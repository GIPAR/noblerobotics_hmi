"""Adaptador ROS/TF/Ollama do mapa 3D. Não publica comandos de movimento."""
import base64
import concurrent.futures
import json
import io
import math
import os
import threading
import time
import sqlite3
import hashlib
import uuid
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import cv2
import message_filters
import numpy as np
import requests
from cv_bridge import CvBridge
from pydantic import BaseModel, ConfigDict, Field
from backend.agent.visual_observation import RoomType,MAX_VISUAL_OBJECTS
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
try:
    from rtabmap_msgs.msg import Info, MapGraph
    _HAS_RTABMAP_MSGS = True
except ImportError:  # real chair runs slam_toolbox (/map); RTAB-Map is optional
    Info = None
    MapGraph = None
    _HAS_RTABMAP_MSGS = False
_RTABMAP_MISSING_LOGGED = False
RTABMAP_UNAVAILABLE_DETAIL = 'rtabmap_msgs indisponível; usando apenas o mapa métrico /map (slam_toolbox)'
RTABMAP_REAL_CHAIR_DISABLED_DETAIL = ('RTAB-Map desabilitado no perfil real_chair; usando o mapa métrico /map '
                                      '(slam_toolbox)')


def _rtabmap_enabled_for_profile(profile) -> bool:
    if not _HAS_RTABMAP_MSGS:
        return False
    is_real = profile is not None and getattr(profile, 'is_real_chair', getattr(profile, 'mode', None) == 'real_chair') is True
    if not is_real:
        return True
    return os.getenv('NARA_USE_RTABMAP', '0').strip().lower() in {'1', 'true', 'yes', 'on'}
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener

from nara_mapping import RGBDMap, transform_matrix
from nara_semantic_memory import rebase_pose
from nara_visit_memory import VisitMemory
from nara_orchestration import TracedStateGraph
from langgraph.graph import END
from nara_door_vision import DoorVisionDetector
from nara_map_store import MapStore
from nara_surface_mesh import SurfaceMesh
from nara_perception_events import PerceptionEvents,ViewRequestBudget

OLLAMA_NUM_CTX = 8192
DEFAULT_VLM_NUM_CTX = 2048
MAX_VLM_NUM_CTX = 4096
MIN_VLM_NUM_CTX = 1024
DEFAULT_OLLAMA_KEEP_ALIVE = '5m'
DEFAULT_VLM_KEEP_ALIVE = '15m'
DEFAULT_OPENING_EVIDENCE_TTL_S = 45.0
DEFAULT_AUTO_FRONTAL_DOOR_COOLDOWN_S = 25.0
DEFAULT_CHAT_VLM_GRACE_S = 8.0
DEFAULT_MAX_VOXELS = 40000
HANDLE_QUEUE_KINDS = frozenset({'requested_door_handle', 'handle_view_retry', 'handle_arrival'})


def _default_max_voxels() -> int:
    raw = os.getenv('NARA_MAX_VOXELS', '').strip()
    if raw:
        try:
            value = int(raw)
            if 1000 <= value <= 500000:
                return value
        except ValueError:
            pass
    return DEFAULT_MAX_VOXELS

try:
    from core.nara_pilot_contract import ollama_num_ctx
except ImportError:
    def ollama_num_ctx(model: str | None = None, explicit_env: str | None = None) -> int:
        default_ctx = 4096 if str(model or '').strip().lower().startswith('nara-pilot') else OLLAMA_NUM_CTX
        raw = explicit_env if explicit_env is not None else os.getenv('NARA_OLLAMA_NUM_CTX')
        if raw is None or not str(raw).strip():
            return default_ctx
        try:
            value = int(str(raw).strip())
        except (TypeError, ValueError):
            return default_ctx
        return max(2048, min(32768, value))


def _ollama_keep_alive():
    return os.getenv('NARA_OLLAMA_KEEP_ALIVE', DEFAULT_OLLAMA_KEEP_ALIVE)


def _vlm_keep_alive():
    """Keep VLM warm in VRAM across turns to avoid 11-17 s non-mmap cold-reload mutex stalls.

    On >=12 GiB GPUs nara-pilot-v2-q8 (4.3 GiB) and qwen3.5:2b (2.7 GiB) coexist in
    VRAM; env-overridable via NARA_VLM_KEEP_ALIVE / NARA_OLLAMA_VLM_KEEP_ALIVE for
    smaller GPUs.
    """
    for key in ('NARA_VLM_KEEP_ALIVE', 'NARA_OLLAMA_VLM_KEEP_ALIVE'):
        raw = os.getenv(key, '').strip()
        if raw:
            return raw
    return DEFAULT_VLM_KEEP_ALIVE


def _vlm_num_ctx(model: str | None = None) -> int:
    """Bounded context window for local VLM calls (default 2048 to avoid swap thrashing)."""
    raw = os.getenv('NARA_VLM_NUM_CTX', '').strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return max(MIN_VLM_NUM_CTX, min(MAX_VLM_NUM_CTX, val))
        except ValueError:
            pass
    base = ollama_num_ctx(model)
    return max(MIN_VLM_NUM_CTX, min(DEFAULT_VLM_NUM_CTX, int(base)))


def _summarize_num_ctx(model: str | None = None) -> int:
    """Cap live v2/VLM summarizer calls at 2048 unless NARA_OLLAMA_NUM_CTX is explicitly set."""
    if os.getenv('NARA_OLLAMA_NUM_CTX', '').strip():
        return ollama_num_ctx(model)
    low = str(model or '').strip().lower()
    if low.startswith(('nara-pilot-v2', 'qwen3.5')):
        return _vlm_num_ctx(model)
    return ollama_num_ctx(model)


def _auto_frontal_door_cooldown_s() -> float:
    raw = os.getenv('NARA_AUTO_FRONTAL_DOOR_COOLDOWN_S', '').strip()
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val) and 5.0 <= val <= 120.0:
                return val
        except ValueError:
            pass
    return DEFAULT_AUTO_FRONTAL_DOOR_COOLDOWN_S


def _json_safe_proposal(proposal):
    """Strip non-JSON binary mask arrays while keeping has_mask and mask_polygon."""
    if not isinstance(proposal, dict) or 'mask' not in proposal:
        return proposal
    cleaned = {k_p: v_p for k_p, v_p in proposal.items() if k_p != 'mask'}
    if proposal.get('mask') is not None:
        cleaned['has_mask'] = True
    return cleaned


def _encode_raw_rgb_jpeg(rgb, quality: int = 85) -> bytes | None:
    if rgb is None:
        return None
    ok, encoded = cv2.imencode(
        '.jpg',
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
    )
    return encoded.tobytes() if ok else None


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=1, max_length=80)
    bbox: list[float] = Field(min_length=4, max_length=4)


class InventoryCrop(BaseModel):
    model_config = ConfigDict(extra='forbid')
    objects: list[Proposal] = Field(max_length=8)


class DoorProposal(BaseModel):
    model_config=ConfigDict(extra='forbid')
    bbox: list[float]=Field(min_length=4,max_length=4)
    state: Literal['open','closed','unknown']
    kind:Literal['sliding','hinged','automatic','glass_sliding','unknown']='unknown'
    handle_bbox:list[float]|None=Field(default=None,min_length=4,max_length=4)


class Observations(BaseModel):
    model_config = ConfigDict(extra="forbid")
    room_type: RoomType
    description: str = Field(min_length=1, max_length=350)
    objects: list[Proposal] = Field(max_length=MAX_VISUAL_OBJECTS)
    doors: list[DoorProposal] = Field(default_factory=list,max_length=6)


class PlaceSummary(BaseModel):
    model_config = ConfigDict(extra='forbid')
    room_type: RoomType
    name: str = Field(min_length=1,max_length=80)
    description: str = Field(min_length=1,max_length=1200)
    evidence_ids: list[str] = Field(min_length=2,max_length=6)
    evidence_sufficient: bool
    exploration_action: Literal['inspect_more','allow_exit']='inspect_more'
    exploration_reason: str=Field(default='',max_length=300)


class DoorInspectionAdmission(dict):
    """Structured admission dict whose truthiness reflects whether the request was accepted."""

    def __bool__(self):
        return bool(self.get('accepted', False))


class MappingService:
    def __init__(self, node):
        self.node = node
        profile = getattr(node, 'runtime_profile', None)
        if profile is not None and not isinstance(getattr(profile, 'mode', None), str):
            profile = None  # Mock/SimpleNamespace test nodes keep the legacy namespace
        self.runtime_profile = profile
        legacy_ns = f'/noblenara/{node.robot_codename}'
        legacy_tf = legacy_ns.lstrip('/')

        def _pstr(name, default):
            value = getattr(profile, name, None) if profile is not None else None
            return value if isinstance(value, str) and value else default

        if profile is not None:
            self.fixed_frame = _pstr('map_frame', legacy_tf + '/map').lstrip('/')
            rgbd_reliable = getattr(profile, 'rgbd_reliable', False) is True
            shadow_mode = getattr(profile, 'shadow_mode', False) is True
        else:
            self.fixed_frame = os.getenv('NARA_MAP_FRAME',f'noblenara/{node.robot_codename}/map')
            rgbd_reliable = os.getenv("NARA_RGBD_RELIABLE", "1") == "1"
            shadow_mode = os.getenv('NARA_SHADOW_MODE', '').strip().lower() in {'1', 'true', 'yes', 'on'}
        self.shadow_mode = shadow_mode
        self.base_frame = _pstr('base_frame', legacy_tf + '/robot_footprint').lstrip('/')
        self.odom_frame = _pstr('odom_frame', legacy_tf + '/odom').lstrip('/')
        self.map_topic = _pstr('map_topic', legacy_ns + '/map')
        self.camera_rgb_topic = _pstr('camera_rgb_topic', legacy_ns + '/camera_link/image')
        self.camera_depth_topic = _pstr('camera_depth_topic', legacy_ns + '/camera_link/depth_image')
        self.camera_info_topic = _pstr('camera_info_topic', legacy_ns + '/camera_link/camera_info')
        self.rgbd_reliable = rgbd_reliable
        self.rtabmap_available = _HAS_RTABMAP_MSGS
        use_rtabmap = _rtabmap_enabled_for_profile(profile)
        self.use_rtabmap = use_rtabmap
        self.map = RGBDMap(voxel_m=.07, stride=4, max_voxels=_default_max_voxels())
        self.bridge = CvBridge()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, node)
        self.lock = threading.RLock()
        self.generation = 0
        self.odometry_session_id = uuid.uuid4().hex
        self.handle_observation = None
        self.handle_session_until = 0.0
        self.handle_session_generation = 0
        self.handle_session_door_id = None
        self.suspended = False
        self.packet = None
        self.packet_stamp_ns = (None, None)
        self._packet_stamps_ns = deque(maxlen=8)
        self.pending = None
        self.primary_frames = deque(maxlen=4)
        self.last_registration = 0.0
        self.status = {"sensor": "waiting", "detail": "Aguardando RGB, profundidade e calibração",
                       "job": "idle", "model": None, "latency_s": None}
        self.visual_observation = None
        self.store=MapStore(os.getenv('NARA_MAP_STORE','/workspace/nara-sim/evidence/maps'),self.fixed_frame,
                           os.getenv('NARA_WORLD_FILE',str(Path(__file__).resolve().parents[1]/'worlds/nara_research.world')))
        self.surface=SurfaceMesh(archive_dir=self.store.session_dir/'mesh-patches')
        from nara_closed_doors import ClosedDoorObservations
        self.closed_doors=ClosedDoorObservations()
        self.memory=VisitMemory(self.store.session_dir/'observations.json',self.store.manifest['map_id'],autoload=True)
        self.persistence_status={'loaded':False,'saved_at':None,'map_id':self.store.manifest['map_id']}
        self.slam_continuity={}
        self.slam_saved_continuity={}
        self.metric_continuity={};self.metric_saved_continuity={}
        try:
            saved=self.store.load()
            if saved:
                self.closed_doors.restore(saved.get('closed_doors',[]))
                self.surface.restore(saved.get('surface_mesh',{}))
                self.slam_saved_continuity=saved.get('slam_continuity',{})
                self.metric_saved_continuity=saved.get('metric_continuity',{})
                self.map.frame_id=self.fixed_frame;self.map.objects=saved.get('objects',[])
                for point in saved.get('points',[]):
                    self.map.voxels[tuple(np.floor(np.asarray(point[:3])/.07).astype(int))]=np.asarray(point)
                self.persistence_status['loaded']=True
        except (OSError,ValueError,TypeError) as exc:self.persistence_status['error']=str(exc)
        self.persistence_status['localization']='awaiting_slam_relocalization' if self.persistence_status['loaded'] else 'current_session'
        self.slam_reference_ids=set()
        database=self.store.root/f'rtabmap-{self.store.world_hash[:12]}.db'
        if database.exists():
            try:
                with sqlite3.connect(f'file:{database}?mode=ro',uri=True,timeout=1) as db:
                    self.slam_reference_ids={row[0] for row in db.execute('SELECT id FROM Node')}
            except sqlite3.Error:pass
        if use_rtabmap:
            self.info_sub=node.create_subscription(Info,f'/noblenara/{node.robot_codename}/info',self._on_slam_info,10)
        else:
            self.info_sub=None
            if not _HAS_RTABMAP_MSGS:
                global _RTABMAP_MISSING_LOGGED
                if not _RTABMAP_MISSING_LOGGED:
                    _RTABMAP_MISSING_LOGGED = True
                    try:
                        node.get_logger().warning(RTABMAP_UNAVAILABLE_DETAIL)
                    except Exception:
                        pass
        self.worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="nara-vlm")
        self.future = None
        self.events = PerceptionEvents()
        self.pending_room_entries = deque(maxlen=self.events.capacity)
        self.inspection_budget=ViewRequestBudget()
        self.inspection_region = None
        self.inspection_views = 0
        self.inspection_pose = None
        from nara_object_detector import create_object_detector
        det_thresh_raw = os.getenv('NARA_DETECTOR_THRESHOLD', '').strip()
        try:
            det_thresh = float(det_thresh_raw) if det_thresh_raw else 0.38
            if not (0.0 < det_thresh < 1.0):
                det_thresh = 0.38
        except ValueError:
            det_thresh = 0.38
        self.object_detector=create_object_detector(threshold=det_thresh)
        self.vlm_retry_after=0.
        self._vlm_retry_source=None
        self.advisor_backoff = (0., None)
        self.door_inspections = {}
        self.door_opening_evidence = {}
        self.frontal_door_verdicts = self.door_opening_evidence
        self._door_inspection_seq = 0
        self.geometry_worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="nara-rgbd")
        self.geometry_future = None
        self.summary_worker=concurrent.futures.ThreadPoolExecutor(max_workers=1,thread_name_prefix='nara-place-summary')
        self.summary_future=None
        self.last_partition=0.;self.partition_future=None
        self.door_worker=concurrent.futures.ThreadPoolExecutor(max_workers=1,thread_name_prefix="nara-door-cv")
        self.door_detector=DoorVisionDetector()
        self.room_events_pub = (
            None if shadow_mode
            else node.create_publisher(String, f'/noblenara/{node.robot_codename}/room_transitions', 10)
        )
        if self.door_detector.error:node.get_logger().warning('YOLO de portas indisponível; perfil RGB-D '+self.door_detector.profile+': '+self.door_detector.error)
        self.door_future=None;self.last_door_stamp=-1.
        from nara_detection_preview import IsolatedCVWorker, ObjectPreviewDetector
        self.object_preview_detector=ObjectPreviewDetector()
        mp_enabled = os.getenv('NARA_CV_MULTIPROCESS', '1').strip().lower() not in {'0', 'false', 'off', 'no'}
        self._cv_process_worker = IsolatedCVWorker() if mp_enabled else None
        self._last_partition_sig = None
        self._last_partition_at = 0.0
        self.detection_preview=None
        self.detection_frames=deque(maxlen=12)
        self.perception_graph=self._build_perception_graph()
        self.slam_poses={}
        self.graph_sub=(node.create_subscription(MapGraph,f'/noblenara/{node.robot_codename}/mapGraph',self._on_pose_graph,
                           QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
                        if use_rtabmap else None)
        self.metric_sub=node.create_subscription(OccupancyGrid,self.map_topic,self._on_metric_map,
                           QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.optimized_cloud = None
        self.cloud_received = 0.0
        self.cloud_future = None
        self.pending_cloud = None
        # RTAB-Map publishes a latched map: receive it even after a gateway restart
        # while the robot is stationary and no new map update is produced.
        cloud_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.cloud_sub = (node.create_subscription(PointCloud2,
            f"/noblenara/{node.robot_codename}/cloud_map", self._on_cloud, cloud_qos)
            if use_rtabmap else None)
        # O ros_gz_bridge atual oferece RELIABLE. Neste ambiente a assinatura
        # BEST_EFFORT perdeu os pacotes RGB grandes; fila confiável e limitada
        # mantém a sincronização. Câmera real (ZED 2i) publica BEST_EFFORT:
        # o perfil real_chair usa rgbd_reliable=False (qos_profile_sensor_data).
        qos = QoSProfile(depth=5) if rgbd_reliable else qos_profile_sensor_data
        self.subscribers = [message_filters.Subscriber(node, Image, self.camera_rgb_topic, qos_profile=qos),
                            message_filters.Subscriber(node, Image, self.camera_depth_topic, qos_profile=qos),
                            message_filters.Subscriber(node, CameraInfo, self.camera_info_topic, qos_profile=qos)]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.subscribers, queue_size=6, slop=.08)
        self.sync.registerCallback(self._on_rgbd)
        self.assistance_pending = None
        self.assistance_frames = deque(maxlen=8)
        assistance_topic = os.getenv('NARA_ASSISTANCE_RGBD_TOPIC')
        if assistance_topic:
            assistance_topic = assistance_topic.rstrip('/')
            self.assistance_subscribers = [message_filters.Subscriber(
                node, message_type, f'{assistance_topic}/{suffix}', qos_profile=qos)
                for suffix, message_type in [('image', Image), ('depth_image', Image), ('camera_info', CameraInfo)]]
            self.assistance_sync = message_filters.ApproximateTimeSynchronizer(
                self.assistance_subscribers, queue_size=4, slop=.05)
            self.assistance_sync.registerCallback(self._on_assistance_rgbd)
        self.retry_timer = node.create_timer(.05, self._fuse_pending)
        self.cloud_retry_timer = node.create_timer(.5, self._fuse_cloud)
        self.persist_timer=node.create_timer(30.,self._periodic_save)
        self.place_timer=node.create_timer(4.,self._schedule_partition)
        self.door_timer=node.create_timer(.5,self._schedule_doors)
        self.visit_timer=node.create_timer(.1,self._track_visits)
        self.event_timer=node.create_timer(.5,self._dispatch_perception_event)

    def _base_frame_id(self):
        frame = getattr(self, 'base_frame', None)
        return frame if isinstance(frame, str) and frame else f'noblenara/{self.node.robot_codename}/robot_footprint'

    def _odom_frame_id(self):
        frame = getattr(self, 'odom_frame', None)
        return frame if isinstance(frame, str) and frame else f'noblenara/{self.node.robot_codename}/odom'

    def _map_topic(self):
        topic = getattr(self, 'map_topic', None)
        return topic if isinstance(topic, str) and topic else f'/noblenara/{self.node.robot_codename}/map'

    def _is_shadow_mode(self) -> bool:
        if getattr(self, 'shadow_mode', False) is True:
            return True
        profile = getattr(self, 'runtime_profile', None)
        if profile is None:
            node_profile = getattr(getattr(self, 'node', None), 'runtime_profile', None)
            if node_profile is not None and isinstance(getattr(node_profile, 'mode', None), str):
                profile = node_profile
        return profile is not None and getattr(profile, 'shadow_mode', False) is True

    def _track_visits(self):
        """Crossing authority uses RGB-D portals + localized pose, not /scan or /map."""
        with self.lock:
            if getattr(self, 'suspended', False):
                return
            if self.persistence_status.get('localization') == 'awaiting_slam_relocalization':
                return
            fixed_frame = self.fixed_frame
            generation = self.generation
            memory = self.memory
            base_frame = self._base_frame_id()
        try:
            tf = self.tf.lookup_transform(fixed_frame, base_frame, Time())
            stamp = Time.from_msg(tf.header.stamp)
            if abs((self.node.get_clock().now() - stamp).nanoseconds) > 1_000_000_000:
                return
            matrix = transform_matrix(tf)
        except Exception:
            return
        with self.lock:
            if (getattr(self, 'suspended', False)
                    or self.generation != generation
                    or self.memory is not memory
                    or self.persistence_status.get('localization') == 'awaiting_slam_relocalization'):
                return
        memory.track_pose(
            (float(matrix[0, 3]), float(matrix[1, 3]), float(np.arctan2(matrix[1, 0], matrix[0, 0]))),
            None,
            {'frame_id': fixed_frame},
            stamp.nanoseconds / 1e9,
        )
        self._emit_room_transitions(memory, generation)
        now_track = time.monotonic()
        with self.lock:
            if (getattr(self, 'suspended', False)
                    or self.generation != generation
                    or self.memory is not memory
                    or self.persistence_status.get('localization') == 'awaiting_slam_relocalization'):
                return
            last_inspect = getattr(self, '_last_visit_inspect_at', 0.0)
            if now_track - last_inspect < 0.5:
                return
            self._last_visit_inspect_at = now_track
        self._inspect_region(matrix, expected_generation=generation, expected_memory=memory)

    def _emit_room_transitions(self,memory,generation):
        """Bounded CV event delivery; optional summary is a background worker."""
        lock = getattr(self, 'lock', nullcontext())
        with lock:
            if generation != self.generation or self.suspended:
                return
        for event in memory.drain_room_events():
            room_pub = getattr(self, 'room_events_pub', None)
            if room_pub is not None and not self._is_shadow_mode():
                room_pub.publish(String(data=json.dumps(event, ensure_ascii=False)))
            with lock:
                if generation != self.generation or self.suspended:
                    return
                self.status['last_room_transition'] = event
                if os.getenv('NARA_AI_ENABLED', '0') == '1':
                    self.pending_room_entries.append({
                        'event': event,
                        'deadline': time.monotonic() + 12.,
                        'payload': None,
                    })
            request = memory.summary_input(event['from_region_id'])
            if request:
                self._schedule_summary(request, memory, generation)

    def _schedule_room_entry(self):
        """Preserve each captured visit while vision has a backlog."""
        entries = getattr(self, 'pending_room_entries', ())
        if not entries:
            return
        with self.memory.lock:
            visit = self.memory.visits[-1] if self.memory.visits else None
        now = time.monotonic()
        nav = getattr(getattr(self, 'node', None), 'navigation', None)
        nav_moving = nav is not None and getattr(nav, 'status', None) in {'sending', 'navigating', 'settling'}
        linear_speed = getattr(getattr(self, 'node', None), 'current_linear_speed', 0.)
        moving_into_room = nav_moving or (isinstance(linear_speed, (int, float)) and abs(linear_speed) > .02)
        for _ in range(len(entries)):
            pending = entries.popleft()
            event = pending['event']
            region = event['target_region_id']
            if now >= pending['deadline']:
                continue
            if pending['payload'] is None:
                if not visit or (visit['region_id'], visit['start_s']) != (region, event['stamp_s']):
                    continue
                prepared = self._prepare_capture()
                chosen = None
                if prepared is not None:
                    packet, capture = prepared
                    if (capture['region_id'] == region and capture['frame_id'] == event['frame_id']
                            and capture['visit_time'] >= event['stamp_s']):
                        if (capture.get('context_role', 'interior') == 'door_transition'
                                and moving_into_room and pending['deadline'] - now > 2.):
                            # Robot is still crossing past the doorway; keep a fallback
                            # snapshot and wait briefly for a clean interior viewpoint
                            # so room_entry is not downgraded to door_transition.
                            pending['fallback_capture'] = (packet, capture)
                        else:
                            chosen = (packet, capture)
                if chosen is None and pending.get('fallback_capture') is not None:
                    if not moving_into_room or pending['deadline'] - now <= 2.:
                        chosen = pending['fallback_capture']
                if chosen is not None:
                    packet, capture = chosen
                    capture = {**capture, 'inspection_kind': 'room_entry', 'entry_event_id': event['event_id']}
                    pending['payload'] = (packet, capture, self.generation, self.map, self.memory)
                    pending['deadline'] = now + self.events.ttl_s
                    self.inspection_region = region
                    self.inspection_views = 1
                    self.inspection_pose = np.array([capture['x'], capture['y'], capture['yaw']])
            if pending['payload'] is None or not self.events.submit('room_entry', event['event_id'], region, pending['payload']):
                entries.append(pending)
            elif hasattr(self.events, 'drop_matching'):
                entry_packet = pending['payload'][0]
                from_region = event.get('from_region_id')
                self.events.drop_matching(
                    lambda queued: (
                        queued['kind'] == 'room_inspection'
                        and isinstance(queued.get('payload'), tuple)
                        and len(queued['payload']) >= 2
                        and (
                            queued['payload'][0][4] == entry_packet[4]
                            or (from_region is not None and queued['region'] == from_region)
                        )
                    ),
                    status='superseded',
                )

    def _handle_session_guard_active(self):
        until = getattr(self, 'handle_session_until', 0.)
        if time.monotonic() >= until:
            return False
        node = getattr(self, 'node', None)
        if node is not None and getattr(node, 'stop_requested', False):
            return False
        return self.generation == getattr(self, 'handle_session_generation', self.generation)

    def _closed_doors_snapshot(self, poses=None):
        doors_store = getattr(self, 'closed_doors', None)
        if doors_store is None:
            return []
        from nara_closed_doors import ClosedDoorObservations
        store = getattr(self, 'store', None)
        manifest = getattr(store, 'manifest', None) if store is not None else None
        map_id = manifest.get('map_id') if isinstance(manifest, dict) else None
        if isinstance(doors_store, ClosedDoorObservations) and map_id is not None:
            return doors_store.snapshot(poses, map_id=map_id)
        return doors_store.snapshot(poses)

    def _handle_freshness_telemetry(self, door_id, doors=None):
        if doors is None:
            doors = self._closed_doors_snapshot(dict(getattr(self, 'slam_poses', {})))
        door = next((d for d in doors if isinstance(d, dict) and d.get('id') == door_id), None)
        handle = door.get('handle') if isinstance(door, dict) else None
        active_views = int(handle.get('multi_view_count', 0)) if isinstance(handle, dict) else 0
        oldest_age = handle.get('oldest_view_age_s') if isinstance(handle, dict) else None
        newest_age = handle.get('newest_view_age_s') if isinstance(handle, dict) else None
        remaining = handle.get('remaining_freshness_s') if isinstance(handle, dict) else None
        freshness_basis = handle.get('freshness_basis') if isinstance(handle, dict) else None
        if isinstance(door, dict) and isinstance(handle, dict) and oldest_age is None:
            ages = [
                v['age_s'] for v in door.get('handle_views', [])
                if v.get('metric_consistent') is True and v.get('age_s') is not None
            ]
            if ages:
                oldest_age = round(max(ages), 3)
                newest_age = round(min(ages), 3)
                ttl = getattr(getattr(self, 'closed_doors', None), 'view_ttl_s', 120.)
                span = getattr(getattr(self, 'closed_doors', None), 'max_chain_span_s', 240.)
                remaining = round(min(max(0., ttl - newest_age), max(0., span - oldest_age)), 3)
                freshness_basis = 'chain_of_custody' if oldest_age > ttl else 'base_ttl'
        vlm_info = self.status.get('vlm', {}) if isinstance(getattr(self, 'status', None), dict) else {}
        return {
            'active_views': active_views,
            'required_views': 3,
            'oldest_view_age_s': oldest_age,
            'newest_view_age_s': newest_age,
            'remaining_freshness_s': remaining,
            'freshness_basis': freshness_basis,
            'handle_conflict': bool(isinstance(door, dict) and door.get('handle_conflict_stamp_s') is not None),
            'vlm_fallback_active': bool(vlm_info.get('fallback_active', False)),
            'vlm_provider': (
                vlm_info.get('active_provider')
                or vlm_info.get('provider')
                or os.getenv('NARA_VLM_PROVIDER', 'ollama')
            ),
        }

    def _inspect_region(self, matrix, *, expected_generation=None, expected_memory=None):
        """Bounded novel views, rather than stopping forever after three images."""
        if os.getenv('NARA_AI_ENABLED', '0') != '1':
            return
        lock = getattr(self, 'lock', nullcontext())
        with lock:
            if getattr(self, 'suspended', False):
                return
            generation = expected_generation if expected_generation is not None else getattr(self, 'generation', None)
            if generation is not None and getattr(self, 'generation', None) != generation:
                return
            memory = self.memory
            if expected_memory is not None and memory is not expected_memory:
                return

        def _still_valid(expected_region=None):
            if getattr(self, 'suspended', False):
                return False
            if generation is not None and getattr(self, 'generation', None) != generation:
                return False
            if self.memory is not memory:
                return False
            if expected_region is not None and self.inspection_region != expected_region:
                return False
            return True

        region = memory.active_region
        pose = np.array([matrix[0, 3], matrix[1, 3], np.arctan2(matrix[1, 0], matrix[0, 0])])
        need_coverage = False
        packet = None
        slam_poses = {}
        views_snapshot = 0
        admission = None
        with lock:
            if not _still_valid():
                return
            if region != self.inspection_region:
                self.inspection_region = region
                self.inspection_views = 0
                self.inspection_pose = None
            if not region:
                return
            if any(entry['payload'] is None and entry['event']['target_region_id'] == region
                   for entry in getattr(self, 'pending_room_entries', ())):
                return
            if not hasattr(self, 'inspection_budget'):
                self.inspection_budget = ViewRequestBudget()
            if self._door_inspection_active_or_pending():
                return
            if self._handle_session_guard_active():
                return
            if self._direct_motion_active():
                # Defer low-priority background room_inspection (YOLOX + VLM)
                # until direct motion stops so cold model loads never thrash RAM/GIL
                # mid-walk (and so the captured room view is sharp, not moving).
                return
            lease = getattr(self, 'handle_observation', None)
            if lease and self._handle_mission_valid(lease):
                obs_state = self.status.get('handle_observation', {}).get('state')
                nav_succeeded = self.node.navigation.status == 'succeeded'
                pending_arrival_capture = (
                    nav_succeeded and not lease['at_viewpoint']
                    and not lease['arrival_requested'] and lease['requests'] > 0
                )
                if ((lease['at_viewpoint'] or nav_succeeded)
                        and (obs_state in {'following_approach', 'capture_queued', 'analyzing', 'awaiting_retry'}
                             or pending_arrival_capture)):
                    # Keep the next worker slot for the requested handle view. Periodic
                    # room coverage resumes once handle acquisition finishes.
                    return
            budget = self.inspection_budget
            admission = budget.snapshot(region)
            if hasattr(self, 'status'):
                self.status['view_budget'] = admission
            if not admission['remaining']:
                return
            old = self.inspection_pose
            if old is not None and np.linalg.norm(pose[:2] - old[:2]) < .6 and abs(np.arctan2(np.sin(pose[2] - old[2]), np.cos(pose[2] - old[2]))) < .5:
                return
            if self.inspection_views >= 3 and getattr(self, 'packet', None) is not None:
                now = time.monotonic()
                if now - getattr(self, 'last_coverage_check', 0.) < 2.:
                    return
                self.last_coverage_check = now
                need_coverage = True
                packet = self.packet
                slam_poses = dict(getattr(self, 'slam_poses', {}))
                views_snapshot = self.inspection_views
        if need_coverage:
            from nara_view_coverage import capture_visibility, analyzed_coverage, visible_mask
            nav = self.node.navigation
            with nav.lock:
                if nav.grid is None or nav.meta is None:
                    return
                grid = nav.grid.copy()
                meta = dict(nav.meta)
            with memory.lock:
                frames = [f for f in memory.keyframes if f.get('region_id') == region and not f.get('legacy')][-60:]
            seen = analyzed_coverage(frames, grid, meta, slam_poses, region)
            current = visible_mask(grid, meta, capture_visibility(packet))
            gain = float(np.count_nonzero(current & ~seen) * meta['resolution'] ** 2)
            with lock:
                if not _still_valid(region):
                    return
                if hasattr(self, 'status'):
                    self.status['view_coverage'] = {
                        'new_visible_m2': round(gain, 2),
                        'scope': 'estimated_2d_visibility_not_object_completeness',
                        'requested_views_this_visit': views_snapshot,
                        'request_limit': admission['limit'],
                        'request_budget_window_s': admission['window_s'],
                    }
            if seen.any() and gain < .5:
                return
        with lock:
            if not _still_valid(region) or getattr(self, 'inspection_budget', None) is not budget:
                return
        token = budget.acquire(region)
        if token is None:
            return
        accepted = False
        try:
            with lock:
                if not _still_valid(region):
                    return
            if getattr(self.request_event, '__func__', None) is MappingService.request_event:
                accepted = self.request_event(
                    'room_inspection',
                    f'{region}:{memory.current_stamp:.6f}',
                    on_evict=lambda _ev, tok=token: budget.release(tok),
                )
            else:
                accepted = self.request_event('room_inspection', f'{region}:{memory.current_stamp:.6f}')
            if accepted:
                with lock:
                    if _still_valid(region):
                        self.inspection_views += 1
                        self.inspection_pose = pose
        finally:
            if not accepted:
                budget.release(token)
            with lock:
                if _still_valid(region) and hasattr(self, 'status'):
                    self.status['view_budget'] = budget.snapshot(region)

    def _door_inspection_active_or_pending(self):
        events = getattr(self, 'events', None)
        if events is not None and hasattr(events, 'has_pending') and events.has_pending({'requested_door'}):
            return True
        inspections = getattr(self, 'door_inspections', None)
        if not isinstance(inspections, dict) or not inspections:
            return False
        now = time.monotonic()
        generation = getattr(self, 'generation', None)
        for entry in list(inspections.values()):
            if not isinstance(entry, dict):
                continue
            if entry.get('status') in {'queued', 'running'}:
                if generation is not None and entry.get('generation') != generation:
                    continue
                if 0. <= now - entry.get('created_at', 0.) < 45.:
                    return True
        return False

    def _active_door_inspection_ids(self):
        """Return set of door/portal IDs currently queued or running focused inspection."""
        ids = set()
        now = time.monotonic()
        generation = getattr(self, 'generation', None)
        inspections = getattr(self, 'door_inspections', None)
        if isinstance(inspections, dict):
            for entry in list(inspections.values()):
                if not isinstance(entry, dict) or entry.get('status') not in {'queued', 'running'}:
                    continue
                if generation is not None and entry.get('generation') != generation:
                    continue
                if 0. <= now - entry.get('created_at', 0.) < 45.:
                    for key in ('target_id', 'resolved_target_id'):
                        val = entry.get(key)
                        if isinstance(val, str) and val:
                            ids.add(val)
        events = getattr(self, 'events', None)
        if events is not None and hasattr(events, 'pending'):
            with events.lock:
                for ev in list(events.pending):
                    if ev.get('kind') != 'requested_door':
                        continue
                    payload = ev.get('payload')
                    if isinstance(payload, tuple) and len(payload) >= 2 and isinstance(payload[1], dict):
                        region = payload[1].get('jamb_target_region')
                        if isinstance(region, dict):
                            for key in ('prior_observation_id', 'resolved_target_id', 'portal_id'):
                                val = region.get(key)
                                if isinstance(val, str) and val:
                                    ids.add(val)
        return ids

    def _current_map_id(self):
        store = getattr(self, 'store', None)
        manifest = getattr(store, 'manifest', None) if store is not None else None
        return manifest.get('map_id') if isinstance(manifest, dict) else None

    def _record_opening_evidence(self, door_ids, verdict):
        if not hasattr(self, 'door_opening_evidence') or not isinstance(self.door_opening_evidence, dict):
            self.door_opening_evidence = {}
        self.frontal_door_verdicts = self.door_opening_evidence
        all_ids = [d for d in door_ids if isinstance(d, str) and d]
        # If a measured doorway verdict carries calibrated (x, y, yaw), also bind it
        # to any matching canonical confirmed portal so jamb-* and portal-* stay unified.
        if (isinstance(verdict, dict) and verdict.get('frame_id')
                and all(isinstance(verdict.get(k), (int, float)) and math.isfinite(verdict[k]) for k in ('x', 'y'))):
            memory = getattr(self, 'memory', None)
            if memory is not None and hasattr(memory, 'portals'):
                try:
                    from nara_place_geometry import canonical_portal_cluster, dominant_reopened_portal, matching_portals
                    with getattr(memory, 'lock', nullcontext()):
                        portals = list(memory.portals)
                    nearby = matching_portals(verdict, portals, verdict['frame_id'])
                    canonical = canonical_portal_cluster(verdict, nearby) or dominant_reopened_portal(verdict, nearby)
                    if canonical is not None and canonical.get('id') and canonical['id'] not in all_ids:
                        all_ids.append(canonical['id'])
                except Exception:
                    pass
        for door_id in all_ids:
            self.door_opening_evidence[door_id] = dict(verdict)
        while len(self.door_opening_evidence) > 32:
            self.door_opening_evidence.pop(next(iter(self.door_opening_evidence)))

    def get_opening_evidence(
        self,
        door_or_id,
        *,
        now=None,
        map_id=None,
        frame_id=None,
        generation=None,
        max_age_s=DEFAULT_OPENING_EVIDENCE_TTL_S,
    ):
        """Return currently valid real-sensor opening evidence for a door/portal, else None."""
        now = time.monotonic() if now is None else float(now)
        if getattr(self, 'suspended', False):
            return None
        if getattr(self, 'persistence_status', {}).get('localization') == 'awaiting_slam_relocalization':
            return None
        door_id = door_or_id.get('id') if isinstance(door_or_id, dict) else door_or_id
        if not isinstance(door_id, str) or not door_id:
            return None
        store = getattr(self, 'door_opening_evidence', None)
        verdict = store.get(door_id) if isinstance(store, dict) else None
        if verdict is None and isinstance(door_or_id, dict):
            candidate = door_or_id.get('opening_evidence')
            if isinstance(candidate, dict):
                verdict = candidate
        if not isinstance(verdict, dict):
            return None
        expected_gen = getattr(self, 'generation', None) if generation is None else generation
        if expected_gen is not None and verdict.get('generation') is not None and verdict['generation'] != expected_gen:
            return None
        expected_frame = getattr(self, 'fixed_frame', None) if frame_id is None else frame_id
        if expected_frame is not None and verdict.get('frame_id') is not None and verdict['frame_id'] != expected_frame:
            return None
        expected_map = self._current_map_id() if map_id is None else map_id
        if expected_map is not None and verdict.get('map_id') is not None and verdict['map_id'] != expected_map:
            return None
        recorded = verdict.get('recorded_monotonic')
        if recorded is not None:
            age = now - float(recorded)
            if not math.isfinite(age) or age < 0. or age > float(max_age_s):
                return None
        return dict(verdict)

    def _snapshot_portals(self):
        memory = getattr(self, 'memory', None)
        if memory is None or not hasattr(memory, 'portals'):
            return []
        lock = getattr(memory, 'lock', None)
        if lock is not None:
            with lock:
                return [dict(p) for p in memory.portals]
        return [dict(p) for p in memory.portals]

    def _refresh_primary_packet(self, now=None):
        """Re-register the newest synchronized RGB-D frame if self.packet is missing/stale."""
        now = time.monotonic() if now is None else float(now)
        with self.lock:
            packet = getattr(self, 'packet', None)
            source_packet, source = getattr(self, 'packet_source', (None, None))
            generation = getattr(self, 'generation', 0)
            frame_id = getattr(self, 'fixed_frame', None)
            stale = packet is None or not (0. <= now - packet[-1] <= 2.)
            candidates = (
                [entry for _, entry in reversed(getattr(self, 'primary_frames', ()))
                 if 0. <= now - entry[-1] <= 2.][:4]
                if stale else []
            )
        if not stale:
            return packet, (source if source_packet is packet else None)
        for entry in candidates:
            try:
                fresh_packet, fresh_source = self._register_rgbd(*entry)
            except Exception:
                continue
            fresh_ns = self._stamp_ns_for_packet(fresh_packet)
            with self.lock:
                if not getattr(self, 'suspended', False) and generation == getattr(self, 'generation', 0) and frame_id == getattr(self, 'fixed_frame', None):
                    self.packet = fresh_packet
                    self.packet_stamp_ns = (fresh_packet, fresh_ns)
                    self.packet_source = (fresh_packet, fresh_source)
                    return fresh_packet, fresh_source
            return None, None
        return None, None

    def _resolve_door_target_region(
        self,
        target_id,
        packet,
        capture,
        now,
        *,
        frames_snapshot=None,
        portals_snapshot=None,
        poses=None,
        localized=True,
    ):
        """Resolve a fresh doorway crop ROI for target_id from live RGB-D observations."""
        import copy
        from backend.agent.door_detail import selected_jamb_region
        from nara_detection_preview import project_measured_doors, _rebased_frame_outline
        from nara_place_geometry import (
            canonical_portal_cluster,
            compatible_portal_geometry,
            dominant_reopened_portal,
            is_confirmed_slam_drift_cluster,
            same_outer_jambs,
        )

        if not isinstance(target_id, str) or not target_id.strip():
            return None
        frame_id = capture['frame_id']
        frames = list(frames_snapshot) if frames_snapshot is not None else list(getattr(self, 'detection_frames', ()))
        portals = list(portals_snapshot) if portals_snapshot is not None else self._snapshot_portals()
        poses = dict(poses) if poses is not None else dict(getattr(self, 'slam_poses', {}))

        def _attach_geometry(region, door_obj, *, resolved_id=None, depth_reverified=True):
            enriched = dict(region)
            enriched.setdefault('prior_observation_id', target_id)
            enriched['resolved_target_id'] = resolved_id or (door_obj.get('id') if isinstance(door_obj, dict) else target_id) or target_id
            enriched.setdefault('capture_stamp_s', packet[4])
            enriched.setdefault('frame_id', frame_id)
            enriched.setdefault('jamb_depth_reverified', bool(depth_reverified))
            if isinstance(door_obj, dict):
                for key in ('x', 'y', 'yaw', 'width_m', 'frame_geometry_status', 'blocking_surface_measured'):
                    if key in door_obj and door_obj[key] is not None and key not in enriched:
                        enriched[key] = door_obj[key]
                if door_obj.get('frame_outline_3d') is not None and 'frame_outline_3d' not in enriched:
                    enriched['frame_outline_3d'] = copy.deepcopy(door_obj['frame_outline_3d'])
                if str(door_obj.get('id', '')).startswith('portal-'):
                    enriched['portal_id'] = door_obj['id']
            return enriched

        def _find_matching_entry(door_id):
            for frame in reversed(frames):
                if not 0. <= now - frame.get('received_at', -math.inf) < 4.:
                    continue
                for field in ('doors', 'door_candidates'):
                    for door in frame.get(field, ()):
                        if door.get('id') == door_id and door.get('frame_id') == frame_id:
                            return door
            for portal in portals:
                if portal.get('id') == door_id and portal.get('frame_id') == frame_id and portal.get('tracking_status') == 'confirmed':
                    return portal
            return None

        # 1. Primary path: selected_jamb_region (preserves exact existing contract)
        region = selected_jamb_region(frames, packet, target_id, frame_id, now)
        if region is not None:
            matched = _find_matching_entry(target_id)
            return _attach_geometry(region, matched, resolved_id=target_id, depth_reverified=True)

        # 2. SLAM pose-rebased projection from detection_frames
        selected_frames = [
            {
                'received_at': frame['received_at'],
                'doors': [
                    door for field in ('doors', 'door_candidates')
                    for door in frame.get(field, ())
                    if door.get('id') == target_id and door.get('frame_id') == frame_id
                ],
            }
            for frame in frames
        ]
        reprojected = project_measured_doors(selected_frames, packet, now, poses=poses) if poses else []
        if reprojected:
            door = reprojected[0]
            box = door.get('bbox')
            if isinstance(box, list) and len(box) == 4 and box[0] < box[2] and box[1] < box[3]:
                base = {
                    'bbox': copy.deepcopy(box),
                    'support_polygon': copy.deepcopy(door.get('frame_outline')),
                    'prior_observation_id': target_id,
                    'proposal_origin': 'current_rgbd_jamb',
                    'capture_stamp_s': packet[4],
                    'frame_id': frame_id,
                }
                return _attach_geometry(base, door, resolved_id=target_id, depth_reverified=True)

        # 3. Confirmed portal fallback (covers frame eviction & jamb-* <-> portal-* promotion)
        confirmed_portals = [
            p for p in portals
            if p.get('frame_id') == frame_id and p.get('tracking_status') == 'confirmed'
        ]
        matched_source = _find_matching_entry(target_id)
        bridge_portals = [p for p in confirmed_portals if p.get('id') == target_id]
        if not bridge_portals and matched_source is not None:
            bridge_portals = [
                p for p in confirmed_portals
                if same_outer_jambs(matched_source, p)
                or (all('width_m' in d for d in (matched_source, p)) and compatible_portal_geometry(matched_source, p))
            ]
        portal_bridge = None
        if len(bridge_portals) == 1:
            portal_bridge = bridge_portals[0]
        elif len(bridge_portals) > 1:
            portal_bridge = (
                canonical_portal_cluster(matched_source or {}, bridge_portals)
                if is_confirmed_slam_drift_cluster(bridge_portals)
                else dominant_reopened_portal(matched_source or {}, bridge_portals)
            )
        if portal_bridge is not None:
            portal = portal_bridge
            portal_proj = project_measured_doors(
                [{'received_at': now, 'doors': [portal]}], packet, now, poses=poses
            )
            if portal_proj:
                door = portal_proj[0]
                box = door.get('bbox')
                if isinstance(box, list) and len(box) == 4 and box[0] < box[2] and box[1] < box[3]:
                    base = {
                        'bbox': copy.deepcopy(box),
                        'support_polygon': copy.deepcopy(door.get('frame_outline')),
                        'prior_observation_id': target_id,
                        'proposal_origin': 'current_rgbd_jamb',
                        'capture_stamp_s': packet[4],
                        'frame_id': frame_id,
                    }
                    return _attach_geometry(base, door, resolved_id=portal['id'], depth_reverified=True)

        # 4. Closed-door projected region fallback
        closed_store = getattr(self, 'closed_doors', None)
        if localized and closed_store is not None and hasattr(closed_store, 'region_candidates'):
            regions = closed_store.region_candidates(
                packet, capture, poses, expected_door_id=target_id, localized=True
            )
            if regions:
                return _attach_geometry(regions[0], matched_source, resolved_id=target_id, depth_reverified=True)

        # 5. Depth-relaxed visual-question-only ROI fallback for oblique/flickering recent jambs
        #    (NEVER grants traversability or open confirmation without full RGB-D aperture!)
        candidate_geom = matched_source or (bridge_portals[0] if len(bridge_portals) == 1 else None)
        if candidate_geom is not None and packet is not None and 0. <= now - packet[-1] < 2.:
            outline = _rebased_frame_outline(candidate_geom, poses=poses)
            if outline is not None and outline.shape == (4, 3) and np.isfinite(outline).all():
                try:
                    fixed_to_optical = np.linalg.inv(packet[3])
                    camera = (np.column_stack((outline, np.ones(4))) @ fixed_to_optical.T)[:, :3]
                    if np.all(camera[:, 2] >= .25):
                        h, w = packet[0].shape[:2]
                        pixels = camera @ packet[2].T
                        uv = pixels[:, :2] / pixels[:, 2, None] / [w, h]
                        low = np.clip(uv.min(axis=0), 0., 1.)
                        high = np.clip(uv.max(axis=0), 0., 1.)
                        if (high[0] - low[0]) * w >= 16. and (high[1] - low[1]) * h >= 16.:
                            v0, v1 = int(low[1] * h), max(int(low[1] * h) + 1, int(high[1] * h))
                            u0, u1 = int(low[0] * w), max(int(low[0] * w) + 1, int(high[0] * w))
                            patch = packet[1][v0:v1:2, u0:u1:2]
                            if np.any(np.isfinite(patch) & (patch >= .25)):
                                base = {
                                    'bbox': [float(low[0]), float(low[1]), float(high[0]), float(high[1])],
                                    'support_polygon': uv.tolist(),
                                    'prior_observation_id': target_id,
                                    'proposal_origin': 'current_rgbd_jamb',
                                    'capture_stamp_s': packet[4],
                                    'frame_id': frame_id,
                                }
                                return _attach_geometry(
                                    base,
                                    candidate_geom,
                                    resolved_id=candidate_geom.get('id', target_id),
                                    depth_reverified=False,
                                )
                except (np.linalg.LinAlgError, ValueError, TypeError, IndexError):
                    pass
        return None

    def _finish_door_inspection_record(self, inspection_id, *, status, verdict=None, error=None):
        inspections = getattr(self, 'door_inspections', None)
        if not isinstance(inspections, dict) or not inspection_id:
            return
        entry = inspections.get(inspection_id)
        if not isinstance(entry, dict):
            return
        entry['status'] = status
        if verdict is not None:
            entry['verdict'] = dict(verdict)
        if error is not None:
            entry['error'] = str(error)[:200]
        done = entry.get('done_event')
        if done is not None:
            done.set()

    def request_door_inspection(self, door_id, *, reason='user_crossing', force=True, dispatch=True):
        """Explicitly enqueue a Tier-0 focused door inspection with structured admission status.

        Returns a dict with status in:
        'queued' | 'already_pending' | 'no_camera_frame' | 'ai_disabled' |
        'suspended' | 'target_not_visible' | 'tf_unavailable' | 'queue_full' | 'invalid_target'.
        """
        base_reply = {
            'accepted': False,
            'status': 'rejected',
            'reason': 'rejected',
            'inspection_id': None,
            'door_id': door_id if isinstance(door_id, str) else None,
            'resolved_door_id': None,
            'event_key': None,
            'done_event': None,
            'stamp_s': None,
            'verdict': None,
            'preempted_key': None,
        }
        if os.getenv('NARA_AI_ENABLED', '0') != '1':
            return DoorInspectionAdmission({**base_reply, 'status': 'ai_disabled', 'reason': 'ai_disabled'})
        if not isinstance(door_id, str) or not door_id.strip():
            return DoorInspectionAdmission({**base_reply, 'status': 'invalid_target', 'reason': 'invalid_target'})
        now = time.monotonic()
        with self.lock:
            if getattr(self, 'suspended', False):
                return DoorInspectionAdmission({**base_reply, 'status': 'suspended', 'reason': 'suspended'})
            generation = getattr(self, 'generation', 0)
            frames_snapshot = list(getattr(self, 'detection_frames', ()))
            poses_snapshot = dict(getattr(self, 'slam_poses', {}))
            localized = getattr(self, 'persistence_status', {}).get('localization') != 'awaiting_slam_relocalization'
            custom_prepare = getattr(self._prepare_capture, '__func__', None) is not MappingService._prepare_capture
        portals_snapshot = self._snapshot_portals()

        # Acquire fresh calibrated RGB-D capture OUTSIDE self.lock to respect canonical lock order.
        if custom_prepare:
            prepared = self._prepare_capture()
            if prepared is None:
                return DoorInspectionAdmission({**base_reply, 'status': 'no_camera_frame', 'reason': 'no_camera_frame'})
            packet, capture = prepared
        else:
            packet, source = self._refresh_primary_packet(now)
            if packet is None:
                return DoorInspectionAdmission({**base_reply, 'status': 'no_camera_frame', 'reason': 'no_camera_frame'})
            prepared = self._capture_context(packet, source)
            if prepared is None:
                return DoorInspectionAdmission({**base_reply, 'status': 'tf_unavailable', 'reason': 'tf_unavailable'})
            packet, capture = prepared

        region = self._resolve_door_target_region(
            door_id,
            packet,
            capture,
            time.monotonic(),
            frames_snapshot=frames_snapshot,
            portals_snapshot=portals_snapshot,
            poses=poses_snapshot,
            localized=localized,
        )
        if region is None:
            return DoorInspectionAdmission({
                **base_reply,
                'status': 'target_not_visible',
                'reason': 'target_not_visible',
                'stamp_s': float(packet[4]),
            })
        resolved_id = region.get('resolved_target_id') or door_id
        stamp_ns = self._stamp_ns_for_packet(packet)
        should_dispatch = False

        with self.lock:
            if getattr(self, 'suspended', False) or getattr(self, 'generation', 0) != generation:
                return DoorInspectionAdmission({**base_reply, 'status': 'suspended', 'reason': 'generation_changed'})
            if not hasattr(self, 'door_inspections') or not isinstance(self.door_inspections, dict):
                self.door_inspections = {}
            target_set = {door_id, resolved_id}

            # 1. Deduplicate against an actively running inspection for the same door.
            for existing in self.door_inspections.values():
                if (existing.get('generation') == generation
                        and existing.get('status') == 'running'
                        and ({existing.get('target_id'), existing.get('resolved_target_id')} & target_set)):
                    return DoorInspectionAdmission({
                        **base_reply,
                        'accepted': True,
                        'status': 'already_pending',
                        'reason': 'in_flight',
                        'inspection_id': existing['id'],
                        'resolved_door_id': existing.get('resolved_target_id') or resolved_id,
                        'event_key': existing.get('event_key'),
                        'done_event': existing.get('done_event'),
                        'stamp_s': existing.get('stamp_s'),
                        'verdict': existing.get('verdict'),
                    })

            # 2. Check queued pending requested_door events for the same door.
            pending_ev = (
                self.events.find_pending(
                    lambda ev: (
                        ev.get('kind') == 'requested_door'
                        and isinstance(ev.get('payload'), tuple)
                        and len(ev['payload']) >= 2
                        and isinstance(ev['payload'][1], dict)
                        and (
                            {
                                (ev['payload'][1].get('jamb_target_region') or {}).get('prior_observation_id'),
                                (ev['payload'][1].get('jamb_target_region') or {}).get('resolved_target_id'),
                            } & target_set
                        )
                    )
                )
                if hasattr(self.events, 'find_pending') else None
            )
            if pending_ev is not None:
                pending_stamp = pending_ev['payload'][0][4]
                pending_insp_id = pending_ev['payload'][1].get('door_inspection_id')
                existing = self.door_inspections.get(pending_insp_id) if pending_insp_id else None
                if not force or pending_stamp == packet[4]:
                    return DoorInspectionAdmission({
                        **base_reply,
                        'accepted': True,
                        'status': 'already_pending',
                        'reason': 'already_queued',
                        'inspection_id': pending_insp_id,
                        'resolved_door_id': resolved_id,
                        'event_key': pending_ev.get('key'),
                        'done_event': existing.get('done_event') if isinstance(existing, dict) else None,
                        'stamp_s': float(pending_stamp),
                        'verdict': existing.get('verdict') if isinstance(existing, dict) else None,
                    })
                # force=True with a newer camera frame: supersede stale queued request for this door.
                self.events.drop_matching(lambda ev, k=pending_ev['key']: ev['key'] == k, status='superseded')

            self._door_inspection_seq = getattr(self, '_door_inspection_seq', 0) + 1
            inspection_id = f'door-insp-{self._door_inspection_seq}-{uuid.uuid4().hex[:8]}'
            event_key = f'requested_door:{resolved_id}:{stamp_ns}:{self._door_inspection_seq}'
            done_event = threading.Event()
            frozen_capture = {
                **capture,
                'inspection_kind': 'requested_door',
                'jamb_target_region': region,
                'door_inspection_id': inspection_id,
                'door_inspection_reason': str(reason),
            }
            record = {
                'id': inspection_id,
                'target_id': door_id,
                'resolved_target_id': resolved_id,
                'event_key': event_key,
                'reason': str(reason),
                'status': 'queued',
                'created_at': time.monotonic(),
                'stamp_s': float(packet[4]),
                'frame_id': capture['frame_id'],
                'map_id': capture.get('map_id'),
                'generation': generation,
                'done_event': done_event,
                'verdict': None,
                'error': None,
            }
            self.door_inspections[inspection_id] = record
            while len(self.door_inspections) > 16:
                oldest_id = next(iter(self.door_inspections))
                if oldest_id == inspection_id:
                    break
                oldest = self.door_inspections.pop(oldest_id)
                if oldest.get('done_event') is not None:
                    oldest['done_event'].set()

            def _on_abort(ev, iid=inspection_id):
                with self.lock:
                    self._finish_door_inspection_record(iid, status='evicted', error='preempted_or_expired')

            submit_fn = getattr(self.events, 'submit_detailed', None)
            if callable(submit_fn):
                admission = submit_fn(
                    'requested_door',
                    event_key,
                    capture['region_id'],
                    (packet, frozen_capture, generation, self.map, self.memory),
                    cooldown_s=0.,
                    bucket=('requested_door', resolved_id, stamp_ns),
                    on_evict=_on_abort,
                    on_expire=_on_abort,
                    force_refresh=bool(force),
                    allow_same_tier_evict_kinds=('requested_door',),
                )
            else:
                ok = self.events.submit(
                    'requested_door',
                    event_key,
                    capture['region_id'],
                    (packet, frozen_capture, generation, self.map, self.memory),
                    cooldown_s=0.,
                    bucket=('requested_door', resolved_id, stamp_ns),
                )
                admission = {'accepted': bool(ok), 'reason': 'queued' if ok else 'queue_full', 'preempted_key': None}

            if not admission['accepted']:
                self._finish_door_inspection_record(inspection_id, status='rejected', error=admission['reason'])
                self.door_inspections.pop(inspection_id, None)
                return DoorInspectionAdmission({
                    **base_reply,
                    'accepted': False,
                    'status': admission['reason'],
                    'reason': admission['reason'],
                    'resolved_door_id': resolved_id,
                    'stamp_s': float(packet[4]),
                })

            if isinstance(getattr(self, 'status', None), dict):
                self.status['door_inspection'] = {
                    'state': 'queued',
                    'inspection_id': inspection_id,
                    'door_id': door_id,
                    'resolved_door_id': resolved_id,
                    'reason': str(reason),
                    'stamp_s': float(packet[4]),
                }
            worker_idle = getattr(self, 'future', None) is None or self.future.done()
            should_dispatch = bool(dispatch and worker_idle and getattr(self, 'worker', None) is not None)

        if should_dispatch:
            self._dispatch_perception_event()

        return DoorInspectionAdmission({
            **base_reply,
            'accepted': True,
            'status': 'queued',
            'reason': 'queued',
            'inspection_id': inspection_id,
            'resolved_door_id': resolved_id,
            'event_key': event_key,
            'done_event': done_event,
            'stamp_s': float(packet[4]),
            'preempted_key': admission.get('preempted_key'),
        })

    def request_event(self,kind,key,*,target_id=None,on_evict=None,force_refresh=None):
        """Freeze capture+region now: a delayed reply cannot migrate to a new room."""
        if os.getenv('NARA_AI_ENABLED','0')!='1':return False
        with self.lock:
            if self.suspended:return False
            prepared=self._prepare_capture()
            if prepared is None:return False
            packet,capture=prepared
            capture={**capture,'inspection_kind':kind}
            if target_id is not None:
                if not isinstance(target_id,str):return False
                if kind=='requested_door':
                    region=self._resolve_door_target_region(
                        target_id,
                        packet,
                        capture,
                        time.monotonic(),
                        frames_snapshot=list(getattr(self,'detection_frames',())),
                        portals_snapshot=self._snapshot_portals(),
                        poses=dict(getattr(self,'slam_poses',{})),
                        localized=getattr(self,'persistence_status',{}).get('localization')!='awaiting_slam_relocalization',
                    )
                    if region is None:return False
                    capture['jamb_target_region']=region
                elif kind=='requested_door_handle':
                    if not any(d['id']==target_id and d['frame_id']==capture['frame_id']
                            for d in self._closed_doors_snapshot(dict(self.slam_poses))):return False
                    capture['handle_target_id']=target_id
                else:return False
            if kind=='room_inspection' and capture.get('context_role')!='interior':return False
            submit_kwargs = {}
            if on_evict is not None:
                submit_kwargs['on_evict'] = on_evict
            if kind == 'requested_door_handle':
                submit_kwargs['cooldown_s'] = 2.
                submit_kwargs['bucket'] = (kind, target_id or capture['region_id'], packet[4])
            elif kind == 'requested_door':
                submit_kwargs['cooldown_s'] = 0.
                submit_kwargs['bucket'] = (kind, target_id or capture['region_id'], packet[4])
                submit_kwargs['force_refresh'] = True if force_refresh is None else bool(force_refresh)
                submit_kwargs['allow_same_tier_evict_kinds'] = ('requested_door',)
            elif force_refresh is not None:
                submit_kwargs['force_refresh'] = bool(force_refresh)
            return self.events.submit(kind,str(key),capture['region_id'],
                                      (packet,capture,self.generation,self.map,self.memory),
                                      **submit_kwargs)

    def _chat_recently_active(self, now=None, *, grace_s=DEFAULT_CHAT_VLM_GRACE_S) -> bool:
        """Return True if a user chat turn is active or finished recently (avoid VRAM swap contention)."""
        now = time.monotonic() if now is None else float(now)
        node = getattr(self, 'node', None)
        if node is not None:
            if getattr(node, 'chat_in_flight', False):
                return True
            agent = getattr(node, 'agent', None)
            if agent is not None and getattr(agent, 'chat_in_flight', False):
                return True
        for ts in (
            getattr(self, '_last_chat_activity_at', None),
            getattr(node, 'last_chat_activity_at', None) if node is not None else None,
            getattr(getattr(node, 'agent', None), 'last_turn_at', None) if node is not None else None,
        ):
            if isinstance(ts, (int, float)) and not isinstance(ts, bool) and math.isfinite(ts):
                if 0.0 <= now - float(ts) <= float(grace_s):
                    return True
        return False

    def _schedule_frontal_door_inspection(self):
        """Auto-enqueue a focused frontal inspection for a stationary frontal-ready unconfirmed doorway.

        Prevents an open doorway (e.g. after approach_door arrival or manual
        alignment) from staying stuck in opening_status='verifying' with
        door_inspection=null while the perception worker is idle. Never guesses
        open: it still runs full calibrated RGB-D + VLM verification and stays
        fail-closed on closed/glass doors, bounded by a per-door cooldown and
        deferring while chat is active to avoid Ollama VRAM eviction.
        """
        if os.getenv('NARA_AI_ENABLED', '0') != '1':
            return False
        now = time.monotonic()
        if self._chat_recently_active(now):
            return False
        cooldown_s = _auto_frontal_door_cooldown_s()
        target_door_id = None
        with self.lock:
            if getattr(self, 'suspended', False):
                return False
            if getattr(self, 'future', None) is not None and not self.future.done():
                return False
            if now < float(getattr(self, 'vlm_retry_after', 0.0) or 0.0):
                return False
            if self._direct_motion_active() or self._door_inspection_active_or_pending() or self._handle_session_guard_active():
                return False
            lease = getattr(self, 'handle_observation', None)
            if lease and self._handle_mission_valid(lease):
                return False
            events_q = getattr(self, 'events', None)
            if events_q is None:
                return False
            # Only defer to urgent Tier-0 events (not low-priority background room_inspection
            # queued during approach_door, which would otherwise starve frontal verification).
            if hasattr(events_q, 'has_pending_tier'):
                if events_q.has_pending_tier(0):
                    return False
            elif hasattr(events_q, 'has_pending') and events_q.has_pending():
                return False
            packet = getattr(self, 'packet', None)
            if packet is None or not (0. <= now - packet[-1] < 2.0):
                return False
            preview = getattr(self, 'detection_preview', None)
            if not isinstance(preview, dict) or not (0. <= now - float(preview.get('received_at', -math.inf)) < 2.5):
                return False
            if getattr(self, 'persistence_status', {}).get('localization') == 'awaiting_slam_relocalization':
                return False
            from nara_detection_preview import _door_viewing_geometry, door_camera_view
            view = door_camera_view(self, now)
            cooldowns = getattr(self, '_auto_frontal_door_cooldowns', None)
            if not isinstance(cooldowns, dict):
                cooldowns = {}
                self._auto_frontal_door_cooldowns = cooldowns
            candidates = []
            for door in view.get('doors', ()):
                door_id = door.get('id')
                if not isinstance(door_id, str) or not door_id or 'width_m' not in door:
                    continue
                if door.get('blocking_surface_measured') or door.get('opening_status') not in {'verifying', 'needs_approach'}:
                    continue
                ev = self.get_opening_evidence(door, now=now)
                if ev is not None:
                    continue
                if now - float(cooldowns.get(door_id, -math.inf)) < cooldown_s:
                    continue
                geom = _door_viewing_geometry(door, packet)
                max_inc = 48.0 if (geom is not None and geom['camera_range_m'] <= 1.95) else 35.0
                if (geom is None or not geom['frontal_ready']
                        or geom['camera_range_m'] > 2.85 or geom['incidence_deg'] > max_inc):
                    continue
                candidates.append((geom['camera_range_m'], door_id))
            if not candidates:
                return False
            candidates.sort(key=lambda item: item[0])
            target_door_id = candidates[0][1]
            cooldowns[target_door_id] = now
            while len(cooldowns) > 32:
                cooldowns.pop(next(iter(cooldowns)))
        admission = self.request_door_inspection(
            target_door_id, reason='auto_frontal_standoff', force=False, dispatch=False
        )
        return bool(admission and admission.get('accepted'))

    def _dispatch_perception_event(self):
        self._schedule_handle_observation()
        # Read navigation outside the mapping lock: never invert ROS/node locks.
        nav=getattr(self.node,'navigation',None) if hasattr(self,'node') else None
        nav_active = False
        if nav is not None:
            with nav.lock:
                events=list(nav.events)
                nav_active = getattr(nav, 'status', 'idle') in {'sending', 'navigating', 'settling', 'canceling'}
            for event in events:
                if event['event']=='EVENT_NAVIGATION_BLOCKED':
                    self.request_event('navigation_blocked',f"nav:{event['token']}")
        if not nav_active:
            self._schedule_frontal_door_inspection()
        chat_active = self._chat_recently_active()
        future = None
        with self.lock:
            if self.suspended or os.getenv('NARA_AI_ENABLED','0')!='1':return
            self._schedule_room_entry()
            if self.future and not self.future.done():return
            pending_obs = getattr(self, '_pending_user_observe', None)
            if pending_obs is not None:
                self._pending_user_observe = None
                p_pkt, p_model, p_cap, p_gen, p_map, p_mem = pending_obs
                if p_gen == self.generation:
                    self.status.update(job='running', model=p_model, trigger='user_observe',
                                       detail='Analisando um frame RGB-D', detail_source='inference')
                    future = self.worker.submit(self._infer, p_pkt, p_model, p_cap, p_gen, p_map, p_mem)
                    self.future = future
            if future is None:
                now = time.monotonic()
                direct_motion_running = self._direct_motion_active()
                take_kinds = None
                if now < self.vlm_retry_after:
                    # Never let a prior background VLM error stall an explicit user door inspection.
                    allow_user_door = (
                        getattr(self, '_vlm_retry_source', None) == 'background'
                        and hasattr(self.events, 'has_pending')
                        and self.events.has_pending({'requested_door'})
                    )
                    if not allow_user_door:
                        return
                    take_kinds = {'requested_door'}
                elif direct_motion_running or chat_active or nav_active:
                    # Do not launch heavy background room_inspection/room_entry (YOLOX + VLM)
                    # while direct motion, Nav2 navigation/crossing, or a user chat turn is
                    # active/recent (prevents qwen3.5:2b from stalling Ollama chat calls);
                    # keep urgent door/handle/nav events eligible.
                    take_kinds = {'requested_door', 'requested_door_handle', 'handle_view_retry', 'handle_arrival', 'navigation_blocked'}
                while (event := (self.events.take(kinds=take_kinds) if take_kinds is not None else self.events.take())) is not None:
                    packet,capture,generation,target_map,memory=event['payload']
                    if generation!=self.generation:
                        self._finish_door_inspection_record(
                            capture.get('door_inspection_id'), status='canceled', error='generation_changed'
                        )
                        continue
                    if event['kind']=='room_inspection':
                        # A crossing can be confirmed after the camera captures it.
                        # Let the entry event own this view instead of analyzing a
                        # second copy as a periodic picture of the previous room.
                        memory.reserve(capture,self._associate)
                        if capture['region_id']!=event['region'] or capture['context_role']!='interior':
                            continue
                    if event['kind'] in {'room_entry', 'room_inspection'}:
                        reused = memory.reuse_room_entry_capture(capture)
                        if reused:
                            self.status['room_entry_reused_keyframe'] = reused
                            continue
                    break
                else:
                    return
                if capture.get('handle_mission') and not self._handle_mission_valid(capture['handle_mission']):return
                model=os.getenv('NARA_VLM_MODEL','qwen3.5:2b')
                self.status.update(job='running',model=model,trigger=event['kind'],event_id=event['key'])
                if capture.get('handle_mission'):
                    self.status['handle_observation'].update(state='analyzing',stamp_s=packet[4])
                if capture.get('door_inspection_id'):
                    insp_id = capture['door_inspection_id']
                    insp = getattr(self, 'door_inspections', {}).get(insp_id)
                    if isinstance(insp, dict):
                        insp['status'] = 'running'
                    if isinstance(self.status.get('door_inspection'), dict):
                        self.status['door_inspection'].update(state='running', inspection_id=insp_id, stamp_s=packet[4])
                future=self.worker.submit(self._infer,packet,model,capture,generation,target_map,memory)
                self.future=future
        if isinstance(future, concurrent.futures.Future):
            future.add_done_callback(self._on_perception_future_done)

    def _on_perception_future_done(self, _future):
        try:
            with self.lock:
                if self.suspended or os.getenv('NARA_AI_ENABLED', '0') != '1':
                    return
                urgent_queued = (
                    self.events.has_pending_tier(0)
                    if hasattr(self.events, 'has_pending_tier') else False
                )
                obs_state = self.status.get('handle_observation', {}).get('state')
                retry_ready = (
                    getattr(self, 'handle_observation', None) is not None
                    and obs_state in {'awaiting_retry', 'following_approach'}
                )
                has_pending_observe = getattr(self, '_pending_user_observe', None) is not None
            if urgent_queued or retry_ready or has_pending_observe:
                self._dispatch_perception_event()
        except Exception:
            pass

    def start_handle_observation(self,door_id,*,navigation_token,motion_epoch,at_viewpoint=False):
        """Follow ONE accepted approach with fresh images; never move the robot."""
        if os.getenv('NARA_AI_ENABLED','0')!='1':return False
        if not isinstance(door_id,str) or not door_id or type(navigation_token) is not int or type(motion_epoch) is not int:return False
        with self.lock:
            if self.suspended:return False
            doors=self._closed_doors_snapshot(dict(self.slam_poses))
            if not any(d['id']==door_id and d['frame_id']==self.fixed_frame for d in doors):return False
            lease={'id':uuid.uuid4().hex,'door_id':door_id,'navigation_token':navigation_token,
                'motion_epoch':motion_epoch,'generation':self.generation,
                'map_id':self.store.manifest['map_id'],'frame_id':self.fixed_frame,
                'started_at':time.monotonic(),'requests':0,'last_requested_at':float('-inf'),
                'last_pose':None,'last_stamp_s':None,'arrival_at':None,'at_viewpoint':at_viewpoint,
                'arrival_requested':False}
            self.handle_observation=lease
            if not self._handle_mission_valid(lease):self.handle_observation=None;return False
            self.status['handle_observation']={
                'state':'following_approach','door_id':door_id,'requests':0,
                'navigation_token':navigation_token,'stage':'viewpoint' if at_viewpoint else 'approach',
                **self._handle_freshness_telemetry(door_id, doors),
            }
            return True

    def request_handle_arrival_observation(self, door_id, *, navigation_token, scene):
        """Reuse pending arrival work, or request one new view at the stopped goal."""
        with self.lock:
            nav = self.node.navigation
            if (nav.status != 'succeeded' or nav.token != navigation_token
                    or self.node.motion_epoch != scene['epoch'] or self.generation != scene['generation']
                    or self.fixed_frame != scene['frame_id'] or self.store.manifest['map_id'] != scene['map_id']):
                return False
            lease = self.handle_observation
            if self._handle_mission_valid(lease):
                if lease['door_id'] != door_id or lease['at_viewpoint']:
                    return False
                status = self.status['handle_observation']
                if not lease['arrival_requested'] or status['state'] in {'capture_queued', 'analyzing'}:
                    return True
            if not self.start_handle_observation(door_id, navigation_token=navigation_token, motion_epoch=scene['epoch']):
                return False
            self.handle_observation['new_capture_after'] = self.handle_observation['started_at']
            return True

    def _handle_mission_valid(self,guard):
        """Read-only lease check. No node/nav locks acquired under mapping lock.

        Validity is checked again at each graph stage and before storage. A
        canceled model call may finish, but cannot refresh this door's evidence.
        """
        lease=getattr(self,'handle_observation',None)
        if (not lease or not guard or lease['id']!=guard.get('id')
                or os.getenv('NARA_AI_ENABLED','0')!='1'):return False
        nav=self.node.navigation
        if (self.suspended or self.node.stop_requested or self.node.motion_epoch!=guard['motion_epoch']
                or self.generation!=guard['generation'] or nav.token!=guard['navigation_token']
                or nav.status not in {'sending','navigating','settling','succeeded'}
                or self.fixed_frame!=guard['frame_id'] or self.store.manifest['map_id']!=guard['map_id']
                or time.monotonic()-lease['started_at']>=180.):return False
        if nav.status=='succeeded':
            if lease['arrival_at'] is None:lease['arrival_at']=time.monotonic()
            if time.monotonic()-lease['arrival_at']>=(55. if lease.get('at_viewpoint') else 25.):return False
        return True

    def _schedule_handle_observation(self):
        if os.getenv('NARA_AI_ENABLED','0')!='1':return
        with self.lock:
            lease=getattr(self,'handle_observation',None)
            if not lease:return
            if not self._handle_mission_valid(lease):
                self.status['handle_observation']={'state':'ended','door_id':lease['door_id'],'requests':lease['requests']}
                self.handle_observation=None;return
            at_viewpoint = lease['at_viewpoint']
            retry_viewpoint = at_viewpoint and lease['requests'] > 0
            previous_status = self.status['handle_observation']
            if at_viewpoint and self.node.navigation.status != 'succeeded':
                return
            if retry_viewpoint and previous_status['state'] != 'awaiting_retry':
                return
            final_view = self.node.navigation.status == 'succeeded' and not at_viewpoint
            stopped_view = final_view or at_viewpoint
            result_at = None
            now=time.monotonic()
            if stopped_view:
                if lease['arrival_requested'] or lease['requests'] >= 8:
                    return
                odom_age = now - getattr(self.node, 'odom_received', float('-inf'))
                linear = getattr(self.node, 'current_linear_speed', float('inf'))
                angular = getattr(self.node, 'current_angular_speed', float('inf'))
                if not (0 <= odom_age <= .5 and abs(linear) <= .003 and abs(angular) <= .005):
                    return
                result_at = next((event.get('received_monotonic_s') for event in reversed(self.node.navigation.events)
                                  if event.get('event') == 'EVENT_NAVIGATION_RESULT'
                                  and event.get('token') == lease['navigation_token']), None)
                if result_at is None:
                    return
                result_at = max(result_at, lease.get('new_capture_after', result_at))
                if retry_viewpoint:
                    result_at = max(result_at, lease['last_requested_at'])
            # Reserve one of the eight slots for a distinct, stopped arrival view.
            handle_queued = (
                self.events.has_pending(HANDLE_QUEUE_KINDS)
                if hasattr(self.events, 'has_pending') else bool(self.events.snapshot()['pending'])
            )
            approach_ref_at = lease.get('last_completed_at', lease['last_requested_at'])
            if (lease['requests'] >= (8 if final_view else 7)
                    or (not final_view and not retry_viewpoint and now - approach_ref_at < 2.)
                    or (self.future and not self.future.done()) or handle_queued
                    or now < self.vlm_retry_after):return
            doors = self._closed_doors_snapshot(dict(self.slam_poses))
            door = next((d for d in doors if d['id'] == lease['door_id']), None)
            if door is None or door['frame_id'] != self.fixed_frame:return
            point = np.asarray((door.get('handle') or door)['position'], float)
            prev_camera = previous_status.get('camera_source')
            if retry_viewpoint and prev_camera == 'front_rgbd' and lease.get('last_had_detail'):
                # Avoid re-running deterministic VLM on an identical stationary front_rgbd crop.
                cameras = (self._prepare_assistance_capture,)
            elif retry_viewpoint and prev_camera == 'front_rgbd':
                cameras = (self._prepare_assistance_capture, self._prepare_capture)
            else:
                cameras = (self._prepare_capture, self._prepare_assistance_capture)
            aux_out_of_fov = False
            selected = None
            for prepare in cameras:
                prepared = prepare()
                if prepared is None:
                    continue
                packet, capture = prepared
                if packet[4] == lease['last_stamp_s'] or (stopped_view and packet[5] <= result_at):
                    continue
                optical = np.linalg.inv(packet[3]) @ np.r_[point, 1.]
                if not np.isfinite(optical).all() or optical[2] < .25:
                    if prepare == self._prepare_assistance_capture:
                        aux_out_of_fov = True
                        if retry_viewpoint and prev_camera == 'front_rgbd':
                            break
                    continue
                pixels = packet[2] @ optical[:3]
                uv = pixels[:2] / pixels[2] / [packet[0].shape[1], packet[0].shape[0]]
                if capture['frame_id'] == door['frame_id'] and ((uv >= .03) & (uv <= .97)).all():
                    selected = (packet, capture)
                    break
                if prepare == self._prepare_assistance_capture:
                    aux_out_of_fov = True
                    if retry_viewpoint and prev_camera == 'front_rgbd':
                        break
            if selected is None:
                if retry_viewpoint and prev_camera == 'front_rgbd' and aux_out_of_fov:
                    self.status['handle_observation'].update(
                        state='observation_completed',
                        retry_skipped_reason='auxiliary_camera_out_of_fov',
                        **self._handle_freshness_telemetry(lease['door_id'], doors),
                    )
                return
            packet, capture = selected
            pose=np.array([capture['x'],capture['y'],capture['yaw']])
            if lease['last_pose'] is not None and not final_view:
                last = lease['last_pose']
                angle = abs(math.remainder(pose[2] - last[2], math.tau))
                nearby = np.linalg.norm(pose[:2] - last[:2]) < .12 and angle < .16
                if nearby != retry_viewpoint:
                    return
            reservation=self.inspection_budget.acquire(capture['region_id'])
            if reservation is None:return
            guard={key:lease[key] for key in ('id','door_id','navigation_token','motion_epoch','generation','map_id','frame_id')}
            if final_view:
                guard['stage'] = 'arrival'
            elif lease.get('at_viewpoint'):
                guard['stage'] = 'viewpoint'
            frozen={**capture,'inspection_kind':'requested_door_handle','handle_mission':guard}
            if final_view:
                kind = 'handle_arrival'
            elif retry_viewpoint:
                # One retry per viewpoint has its own cooldown. It still
                # needs a fresh capture, a valid mission and a budget slot.
                kind = 'handle_view_retry'
            else:
                kind = 'requested_door_handle'
            accepted=self.events.submit(
                kind, f"{lease['id']}:{packet[4]}", capture['region_id'],
                (packet, frozen, self.generation, self.map, self.memory),
                cooldown_s=0., bucket=(kind, lease['id'], lease['navigation_token']),
            )
            if not accepted:self.inspection_budget.release(reservation);return
            lease.update(requests=lease['requests']+1,last_requested_at=now,last_pose=pose,last_stamp_s=packet[4])
            if final_view:
                lease['arrival_requested'] = True
            self.status['handle_observation']={
                'state':'capture_queued','door_id':lease['door_id'],
                'requests':lease['requests'],'stamp_s':packet[4],'navigation_token':lease['navigation_token'],
                'stage':guard.get('stage','approach'),'camera_source':capture.get('camera_source','front_rgbd'),
                **self._handle_freshness_telemetry(lease['door_id'], doors),
            }

    def _schedule_partition(self):
        if self.suspended or (self.partition_future and not self.partition_future.done()):return
        if self.geometry_future is not None and not self.geometry_future.done():return
        nav=getattr(self.node,'navigation',None)
        if nav is None:return
        now = time.monotonic()
        with nav.lock:
            if nav.grid is None or nav.meta is None:return
            grid_shape = nav.grid.shape
            grid_meta_key = (
                nav.meta.get('frame_id'),
                nav.meta.get('resolution'),
                tuple(nav.meta.get('origin', ())),
            )
            grid_sig = (grid_shape, grid_meta_key, int(nav.grid.sum()), int(np.count_nonzero(nav.grid >= 50)))
        with self.memory.lock:
            mem_sig = (len(self.memory.portals), len(self.memory.keyframes), getattr(self.memory, 'revision', 0))
        with self.map.lock:
            obj_sig = (len(self.map.objects), getattr(self.map, '_objects_rev', 0))
        sig = (self.generation, grid_sig, mem_sig, obj_sig)
        if sig == getattr(self, '_last_partition_sig', None) and (now - getattr(self, '_last_partition_at', 0.0)) < 10.0:
            return
        with nav.lock:
            if nav.grid is None or nav.meta is None:return
            grid=nav.grid.copy();meta=dict(nav.meta)
        self._last_partition_sig = sig
        self._last_partition_at = now
        self.partition_future=self.geometry_worker.submit(self._partition_places,grid,meta,self.memory,self.map,self.generation)

    def _partition_places(self,grid,meta,memory,target_map,generation):
        with self.lock:
            if generation!=self.generation:return
        self._rebase_semantics(memory,target_map)
        memory.update_partition(grid,meta)
        state=memory.snapshot()
        # Leaving a place must not strand the last one or two observations
        # below the normal three-new-views synthesis cadence.
        for region in state['regions']:
            active = region['id'] == state.get('active_region')
            needs_initial = (
                not region.get('summary_evidence_sufficient')
                or region.get('classification_source') == 'object_cooccurrence'
            )
            min_new = 1 if (not active or needs_initial) else 3
            request=memory.summary_input(region['id'], minimum_new_views=min_new)
            if request and self._schedule_summary(request,memory,generation):break
        # Room assignments belong to the capture's pose; reassociate objects by
        # their measured 3D coordinates rather than the latest camera view.
        from nara_place_geometry import object_place_label
        with memory.lock,target_map.lock:
            if memory.partition is not None:
                frames={frame['id']:frame for frame in memory.keyframes}
                for obj in target_map.objects:
                    frame=frames.get(obj.get('evidence_keyframe_id'))
                    label=object_place_label(memory.partition,meta,(obj['x'],obj['y']),frame['pose'] if frame else None)
                    region=memory.partition_ids.get(label)
                    obj['region_id']=region;obj['place_association']='nearby_observed_floor' if region else 'unknown'
    def _on_metric_map(self,msg):
        if msg.header.frame_id.lstrip('/')!=self.fixed_frame:return
        endpoints=self.node.get_publishers_info_by_topic(self._map_topic())
        if len(endpoints)!=1:return
        from nara_metric_continuity import fingerprint,can_resume
        current=fingerprint(msg,bytes(endpoints[0].endpoint_gid).hex())
        with self.lock:
            if self.suspended:return
            prior_graph=getattr(self,'slam_saved_continuity',{})
            if (self.persistence_status.get('localization')=='awaiting_slam_relocalization' and
                can_resume(self.metric_saved_continuity,current,
                    pose_graph_present=bool(self.slam_poses or prior_graph.get('poses')))):
                self.persistence_status['localization']='metric_session_continued'
            self.metric_continuity=current

    def _on_pose_graph(self,msg,info):
        if msg.header.frame_id.lstrip('/')!=self.fixed_frame:return
        poses={}
        for identifier,pose in zip(msg.poses_id,msg.poses):
            q=pose.orientation
            yaw=float(np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
            poses[int(identifier)]={'x':pose.position.x,'y':pose.position.y,'yaw':yaw}
        # Jazzy's executor supplies MessageInfo as a dict, not the C++ struct.
        gid=info.get('publisher_gid',[]) if isinstance(info,dict) else getattr(info,'publisher_gid',[])
        # Python Jazzy exposes timestamps/sequences but may omit the GID.
        # Resolve it from the live ROS graph only when there is one publisher.
        if not gid and getattr(self,'node',None) is not None:
            endpoints=self.node.get_publishers_info_by_topic(f'/noblenara/{self.node.robot_codename}/mapGraph')
            if len(endpoints)==1:gid=endpoints[0].endpoint_gid
        publisher=bytes(gid).hex()
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        with self.lock:
            self.slam_poses=poses
            previous=self.slam_saved_continuity
            # A gateway restart does not restart RTAB-Map's DDS publisher.
            # A different publisher, clock rewind or changed graph still needs
            # an actual SLAM match. Never promote an unlocalized saved session.
            if self.persistence_status.get('localization')=='awaiting_slam_relocalization' and previous.get('localized') and publisher and publisher==previous.get('publisher_gid') and stamp>=previous.get('stamp_s',float('inf')):
                matching=[int(key) for key,pose in previous.get('poses',{}).items()
                          if int(key) in poses and np.hypot(pose['x']-poses[int(key)]['x'],pose['y']-poses[int(key)]['y'])<.1
                          and abs(np.arctan2(np.sin(pose['yaw']-poses[int(key)]['yaw']),np.cos(pose['yaw']-poses[int(key)]['yaw'])))<.1]
                graph_nodes=previous.get('graph_nodes')
                complete_small_graph=(type(graph_nodes) is int and 0<graph_nodes<3
                    and len(previous.get('poses',{}))==graph_nodes and len(matching)==graph_nodes)
                if len(matching)>=3 or complete_small_graph:self.persistence_status['localization']='slam_session_continued'
            selected=list(poses)[::max(1,len(poses)//64)][:64]
            self.slam_continuity={'publisher_gid':publisher,'stamp_s':stamp,
                'graph_nodes':len(poses),
                'localized':self.persistence_status.get('localization')!='awaiting_slam_relocalization',
                'poses':{str(key):poses[key] for key in selected}}

    def _rebase_semantics(self,memory,target_map):
        with self.lock:poses=dict(self.slam_poses)
        memory.apply_pose_graph(poses)
        with target_map.lock:
            rebased_any = False
            for obj in target_map.objects:
                anchor=obj.get('slam_anchor')
                if anchor and anchor['id'] in poses:
                    obj.update(rebase_pose(anchor,poses[anchor['id']],obj['anchor_position']))
                    rebased_any = True
            if rebased_any:
                target_map._objects_rev = getattr(target_map, '_objects_rev', 0) + 1

    def _direct_motion_active(self):
        node_ref = getattr(self, 'node', None)
        motion_prog = getattr(node_ref, 'motion_progress', None) if node_ref is not None else None
        return isinstance(motion_prog, dict) and motion_prog.get('status') in {
            'running', 'waiting_sensors', 'waiting_control',
        }

    def _periodic_save(self):
        if self.suspended or self._direct_motion_active() or (self.geometry_future is not None and not self.geometry_future.done()):return
        self.geometry_future=self.geometry_worker.submit(self.save,self.generation,self.map,self.memory)

    def _on_slam_info(self,msg):
        matched=msg.loop_closure_id in self.slam_reference_ids or msg.proximity_detection_id in self.slam_reference_ids
        if matched:
            with self.lock:self.persistence_status['localization']='slam_match_observed'

    def save_bundle(self):
        """Backup RTAB-Map deliberately pauses its internal mapping; require stop."""
        result=self.save()
        profile=getattr(self,'runtime_profile',None)
        use_rtabmap = getattr(self, 'use_rtabmap', None)
        if not isinstance(use_rtabmap, bool):
            use_rtabmap = _rtabmap_enabled_for_profile(profile)
        if not use_rtabmap:
            # slam_toolbox-only stack (real chair or missing rtabmap_msgs): no /rtabmap/backup service exists.
            result['slam_backup']='unavailable'
            result['slam_error']=(RTABMAP_UNAVAILABLE_DETAIL if not _HAS_RTABMAP_MSGS
                                  else RTABMAP_REAL_CHAIR_DISABLED_DETAIL)
            return result
        if self._is_shadow_mode():
            result['slam_backup']='skipped_shadow_mode';return result
        with self.node.lock:
            if (not self.node.stop_requested or self.node.navigation.active or
                    getattr(self.node,'map_backup_in_progress',False) or getattr(self.node,'reset_in_progress',False)):
                result['slam_backup']='deferred_until_stop';return result
            self.node.map_backup_in_progress=True
        from std_srvs.srv import Empty
        client=self.node.create_client(Empty,f'/noblenara/{self.node.robot_codename}/rtabmap/backup')
        try:
            if not client.wait_for_service(timeout_sec=2):raise RuntimeError('Backup SLAM indisponível')
            future=client.call_async(Empty.Request());done=threading.Event()
            future.add_done_callback(lambda _:done.set())
            if not done.wait(15):future.cancel();raise RuntimeError('Prazo do backup SLAM excedido')
            future.result();result['slam_backup']='done'
            self.persistence_status['slam_backup']='done'
        except Exception as exc:result['slam_backup']='failed';result['slam_error']=str(exc)
        finally:
            self.node.destroy_client(client)
            with self.node.lock:self.node.map_backup_in_progress=False
        return result

    def save(self,generation=None,target_map=None,memory=None):
        from contextlib import nullcontext
        generation=self.generation if generation is None else generation
        target_map=target_map or self.map;memory=memory or self.memory
        snapshot=target_map.snapshot(12000)
        if not snapshot['frame_id']:snapshot['frame_id']=self.fixed_frame
        with self.lock:
            if generation!=self.generation:return {'status':'obsolete'}
            localized=self.persistence_status.get('localization')!='awaiting_slam_relocalization'
            snapshot['slam_continuity']={**dict(self.slam_continuity),'localized':localized}
            snapshot['metric_continuity']={**getattr(self,'metric_continuity',{}),'localized':localized}
            snapshot['surface_mesh']=self.surface.persist()
            snapshot['closed_doors']=self.closed_doors.persist()
            store=self.store
            manifest=getattr(store,'manifest',None)
            expected_map_id=manifest.get('map_id') if isinstance(manifest,dict) else None
        # Release mapping.lock BEFORE multi-MB JSON serialization and disk I/O so
        # high-frequency web/telemetry routes never stall behind fsync writes.
        with getattr(store,'lock',nullcontext()):
            cur_manifest=getattr(store,'manifest',None)
            if (expected_map_id is not None and isinstance(cur_manifest,dict)
                    and cur_manifest.get('map_id')!=expected_map_id):
                return {'status':'obsolete'}
            result=store.save(snapshot)
        memory.persist()
        with self.lock:
            if generation!=self.generation:return {'status':'obsolete'}
            self.persistence_status.update(result)
        return {'status':'saved',**result}

    def _associate(self,a,b):
        from nara_exploration import clear_segment
        nav=getattr(self.node,'navigation',None)
        if nav is None:return False
        with nav.lock:
            if nav.grid is None or nav.meta is None:return False
            return clear_segment(nav.grid,nav.meta['origin'],nav.meta['resolution'],a,b)

    def _summarize(self,request,memory,generation):
        model=os.getenv('NARA_LLM_MODEL','qwen2.5:3b')
        schema = PlaceSummary.model_json_schema()
        schema['properties']['evidence_ids']['items']['enum'] = [view['id'] for view in request['observations']]
        try:
            response=requests.post(os.getenv('OLLAMA_BASE_URL','http://localhost:11434').rstrip('/')+'/api/chat',
                json={'model':model,'stream':False,'format':schema,'keep_alive':_ollama_keep_alive(),
                      'options':{'temperature':0,'num_predict':384,'num_ctx':_summarize_num_ctx(model)},
                      'messages':[{'role':'system','content':'Sintetize as observações em português. Use somente evidências fornecidas. '
                                   'Escolha a categoria mais específica sustentada por pelo menos duas vistas distintas. '
                                   'Uma categoria ampla como sala, corredor ou área de trabalho basta quando a finalidade exata é incerta. '
                                   'Use evidence_sufficient=true se as vistas sustentarem a categoria escolhida. '
                                   'Use desconhecido e evidence_sufficient=false se nenhuma categoria tiver suporte. '
                                   'Use os votos como pistas e preserve consenso compatível com as descrições. '
                                   'O que aparece do outro lado de uma porta pode pertencer a outro local. '
                                   'Uma lista vazia do detector apenas indica falta de reconhecimento. '
                                   'Descreva os elementos visíveis na sala em até duas frases. Cite os IDs de vistas distintas que sustentam o texto. '
                                   'Use inspect_more se uma vista adicional puder esclarecer a função, mesmo com uma categoria ampla sustentada. '
                                   'Use allow_exit quando houver evidência da função e justifique a decisão em uma frase.'},
                                  {'role':'user','content':json.dumps(request,ensure_ascii=False)}]},timeout=(3,18))
            response.raise_for_status();summary=PlaceSummary.model_validate_json(response.json()['message']['content'])
            with self.lock:
                if generation!=self.generation:return
                memory.apply_summary(request,summary.model_dump(),model)
        except Exception as exc:
            self.node.get_logger().debug(f'Resumo de lugar indisponível: {type(exc).__name__}')

    def _on_cloud(self, msg):
        if self.suspended:return
        if Time.from_msg(msg.header.stamp).nanoseconds < getattr(self,'reset_after_ns',0):return
        self.pending_cloud = msg

    def _fuse_cloud(self):
        if self.suspended:return
        if self.pending_cloud is None:
            return
        if self.cloud_future is not None and not self.cloud_future.done():
            return
        msg=self.pending_cloud
        try:
            matrix=transform_matrix(self.tf.lookup_transform(self.fixed_frame,msg.header.frame_id,Time()))
        except Exception:
            # A latched map may arrive before /tf on startup. Keep only the latest
            # map and retry without blocking the ROS executor or movement gateway.
            return
        self.pending_cloud=None
        self.cloud_future=self.geometry_worker.submit(self._convert_cloud,msg,matrix,self.generation)

    def _convert_cloud(self, msg, matrix, generation):
        try:
            xyz = None
            colors = None
            point_step = int(getattr(msg, 'point_step', 0) or 0)
            raw_data = getattr(msg, 'data', None)
            fields = {f.name: f for f in getattr(msg, 'fields', ())}
            if (
                point_step >= 16
                and raw_data is not None
                and not getattr(msg, 'is_bigendian', False)
                and all(name in fields for name in ('x', 'y', 'z', 'rgb'))
                and all(fields[name].datatype == 7 for name in ('x', 'y', 'z'))
            ):
                buf = np.frombuffer(raw_data, dtype=np.uint8)
                n_pts = len(buf) // point_step
                if n_pts > 0:
                    step = max(1, n_pts // 12000)
                    rows = buf[: n_pts * point_step].reshape(n_pts, point_step)[::step]
                    fx, fy, fz, frgb = (fields[k].offset for k in ('x', 'y', 'z', 'rgb'))
                    xs = rows[:, fx:fx + 4].copy().view(np.float32).reshape(-1)
                    ys = rows[:, fy:fy + 4].copy().view(np.float32).reshape(-1)
                    zs = rows[:, fz:fz + 4].copy().view(np.float32).reshape(-1)
                    rgb_u32 = rows[:, frgb:frgb + 4].copy().view(np.uint32).reshape(-1)
                    valid = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs)
                    if valid.any():
                        xyz = np.column_stack((xs[valid], ys[valid], zs[valid])).astype(np.float64)
                        raw = rgb_u32[valid]
                        colors = np.column_stack(((raw >> 16) & 255, (raw >> 8) & 255, raw & 255)).astype(np.float32) / np.float32(255.0)
            if xyz is None:
                records=point_cloud2.read_points(msg,field_names=("x","y","z","rgb"),skip_nans=True)
                if not len(records):
                    return
                records=records[::max(1,len(records)//12000)]
                xyz=np.column_stack([records[k] for k in ("x","y","z")]).astype(np.float64)
                raw=np.asarray(records["rgb"]).astype(np.float32).view(np.uint32)
                colors=np.column_stack(((raw>>16)&255,(raw>>8)&255,raw&255)).astype(np.float32)/np.float32(255.0)
            xyz=xyz @ matrix[:3,:3].T+matrix[:3,3]
            compact=np.column_stack((xyz.astype(np.float32),colors))
            with self.lock:
                if generation != self.generation:return
                self.optimized_cloud=compact
                self.cloud_received=time.monotonic()
        except Exception as exc:
            self.node.get_logger().debug(f"Nuvem otimizada indisponível: {exc}")

    def _record_packet_stamp_ns(self, packet, stamp_ns):
        if not hasattr(self, '_packet_stamps_ns'):
            self._packet_stamps_ns = deque(maxlen=8)
        # Store scalar identity keys only (never pin strong references to old RGB-D arrays).
        self._packet_stamps_ns.append((id(packet), float(packet[4]), float(packet[5]), int(stamp_ns)))

    def _stamp_ns_for_packet(self, packet):
        if packet is None:
            return None
        stamped = getattr(self, 'packet_stamp_ns', (None, None))
        if stamped[0] is packet and isinstance(stamped[1], int):
            return stamped[1]
        pkt_id = id(packet)
        pkt_s = float(packet[4])
        pkt_rec = float(packet[5])
        for item in reversed(getattr(self, '_packet_stamps_ns', ())):
            if len(item) == 4:
                ident, s_val, rec_val, stamp_ns = item
                if ident == pkt_id and s_val == pkt_s and rec_val == pkt_rec:
                    return stamp_ns
            elif len(item) == 3:
                ident, ref, stamp_ns = item
                if ident == pkt_id and ref is packet:
                    return stamp_ns
        return round(pkt_s * 1e9)

    def _on_rgbd(self, rgb_msg, depth_msg, info):
        if self.suspended:return
        stamp_ns = Time.from_msg(depth_msg.header.stamp).nanoseconds
        if stamp_ns < getattr(self,'reset_after_ns',0):return
        now = time.monotonic()
        entry = (rgb_msg, depth_msg, info, now)
        with self.lock:
            if hasattr(self, 'primary_frames'):
                self.primary_frames.append((stamp_ns, entry))
            # TF costuma chegar depois da imagem. Enquanto dentro da janela de
            # cadência de 0,5 s, mantém o frame mais recente; ao iniciar o
            # registro, retém o pacote por até 1 s aguardando TF sem bloquear.
            if self.pending is None or now - self.pending[-1] > 1. or now - getattr(self, 'last_registration', 0.) < .4:
                self.pending = entry

    def _on_assistance_rgbd(self, rgb_msg, depth_msg, info):
        stamp = Time.from_msg(depth_msg.header.stamp).nanoseconds
        with self.lock:
            if not self.suspended and stamp >= getattr(self, 'reset_after_ns', 0):
                self.assistance_pending = (rgb_msg, depth_msg, info, time.monotonic())
                self.assistance_frames.append((stamp, self.assistance_pending))

    def _register_rgbd(self, rgb_msg, depth_msg, info, received):
        source = depth_msg.header.frame_id
        stamp = Time.from_msg(depth_msg.header.stamp)
        stamp_ns = int(stamp.nanoseconds)
        transform = self.tf.lookup_transform(self.fixed_frame, source, stamp, timeout=Duration(seconds=0))
        rgb = self.bridge.imgmsg_to_cv2(rgb_msg, 'rgb8').copy()
        raw_depth = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough')
        if depth_msg.encoding == '16UC1':
            depth = raw_depth.astype(np.float32) * np.float32(.001)
        elif depth_msg.encoding == '32FC1':
            depth = np.array(raw_depth, dtype=np.float32, copy=True)
        else:
            raise ValueError(f'Profundidade não suportada: {depth_msg.encoding}')
        if rgb.shape[:2] != depth.shape or (info.height, info.width) != depth.shape:
            raise ValueError('Resoluções RGB, profundidade e CameraInfo incompatíveis')
        k = np.array(info.k).reshape(3, 3)
        optical_to_fixed = transform_matrix(transform)
        if 'optical' not in source:
            # Gazebo pode declarar frame de corpo REP-103, com X à frente.
            optical_to_body = np.eye(4)
            optical_to_body[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
            optical_to_fixed = optical_to_fixed @ optical_to_body
        packet = (rgb, depth, k, optical_to_fixed, stamp_ns / 1e9, received)
        self._record_packet_stamp_ns(packet, stamp_ns)
        return packet, source

    def _fuse_pending(self):
        if self.suspended:return
        if self.pending is None:
            return
        if time.monotonic() - self.last_registration < .5:
            return
        pending = self.pending
        try:
            packet, source = self._register_rgbd(*pending)
            with self.lock:
                if self.suspended or self.pending is not pending:
                    return
                self.last_registration = time.monotonic()
                self.pending = None
                if hasattr(self, 'primary_frames'):
                    while self.primary_frames and (self.last_registration - self.primary_frames[0][1][-1]) > 2.5:
                        self.primary_frames.popleft()
                self.packet = packet
                self.packet_stamp_ns = (self.packet, self._stamp_ns_for_packet(self.packet))
                self.packet_source = (self.packet,source)
                # Keep registered depth available to perception even while a
                # prior frame is being fused or the map is being saved.
                if self.geometry_future is None or self.geometry_future.done():
                    self.geometry_future = self.geometry_worker.submit(self._fuse_geometry, *packet[:5], self.map)
                self.status.update(sensor="ready", sensor_detail="RGB-D sincronizado com TF", sensor_error=None)
                if self.status.get('detail_source') == 'sensor':
                    self.status.update(detail='RGB-D sincronizado com TF', detail_source=None)
        except Exception as exc:
            with self.lock:
                if self.suspended or self.pending is not pending:
                    return
                expired = time.monotonic() - pending[-1] > 1
                if expired:
                    self.pending = None
                self.status.update(sensor="unavailable" if expired else "waiting_tf",
                    sensor_error=str(exc)[:240], detail_source='sensor',
                    detail='Transformação da captura indisponível; tentando o próximo frame' if expired
                           else 'Aguardando transformação no instante da captura')

    def _fuse_geometry(self, rgb, depth, k, transform, stamp, target_map):
        try:
            target_map.fuse(rgb, depth, k, transform, self.fixed_frame, stamp)
            with self.lock:
                if target_map is not self.map:return
                surface=self.surface;poses=dict(self.slam_poses)
            anchor=None
            if poses:
                identifier,pose=min(poses.items(),key=lambda pair:np.hypot(pair[1]['x']-transform[0,3],pair[1]['y']-transform[1,3]))
                anchor={'id':identifier,'pose':dict(pose)}
            surface.add(rgb,depth,k,transform,self.fixed_frame,stamp,anchor)
        except Exception as exc:
            with self.lock:
                self.status.update(sensor="unavailable", detail=str(exc)[:240])

    def export_ply(self):
        with self.lock:
            points=self.optimized_cloud
        if points is None or len(points) == 0:
            return self.map.ply()
        rows=["ply","format ascii 1.0","comment frame "+self.fixed_frame,
              "comment source RTAB-Map optimized cloud, sampled",f"element vertex {len(points)}",
              "property float x","property float y","property float z",
              "property uchar red","property uchar green","property uchar blue","end_header"]
        rows += [f"{float(p[0]):.4f} {float(p[1]):.4f} {float(p[2]):.4f} {int(float(p[3])*255)} {int(float(p[4])*255)} {int(float(p[5])*255)}" for p in points]
        return "\n".join(rows)+"\n"

    def surface_snapshot(self, *, annotations=False):
        with self.lock:
            surface = self.surface
            poses = dict(self.slam_poses)
            generation = self.generation
            map_id = self.persistence_status.get('map_id')
            map_ref = self.map if annotations else None
            memory_ref = self.memory if annotations else None
        objects = map_ref.surface_objects() if (annotations and map_ref is not None) else []
        rooms = []
        if annotations and memory_ref is not None:
            with memory_ref.lock:
                rooms = [dict(room) for room in memory_ref.regions
                         if not room.get('legacy') and room.get('keyframe_ids')]
        geometry = surface.snapshot(poses)
        if not annotations:
            return geometry

        frame = geometry['frame_id']
        markers = []
        for room in rooms:
            if room.get('frame_id') == frame:
                markers.append({key: room[key] for key in ('id', 'name', 'description', 'x', 'y')
                                if key in room} | {'kind': 'room'})
        kinds = {'multi_view_supported': 'supported', 'human_confirmed': 'reviewed',
                 'vlm_proposal': 'hypothesis', 'detector_proposal': 'hypothesis'}
        from nara_detection_preview import MAX_OBJECT_BOTTOM_Z_M, MAX_OBJECT_MEDIAN_Z_M, MIN_OBJECT_TOP_Z_M
        for obj in objects:
            kind = kinds.get(obj.get('semantic_status'))
            if not kind or obj.get('frame_id') != frame:
                continue
            position = {key: obj[key] for key in ('x', 'y', 'z')}
            anchor = obj.get('slam_anchor')
            if anchor and anchor['id'] in poses and obj.get('anchor_position'):
                position.update(rebase_pose(anchor, poses[anchor['id']], obj['anchor_position']))
            ev_bounds = [
                patch['bounds_3d'] for patch in obj.get('instance_evidence', [])
                if isinstance(patch.get('bounds_3d'), (list, tuple)) and len(patch['bounds_3d']) == 2
            ]
            min_z = min((float(b[0][2]) for b in ev_bounds), default=float(position['z']))
            top_z = max((float(b[1][2]) for b in ev_bounds), default=float(position['z']))
            if top_z <= MIN_OBJECT_TOP_Z_M or min_z >= MAX_OBJECT_BOTTOM_Z_M or (float(position['z']) >= MAX_OBJECT_MEDIAN_Z_M and min_z >= 1.95):
                continue
            markers.append({'id': obj['id'], 'label': obj['label'], 'kind': kind, **position,
                            'top_z': top_z, 'views': len(set(obj.get('independent_evidence_ids', [])))})
        with self.lock:
            if self.generation != generation or self.surface is not surface:
                return None
        return {**geometry, 'map_id': map_id, 'annotations': markers}

    def table_surface_points(self,object_id):
        """Only registered, SLAM-anchored surface evidence; no world fixtures."""
        import copy
        from nara_object_surfaces import table_points
        with self.lock:
            poses=dict(self.slam_poses);target=self.map
            with target.lock:
                obj=next((copy.deepcopy(o) for o in target.objects if o['id']==object_id),None)
        if obj is None or obj.get('frame_id')!=self.fixed_frame:return []
        return table_points(obj,poses)

    def table_knee_clearance(self, goal, frame_id, generation, *, captured_after_s=None):
        return self.table_knee_clearances((goal,), frame_id, generation,
                                          captured_after_s=captured_after_s)[0]

    def table_knee_clearances(self, goals, frame_id, generation, *, captured_after_s=None):
        """Compare a bounded set of parking poses from the same current views."""
        from nara_table_approach import knee_space

        now = time.monotonic()
        cutoff_ns = round(float(captured_after_s) * 1e9) if captured_after_s is not None else None
        with self.lock:
            packet = self.packet
            if self.suspended or generation != self.generation or frame_id != self.fixed_frame:
                return [{'status': 'unknown', 'reason': 'invalid_table_context'} for _ in goals]
            packet_stamp_ns = self._stamp_ns_for_packet(packet) if packet is not None else None
            stale_primary = (
                packet is None or not 0 <= now - packet[-1] <= 2.
                or (cutoff_ns is not None and (packet_stamp_ns is None or packet_stamp_ns <= cutoff_ns))
            )
            primary_candidates = (
                [entry for stamp_ns, entry in reversed(getattr(self, 'primary_frames', ()))
                 if (cutoff_ns is None or stamp_ns > cutoff_ns) and 0 <= now - entry[-1] <= 2.][:4]
                if stale_primary else []
            )
        if stale_primary and primary_candidates:
            for entry in primary_candidates:
                try:
                    fresh_packet, fresh_source = self._register_rgbd(*entry)
                except Exception:
                    continue
                fresh_ns = self._stamp_ns_for_packet(fresh_packet)
                if cutoff_ns is not None and (fresh_ns is None or fresh_ns <= cutoff_ns):
                    continue
                with self.lock:
                    if not self.suspended and generation == self.generation and frame_id == self.fixed_frame:
                        self.packet = fresh_packet
                        self.packet_stamp_ns = (fresh_packet, fresh_ns)
                        self.packet_source = (fresh_packet, fresh_source)
                        packet = fresh_packet
                        packet_stamp_ns = fresh_ns
                        stale_primary = False
                break
        if stale_primary:
            return [{'status': 'unknown', 'reason': 'no_current_depth'} for _ in goals]
        if captured_after_s is None:
            other = self._prepare_assistance_capture(matching_stamp_s=packet[4])
        else:
            other = self._prepare_assistance_capture(matching_stamp_s=packet[4], min_stamp_s=captured_after_s)
        other_valid = False
        if other is not None:
            other_ns = self._stamp_ns_for_packet(other[0])
            other_valid = (
                captured_after_s is None
                or (other_ns is not None and other_ns > cutoff_ns)
                or other[0][4] > captured_after_s
            )
        extra = (other[0][1:4],) if other_valid else ()
        results = [knee_space(goal, packet[1:4], additional_views=extra) for goal in goals]
        with self.lock:
            if self.suspended or generation != self.generation or frame_id != self.fixed_frame:
                return [{'status': 'unknown', 'reason': 'invalid_table_context'} for _ in goals]
            if time.monotonic() - packet[-1] > 2.:
                return [{'status': 'unknown', 'reason': 'no_current_depth'} for _ in goals]
            if isinstance(getattr(self, 'status', None), dict):
                pair_skew_ms = None
                if other_valid:
                    other_ns = self._stamp_ns_for_packet(other[0])
                    if packet_stamp_ns is not None and other_ns is not None:
                        pair_skew_ms = round(abs(other_ns - packet_stamp_ns) / 1e6, 2)
                    else:
                        pair_skew_ms = round(abs(other[0][4] - packet[4]) * 1000., 2)
                self.status['table_pairing'] = {
                    'views_used': 2 if other_valid else 1,
                    'camera_sources': ['front_rgbd', 'assistance_rgbd'] if other_valid else ['front_rgbd'],
                    'pair_skew_ms': pair_skew_ms,
                    'auxiliary_status': 'paired' if other_valid else getattr(self, '_last_assistance_status', 'unpaired'),
                }
        return results

    def export_keyframe(self):
        with self.lock:
            packet=self.packet
        if packet is None or time.monotonic()-packet[-1]>2:
            raise ValueError('Aguardando um pacote RGB-D recente')
        rgb,depth,k,transform,stamp,_=packet
        stream=io.BytesIO()
        np.savez_compressed(stream,rgb=rgb,depth_m=depth.astype(np.float32),
                            intrinsics=k,optical_to_fixed=transform,
                            stamp_s=np.array(stamp),frame_id=np.array(self.fixed_frame))
        return stream.getvalue()

    def snapshot(self, limit=12000):
        result = self.map.snapshot(limit,include_surface_points=False,inventory_only=True)
        with self.lock:
            status = dict(self.status)
            observation = self.visual_observation
            age = time.monotonic() - self.packet[-1] if self.packet else None
        if age is not None and age > 2:
            status.update(sensor="stale", detail="Fluxo RGB-D sem atualização recente")
        result["status"] = status
        result["perception_events"] = self.events.snapshot()
        result["sensor_age_s"] = round(age, 2) if age is not None else None
        result["visual_observation"] = observation
        memory = self.memory
        with memory.lock:
            result["semantic_memory"] = memory.snapshot()
            result["last_visit_pose_received_monotonic_s"] = getattr(memory, 'latest_pose_received_monotonic_s', None)
        with self.lock:poses=dict(self.slam_poses)
        result['closed_doors']=self._closed_doors_snapshot(poses)
        now_snap = time.monotonic()
        with self.lock:
            opening_evidence = {}
            for door_id in list(getattr(self, 'door_opening_evidence', {})):
                ev = self.get_opening_evidence(door_id, now=now_snap)
                if ev is not None:
                    opening_evidence[door_id] = ev
        result['door_opening_evidence'] = opening_evidence
        result['frontal_door_verdicts'] = opening_evidence
        result['door_visual_states'] = opening_evidence
        if isinstance(status.get('handle_observation'), dict) and status['handle_observation'].get('door_id'):
            status['handle_observation'] = {
                **status['handle_observation'],
                **self._handle_freshness_telemetry(status['handle_observation']['door_id'], result['closed_doors']),
            }
        result['persistence']=dict(self.persistence_status)
        with self.lock:
            has_opt_cloud = self.optimized_cloud is not None and len(self.optimized_cloud) > 0
            result["geometry_source"]="rtabmap" if has_opt_cloud else "rgbd_odometry"
            if has_opt_cloud:
                sliced = self.optimized_cloud[:limit]
                result["points"] = (
                    np.round(sliced.astype(np.float64), 4).tolist()
                    if isinstance(sliced, np.ndarray) else sliced
                )
                result["version"]+=int(self.cloud_received*1000)
                result["optimized_cloud_age_s"]=round(time.monotonic()-self.cloud_received,2)
        return result

    def observe(self, model):
        if os.getenv('NARA_AI_ENABLED','0') != '1':
            return {'accepted':False,'detail':'Percepção cognitiva desativada nesta fase'}
        with self.lock:
            if self.suspended or getattr(self.node, 'reset_in_progress', False):
                return {'accepted':False,'reason':'Reset em andamento; aguardando a nova sessão'}
            prepared=self._prepare_capture()
            if prepared is None:
                return {'accepted':False,'reason':'RGB-D/TF da captura indisponível; aguardando sensores'}
            packet,capture=prepared
            if self.future and not self.future.done():
                self._pending_user_observe = (
                    packet, model, capture, self.generation, self.map, self.memory
                )
                return {
                    'accepted': True,
                    'queued': True,
                    'model': model,
                    'detail': 'Análise VLM enfileirada logo após a captura atual',
                }
            self.status.update(job="running", model=model, detail="Analisando um frame RGB-D",detail_source='inference')
            future = self.worker.submit(self._infer, packet, model, capture,
                                        self.generation, self.map, self.memory)
            self.future = future
        if isinstance(future, concurrent.futures.Future):
            future.add_done_callback(self._on_perception_future_done)
        return {"accepted": True, "model": model}

    def _prepare_capture(self):
        with self.lock:
            packet = getattr(self, 'packet', None)
            source_packet, source = getattr(self, 'packet_source', (None, None))
        return self._capture_context(packet, source if source_packet is packet else None)

    def corroborates_handle_door(self, door_id):
        with self.lock:
            if self.suspended or (prepared := self._prepare_capture()) is None:
                return False
            packet, capture = prepared
            if not 0 <= time.monotonic() - packet[-1] < .9:
                return False
            return bool(self.closed_doors.reprojection_candidates(
                packet, capture, self.slam_poses, expected_door_id=door_id))

    def _prepare_assistance_capture(self, *, matching_stamp_s=None, matching_stamp_ns=None,
                                    min_stamp_s=None, min_stamp_ns=None):
        with self.lock:
            if self.suspended:
                self._last_assistance_status = 'suspended'
                return None
            generation = self.generation
            now = time.monotonic()
            cutoff_ns = (
                int(min_stamp_ns) if min_stamp_ns is not None
                else (round(float(min_stamp_s) * 1e9) if min_stamp_s is not None else None)
            )
            frames = list(getattr(self, 'assistance_frames', ()))
            latest = getattr(self, 'assistance_pending', None)
            if matching_stamp_s is None and matching_stamp_ns is None:
                candidates_list = []
                if latest is not None and 0 <= now - latest[-1] <= 1.:
                    latest_ns = Time.from_msg(latest[1].header.stamp).nanoseconds
                    if cutoff_ns is None or latest_ns > cutoff_ns:
                        candidates_list.append(latest)
                for stamp, pending in reversed(frames):
                    if cutoff_ns is not None and stamp <= cutoff_ns:
                        continue
                    if not 0 <= now - pending[-1] <= 1.:
                        continue
                    if any(pending is existing for existing in candidates_list):
                        continue
                    candidates_list.append(pending)
                    if len(candidates_list) >= 8:
                        break
                if not candidates_list:
                    self._last_assistance_status = 'no_frames' if not frames and latest is None else 'before_cutoff'
                    return None
                candidates = tuple(candidates_list)
            else:
                # The primary registration can lag transport by more than a
                # frame. Preserve exact integer-ns matching and enforce post-stop
                # cutoff BEFORE sorting so a closer pre-stop frame never shadows
                # a valid post-stop frame.
                if matching_stamp_ns is not None:
                    target_ns = int(matching_stamp_ns)
                elif getattr(self, 'packet', None) is not None and self.packet[4] == matching_stamp_s:
                    target_ns = self._stamp_ns_for_packet(self.packet)
                else:
                    target_ns = round(float(matching_stamp_s) * 1e9)
                if not frames:
                    self._last_assistance_status = 'no_frames' if hasattr(self, 'assistance_sync') else 'unconfigured'
                    return None
                within_ttl = [(stamp, pending) for stamp, pending in frames if 0 <= now - pending[-1] <= 2.]
                if not within_ttl:
                    self._last_assistance_status = 'no_frames'
                    return None
                after_cutoff = (
                    [(stamp, pending) for stamp, pending in within_ttl if stamp > cutoff_ns]
                    if cutoff_ns is not None else within_ttl
                )
                if not after_cutoff:
                    self._last_assistance_status = 'before_cutoff'
                    return None
                matches = [
                    (abs(stamp - target_ns), pending) for stamp, pending in after_cutoff
                    if abs(stamp - target_ns) <= 200_000_000
                ]
                if not matches:
                    self._last_assistance_status = 'skew_exceeded'
                    return None
                candidates = tuple(pending for _, pending in sorted(matches, key=lambda item: item[0]))
        paired_depth_only = matching_stamp_s is not None or matching_stamp_ns is not None
        for pending in candidates:
            rgb, depth, info, _ = pending
            if not depth.header.frame_id or len({rgb.header.frame_id, depth.header.frame_id, info.header.frame_id}) != 1:
                continue
            try:
                packet, source = self._register_rgbd(*pending)
            except Exception:
                continue
            if paired_depth_only:
                prepared = self._capture_context(
                    packet, source, camera_source='assistance_rgbd',
                    reserve_memory=False, compute_visibility=False,
                )
            else:
                prepared = self._capture_context(packet, source, camera_source='assistance_rgbd')
            if prepared is not None:
                with self.lock:
                    if not self.suspended and generation == self.generation:
                        self._last_assistance_status = 'paired'
                        return prepared
                return None
        self._last_assistance_status = 'tf_failed'
        return None

    def _capture_context(self, packet, source, *, camera_source='front_rgbd',
                         reserve_memory=True, compute_visibility=True):
        if getattr(self,'persistence_status',{}).get('localization')=='awaiting_slam_relocalization':return None
        if getattr(self.memory,'resume_pending',False):return None
        if packet is None or time.monotonic() - packet[-1] > 2:
            return None
        stamp_ns = self._stamp_ns_for_packet(packet)
        try:
            footprint_frame = self._base_frame_id()
            try:
                tf=self.tf.lookup_transform(self.fixed_frame, footprint_frame, Time(nanoseconds=stamp_ns))
            except Exception:
                # Bounded <=150 ms latest-TF fallback when TF lags image delivery under load.
                tf = self.tf.lookup_transform(self.fixed_frame, footprint_frame, Time())
                tf_ns = Time.from_msg(tf.header.stamp).nanoseconds
                if abs(tf_ns - stamp_ns) > 150_000_000:
                    raise
            matrix=transform_matrix(tf)
            capture={'x':float(matrix[0,3]),'y':float(matrix[1,3]),
                     'yaw':float(np.arctan2(matrix[1,0],matrix[0,0])),
                     'frame_id':self.fixed_frame,'stamp_s':packet[4],
                     'stamp_ns':stamp_ns,'camera_source':camera_source}
            store = getattr(self, 'store', None)
            manifest = getattr(store, 'manifest', None) if store is not None else None
            if isinstance(manifest, dict) and manifest.get('map_id'):
                capture['map_id'] = manifest['map_id']
            if compute_visibility:
                from nara_view_coverage import capture_visibility
                capture['visibility']=capture_visibility(packet)
        except Exception:
            return None
        # Same-stamp local reference is optional: missing TF never fabricates
        # odometry from the map or changes the navigation's fixed frame.
        try:
            odom_frame=self._odom_frame_id()
            if not source:raise ValueError('Camera frame missing for this packet')
            odom_camera=transform_matrix(self.tf.lookup_transform(odom_frame,source,
                Time(nanoseconds=stamp_ns)))
            if 'optical' not in source:
                optical_to_body=np.eye(4);optical_to_body[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
                odom_camera=odom_camera@optical_to_body
            capture['odometry_camera']={'frame_id':odom_frame,'session_id':self.odometry_session_id,
                'generation':self.generation,'stamp_s':packet[4],'source_frame_id':source,
                'transform':odom_camera.tolist()}
        except Exception:
            capture['local_tracking']='unavailable_same_stamp_odometry'
        with self.lock:
            slam_poses = dict(self.slam_poses)
        if slam_poses:
            identifier,pose=min(slam_poses.items(),key=lambda pair:np.hypot(pair[1]['x']-capture['x'],pair[1]['y']-capture['y']))
            if np.hypot(pose['x']-capture['x'],pose['y']-capture['y'])<1.:
                capture['slam_anchor']={'id':identifier,'pose':dict(pose),
                                        'capture_pose':{key:capture[key] for key in ('x','y','yaw')}}
        if reserve_memory:
            capture['region_id']=self.memory.reserve(capture,self._associate)
        return packet,capture

    def _build_perception_graph(self):
        graph=TracedStateGraph(dict,'perception')
        for name,fn in [('CaptureContext',self._perception_context),('ObjectDetector',self._perception_detect),('VLMExtract',self._perception_extract),
                        ('GroundAndStore',self._perception_store),('EvidenceGate',self._perception_evidence),
                        ('SynthesizePlace',self._perception_summary),('PersistObservation',self._perception_finish)]:
            graph.add_node(name,fn)
        graph.set_entry_point('CaptureContext')
        graph.add_edge('CaptureContext','ObjectDetector');graph.add_edge('ObjectDetector','VLMExtract');graph.add_edge('VLMExtract','GroundAndStore')
        graph.add_edge('GroundAndStore','EvidenceGate')
        graph.add_conditional_edges('EvidenceGate',lambda state:'summarize' if state.get('summary_request') else 'persist',
                                   {'summarize':'SynthesizePlace','persist':'PersistObservation'})
        graph.add_edge('SynthesizePlace','PersistObservation');graph.add_edge('PersistObservation',END)
        return graph.compile()

    def _check_generation(self,state):
        with self.lock:
            if state['generation']!=self.generation or self.suspended:raise RuntimeError('Captura invalidada pelo reset')
            guard=state.get('capture',{}).get('handle_mission')
            if guard and not self._handle_mission_valid(guard):raise RuntimeError('Observação descartada: aproximação encerrada ou substituída')

    def _perception_context(self,state):
        self._check_generation(state)
        state['region_id']=state['memory'].reserve(state['capture'],self._associate)
        state['capture_stamp_s']=state['packet'][4]
        rgb=state['packet'][0]
        ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(cv2.resize(rgb,(480,360)),cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('Falha ao arquivar a captura')
        state['encoded']=encoded
        frame=state['memory'].add(state['capture'],{'room_type':'desconhecido',
            'description':'Captura registrada; análise pendente.','analysis_status':'pending'},[],
            base64.b64encode(encoded).decode(),state['model'],state['packet'][4],self._associate,state['region_id'])
        state['frame']=frame;state['keyframe_id']=frame['id']
        try:
            archive=self.store.archive_rgbd(frame['id'],state['packet'],state['capture'],hashlib.sha256(encoded).hexdigest())
        except (OSError,ValueError) as exc:
            archive={'status':'unavailable','detail':str(exc)[:160]}
        with state['memory'].lock:
            saved=next(f for f in state['memory'].keyframes if f['id']==frame['id'])
            saved['sensor_archive']=archive;state['memory'].persist()
        with self.lock:self.status['sensor_archive']=archive
        with self.lock:self.status['last_archived_keyframe']=frame['id']
        return state

    def _primary_object_detector_ready(self) -> bool:
        det = getattr(self, 'object_detector', None)
        if det is None:
            return False
        det_status = getattr(det, 'status', None)
        if isinstance(det_status, dict) and det_status.get('state') == 'unavailable':
            return False
        from nara_object_detector import YoloXDetector
        if isinstance(det, YoloXDetector):
            return det.net is not None or det.path.is_file()
        return callable(getattr(det, 'detect', None))

    def _preview_object_detector_ready(self) -> bool:
        det = getattr(self, 'object_preview_detector', None)
        return det is not None and getattr(det, 'model', None) is not None and not getattr(det, 'error', None)

    def _perception_worker_inflight(self) -> bool:
        with self.lock:
            fut = getattr(self, 'future', None)
            return fut is not None and not fut.done()

    def _fresh_cognitive_objects(self, capture: dict, now: float) -> list[dict] | None:
        with self.lock:
            cached = getattr(self, '_cached_cognitive_objects', None)
        if not isinstance(cached, dict):
            return None
        age = now - float(cached.get('at_monotonic', -1e9))
        if not (0.0 <= age < 4.0):
            return None
        from nara_detection_preview import overlay_matches_pose
        cur_pose = [capture.get('x', 0.0), capture.get('y', 0.0), capture.get('yaw', 0.0)]
        if not overlay_matches_pose(cached.get('capture_pose'), cur_pose, min(age, 1.4)):
            return None
        return [dict(item) for item in cached.get('objects', ())]

    def _perception_detect(self,state):
        from nara_object_grounding import mark_proposal_persistence

        self._check_generation(state)
        capture=state.get('capture',{})
        if capture.get('inspection_kind')=='requested_door_handle' or capture.get('jamb_target_region'):
            # A focused door observation is not another inventory of the room.
            # In particular, repeated views of the occupant/own chair must not
            # contribute detector landmarks while measuring a handle.
            state['detector_proposals']=[]
            state['detector_scope']='skipped_door_detail'
            return state
        rgb = state['packet'][0]
        proposals = None
        det_status = None
        if self._primary_object_detector_ready():
            from nara_object_detector import YoloXDetector
            cv_worker = getattr(self, '_cv_process_worker', None)
            raw_primary = None
            primary_status = None
            mp_primary_attempted = False
            if cv_worker is not None and type(self.object_detector) is YoloXDetector:
                mp_primary_attempted = True
                try:
                    mp_reply = cv_worker.detect_objects(
                        rgb,
                        threshold=self.object_detector.threshold,
                        yolox_path=str(self.object_detector.path),
                    )
                    raw_primary = mp_reply['proposals']
                    primary_status = mp_reply['status']
                    if isinstance(primary_status, dict):
                        self.object_detector.status.update(primary_status)
                except Exception as exc:
                    # Never pull a duplicate ONNX runtime into the gateway main GIL on
                    # transient worker timeout; keep perception degraded cleanly.
                    raw_primary = []
                    primary_status = {'state': 'busy', 'error': str(exc)[:160]}
            if raw_primary is None and not mp_primary_attempted:
                raw_primary = self.object_detector.detect(rgb)
                primary_status = getattr(self.object_detector, 'status', None)
            if not (isinstance(primary_status, dict) and primary_status.get('state') == 'unavailable' and self._preview_object_detector_ready()):
                proposals = [mark_proposal_persistence(p) for p in raw_primary]
                det_status = dict(primary_status) if isinstance(primary_status, dict) else {'state': 'ready'}
        if proposals is None and self._preview_object_detector_ready():
            raw_preview = self.object_preview_detector.detect(rgb)
            proposals = [
                mark_proposal_persistence({
                    'label': d['label'],
                    'bbox': d['bbox'],
                    'score': d.get('confidence', d.get('score', 0.0)),
                    'source': 'detector',
                    'detector_model': d.get('model', getattr(self.object_preview_detector, 'model_name', 'yolo11n')),
                })
                for d in raw_preview
            ]
            det_status = {
                'backend': 'ultralytics_yolo',
                'model': getattr(self.object_preview_detector, 'model_name', 'yolo11n'),
                'state': 'ready',
                'detections': len(proposals),
                'error': getattr(self.object_preview_detector, 'error', None),
            }
        elif proposals is None:
            proposals = [mark_proposal_persistence(p) for p in self.object_detector.detect(rgb)]
            det_status = dict(self.object_detector.status)
        from nara_detection_preview import is_wheelchair_ego_body_bbox, proposal_has_valid_object_elevation
        from nara_object_detector import is_indoor_assistive_label
        pkt = state.get('packet', ())
        pkt_depth = pkt[1] if len(pkt) > 3 else None
        pkt_k = pkt[2] if len(pkt) > 3 else None
        pkt_tf = pkt[3] if len(pkt) > 3 else None
        proposals = [
            p for p in proposals
            if not is_wheelchair_ego_body_bbox(p.get('bbox'), depth=pkt_depth)
            and (
                p.get('dynamic') is True
                or (
                    is_indoor_assistive_label(p.get('label'), p.get('class_name'))
                    and proposal_has_valid_object_elevation(p.get('bbox'), pkt_depth, pkt_k, pkt_tf)
                )
            )
        ]
        state['detector_proposals'] = proposals
        state['detector_scope'] = 'scene'
        stamp_s = pkt[4] if len(pkt) > 4 else time.monotonic()
        preview_objects = []
        for p in proposals:
            item = {
                k_p: v_p for k_p, v_p in p.items() if k_p != 'mask'
            }
            if 'mask' in p and p['mask'] is not None:
                item['has_mask'] = True
            item['confidence'] = float(p.get('confidence', p.get('score', 0.0)) or 0.0)
            item['model'] = p.get('model') or p.get('detector_model') or 'detector'
            preview_objects.append(item)
        with self.lock:
            self.status['object_detector'] = det_status
            if state.get('generation') == self.generation and not getattr(self, 'suspended', False):
                self._cached_cognitive_objects = {
                    'objects': preview_objects,
                    'stamp_s': stamp_s,
                    'capture_pose': [capture.get('x', 0.0), capture.get('y', 0.0), capture.get('yaw', 0.0)],
                    'at_monotonic': time.monotonic(),
                }
        return state

    def _perception_extract(self,state):
        """VLM outages cannot discard images or detector evidence."""
        local_model = state['model']
        capture = state.get('capture', {})
        is_focused_door = bool(capture.get('jamb_target_region') or capture.get('inspection_kind') == 'requested_door')
        try:
            if time.monotonic() < self.vlm_retry_after:
                if not (is_focused_door and getattr(self, '_vlm_retry_source', None) == 'background'):
                    raise ConnectionError('VLM indisponível; nova tentativa após intervalo de 15 s')
            fallback = self._extract_perception_vlm(state)
            partial_error=state.pop('partial_vlm_error',None)
            self.vlm_retry_after=time.monotonic()+(6 if is_focused_door else 15) if partial_error else 0.
            self._vlm_retry_source = ('focused_door' if is_focused_door else 'background') if partial_error else None
            state['analysis_status']='partial' if partial_error else 'done'
            with self.lock:
                configured_provider = os.getenv('NARA_VLM_PROVIDER', 'ollama')
                active_provider = 'ollama' if fallback else configured_provider
                retry_at, _ = getattr(self, 'advisor_backoff', (0., None))
                retry_after_s = round(max(0., retry_at - time.monotonic()), 1) if retry_at > time.monotonic() else 0.
                vlm_status = {
                    'state': 'unavailable' if partial_error else 'ready',
                    'error': partial_error,
                    'configured_provider': configured_provider,
                    'active_provider': active_provider,
                    'fallback_active': bool(fallback),
                    'fallback_reason': fallback,
                    'advisor_retry_after_s': retry_after_s,
                    'model': state.get('model'),
                }
                if fallback:
                    vlm_status.update(provider='ollama', advisor_error=fallback)
                self.status['vlm'] = vlm_status
        except Exception as exc:
            self._check_generation(state)
            if not isinstance(exc, ConnectionError):
                self.vlm_retry_after = time.monotonic() + (6 if is_focused_door else 15)
                self._vlm_retry_source = 'focused_door' if is_focused_door else 'background'
            detail=f'{type(exc).__name__}: {str(exc)[:160]}'
            labels=[p['label'] for p in state.get('detector_proposals',[])]
            state.update(observations=Observations(room_type='desconhecido',description=
                'VLM indisponível. '+('Detector sugere: '+', '.join(labels) if labels else 'Nenhum objeto sustentado pelo detector nesta vista.'),
                objects=[],doors=[]),proposals=[],door_proposals=[],output={},analysis_status='detector_only')
            with self.lock:self.status['vlm']={'state':'unavailable','error':detail}
        # Visual text alone never creates navigable objects. Tables require a
        # measured horizontal plane; other instances must pass foreground/depth
        # corroboration in RGBDMap. Independent viewpoints are still required.
        state['vlm_proposals']=state.get('proposals',[])
        from nara_detection_preview import is_wheelchair_ego_body_bbox, proposal_has_valid_object_elevation
        from nara_object_detector import is_indoor_assistive_label
        from nara_object_grounding import box_coverage, is_inventory_label
        from nara_object_surfaces import horizontal_patch,is_table_label
        _,depth,k,transform,_,_=state['packet']
        state['proposals']=[
            p for p in state.get('detector_proposals',[])
            if is_inventory_label(p['label'])
            and is_indoor_assistive_label(p.get('label'), p.get('class_name'))
            and not is_wheelchair_ego_body_bbox(p.get('bbox'), depth=depth)
            and proposal_has_valid_object_elevation(p.get('bbox'), depth, k, transform)
        ]
        tables, instances = [], []
        for proposal in state['vlm_proposals']:
            label = proposal['label']
            if not is_inventory_label(label) or not is_indoor_assistive_label(label):
                continue
            if is_wheelchair_ego_body_bbox(proposal.get('bbox'), depth=depth):
                continue
            if not proposal_has_valid_object_elevation(proposal.get('bbox'), depth, k, transform):
                continue
            if is_table_label(label):
                if horizontal_patch(depth,k,transform,proposal['bbox']):
                    tables.append({**proposal,'source':'vlm_rgbd_surface'})
            else:
                instances.append({**proposal,'source':'vlm_rgbd_instance'})
        state['proposals'].extend(tables)
        ambiguous = []
        for proposal in instances:
            if any(box_coverage(proposal['bbox'], table['bbox']) >= .65 for table in tables):
                ambiguous.append(proposal)
            else:
                state['proposals'].append(proposal)
        if ambiguous:
            self._refine_inventory_crop(state, local_model, ambiguous)
        state['object_proposal_count']=len(state['proposals'])
        return state

    def _refine_inventory_crop(self, state, model, ambiguous):
        from nara_object_grounding import box_coverage, category_key

        self._check_generation(state)
        # One crop and one bounded call on the perception worker. Leave the
        # broad scene description intact if the detail cannot be resolved.
        boxes = np.asarray([p['bbox'] for p in ambiguous])
        left, top = boxes[:, :2].min(axis=0)
        right, bottom = boxes[:, 2:].max(axis=0)
        pad_x = min(.18, max(.15, .9 * (right - left)))
        pad_y = min(.25, max(.22, bottom - top))
        width, height = 480, 360
        x0 = max(0, math.floor((left - pad_x) * width))
        x1 = min(width, math.ceil((right + .55 * pad_x) * width))
        y0 = max(0, math.floor((top - .22 * pad_y) * height))
        y1 = min(height, math.ceil((bottom + .75 * pad_y) * height))
        labels = {category_key(proposal['label']) for proposal in ambiguous}
        for detection in state.get('detector_proposals', []):
            if category_key(detection['label']) not in labels:
                continue
            dl, dt, dr, db = detection['bbox']
            # Trim only padding shared with an already detected instance.
            # Preserve every pixel covered by any original target proposal.
            if max(top, dt) < min(bottom, db):
                if dr <= left:
                    x0 = max(x0, min(math.floor(left * width), math.ceil(dr * width)))
                if dl >= right:
                    x1 = min(x1, max(math.ceil(right * width), math.floor(dl * width)))
            if max(left, dl) < min(right, dr):
                if db <= top:
                    y0 = max(y0, min(math.floor(top * height), math.ceil(db * height)))
                if dt >= bottom:
                    y1 = min(y1, max(math.ceil(bottom * height), math.floor(dt * height)))
        state['object_refinement'] = {'bbox': [x0 / width, y0 / height, x1 / width, y1 / height],
                                      'labels': sorted({p['label'] for p in ambiguous}), 'status': 'unresolved'}
        if min(x1 - x0, y1 - y0) < 16:
            return
        frame = cv2.resize(state['packet'][0], (width, height))
        crop = frame[y0:y1, x0:x1]
        scale = 480 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=scale, fy=scale)
        ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return
        schema = InventoryCrop.model_json_schema()
        schema['$defs']['Proposal']['properties']['bbox']['items'] = {'type': 'integer', 'minimum': 0, 'maximum': 1000}
        request = {'model': model, 'stream': False, 'think': False, 'format': schema, 'keep_alive': _vlm_keep_alive(),
                   'options': {'temperature': 0, 'num_predict': 512, 'num_ctx': _vlm_num_ctx(model)},
                   'messages': [{'role': 'user', 'images': [base64.b64encode(jpeg).decode()],
                                 'content': 'Localize cada móvel ou objeto visível neste trecho. Retorne uma caixa '
                                 'separada para cada instância, mesmo quando tiver o mesmo nome. Enquadre só os pixels '
                                 'visíveis de cada instância. Separe móveis que se sobrepõem na imagem, incluindo as partes '
                                 'visíveis de cada um. Ignore superfícies do ambiente ou partes não identificadas. '
                                 'Use rótulos em português e coordenadas inteiras relativas ao recorte, de 0 a 1000, '
                                 '[esquerda,cima,direita,base]. Use apenas o JSON.'}]}
        url = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434').rstrip('/')
        try:
            response = requests.post(f'{url}/api/chat', json=request, timeout=(2, 12))
            response.raise_for_status()
            answer = InventoryCrop.model_validate_json(response.json()['message']['content'])
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            state['object_refinement']['error'] = type(exc).__name__
            return
        self._check_generation(state)
        from nara_detection_preview import proposal_has_valid_object_elevation
        _, ref_depth, ref_k, ref_tf, _, _ = state['packet']
        count = 0
        for obj in answer.objects:
            l, t, r, b = obj.bbox
            if not (0 <= l < r <= 1000 and 0 <= t < b <= 1000):
                continue
            dx, dy = (x1 - x0) / 1000, (y1 - y0) / 1000
            bbox = [(x0 + l * dx) / width, (y0 + t * dy) / height,
                    (x0 + r * dx) / width, (y0 + b * dy) / height]
            if not proposal_has_valid_object_elevation(bbox, ref_depth, ref_k, ref_tf):
                continue
            label = category_key(obj.label)
            if any(category_key(p['label']) == label and box_coverage(p['bbox'], bbox) >= .20 for p in ambiguous):
                state['proposals'].append({'label': obj.label, 'bbox': bbox, 'source': 'vlm_rgbd_instance',
                                           'refinement': 'inventory_crop'})
                count += 1
        state['object_refinement'].update(status='refined' if count else 'unresolved', refined_boxes=count)

    def _extract_perception_vlm(self, state):
        """Keep scene analysis available while the image advisor cools down."""
        capture = state.get('capture', {})
        if (os.getenv('NARA_VLM_PROVIDER', 'ollama') != 'antigravity'
                or capture.get('handle_mission') or capture.get('handle_target_id')
                or capture.get('jamb_target_region') or capture.get('inspection_kind') == 'requested_door_handle'):
            self._extract_vlm(state)
            return None

        retry_at, reason = getattr(self, 'advisor_backoff', (0., None))
        if time.monotonic() >= retry_at:
            try:
                self._extract_vlm(state)
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                code = exc.response.status_code if exc.response is not None else 0
                if isinstance(exc, requests.HTTPError) and code != 429 and not 500 <= code < 600:
                    raise
                reason = f'HTTP {code}' if code else type(exc).__name__
                retry_seconds = 15.
                if code == 429:
                    retry = exc.response.headers.get('Retry-After', '')
                    if retry.isascii() and retry.isdecimal() and len(retry) <= 4:
                        retry_seconds = max(15., min(300., int(retry)))
                        reason = 'Cota visual do Antigravity temporariamente indisponível'
                self.advisor_backoff = (time.monotonic() + retry_seconds, reason)
            else:
                self.advisor_backoff = (0., None)
                return None
        self._extract_vlm(state, provider='ollama')
        return reason

    def _focused_door_region(self, state):
        capture=state.get('capture',{});region=capture.get('jamb_target_region')
        guard=capture.get('handle_mission');target_id=guard['door_id'] if guard else capture.get('handle_target_id')
        if region is None and capture.get('inspection_kind')=='requested_door_handle' and target_id:
            with self.lock:
                regions=self.closed_doors.region_candidates(state['packet'],capture,dict(self.slam_poses),
                    expected_door_id=target_id,
                    localized=self.persistence_status.get('localization')!='awaiting_slam_relocalization')
            region=regions[0] if regions else None
        return region,target_id

    def _extract_local_handle(self, state, rgb, encoded):
        from backend.agent.door_detail import inspect_local_handle, refine_handles

        region,target = self._focused_door_region(state)
        proposals, details = [], []
        if region is not None and target is not None:
            _,depth,k,transform,_,_ = state['packet']
            prior = {'bbox':region['bbox'],'support_polygon':region.get('support_polygon'),
                     'state':'unknown','proposal_origin':'rgbd_reprojection','prior_observation_id':target}
            if 'prior_handle_position' in region:
                prior['prior_handle_position'] = region['prior_handle_position']
            model = state['model']
            measured, details = refine_handles(rgb, [prior], lambda image: inspect_local_handle(image, model),
                max_calls=1, depth=depth, k=k, transform=transform, require_unique_component=True)
            self._check_generation(state)
            proposals = [{**p,'handle_only':True} for p in measured
                         if p.get('handle_evaluation')=='pull_handle' and p.get('handle_bbox')]
            if details and details[0].get('rejected')=='visual_box_does_not_match_measured_component':
                proposals = [{**prior,'handle_only':True,'handle_evaluation':'uncertain'}]
            elif measured and measured[0].get('handle_evaluation')=='other':
                state['handle_rejection'] = {'door_id':target,'stamp_s':state['packet'][4],
                                             'reason':'current_visual_component_not_a_handle'}
        if details and details[0].get('error'):
            state['partial_vlm_error'] = f"Consulta local do puxador indisponível ({details[0]['error']})"
        if proposals and proposals[0]['handle_evaluation']=='pull_handle':
            description = 'Um possível puxador tem apoio visual e de profundidade nesta vista.'
        elif proposals:
            description = 'Caixa visual inconclusiva. A associação ao puxador depende da profundidade atual.'
        else:
            description = 'Puxador inconclusivo nesta vista.'
        state.update(observations=Observations(room_type='desconhecido',description=description,objects=[],doors=[]),
                     proposals=[],door_proposals=proposals,encoded=encoded,object_proposal_count=0,
                     output={'provider':'ollama','inspection_scope':'door_detail','door_details':details})
        return state

    def _inspect_local_door_region(self, image, model):
        """Classify one focused doorway crop with local Ollama using VisualDoorRegion schema."""
        from backend.agent import door_detail
        from backend.agent.visual_observation import VisualDoorRegion

        helper = getattr(door_detail, 'inspect_local_door_region', None)
        if callable(helper):
            return helper(image, model)

        schema = VisualDoorRegion.model_json_schema()
        for field_name in ('bbox', 'handle_bbox'):
            prop = schema.get('properties', {}).get(field_name)
            if not isinstance(prop, dict):
                continue
            for branch in prop.get('anyOf', ()):
                if isinstance(branch, dict) and branch.get('type') == 'array':
                    branch['items'] = {'type': 'integer', 'minimum': 0, 'maximum': 1000}
            if prop.get('type') == 'array':
                prop['items'] = {'type': 'integer', 'minimum': 0, 'maximum': 1000}
        prompt = (
            'Inspect this focused crop of a measured architectural doorway/opening. '
            'Choose candidate="door" only if an architectural doorway is visible, else "other" or "uncertain". '
            'Choose state="open" ONLY when the passage is unmistakably open and unobstructed: no solid door leaf, '
            'no transparent or tinted glass panel, no inner stiles/rails/mullions, no pull handle, '
            'no frosted safety stripe or specular reflection across the opening, and continuous floor/interior visible through the frame. '
            'Choose state="closed" if a solid door, glass door/panel (kind="glass_sliding"), pull handle, bottom track/rail, '
            'or partial leaf blocks the doorway. '
            'Choose state="unknown" if oblique, blurry, or transparent glass cannot be ruled out. '
            'Return tight bbox [left,top,right,bottom] in integer 0..1000 coordinates (or null if candidate!="door"), '
            'handle_bbox in 0..1000 only if a distinct graspable pull handle is visible on a non-open door (else null), '
            'and a concise Portuguese description of the visual evidence.'
        )
        payload = {
            'model': model,
            'stream': False,
            'think': False,
            'keep_alive': _vlm_keep_alive(),
            'format': schema,
            'options': {'temperature': 0, 'num_predict': 320, 'num_ctx': _vlm_num_ctx(model)},
            'messages': [{'role': 'user', 'images': [image], 'content': prompt}],
        }
        url = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434').rstrip('/')
        response = requests.post(f'{url}/api/chat', json=payload, timeout=(3, 35))
        response.raise_for_status()
        answer = json.loads(response.json()['message']['content'])
        if not isinstance(answer, dict):
            raise ValueError('Expected JSON object from local door_region model')
        for field_name in ('bbox', 'handle_bbox'):
            box = answer.get(field_name)
            if box is None:
                continue
            if not isinstance(box, list) or len(box) != 4 or any(isinstance(v, bool) for v in box):
                raise ValueError(f'Invalid {field_name} coordinates')
            if all(type(v) is int and 0 <= v <= 1000 for v in box):
                answer[field_name] = [v / 1000.0 for v in box]
            elif all(isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= float(v) <= 1.0 for v in box):
                answer[field_name] = [float(v) for v in box]
            else:
                raise ValueError(f'Out-of-range {field_name} coordinates')
        validated = VisualDoorRegion.model_validate(answer)
        return {'provider': 'ollama', 'model': model, 'answer': validated.model_dump()}

    def _extract_focused_door(self,state,rgb,encoded,*,use_advisor=True):
        """Inspect a selected measured region without repeatedly inventorying the room.

        Runs on BOTH local Ollama (qwen3.5:2b) and optional Antigravity advisor.
        At most one door classification plus one handle detail. No target or
        insufficient reprojection falls back to full-scene discovery. Semantic
        identity is always asked anew; no prior label is an affirmative answer.
        """
        capture=state.get('capture',{})
        region,target_id=self._focused_door_region(state)
        if region is None:return False
        _,depth,k,transform,stamp,_=state['packet']
        if region.get('capture_stamp_s',stamp)!=stamp or region.get('frame_id',capture['frame_id'])!=capture['frame_id']:
            raise ValueError('Selected jamb does not belong to this captured image')
        from backend.agent.door_detail import inspect_door_region,inspect_local_handle,refine_handles
        local_model = state['model']
        if use_advisor:
            from backend.agent.advisor_client import inspect_image
            context=base64.b64encode(encoded).decode()
            inspect_region = lambda image: inspect_image(image, task='door_region', context_image_base64=context)
            inspect_handle = lambda image: inspect_image(image, task='door_handle', context_image_base64=context)
            require_unique = False
            default_provider, default_model = 'antigravity', 'door_detail'
        else:
            inspect_region = lambda image: self._inspect_local_door_region(image, local_model)
            inspect_handle = lambda image: inspect_local_handle(image, local_model)
            require_unique = True
            default_provider, default_model = 'ollama', local_model
        proposals,record=inspect_door_region(rgb,region,inspect_region,depth=depth,k=k,transform=transform)
        self._check_generation(state)
        if record.get('error'):
            raise RuntimeError(f"Consulta visual da porta indisponível ({record['error']})")
        reply=record.get('reply',{})
        output={'provider':reply.get('provider', default_provider),'target_region_detail':record,'inspection_scope':'door_detail'}
        answer=record.get('classification',{})
        if target_id and (answer.get('candidate')=='other' or answer.get('state')=='open'):
            state['handle_rejection']={'door_id':target_id,'stamp_s':stamp,
                'reason':'current_visual_region_not_a_door' if answer.get('candidate')=='other' else 'current_visual_region_open'}
        needs_handle = (capture.get('inspection_kind') == 'requested_door_handle'
                        or (capture.get('jamb_target_region') and answer.get('state') == 'closed'))
        if needs_handle and proposals and proposals[0].get('handle_evaluation')!='pull_handle':
            proposals,details=refine_handles(rgb,proposals,inspect_handle,max_calls=1,depth=depth,k=k,transform=transform,
                                             require_unique_component=require_unique)
            self._check_generation(state);output['door_details']=details
            if details and details[0].get('error'):
                # Keep an observed leaf as a hypothesis, withhold a handle
                # verdict, and cool down before calling the provider again.
                state['partial_vlm_error']=f"Consulta do puxador indisponível ({details[0]['error']})"
        state.update(observations=Observations(room_type='desconhecido',
            description=answer.get('description') or 'Inspeção focada inconclusiva; nenhuma classificação de cômodo.',
            objects=[],doors=[]),proposals=[],door_proposals=proposals,encoded=encoded,output=output,object_proposal_count=0,
            model=reply.get('provider',default_provider)+':'+reply.get('model',default_model))
        return True

    def _extract_vlm(self,state,*,provider=None):
        self._check_generation(state)
        rgb,depth,k,transform,stamp,_=state['packet'];model=state['model']
        use_advisor = (provider or os.getenv('NARA_VLM_PROVIDER', 'ollama')) == 'antigravity'
        qwen=model.startswith('qwen3');unit='coordinates 0..1000' if qwen else 'normalized to 0..1'
        # Local VLM has a small image budget. The installed remote consultant
        # can retain native camera detail: reducing 640px to 480px erased small
        # objects before they ever reached the model. Coordinates stay normalized.
        if use_advisor:
            ratio=min(1.,960/max(rgb.shape[:2]))
            scaled=rgb if ratio==1. else cv2.resize(rgb,(round(rgb.shape[1]*ratio),round(rgb.shape[0]*ratio)))
        else:scaled=cv2.resize(rgb,(480,360))
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(scaled, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("Falha na codificação da imagem")
        if not use_advisor and state.get('capture',{}).get('inspection_kind')=='requested_door_handle':
            return self._extract_local_handle(state,rgb,encoded)
        if self._extract_focused_door(state,rgb,encoded,use_advisor=use_advisor):
            return state
        if use_advisor:
            from backend.agent.advisor_client import inspect_image
            result=inspect_image(base64.b64encode(encoded).decode())
            output={'message':{'content':json.dumps(result['answer'],ensure_ascii=False)},'provider':result['provider']}
            observations=Observations.model_validate(result['answer'])
            state['model']=result['provider']+':'+result['model'];model=state['model'];qwen=False
        else:
            schema=Observations.model_json_schema()
            if 'doors' not in schema['required']:schema['required'].append('doors')
            if qwen:
                schema["$defs"]["Proposal"]["properties"]["bbox"]["items"]={"type":"integer","minimum":0,"maximum":1000}
                schema['$defs']['DoorProposal']['properties']['bbox']['items']={'type':'integer','minimum':0,'maximum':1000}
            payload = {"model": model, "stream": False,
                       "format": schema, "keep_alive": _vlm_keep_alive(), "think": False,
                       "options": {"temperature": 0, "num_predict": 1024, "num_ctx": _vlm_num_ctx(model)},
                       "messages": [{"role": "user", "images": [base64.b64encode(encoded).decode()],
                                     "content": "Describe only this image. Use a short Portuguese room category supported by visual evidence; choose desconhecido when ambiguous. "
                                                "Write description in Portuguese, explaining visible evidence for that hypothesis. "
                                                f"Inventory visible items, up to {MAX_VISUAL_OBJECTS} instances per image, without a preferred class list. "
                                                "Use an object noun as the label. Use clear everyday Portuguese nouns for visible furniture (e.g. mesa, cadeira, sofá, banco, estante, planta, pia, geladeira, monitor, quadro) whenever clearly visible. Describe construction materials and fixed surfaces only in the scene description. "
                                                "Partial and hidden objects may remain unidentified; never invent items to fill the budget. "
                                                "Never box ceiling fixtures, beams, lights, lintels, floor tiles, ramp strips, wall strips, or parts of the wheelchair itself (footrest, armrest, joystick); avoid duplicate instances. "
                                                "IMPORTANT: separately list EVERY visible architectural door or doorway/opening in doors, with its bounding box and state open/closed/unknown. "
                                                "Include open passages without a door leaf. Do not mistake panels, furniture or windows for doors. Box edges should follow the two jambs. "
                                                "Seeing through transparent glass does not establish an open doorway. Use open only with evidence that the leaf is displaced/retracted or absent; use unknown if closed glass and empty space cannot be distinguished. "
                                                "Return objects with label in Portuguese and bbox [left,top,right,bottom] " +
                                                unit+". Do not infer metric distance or accessibility. "
                                                "Return an empty objects list when unsure. JSON schema: " +
                                                json.dumps(schema)}]}
            url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
            response = requests.post(f"{url}/api/chat", json=payload, timeout=(3, 20))
            response.raise_for_status()
            output = {**response.json(), 'provider': 'ollama'}
            observations = Observations.model_validate_json(output["message"]["content"])
        proposals=[o.model_dump() for o in observations.objects]
        door_proposals=[o.model_dump() for o in observations.doors]
        guard=state.get('capture',{}).get('handle_mission')
        target_id=guard['door_id'] if guard else state.get('capture',{}).get('handle_target_id')
        if use_advisor and target_id:
            self._check_generation(state)
            from backend.agent.door_detail import inspect_door_region,support_door_regions
            with self.lock:
                regions=self.closed_doors.region_candidates(state['packet'],state['capture'],dict(self.slam_poses),
                    expected_door_id=target_id,
                    localized=self.persistence_status.get('localization')!='awaiting_slam_relocalization')
            if regions and door_proposals:
                door_proposals=support_door_regions(door_proposals,regions[0])
            elif regions:
                door_proposals,record=inspect_door_region(rgb,regions[0],lambda image:inspect_image(image,
                    task='door_region',context_image_base64=base64.b64encode(encoded).decode()))
                self._check_generation(state)
                output['target_region_detail']=record
                answer=record.get('classification',{})
                if answer.get('candidate')=='other' or (answer.get('candidate')=='door' and answer.get('state')=='open'):
                    state['handle_rejection']={'door_id':target_id,'stamp_s':stamp,
                        'reason':'current_visual_region_not_a_door' if answer.get('candidate')=='other' else 'current_visual_region_open'}
        if (use_advisor and
                state.get('capture',{}).get('inspection_kind')=='requested_door_handle'):
            from backend.agent.door_detail import refine_handles,augment_door_proposals
            with self.lock:
                priors=self.closed_doors.reprojection_candidates(state['packet'],state['capture'],dict(self.slam_poses))
            door_proposals=augment_door_proposals(door_proposals,priors)
            door_proposals,details=refine_handles(rgb,door_proposals,lambda image:inspect_image(image,task='door_handle',
                context_image_base64=base64.b64encode(encoded).decode()),
                depth=depth,k=k,transform=transform)
            output['door_details']=details
        if qwen:
            for proposal in proposals:
                proposal["bbox"]=[v/1000 for v in proposal["bbox"]]
            for proposal in door_proposals:
                proposal['bbox']=[v/1000 for v in proposal['bbox']]
                if proposal.get('handle_bbox'):proposal['handle_bbox']=[v/1000 for v in proposal['handle_bbox']]
        state.update(observations=observations,proposals=proposals,door_proposals=door_proposals,
                     encoded=encoded,output=output,object_proposal_count=len(proposals))
        return state

    def _perception_store(self,state):
        self._check_generation(state)
        rgb,depth,k,transform,stamp,_=state['packet']
        model=state['model'];capture=state['capture'];memory=state['memory'];target_map=state['target_map']
        observations=state['observations'];proposals=state['proposals'];door_proposals=state['door_proposals'];encoded=state['encoded']
        with self.lock:anchor_poses=dict(self.slam_poses)
        with memory.lock:
            active_portals = [dict(p) for p in getattr(memory, 'portals', ())]
            partition = getattr(memory, 'partition', None)
            partition_meta = getattr(memory, 'partition_meta', None)
            partition_ids = dict(getattr(memory, 'partition_ids', {}))
        objects = target_map.add_proposals(
            proposals, depth, k, transform, model, self.fixed_frame, stamp,
            capture=capture, rgb=rgb, anchor_poses=anchor_poses, portals=active_portals,
        )
        safe_proposals = [_json_safe_proposal(p) for p in proposals]
        state['proposals'] = safe_proposals
        image_b64=base64.b64encode(encoded).decode()
        frame=memory.complete_frame(state['keyframe_id'],{'room_type':observations.room_type,
                'description':observations.description,'visible_labels':[p['label'] for p in safe_proposals],
                'proposals':safe_proposals,'analysis_status':state.get('analysis_status','done'),
                'detector_evidence':[{'label':p['label'],'score':p.get('score'),'source':p['source']} for p in safe_proposals]},objects,model)
        with self.lock:
            self._check_generation(state)
            if state.get('handle_rejection'):
                rejection=state['handle_rejection']
                self.closed_doors.reject_handle(rejection['door_id'],stamp_s=rejection['stamp_s'],reason=rejection['reason'])
            self.closed_doors.add(door_proposals,state['packet'],capture,frame['id'],dict(self.slam_poses),
                expected_door_id=capture['handle_mission']['door_id'] if capture.get('handle_mission') else capture.get('handle_target_id'))
        measured=[]  # Doors are registered by the independent CV + RGB-D worker.
        with memory.lock:
            saved=next(f for f in memory.keyframes if f['id']==frame['id'])
            saved['door_proposals']=door_proposals;saved['doors_measured']=len(measured)
            if state.get('output',{}).get('target_region_detail'):
                saved['target_region_detail']=state['output']['target_region_detail']
            if state.get('output',{}).get('door_details'):
                saved['door_details']=state['output']['door_details']
            if 'object_refinement' in state:
                saved['object_refinement'] = state['object_refinement']
            saved['visual_answer']=observations.model_dump()
            memory.persist()
        can_associate_partition = (
            partition is not None
            and isinstance(partition_meta, dict)
            and partition_meta.get('frame_id') == capture.get('frame_id')
        )
        if can_associate_partition:
            from nara_place_geometry import object_place_label
        with target_map.lock:
            for obj in target_map.objects:
                if obj['id'] in frame['object_ids']:
                    obj['evidence_keyframe_id']=frame['id']
                    # Visible objects may be beyond a doorway, in another room.
                    if can_associate_partition:
                        lbl = object_place_label(partition, partition_meta, (obj['x'], obj['y']), frame.get('pose'))
                        reg = partition_ids.get(lbl)
                        if reg:
                            obj['region_id'] = reg
                            obj['place_association'] = 'nearby_observed_floor'
                        else:
                            obj.setdefault('place_association', 'unknown')
                    else:
                        obj.setdefault('place_association','unknown')
                    if capture.get('slam_anchor') and 'slam_anchor' not in obj:
                        obj['slam_anchor']=capture['slam_anchor'];obj['anchor_position']={key:obj[key] for key in ('x','y')}
                    if frame['independent_view']:
                        evidence=obj.setdefault('independent_evidence_ids',[])
                        evidence.append(frame['id']);obj['independent_evidence_ids']=evidence[-20:]
                        if len(evidence)>=2 and obj['semantic_status'] in {'vlm_proposal','detector_proposal'}:obj['semantic_status']='multi_view_supported'
        state.update(frame=frame,objects=objects,image_b64=image_b64,region_id=frame['region_id'],keyframe_id=frame['id'])
        return state

    def _perception_evidence(self,state):
        self._check_generation(state)
        region_id = state['frame']['region_id']
        with state['memory'].lock:
            reg = next((r for r in state['memory'].regions if r['id'] == region_id), None)
            needs_initial = (
                reg is None
                or not reg.get('summary_evidence_sufficient')
                or reg.get('classification_source') == 'object_cooccurrence'
            )
        request=state['memory'].summary_input(region_id, minimum_new_views=1 if needs_initial else 3)
        state.update(summary_request=request,evidence_sufficient=bool(request))
        return state

    def _perception_summary(self,state):
        self._check_generation(state)
        request=state['summary_request']
        scheduled=self._schedule_summary(request,state['memory'],state['generation'])
        state['summary_scheduled']=bool(scheduled)
        return state

    def _schedule_summary(self,request,memory,generation):
        if os.getenv('NARA_AI_ENABLED','0') != '1':return False
        if self._chat_recently_active():return False
        if self._direct_motion_active():return False
        nav = getattr(getattr(self, 'node', None), 'navigation', None)
        if nav is not None and getattr(nav, 'active', False):
            return False
        with self.lock:
            if generation!=self.generation or self.suspended or time.monotonic()<self.vlm_retry_after:return False
            if self._door_inspection_active_or_pending():
                return False
            lease = getattr(self, 'handle_observation', None)
            if (lease and self._handle_mission_valid(lease)) or self._handle_session_guard_active():
                return False
            if self.summary_future is not None and not self.summary_future.done():return False
            self.summary_future=self.summary_worker.submit(self._summarize,request,memory,generation)
            return True

    @staticmethod
    def _evaluate_frontal_rgbd_aperture(portal_geom, packet, region=None):
        """Measure close-frontal viewing geometry and unobstructed RGB-D rays on one frozen capture."""
        from nara_aperture import inspect_aperture
        from nara_detection_preview import portal_jambs_match_depth
        from nara_door_vision import surface_in_measured_passage
        from nara_safety import FOOTPRINT, SAFETY_MARGIN

        rgb, depth, k, transform, _, received = packet
        result = {
            'has_geometry': False,
            'frontal_ready': False,
            'camera_range_m': None,
            'standoff_m': None,
            'incidence_deg': None,
            'projected_width_px': None,
            'jambs_matched': False,
            'blocking_surface_detected': False,
            'blocked_surface': None,
            'rgbd_aperture_clear': False,
            'clear_ratio': 0.0,
            'clear_width_m': 0.0,
            'intervals_m': [],
            'surface_columns': None,
        }
        if not isinstance(portal_geom, dict):
            return result
        try:
            px = float(portal_geom['x'])
            py = float(portal_geom['y'])
            pyaw = float(portal_geom['yaw'])
            tf = np.asarray(transform, dtype=float)
            if tf.shape != (4, 4) or not np.isfinite([px, py, pyaw, *tf.ravel()]).all():
                return result
        except (KeyError, TypeError, ValueError):
            return result

        result['has_geometry'] = True
        centre = np.array([px, py], dtype=float)
        normal = np.array([math.cos(pyaw), math.sin(pyaw)], dtype=float)
        tangent = np.array([-normal[1], normal[0]], dtype=float)
        cam_xy = tf[:2, 3]
        vec = centre - cam_xy
        camera_range_m = float(math.hypot(vec[0], vec[1]))
        side = float(vec @ normal)
        standoff_m = abs(side)
        lateral = abs(float(vec @ tangent))
        incidence_deg = float(math.degrees(math.atan2(lateral, max(standoff_m, 1e-6))))
        through = (math.copysign(1.0, side) if abs(side) > 1e-6 else 1.0) * normal
        cam_fwd = tf[:2, 2]
        facing_portal = float(cam_fwd @ through) > 0.15

        bbox = (region or {}).get('bbox') or portal_geom.get('bbox')
        img_w = int(rgb.shape[1]) if hasattr(rgb, 'shape') and len(rgb.shape) >= 2 else 640
        projected_width_px = None
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox):
            projected_width_px = float((bbox[2] - bbox[0]) * img_w)

        min_px = min(64.0, 0.25 * img_w)
        max_inc = 48.0 if camera_range_m <= 1.95 else 35.0
        frontal_ready = (
            facing_portal
            and 0.55 <= standoff_m <= 2.65
            and camera_range_m <= 2.85
            and incidence_deg <= max_inc
            and (projected_width_px is None or projected_width_px >= min_px)
        )
        result.update(
            frontal_ready=bool(frontal_ready),
            camera_range_m=round(camera_range_m, 3),
            standoff_m=round(standoff_m, 3),
            incidence_deg=round(incidence_deg, 2),
            projected_width_px=round(projected_width_px, 1) if projected_width_px is not None else None,
        )

        width_m = portal_geom.get('width_m')
        if not (isinstance(width_m, (int, float)) and not isinstance(width_m, bool) and math.isfinite(width_m)):
            return result

        check_frame = dict(portal_geom)
        if bbox is not None and 'bbox' not in check_frame:
            check_frame['bbox'] = list(bbox)
        blocked = None
        if check_frame.get('frame_outline_3d') is not None and check_frame.get('bbox') is not None:
            blocked = surface_in_measured_passage(depth, k, tf, check_frame)

        sample = inspect_aperture(check_frame, depth, k, tf)
        jambs_matched = portal_jambs_match_depth(check_frame, packet, received, allow_inner=True)
        if (
            not jambs_matched
            and frontal_ready
            and blocked is None
            and isinstance(region, dict)
            and region.get('frame_outline_3d') is not None
            and region is not portal_geom
            and portal_jambs_match_depth(region, packet, received, allow_inner=True)
        ):
            reg_check = dict(region)
            if bbox is not None and 'bbox' not in reg_check:
                reg_check['bbox'] = list(bbox)
            reg_blocked = (
                surface_in_measured_passage(depth, k, tf, reg_check)
                if reg_check.get('bbox') is not None else None
            )
            if reg_blocked is not None:
                blocked = reg_blocked
            else:
                jambs_matched = True
                reg_sample = inspect_aperture(reg_check, depth, k, tf)
                if isinstance(reg_sample, dict) and (
                    sample is None
                    or float(reg_sample.get('width_m', 0.0)) > float(sample.get('width_m', 0.0))
                ):
                    sample = reg_sample
        if not jambs_matched and frontal_ready and blocked is None:
            # A portal initially triangulated from 5-8 m oblique corridor range can
            # carry 10-25 cm wall-reveal parallax relative to the tight +/-8 cm
            # frontal depth gate. Re-verify directly against current-packet live
            # depth-measured jambs (same real RGB-D frame, never weakening glass/leaf checks).
            try:
                from nara_door_vision import detect_doors as _detect_live_doors
                from nara_place_geometry import matching_portals as _match_portals, same_outer_jambs as _same_outer
                frame_id = check_frame.get('frame_id')
                live_doors = _detect_live_doors(rgb, depth, k, tf)
                for live in live_doors:
                    live_with_frame = {**live, 'frame_id': frame_id} if frame_id else dict(live)
                    matches = (
                        (frame_id and bool(_match_portals(live_with_frame, [check_frame], frame_id)))
                        or _same_outer(live_with_frame, check_frame)
                    )
                    if not matches:
                        continue
                    live_blocked = surface_in_measured_passage(depth, k, tf, live_with_frame)
                    if live.get('blocking_surface_measured') or live_blocked is not None:
                        blocked = live_blocked or {'state': 'unknown', 'source': 'live_frontal_blocking'}
                        jambs_matched = False
                        break
                    if portal_jambs_match_depth(live_with_frame, packet, received, allow_inner=True):
                        jambs_matched = True
                        live_sample = inspect_aperture(live_with_frame, depth, k, tf)
                        if isinstance(live_sample, dict) and (
                            sample is None
                            or float(live_sample.get('width_m', 0.0)) > float(sample.get('width_m', 0.0))
                        ):
                            sample = live_sample
                        break
            except Exception:
                pass

        sampled = max(1, int(sample.get('sampled_columns', 1))) if isinstance(sample, dict) else 1
        surface_columns = int(sample['surface_columns']) if isinstance(sample, dict) else None
        # inspect_aperture samples from -width/2 to +width/2 inclusive, so the
        # outermost jamb edge columns legitimately return 'surface' on open doors.
        blocking_detected = (
            blocked is not None
            or (surface_columns is not None and surface_columns > max(4, int(0.25 * sampled)))
        )
        clear_ratio = 0.0
        clear_width_m = 0.0
        intervals_m = []
        if isinstance(sample, dict):
            free_cols = int(sample.get('column_reasons', {}).get('free', 0))
            clear_ratio = round(free_cols / sampled, 4)
            clear_width_m = round(float(sample.get('width_m', 0.0)), 3)
            intervals_m = list(sample.get('intervals_m') or [])

        min_passable_m = (FOOTPRINT[3] - FOOTPRINT[2]) + 2.0 * (SAFETY_MARGIN + 0.02)
        rgbd_aperture_clear = bool(
            not blocking_detected
            and sample is not None
            and bool(intervals_m)
            and clear_width_m >= min_passable_m
            and clear_ratio >= 0.55
            and (surface_columns is None or surface_columns <= max(4, int(0.15 * sampled)))
        )
        result.update(
            jambs_matched=bool(jambs_matched),
            blocking_surface_detected=bool(blocking_detected),
            blocked_surface=blocked,
            rgbd_aperture_clear=rgbd_aperture_clear,
            clear_ratio=clear_ratio,
            clear_width_m=clear_width_m,
            intervals_m=intervals_m,
            surface_columns=surface_columns,
        )
        return result

    def _persist_focused_door_verdict(self, state):
        """Fuse focused frontal VLM + real RGB-D aperture on the SAME capture and persist evidence.

        Open confirmation requires BOTH unobstructed close-frontal RGB-D rays (zero
        blocking surfaces + corroborated jambs) AND VLM open-passage confirmation
        (zero glass/leaf/handle cues). Any glass/closed/handle report or RGB-D
        blocking surface persists a fail-closed closed_hypothesis / glass_hypothesis
        and immediately revokes any prior open evidence.
        """
        import copy
        from nara_place_geometry import canonical_portal_cluster, dominant_reopened_portal, matching_portals, same_outer_jambs

        capture = state.get('capture') or {}
        region = capture.get('jamb_target_region')
        is_focused = bool(
            region is not None
            or capture.get('inspection_kind') == 'requested_door'
            or capture.get('door_inspection_id')
        )
        if not is_focused:
            return None
        packet = state.get('packet')
        if packet is None:
            return None
        stamp = float(packet[4])
        received = float(packet[-1])
        now = time.monotonic()

        target_id = None
        resolved_id = None
        if isinstance(region, dict):
            target_id = region.get('prior_observation_id')
            resolved_id = region.get('resolved_target_id') or region.get('portal_id') or target_id
        if not resolved_id:
            insp = getattr(self, 'door_inspections', {}).get(capture.get('door_inspection_id'))
            if isinstance(insp, dict):
                target_id = target_id or insp.get('target_id')
                resolved_id = insp.get('resolved_target_id') or target_id

        memory = state.get('memory')
        portal_ref = None
        portal_geom = None
        if memory is not None and hasattr(memory, 'portals'):
            mem_lock = getattr(memory, 'lock', None)
            if mem_lock is not None:
                mem_lock.acquire()
            try:
                portals = list(memory.portals)
                frame_id = capture.get('frame_id')
                for cand_id in (resolved_id, target_id):
                    if cand_id:
                        portal_ref = next(
                            (p for p in portals if p.get('id') == cand_id and p.get('frame_id') == frame_id),
                            None,
                        )
                        if portal_ref is not None:
                            break
                if portal_ref is None and isinstance(region, dict) and all(k in region for k in ('x', 'y')):
                    nearby = matching_portals(region, portals, frame_id)
                    if len(nearby) == 1:
                        portal_ref = nearby[0]
                    elif len(nearby) > 1:
                        portal_ref = canonical_portal_cluster(region, nearby) or dominant_reopened_portal(region, nearby)
                    if portal_ref is None and region.get('frame_outline_3d') is not None:
                        same = [p for p in portals if p.get('frame_id') == frame_id and same_outer_jambs(region, p)]
                        if len(same) == 1:
                            portal_ref = same[0]
                        elif len(same) > 1:
                            portal_ref = canonical_portal_cluster(region, same) or dominant_reopened_portal(region, same)
                if portal_ref is not None:
                    portal_geom = copy.deepcopy(portal_ref)
                    resolved_id = portal_ref['id']
            finally:
                if mem_lock is not None:
                    mem_lock.release()

        if portal_geom is None and isinstance(region, dict):
            portal_geom = dict(region)

        rgbd = self._evaluate_frontal_rgbd_aperture(portal_geom, packet, region)

        output = state.get('output') or {}
        detail = output.get('target_region_detail') if isinstance(output, dict) else None
        classification = detail.get('classification', {}) if isinstance(detail, dict) else {}
        door_proposals = state.get('door_proposals') or []
        vision_failed = (
            state.get('analysis_status') in {'detector_only', 'partial'}
            or bool(isinstance(detail, dict) and (detail.get('error') or detail.get('rejected')))
        )

        candidate = classification.get('candidate')
        vlm_state = classification.get('leaf_state') or classification.get('state')
        vlm_kind = classification.get('kind', 'unknown')
        vlm_passage = classification.get('passage_class')
        vlm_barrier = classification.get('barrier_type')
        vlm_glass_cues = classification.get('glass_cues_visible')
        vlm_floor_unbroken = classification.get('floor_continues_unbroken')
        vlm_interior_visible = classification.get('interior_clearly_visible')
        vlm_desc = str(classification.get('description') or getattr(state.get('observations'), 'description', '') or '')
        desc_low = vlm_desc.casefold()
        has_handle = bool(
            classification.get('handle_bbox') is not None
            or any(
                isinstance(p, dict) and (p.get('handle_bbox') is not None or p.get('handle_evaluation') == 'pull_handle')
                for p in door_proposals
            )
        )
        glass_tokens = ('vidro', 'glass', 'envidraç', 'envidrac', 'reflexo', 'transparente', 'vidraça')
        negated_glass = any(
            neg in desc_low for neg in ('sem vidro', 'nenhum vidro', 'no glass', 'without glass', 'ausência de vidro')
        )
        vlm_reports_glass = bool(
            vlm_kind == 'glass_sliding'
            or vlm_passage == 'closed_glass'
            or vlm_barrier == 'glass_or_transparent'
            or vlm_glass_cues is True
            or (vlm_state != 'open' and not negated_glass and any(tok in desc_low for tok in glass_tokens))
        )
        vlm_reports_closed = bool(
            candidate == 'door'
            and (
                vlm_state == 'closed'
                or vlm_passage == 'closed_solid'
                or has_handle
                or vlm_barrier in {'solid_door', 'partial_obstruction'}
            )
        )
        vlm_confirms_open = bool(
            not vision_failed
            and candidate == 'door'
            and vlm_state == 'open'
            and not vlm_reports_glass
            and not vlm_reports_closed
            and vlm_passage in {None, 'open_passage'}
            and vlm_barrier in {None, 'none_open_passage'}
            and vlm_glass_cues is not True
            and vlm_floor_unbroken is not False
            and vlm_interior_visible is not False
            and not has_handle
        )

        pose_dict = {
            'x': round(float(capture.get('x', 0.0)), 4),
            'y': round(float(capture.get('y', 0.0)), 4),
            'yaw': round(float(capture.get('yaw', 0.0)), 4),
        }
        map_id = capture.get('map_id') or self._current_map_id()
        keyframe_id = (state.get('frame') or {}).get('id')
        vlm_provider = output.get('provider') if isinstance(output, dict) else None
        if not vlm_provider:
            model_name = str(state.get('model') or '')
            vlm_provider = model_name.split(':', 1)[0] if ':' in model_name else os.getenv('NARA_VLM_PROVIDER', 'ollama')

        base_evidence = {
            'source': 'frontal_rgbd_vlm',
            'stamp_s': stamp,
            'received_at': now,
            'packet_received_at': received,
            'recorded_monotonic': now,
            'pose': pose_dict,
            'camera_range_m': rgbd['camera_range_m'],
            'distance_m': rgbd['camera_range_m'],
            'standoff_m': rgbd['standoff_m'],
            'incidence_deg': rgbd['incidence_deg'],
            'clear_ratio': rgbd['clear_ratio'],
            'clear_width_m': rgbd['clear_width_m'],
            'intervals_m': rgbd['intervals_m'],
            'frontal_ready': rgbd['frontal_ready'],
            'jambs_matched': rgbd['jambs_matched'],
            'blocking_surface_measured': rgbd['blocking_surface_detected'],
            'frame_id': capture.get('frame_id'),
            'map_id': map_id,
            'generation': state.get('generation', getattr(self, 'generation', 0)),
            'keyframe_id': keyframe_id,
            'vlm_provider': vlm_provider,
            'vlm_model': state.get('model'),
            'description': vlm_desc[:350],
            'door_id': resolved_id or target_id,
            'portal_id': resolved_id or target_id,
            'target_id': target_id or resolved_id,
            'candidate': candidate or 'uncertain',
            'kind': vlm_kind or 'unknown',
            'floor_continues_unbroken': vlm_floor_unbroken,
            'glass_cues_visible': vlm_glass_cues,
            'interior_clearly_visible': vlm_interior_visible,
            'handle_bbox': classification.get('handle_bbox'),
        }
        if isinstance(portal_geom, dict):
            for coord in ('x', 'y', 'yaw'):
                if isinstance(portal_geom.get(coord), (int, float)) and math.isfinite(portal_geom[coord]):
                    base_evidence[coord] = float(portal_geom[coord])

        if rgbd['blocking_surface_detected'] or vlm_reports_glass or vlm_reports_closed:
            hypothesis = 'glass_hypothesis' if vlm_reports_glass else 'closed_hypothesis'
            leaf_val = 'closed' if (vlm_reports_closed or rgbd['blocking_surface_detected']) else 'unknown'
            verdict = {
                **base_evidence,
                'leaf_state': leaf_val,
                'state': leaf_val,
                'visual_state': leaf_val,
                'passage_class': 'closed_glass' if vlm_reports_glass else 'closed_solid',
                'status': 'closed_or_glass',
                'hypothesis': hypothesis,
                'glass_hypothesis': bool(vlm_reports_glass),
                'closed_hypothesis': bool(vlm_reports_closed or rgbd['blocking_surface_detected']),
                'glass_barrier_detected': bool(vlm_reports_glass),
                'solid_barrier_detected': bool(vlm_reports_closed or rgbd['blocking_surface_detected']),
                'open_visual_confirmed': False,
            }
        elif (
            vlm_confirms_open
            and rgbd['frontal_ready']
            and rgbd['rgbd_aperture_clear']
            and rgbd['jambs_matched']
            and not rgbd['blocking_surface_detected']
        ):
            verdict = {
                **base_evidence,
                'leaf_state': 'open',
                'state': 'open',
                'visual_state': 'open',
                'passage_class': 'open_passage',
                'status': 'open_confirmed',
                'hypothesis': None,
                'glass_hypothesis': False,
                'closed_hypothesis': False,
                'glass_barrier_detected': False,
                'solid_barrier_detected': False,
                'open_visual_confirmed': True,
                'portal_confirmed': bool(portal_ref is not None and portal_ref.get('tracking_status') == 'confirmed'),
            }
        elif not rgbd['frontal_ready']:
            verdict = {
                **base_evidence,
                'leaf_state': 'unknown',
                'state': 'unknown',
                'visual_state': 'unknown',
                'passage_class': 'uncertain',
                'status': 'needs_approach',
                'hypothesis': None,
                'glass_hypothesis': False,
                'closed_hypothesis': False,
                'glass_barrier_detected': False,
                'solid_barrier_detected': False,
                'open_visual_confirmed': False,
                'vlm_leaf_state': vlm_state,
            }
        else:
            verdict = {
                **base_evidence,
                'leaf_state': 'unknown',
                'state': 'unknown',
                'visual_state': 'unknown',
                'passage_class': 'uncertain',
                'status': 'uncertain',
                'hypothesis': None,
                'glass_hypothesis': False,
                'closed_hypothesis': False,
                'glass_barrier_detected': False,
                'solid_barrier_detected': False,
                'open_visual_confirmed': False,
                'vlm_leaf_state': vlm_state,
            }

        door_keys = [k for k in dict.fromkeys((resolved_id, target_id)) if isinstance(k, str) and k]
        with self.lock:
            self._record_opening_evidence(door_keys, verdict)
            poses = dict(getattr(self, 'slam_poses', {}))
            closed_store = getattr(self, 'closed_doors', None)

        # Persist onto matching VisitMemory portal record (or revoke stale open evidence).
        if portal_ref is not None and memory is not None:
            mem_lock = getattr(memory, 'lock', None)
            if mem_lock is not None:
                mem_lock.acquire()
            try:
                stored_portal = next((p for p in memory.portals if p.get('id') == portal_ref['id']), None)
                if stored_portal is not None:
                    if verdict['status'] == 'open_confirmed':
                        stored_portal['opening_evidence'] = copy.deepcopy(verdict)
                        stored_portal.pop('closed_hypothesis', None)
                        stored_portal.pop('glass_hypothesis', None)
                        stored_portal.pop('blocking_surface_measured', None)
                    elif verdict['status'] == 'closed_or_glass':
                        stored_portal['opening_evidence'] = copy.deepcopy(verdict)
                        stored_portal['closed_hypothesis'] = bool(verdict['closed_hypothesis'])
                        stored_portal['glass_hypothesis'] = bool(verdict['glass_hypothesis'])
                    else:
                        if (stored_portal.get('opening_evidence') or {}).get('leaf_state') == 'open':
                            stored_portal.pop('opening_evidence', None)
            finally:
                if mem_lock is not None:
                    mem_lock.release()

        # Persist closed_hypothesis / glass_hypothesis onto ClosedDoorObservations (fail-closed!).
        if closed_store is not None:
            if verdict['status'] == 'closed_or_glass':
                if hasattr(closed_store, 'set_opening_evidence'):
                    for key_id in door_keys:
                        closed_store.set_opening_evidence(key_id, None)
                added_surface = False
                if rgbd.get('blocked_surface') is not None and hasattr(closed_store, 'add'):
                    blocked_prop = {
                        **rgbd['blocked_surface'],
                        'state': 'glass_hypothesis' if verdict['glass_hypothesis'] else 'closed',
                        'kind': 'glass_sliding' if verdict['glass_hypothesis'] else (vlm_kind or 'unknown'),
                        'glass_hypothesis': bool(verdict['glass_hypothesis']),
                        'observed_portal_id': resolved_id or target_id,
                    }
                    before_snap = closed_store.snapshot(poses) if hasattr(closed_store, 'snapshot') else []
                    closed_store.add([blocked_prop], packet, capture, keyframe_id, poses)
                    after_snap = closed_store.snapshot(poses) if hasattr(closed_store, 'snapshot') else []
                    added_surface = len(after_snap) > len(before_snap) or any(
                        d.get('observed_portal_id') in door_keys and d.get('stamp_s') == stamp for d in after_snap
                    )
                elif door_proposals and hasattr(closed_store, 'add'):
                    tagged = [
                        {
                            **p,
                            'state': 'glass_hypothesis' if (verdict['glass_hypothesis'] and p.get('state') != 'closed') else p.get('state', 'closed'),
                            'glass_hypothesis': bool(verdict['glass_hypothesis']),
                            'observed_portal_id': resolved_id or target_id,
                        }
                        for p in door_proposals
                        if isinstance(p, dict) and p.get('state') in {'closed', 'unknown', 'glass_hypothesis'}
                    ]
                    if tagged:
                        closed_store.add(tagged, packet, capture, keyframe_id, poses)
                        after_snap = closed_store.snapshot(poses) if hasattr(closed_store, 'snapshot') else []
                        added_surface = any(
                            d.get('observed_portal_id') in door_keys and d.get('stamp_s') == stamp for d in after_snap
                        )
                if not added_surface and portal_geom is not None and hasattr(closed_store, 'record_transparent_hypothesis'):
                    closed_store.record_transparent_hypothesis(
                        resolved_id or target_id,
                        state=verdict['hypothesis'] or 'closed_hypothesis',
                        packet=packet,
                        capture=capture,
                        keyframe_id=keyframe_id,
                        geometry=portal_geom,
                        kind='glass_sliding' if verdict['glass_hypothesis'] else (vlm_kind or 'unknown'),
                        bbox=(region or {}).get('bbox'),
                        support_polygon=(region or {}).get('support_polygon'),
                        description=vlm_desc,
                        poses=poses,
                    )
            elif verdict['status'] == 'open_confirmed' and hasattr(closed_store, 'set_opening_evidence'):
                for key_id in door_keys:
                    closed_store.set_opening_evidence(key_id, verdict)

        state['opening_verdict'] = verdict
        return verdict

    def _invalidate_opening_evidence_for_blocking(
        self, doors, blocked_frames, packet, capture, memory=None, *, expected_generation=None
    ):
        """Immediately revoke any open opening_evidence whenever RGB-D measures a blocking surface."""
        from nara_door_vision import surface_blocks_passage
        from nara_closed_doors import surface_support

        if expected_generation is not None:
            with self.lock:
                if getattr(self, 'suspended', False) or getattr(self, 'generation', None) != expected_generation:
                    return

        blocked_door_ids = {
            d['id'] for d in doors
            if isinstance(d, dict) and d.get('blocking_surface_measured') and d.get('id')
        }
        blocked_planes = []
        if blocked_frames and packet is not None:
            _, depth, k, transform, _, _ = packet
            for item in blocked_frames:
                if not isinstance(item, dict) or not item.get('bbox'):
                    continue
                plane = surface_support(depth, k, transform, item['bbox'], support_polygon=item.get('support_polygon'))
                if plane is not None:
                    blocked_planes.append(plane)

        if not blocked_door_ids and not blocked_planes:
            return

        now = time.monotonic()
        stamp = float(packet[4]) if packet is not None else 0.0
        revoked_ids = set(blocked_door_ids)
        mem = memory or getattr(self, 'memory', None)
        if mem is not None and hasattr(mem, 'portals'):
            mem_lock = getattr(mem, 'lock', None)
            if mem_lock is not None:
                mem_lock.acquire()
            try:
                for portal in mem.portals:
                    if portal.get('frame_id') != capture.get('frame_id'):
                        continue
                    hit = portal.get('id') in blocked_door_ids or any(
                        surface_blocks_passage(plane, portal) for plane in blocked_planes
                    )
                    if hit:
                        revoked_ids.add(portal['id'])
                        portal.pop('opening_evidence', None)
                        portal['closed_hypothesis'] = True
            finally:
                if mem_lock is not None:
                    mem_lock.release()

        with self.lock:
            if getattr(self, 'suspended', False) or (
                expected_generation is not None and getattr(self, 'generation', None) != expected_generation
            ):
                return
            store = getattr(self, 'door_opening_evidence', None)
            if isinstance(store, dict):
                for door_id in revoked_ids:
                    prior = store.get(door_id)
                    store[door_id] = {
                        'source': 'rgbd_blocking_surface',
                        'leaf_state': 'closed',
                        'state': 'closed',
                        'visual_state': 'closed',
                        'passage_class': 'closed_solid',
                        'status': 'closed_or_glass',
                        'hypothesis': 'closed_hypothesis',
                        'closed_hypothesis': True,
                        'glass_hypothesis': bool((prior or {}).get('glass_hypothesis', False)),
                        'solid_barrier_detected': True,
                        'glass_barrier_detected': bool((prior or {}).get('glass_hypothesis', False)),
                        'open_visual_confirmed': False,
                        'blocking_surface_measured': True,
                        'stamp_s': stamp,
                        'received_at': now,
                        'recorded_monotonic': now,
                        'frame_id': capture.get('frame_id'),
                        'map_id': capture.get('map_id') or self._current_map_id(),
                        'generation': getattr(self, 'generation', 0),
                        'door_id': door_id,
                        'portal_id': door_id,
                        'target_id': door_id,
                    }
            closed_store = getattr(self, 'closed_doors', None)
            if closed_store is not None and hasattr(closed_store, 'set_opening_evidence'):
                for door_id in revoked_ids:
                    closed_store.set_opening_evidence(door_id, None)

    def _perception_finish(self,state):
        self._check_generation(state)
        verdict = self._persist_focused_door_verdict(state)
        geometry_worker = getattr(self, 'geometry_worker', None)
        if geometry_worker is not None:
            with self.lock:
                if getattr(self, 'geometry_future', None) is None or self.geometry_future.done():
                    self.geometry_future = geometry_worker.submit(
                        self.save, state['generation'], state['target_map'], state['memory'])
        else:
            self.save(state['generation'], state['target_map'], state['memory'])
        with self.lock:
            self._check_generation(state)
            safe_obs_proposals = [_json_safe_proposal(p) for p in state['proposals']]
            self.visual_observation={'stamp_s':state['packet'][4],'model':state['model'],
                'description':state['observations'].description,'received_monotonic':time.monotonic(),
                'image':state['image_b64'],'proposals':safe_obs_proposals,'keyframe_id':state['frame']['id'],
                'located_ids':[o['id'] for o in state['objects']],
                'capture_pose':dict(state['capture']),
                'note':'Identidade do lugar por travessia; classificação visual é uma hipótese.'}
            vision_failed=state.get('analysis_status') in {'detector_only','partial'}
            self.status.update(job='done',model=state['model'],latency_s=round(time.monotonic()-state['started'],3),
                               objects_added=len(state['objects']),detail=f"Captura salva; {len(state['objects'])} detecções localizadas em 3D"+
                               ('; VLM indisponível' if vision_failed else ''))
            if verdict is not None:
                insp_id = state['capture'].get('door_inspection_id')
                self._finish_door_inspection_record(
                    insp_id,
                    status='completed' if not vision_failed else 'failed',
                    verdict=verdict,
                    error='vlm_unavailable' if vision_failed else None,
                )
                self.status['door_inspection'] = {
                    'state': 'completed' if not vision_failed else 'failed',
                    'inspection_id': insp_id,
                    'door_id': verdict.get('door_id'),
                    'opening_status': verdict.get('status'),
                    'leaf_state': verdict.get('leaf_state'),
                    'hypothesis': verdict.get('hypothesis'),
                    'stamp_s': verdict.get('stamp_s'),
                    'camera_range_m': verdict.get('camera_range_m'),
                    'incidence_deg': verdict.get('incidence_deg'),
                    'clear_ratio': verdict.get('clear_ratio'),
                    'keyframe_id': state['frame']['id'],
                }
            if state['capture'].get('handle_mission'):
                guard = state['capture']['handle_mission']
                doors = self._closed_doors_snapshot(dict(self.slam_poses))
                door = next((d for d in doors if d['id'] == guard['door_id']), None)
                measured = (
                    door['handle']
                    if door and door.get('keyframe_id') == state['frame']['id'] and door.get('handle')
                    else None
                )
                metric_conflict = bool(
                    door is not None and door.get('handle_conflict_stamp_s') == state['packet'][4]
                )
                details = state.get('output', {}).get('door_details') or []
                first_detail = details[0] if details and isinstance(details[0], dict) else {}
                had_detail = bool(first_detail and not first_detail.get('error'))
                crop_sha = first_detail.get('image_sha256')
                camera_source = state['capture'].get('camera_source', 'front_rgbd')
                lease = getattr(self, 'handle_observation', None)
                if lease and lease['id'] == guard['id']:
                    lease['last_completed_at'] = time.monotonic()
                    lease['last_camera_source'] = camera_source
                    lease['last_had_detail'] = had_detail
                    if crop_sha:
                        lease['last_crop_sha256'] = crop_sha
                has_alternate_camera = (
                    camera_source != 'front_rgbd'
                    or hasattr(self, 'assistance_sync')
                    or bool(getattr(self, 'assistance_frames', None))
                    or getattr(self._prepare_assistance_capture, '__func__', None) is not MappingService._prepare_assistance_capture
                )
                result = 'observation_rejected' if vision_failed else 'observation_completed'
                retry_skipped = None
                if (guard.get('stage') == 'viewpoint' and measured is None and not vision_failed
                        and not state.get('handle_rejection') and self.handle_observation['requests'] < 2):
                    if metric_conflict:
                        retry_skipped = 'metric_conflict'
                    elif had_detail and not has_alternate_camera:
                        retry_skipped = 'no_alternate_camera'
                    else:
                        result = 'awaiting_retry'
                telemetry = self._handle_freshness_telemetry(guard['door_id'], doors)
                if metric_conflict:
                    telemetry['handle_conflict'] = True
                if telemetry['active_views'] >= 3 or state.get('handle_rejection'):
                    self.handle_session_until = 0.0
                    self.handle_session_door_id = None
                elif not vision_failed and result in {'observation_completed', 'awaiting_retry'}:
                    self.handle_session_until = time.monotonic() + 15.0
                    self.handle_session_generation = self.generation
                    self.handle_session_door_id = guard['door_id']
                update = {
                    'state': result,
                    'keyframe_id': state['frame']['id'],
                    'measured_handle': measured is not None,
                    **telemetry,
                }
                if retry_skipped is not None:
                    update['retry_skipped_reason'] = retry_skipped
                self.status['handle_observation'].update(update)
        return state

    def _infer(self,packet,model,capture,generation,target_map,memory):
        started=time.monotonic()
        try:
            self.perception_graph.invoke(dict(packet=packet,model=model,capture=capture,generation=generation,
                                             target_map=target_map,memory=memory,started=started))
        except Exception as exc:
            with self.lock:
                if generation==self.generation:
                    self.status.update(job='failed',latency_s=round(time.monotonic()-started,3),detail=f'Análise falhou: {str(exc)[:180]}')
                    if capture.get('handle_mission') and self.status.get('handle_observation'):
                        self.status['handle_observation'].update(state='observation_rejected')
                    if capture.get('door_inspection_id'):
                        self._finish_door_inspection_record(
                            capture['door_inspection_id'], status='failed', error=f'{type(exc).__name__}: {exc}'
                        )
                        if isinstance(self.status.get('door_inspection'), dict):
                            self.status['door_inspection'].update(state='failed', error=str(exc)[:160])
            if capture.get('handle_mission') and not self._handle_mission_valid(capture['handle_mission']):
                with memory.lock:
                    for frame in memory.keyframes:
                        if frame.get('stamp_s')==packet[4] and frame.get('analysis_status')=='pending':
                            frame.update(analysis_status='canceled',description='Captura preservada; missão de aproximação encerrada antes do resultado.')
                    memory.persist()
        finally:
            if capture.get('door_inspection_id'):
                with self.lock:
                    insp = getattr(self, 'door_inspections', {}).get(capture['door_inspection_id'])
                    if isinstance(insp, dict) and insp.get('done_event') is not None and not insp['done_event'].is_set():
                        self._finish_door_inspection_record(capture['door_inspection_id'], status='failed', error='incomplete')

    def _schedule_doors(self):
        with self.lock:
            if self.suspended or (self.door_future and not self.door_future.done()):
                return
            packet = self.packet
            if packet is None or packet[4] <= self.last_door_stamp or time.monotonic() - packet[-1] > 2:
                return
            fixed_frame = self.fixed_frame
            slam_poses = dict(self.slam_poses)
            memory = self.memory
            generation = self.generation
            base_frame = self._base_frame_id()
            stamp_ns = self._stamp_ns_for_packet(packet)
        try:
            tf = self.tf.lookup_transform(
                fixed_frame,
                base_frame,
                Time(nanoseconds=stamp_ns),
            )
            matrix = transform_matrix(tf)
            capture = {
                'x': float(matrix[0, 3]),
                'y': float(matrix[1, 3]),
                'yaw': float(np.arctan2(matrix[1, 0], matrix[0, 0])),
                'frame_id': fixed_frame,
                'stamp_s': packet[4],
            }
            if slam_poses:
                identifier, pose = min(
                    slam_poses.items(),
                    key=lambda pair: np.hypot(pair[1]['x'] - capture['x'], pair[1]['y'] - capture['y']),
                )
                if np.hypot(pose['x'] - capture['x'], pose['y'] - capture['y']) < 1:
                    capture['slam_anchor'] = {
                        'id': identifier,
                        'pose': dict(pose),
                        'capture_pose': {k: capture[k] for k in ('x', 'y', 'yaw')},
                    }
        except Exception:
            return
        # Bind the room before asynchronous detection; a later crossing
        # must not move this image into the room currently occupied.
        memory.reserve(capture)
        with self.lock:
            if (self.suspended or generation != self.generation or memory is not self.memory
                    or (self.door_future and not self.door_future.done())
                    or packet[4] <= self.last_door_stamp):
                return
            self.last_door_stamp = packet[4]
            self.door_future = self.door_worker.submit(self._detect_doors, packet, capture, memory, generation)

    def fuse_frame_perception_v2(self, visual_detections, doors, packet):
        """Optional Perception v2 geometric fusion + mask-aware grounding helper.

        Returns JSON-safe fused hypotheses (``authorizes_motion=False`` always).
        """
        from nara_open_vocab_perception import fuse_perception_hypotheses

        depth = packet[1] if packet is not None and len(packet) > 1 else None
        k = packet[2] if packet is not None and len(packet) > 2 else None
        transform = packet[3] if packet is not None and len(packet) > 3 else None
        fused = fuse_perception_hypotheses(
            visual_detections,
            doors,
            depth=depth,
            k=k,
            transform=transform,
        )
        # Strip non-JSON binary mask arrays before attaching to preview snapshots.
        clean_objects = []
        for obj in fused['objects']:
            clean = {key: val for key, val in obj.items() if key != 'mask'}
            if obj.get('mask') is not None:
                clean['has_mask'] = True
            clean_objects.append(clean)
        fused['objects'] = clean_objects
        return fused

    def _perception_v2_fusion_enabled(self) -> bool:
        raw = os.getenv('NARA_PERCEPTION_V2_FUSION', '').strip().lower()
        if raw in {'1', 'true', 'yes', 'on'}:
            return True
        if raw in {'0', 'false', 'no', 'off'}:
            return False
        det = getattr(self, 'object_detector', None)
        det_status = getattr(det, 'status', None)
        return isinstance(det_status, dict) and det_status.get('open_vocab') is True

    def _detect_doors(self,packet,capture,memory,generation):
        started=time.monotonic()
        mp_raw_jpeg = None
        mp_used = False
        cv_worker = getattr(self, '_cv_process_worker', None)
        try:
            from nara_detection_preview import (
                ObjectPreviewDetector,
                annotate,
                filter_doorframe_false_objects,
                project_measured_doors,
                proposal_has_valid_object_elevation,
                separate_partial_apertures,
            )
            from nara_object_grounding import mark_proposal_persistence

            worker_inflight = self._perception_worker_inflight()
            cached_cognitive = self._fresh_cognitive_objects(capture, started)
            last_obj_at = getattr(self, '_last_object_preview_at', 0.0)
            prev_preview = getattr(self, 'detection_preview', None)
            direct_motion_running = self._direct_motion_active()
            run_objects = (
                not worker_inflight
                and not direct_motion_running
                and cached_cognitive is None
                and (
                    prev_preview is None
                    or (started - last_obj_at) >= 2.0
                    or not isinstance(prev_preview.get('objects'), list)
                )
            )
            v2_enabled = self._perception_v2_fusion_enabled()
            use_mp_doors = (
                cv_worker is not None
                and type(self.door_detector) is DoorVisionDetector
                and getattr(self.door_detector, 'model', None) is None
            )
            preview_yolox = getattr(self.object_preview_detector, '_yolox', None)
            use_mp_objects = (
                use_mp_doors
                and run_objects
                and type(self.object_preview_detector) is ObjectPreviewDetector
                and preview_yolox is not None
            )
            mp_reply = None
            if use_mp_doors:
                if hasattr(cv_worker, 'is_busy') and cv_worker.is_busy():
                    return
                try:
                    mp_reply = cv_worker.detect_frame(
                        packet[0], packet[1], packet[2], packet[3], packet[4],
                        run_objects=use_mp_objects,
                        run_ramps=bool(run_objects and not direct_motion_running and not v2_enabled),
                        want_raw_jpeg=bool(use_mp_objects),
                        object_threshold=float(getattr(preview_yolox, 'threshold', 0.38)) if preview_yolox is not None else 0.38,
                        yolox_path=str(getattr(preview_yolox, 'path', '')) if preview_yolox is not None else None,
                        model_name=getattr(self.object_preview_detector, 'model_name', 'yolox_s_coco'),
                    )
                    mp_used = True
                except Exception as exc:
                    # Never fall back to running heavy OpenCV/ONNX/open_vocab in-process
                    # inside the gateway GIL when isolated multiprocessing is enabled.
                    with self.lock:
                        if generation == self.generation and not getattr(self, 'suspended', False):
                            self.status['door_detector'] = {
                                **(self.status.get('door_detector') if isinstance(self.status.get('door_detector'), dict) else {}),
                                'isolated_worker': True,
                                'worker_error': str(exc)[:160],
                                'worker_respawns': getattr(cv_worker, 'respawns', 0),
                            }
                    return

            if mp_reply is not None:
                doors = list(mp_reply['doors'])
                candidates = list(mp_reply['visual_candidates'])
                blocked_frames = tuple(mp_reply.get('blocked_frames', ()))
                mp_raw_jpeg = mp_reply.get('raw_jpeg')
            else:
                doors=self.door_detector.detect(*packet[:4])
                candidates=list(self.door_detector.visual_candidates)
                blocked_frames = getattr(self.door_detector, 'blocked_frames', ())

            with memory.lock:portals=[dict(portal) for portal in memory.portals]
            doors,partial_frames=separate_partial_apertures(doors,portals,packet,capture['frame_id'])
            with self.lock:
                if generation != self.generation or getattr(self, 'suspended', False):
                    return
                poses=dict(self.slam_poses);closed=self.closed_doors
                recent_frames = tuple(self.detection_frames)
                localized = self.persistence_status.get('localization') != 'awaiting_slam_relocalization'
            reprojected = project_measured_doors(recent_frames,packet,time.monotonic()) if isinstance(memory, VisitMemory) else []
            if localized and blocked_frames:
                closed.add(blocked_frames, packet, capture, None, poses, geometry_only=True)
            closed.track(packet,capture,poses)
            candidates.extend(closed.projected_preview(packet,capture,poses,localized=localized))
            doors_done=time.monotonic()
            if cached_cognitive is not None:
                objects = filter_doorframe_false_objects(cached_cognitive, doors, candidates, depth=packet[1])
            elif worker_inflight or direct_motion_running:
                objects = list(prev_preview.get('objects', [])) if isinstance(prev_preview, dict) else []
            elif mp_reply is not None and use_mp_objects and mp_reply.get('objects') is not None:
                objects = filter_doorframe_false_objects(list(mp_reply['objects']), doors, candidates, depth=packet[1])
                self.object_preview_detector.error = mp_reply.get('object_error')
                self._last_object_preview_at = time.monotonic()
            elif run_objects and not use_mp_doors:
                try:
                    raw_objs=[mark_proposal_persistence(d) for d in self.object_preview_detector.detect(packet[0])]
                    objects=[
                        d for d in raw_objs
                        if d.get('dynamic') is True or proposal_has_valid_object_elevation(d.get('bbox'), packet[1], packet[2], packet[3])
                    ]
                    objects = filter_doorframe_false_objects(objects, doors, candidates, depth=packet[1])
                except Exception as exc:
                    objects=[]
                    self.object_preview_detector.error=str(exc)[:160]
                self._last_object_preview_at = time.monotonic()
            else:
                objects = list(prev_preview.get('objects', []))
            objects_done=time.monotonic()
            perception_v2=None
            ramps=();handrails=()
            if v2_enabled:
                perception_v2=self.fuse_frame_perception_v2(objects,doors,packet)
                doors=perception_v2['doors']
                ramps=perception_v2['ramps']
                handrails=perception_v2['handrails']
            elif mp_reply is not None and run_objects and not direct_motion_running:
                ramps = tuple(mp_reply.get('ramps', ()))
                handrails = tuple(mp_reply.get('handrails', ()))
            elif run_objects and not direct_motion_running and not use_mp_doors:
                try:
                    from nara_open_vocab_perception import detect_handrails_rgbd, detect_ramp_plane_rgbd
                    ramp_hit = detect_ramp_plane_rgbd(packet[1], packet[2], packet[3])
                    if ramp_hit is not None:
                        ramps = (ramp_hit,)
                        handrails = tuple(detect_handrails_rgbd(packet[1], packet[2], packet[3]))
                except Exception:
                    ramps = ()
                    handrails = ()
        except Exception as exc:
            with self.lock:
                if generation == self.generation and not getattr(self, 'suspended', False):
                    self.status['door_detector']={'error':str(exc)[:160]}
            return
        with self.lock:
            if generation != self.generation or getattr(self, 'suspended', False):
                return
            frames_snapshot = list(self.detection_frames)
            map_ref = getattr(self, 'map', None)
        if doors:
            memory.register_doors(doors, capture, f"cv-{packet[4]:.3f}")
        if reprojected:
            # Keep only already identified jambs supported by both
            # strips in the current registered image. Raw preview can
            # still expire independently and carry no opening evidence.
            memory.corroborate_jambs(reprojected, capture)
        from nara_detection_preview import bind_door_ids, classify_door_opening_status
        with memory.lock:
            portals = list(memory.portals)
        bind_door_ids(doors, candidates, frames_snapshot, portals, capture['frame_id'])
        if localized and (blocked_frames or any(d.get('blocking_surface_measured') for d in doors)):
            self._invalidate_opening_evidence_for_blocking(
                doors, blocked_frames, packet, capture, memory=memory, expected_generation=generation
            )
        candidates.extend(partial_frames)
        # Attach live opening_status to the server-rendered JPEG preview so HUD
        # banners match /api/perception/doors (abertura confirmada / verificando / fechada ou vidro).
        now_tag = time.monotonic()
        with self.lock:
            inspecting_ids = self._active_door_inspection_ids() if hasattr(self, '_active_door_inspection_ids') else set()
            closed_ids = set()
            if hasattr(self, 'closed_doors') and hasattr(self.closed_doors, 'snapshot'):
                try:
                    for cd in self.closed_doors.snapshot(poses):
                        if cd.get('id'):
                            closed_ids.add(cd['id'])
                        if cd.get('observed_portal_id'):
                            closed_ids.add(cd['observed_portal_id'])
                except Exception:
                    pass
            ev_by_id = {}
            for item in (*doors, *candidates):
                did = item.get('id')
                if isinstance(did, str) and did and did not in ev_by_id and hasattr(self, 'get_opening_evidence'):
                    ev_by_id[did] = self.get_opening_evidence(item, now=now_tag)
        annotated_doors = [
            {
                **d,
                'opening_status': classify_door_opening_status(
                    d, packet=packet, now=now_tag,
                    opening_evidence=ev_by_id.get(d.get('id')),
                    inspecting_ids=inspecting_ids,
                    closed_door_ids=closed_ids,
                ),
            }
            for d in doors
        ]
        annotated_candidates = [
            {
                **c,
                'opening_status': classify_door_opening_status(
                    c, packet=packet, now=now_tag,
                    opening_evidence=ev_by_id.get(c.get('id')),
                    inspecting_ids=inspecting_ids,
                    closed_door_ids=closed_ids,
                ),
            }
            for c in candidates
        ]
        from nara_detection_preview import _deduplicate_frame_leaf_pairs
        preview_entries = _deduplicate_frame_leaf_pairs(
            [('doors', d) for d in annotated_doors] + [('door_candidates', c) for c in annotated_candidates],
            pose=(capture['x'], capture['y'], capture['yaw']),
        )
        draw_doors = [item for kind, item in preview_entries if kind == 'doors']
        draw_candidates = [item for kind, item in preview_entries if kind == 'door_candidates']
        preview = None
        if mp_used and cv_worker is not None:
            try:
                preview = cv_worker.annotate_cached(
                    packet[4], draw_doors, objects, draw_candidates, ramps=ramps, handrails=handrails
                )
            except Exception:
                preview = None
        if preview is None:
            preview = annotate(packet[0], draw_doors, objects, packet[4], draw_candidates, ramps=ramps, handrails=handrails)
        preview_done = time.monotonic()
        preview_entry = {
            'jpeg': preview,
            'stamp_s': packet[4],
            'received_at': packet[-1],
            'image_size': [packet[0].shape[1], packet[0].shape[0]],
            'capture_pose': [capture['x'], capture['y'], capture['yaw']],
            'doors': doors,
            'door_candidates': candidates,
            'objects': objects,
            'object_detector_enabled': (
                self.object_preview_detector.model is not None
                or cached_cognitive is not None
                or worker_inflight
            ),
            'object_detector_error': self.object_preview_detector.error,
        }
        if perception_v2 is not None:
            preview_entry['perception_v2'] = {
                'ramps': perception_v2['ramps'],
                'handrails': perception_v2['handrails'],
                'hazards': perception_v2['hazards'],
                'authorizes_motion': False,
            }
        with self.lock:
            if generation != self.generation or getattr(self, 'suspended', False):
                return
            self.detection_preview = preview_entry
            self.detection_frames.append(preview_entry)
            ref_now = float(preview_entry.get('received_at', time.monotonic()))
            for old_frame in self.detection_frames:
                if old_frame is not preview_entry and old_frame.get('jpeg') is not None:
                    if ref_now - float(old_frame.get('received_at', ref_now)) > 3.5:
                        old_frame['jpeg'] = None
            fut = getattr(self, 'future', None)
            now_inflight = fut is not None and not fut.done()
            vlm_healthy = time.monotonic() >= float(getattr(self, 'vlm_retry_after', 0.0) or 0.0)
            cognitive_pose_owned = (
                os.getenv('NARA_AI_ENABLED', '0') == '1'
                and vlm_healthy
                and (now_inflight or cached_cognitive is not None)
            )
            run_record = (
                run_objects
                and not cognitive_pose_owned
                and self.object_preview_detector.model is not None
                and not self.object_preview_detector.error
            )
        if run_record and map_ref is not None:
            raw_jpeg = mp_raw_jpeg if mp_raw_jpeg else _encode_raw_rgb_jpeg(packet[0])
            if raw_jpeg:
                from nara_detection_preview import record_detector_view
                geo_labels = []
                if ramps:
                    geo_labels.append('rampa')
                if handrails:
                    geo_labels.append('corrimão')
                record_detector_view(
                    memory, map_ref, packet, capture, objects, raw_jpeg,
                    anchor_poses=poses,
                    model_name=getattr(self.object_preview_detector, 'model_name', None),
                    portals=portals,
                    extra_labels=geo_labels,
                )
        self._emit_room_transitions(memory, generation)
        finished = time.monotonic()
        with self.lock:
            if generation != self.generation or getattr(self, 'suspended', False):
                return
            self.status['door_detector'] = {
                'profile': ('trained_yolo_plus_' if self.door_detector.model else '') + self.door_detector.profile,
                'latency_ms': round((finished - started) * 1000, 2),
                'stage_ms': {
                    'doors': round((doors_done - started) * 1000, 2),
                    'objects': round((objects_done - doors_done) * 1000, 2),
                    'encode': round((preview_done - objects_done) * 1000, 2),
                    'archive': round((finished - preview_done) * 1000, 2),
                },
                'proposals': len(doors),
                'stamp_s': packet[4],
                'unmeasured_candidates': len(candidates),
                'target_width_80_100_cm': sum(d['target_width_80_100_cm'] for d in doors),
                'yolo_configuration_error': self.door_detector.error,
                'isolated_worker': bool(mp_used),
                'worker_pid': cv_worker.pid if (mp_used and cv_worker is not None) else None,
                'worker_respawns': getattr(cv_worker, 'respawns', 0) if cv_worker is not None else 0,
            }

    def begin_reset(self):
        with self.lock:
            # Persist identity first; permission failure must not clear half a map.
            self.store.new_session()
            self.surface=SurfaceMesh(archive_dir=self.store.session_dir/'mesh-patches')
            from nara_closed_doors import ClosedDoorObservations
            self.closed_doors=ClosedDoorObservations()
            self.handle_observation=None
            self.handle_session_until=0.0
            self.handle_session_door_id=None
            self.suspended=True;self.generation+=1
            self.handle_session_generation=self.generation
            self.detection_preview=None
            self._cached_cognitive_objects=None
            self._last_partition_sig=None
            self._last_partition_at=0.0
            self.detection_frames.clear()
            self.events.clear();self.pending_room_entries.clear()
            for insp in getattr(self, 'door_inspections', {}).values():
                if isinstance(insp, dict):
                    insp['status'] = 'canceled'
                    if insp.get('done_event') is not None:
                        insp['done_event'].set()
            if hasattr(self, 'door_inspections'):self.door_inspections.clear()
            if hasattr(self, 'door_opening_evidence'):self.door_opening_evidence.clear()
            self._pending_user_observe = None
            if hasattr(self, 'frontal_door_verdicts') and isinstance(self.frontal_door_verdicts, dict):
                self.frontal_door_verdicts.clear()
            if hasattr(self, '_auto_frontal_door_cooldowns') and isinstance(self._auto_frontal_door_cooldowns, dict):
                self._auto_frontal_door_cooldowns.clear()
            self._vlm_retry_source = None
            self.inspection_region=None;self.inspection_views=0;self.inspection_pose=None
            self.inspection_budget.clear()
            self.map=RGBDMap(voxel_m=.07,stride=4,max_voxels=_default_max_voxels())
            self.memory=VisitMemory(self.store.session_dir/'observations.json',self.store.manifest['map_id'])
            self.persistence_status={'loaded':False,'saved_at':None,'map_id':self.store.manifest['map_id']}
            self.persistence_status['localization']='current_session'
            self.slam_continuity={};self.slam_saved_continuity={}
            self.metric_continuity={};self.metric_saved_continuity={}
            self.slam_reference_ids=set()
            self.packet=None;self.packet_stamp_ns=(None,None);self.pending=None;self.pending_cloud=None;self.assistance_pending=None
            if hasattr(self, '_packet_stamps_ns'):self._packet_stamps_ns.clear()
            if hasattr(self, 'primary_frames'):self.primary_frames.clear()
            self.assistance_frames.clear()
            self.optimized_cloud=None;self.cloud_received=0
            self.visual_observation=None
            self.status={'sensor':'waiting','job':'idle','model':None,'latency_s':None,
                         'detail':'Novo mapa: aguardando RGB-D'}
            self.tf.clear()

    def end_reset(self):
        with self.lock:
            if self.suspended:
                self.reset_after_ns=self.node.get_clock().now().nanoseconds
                self.pending=None;self.pending_cloud=None;self.assistance_pending=None
                if hasattr(self, 'primary_frames'):self.primary_frames.clear()
                self.assistance_frames.clear()
            self.suspended=False

    def close(self):
        self.save()
        cv_worker = getattr(self, '_cv_process_worker', None)
        if cv_worker is not None:
            try:
                cv_worker.close()
            except Exception:
                pass
        self.summary_worker.shutdown(wait=False,cancel_futures=True)
        self.door_worker.shutdown(wait=False,cancel_futures=True)
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.geometry_worker.shutdown(wait=False, cancel_futures=True)
