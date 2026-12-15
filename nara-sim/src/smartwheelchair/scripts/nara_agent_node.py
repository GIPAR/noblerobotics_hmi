#!/usr/bin/env python3
# ==============================================================================
# NARA Agent Node - LangGraph + ROS 2 + Ollama (Llama 3.1 & LLaVA) + Web Dashboard
# Sistema Autônomo de Exploração, Percepção VLM e Mapeamento Semântico 3D
# IHC para Agentes Autônomos com LLMs (Pesquisa PIBIC)
# ==============================================================================
import os
from collections import deque
from contextlib import nullcontext
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
import time
import inspect
import json
import math
import base64
import threading
import requests
import uuid
import numpy as np
from rclpy.time import Time
from nara_safety import swept_collision, FOOTPRINT
from nara_rgbd_mapping import transform_matrix
from typing import TypedDict, Optional, List, Dict, Any, Literal

import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, String
from sensor_msgs.msg import LaserScan, Image
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data

try:
    from sensor_msgs.msg import BatteryState
except ImportError:  # pragma: no cover - minimal ROS installs
    BatteryState = None
try:
    from sensor_msgs.msg import CompressedImage
except ImportError:  # pragma: no cover - minimal ROS installs
    CompressedImage = None

from core.robot_profile import RobotRuntimeProfile

import cv2
from cv_bridge import CvBridge

from pydantic import BaseModel, Field, ConfigDict
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from nara_rgbd_mapping import MappingService
from nara_navigation import NavigationService
from nara_exploration import ExplorationService
from rclpy.parameter import Parameter

# Importa Ollama via langchain
try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

# Garante que o diretório do script esteja no sys.path para importar o servidor web
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from nara_web_server import (
    start_web_server,
    notify_state_transition,
    notify_new_landmark,
    SHARED_STATE
)


# ==============================================================================
# Modelos de Dados Pydantic
# ==============================================================================
from backend.agent.state import AgentState, RobotAction, MapSelection

# ==============================================================================
# Helpers de pontos de obstáculo (aceita lista ou ndarray sem quebrar callers)
# ==============================================================================
_EMPTY_OBSTACLE_POINTS = np.empty((0, 2), dtype=np.float64)
_EMPTY_OBSTACLE_POINTS.setflags(write=False)


def _parse_clamped_int_env(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return max(lo, min(hi, int(raw.strip())))
    except (TypeError, ValueError):
        return default


def _mjpeg_fps_from_env() -> int:
    return _parse_clamped_int_env("NARA_MJPEG_FPS", 15, 1, 30)


def _mjpeg_quality_from_env() -> int:
    return _parse_clamped_int_env("NARA_MJPEG_QUALITY", 78, 45, 95)


def _mjpeg_always_encode() -> bool:
    return os.getenv("NARA_MJPEG_ALWAYS_ENCODE", "0").strip().lower() in {"1", "true", "yes"}


# ==============================================================================
# Perfil de execução (sim vs. cadeira real) e guardas de atuação
# ==============================================================================
SINGLE_LIDAR_REVERSE_EPS = -0.01
SINGLE_LIDAR_REVERSE_REASON = 'Ré bloqueada: LiDAR único 360° tem o cone traseiro ocluído pelo encosto'
DIRECT_MOTION_SHADOW_REASON = '[MODO SOMBRA] Nenhum comando de velocidade é enviado: cadeira em modo somente leitura'
DIRECT_MOTION_BASE_NAV2_REASON = ('Comando de velocidade direto desabilitado: a base Nav2/micro-ROS da cadeira '
                                  'controla a tração')
# Primary source (e.g. /odometry/filtered, /noblenara/scan_filtered) always wins
# while it is fresher than this; the fallback topic is only consumed after it.
FALLBACK_SOURCE_TIMEOUT_S = 2.0
BATTERY_DEFAULT_MAX_AGE_S = 15.0
# Upstream ESP32 zero-initializes BatteryState.percentage = 0.0f while reading
# a healthy 24 V VRLA pack (~24–25.6 V); treat 0.0 % above this floor as unset.
BATTERY_UNPOPULATED_ZERO_MIN_VOLTAGE = 21.0
SCAN_MIN_PLANAR_RZZ = 0.95
DUAL_LIDAR_MIN_USABLE_RATIO = 0.80
SINGLE_LIDAR_MIN_USABLE_RATIO = 0.50
SINGLE_LIDAR_MIN_FORWARD_USABLE_RATIO = 0.70
_POWER_SUPPLY_STATUS_CHARGING = 1
_POWER_SUPPLY_STATUS_FULL = 4
BRIDGE_LATCHED_STATUSES = frozenset({
    'estop',
    'estop_handshake_required',
    'gateway_watchdog_latched',
    'rogue_cmd_vel_publisher',
})
BRIDGE_EXTERNAL_LATCH_STATUSES = frozenset({
    'estop_handshake_required',
    'gateway_watchdog_latched',
    'rogue_cmd_vel_publisher',
})


def _node_profile(node):
    """Return a real-looking runtime profile or None (legacy/unit-test nodes)."""
    profile = getattr(node, 'runtime_profile', None)
    if profile is None or not isinstance(getattr(profile, 'mode', None), str):
        return None
    return profile


def _may_publish_cmd(node) -> bool:
    """True only when this process owns actuation (never shadow / base_nav2)."""
    profile = _node_profile(node)
    if profile is None:
        return True  # legacy simulation nodes without a profile keep their behaviour
    raw = getattr(profile, 'may_publish_cmd_vel', None)
    if isinstance(raw, bool):
        return raw
    if getattr(profile, 'shadow_mode', True) is not False:
        return False
    return getattr(profile, 'actuation_owner', None) == 'safety_bridge'


def _direct_motion_block_reason(node) -> str:
    profile = _node_profile(node)
    if profile is not None and getattr(profile, 'shadow_mode', False) is not False:
        return DIRECT_MOTION_SHADOW_REASON
    return DIRECT_MOTION_BASE_NAV2_REASON


def _bridge_required(node) -> bool:
    """The independent SafetyNavigationBridge gates motion only when it owns actuation."""
    return _may_publish_cmd(node)


def _single_lidar(node) -> bool:
    profile = _node_profile(node)
    if profile is not None:
        return getattr(profile, 'single_lidar_360', False) is True
    return getattr(node, 'single_lidar_360', False) is True


def _base_frame(node) -> str:
    profile = _node_profile(node)
    frame = getattr(profile, 'base_frame', None) if profile is not None else None
    if isinstance(frame, str) and frame:
        return frame.lstrip('/')
    return f"noblenara/{node.robot_codename}/robot_footprint"


def _publish_cmd(node, twist) -> bool:
    """Single hard gate for every Twist: zero messages in shadow_mode or base_nav2."""
    pub = getattr(node, 'cmd_pub', None)
    if pub is None or not _may_publish_cmd(node):
        return False
    pub.publish(twist)
    return True


def _publish_lease(node, payload) -> bool:
    """Single hard gate for the safety-bridge lease (never in shadow_mode / base_nav2)."""
    pub = getattr(node, 'lease_pub', None)
    if pub is None or not _may_publish_cmd(node):
        return False
    msg = payload if isinstance(payload, String) else String(data=json.dumps(payload, separators=(',', ':')))
    pub.publish(msg)
    return True


def _battery_voltage(raw) -> Optional[float]:
    if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
        return None
    value = float(raw)
    return value if math.isfinite(value) and value > 0.0 else None


def _battery_percentage(raw) -> Optional[float]:
    """ROS 2 standard 0..1 is scaled to %; drivers emitting 1..100 pass through.

    Tiny float32 full-charge overshoots (1.0 < v <= 1.01 or 100.0 < v <= 100.05)
    clamp to 100.0 instead of dropping across the 1.0 cliff to ~1 %.
    Missing, NaN, Inf or out-of-range readings return None, never a fake 0 %.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
        return None
    value = float(raw)
    if not math.isfinite(value) or value < 0.0 or value > 100.05:
        return None
    if value <= 1.0:
        return value * 100.0
    if value <= 1.01 or value >= 100.0:
        return 100.0
    return value


def _battery_status(power_supply_status, percentage: Optional[float]) -> str:
    """Canonical PT-BR labels consumed by frontend BATTERY_STATUS_CANONICAL."""
    if isinstance(power_supply_status, (int, np.integer)) and not isinstance(power_supply_status, bool):
        if int(power_supply_status) == _POWER_SUPPLY_STATUS_CHARGING:
            return 'Carregando'
        if int(power_supply_status) == _POWER_SUPPLY_STATUS_FULL:
            return 'Carregada'
    if percentage is None:
        return 'Sem dados'
    if percentage >= 70.0:
        return 'Carregada'
    if percentage >= 30.0:
        return 'Boa'
    if percentage >= 15.0:
        return 'Fraca'
    return 'Depletada'


def _scan_mount_from_matrix(matrix) -> Optional[tuple[float, float]]:
    """Extract (planar_yaw, r_zz) from a 4x4 base_frame <- scan_frame matrix.

    Returns None when the LiDAR is tilted out of the horizontal plane
    (|r_zz| < 0.95), where r_zz = 1 - 2*(qx^2 + qy^2).
    """
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return None
    r_zz = float(matrix[2, 2])
    if abs(r_zz) < SCAN_MIN_PLANAR_RZZ:
        return None
    yaw = math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
    return (yaw, r_zz) if math.isfinite(yaw) else None


def _resolve_scan_mount(node, frame_id: str) -> tuple[Optional[tuple[float, float]], bool]:
    """Return ((planar_yaw, r_zz), tilted_rejected) for scan_callback sector angles.

    Falls back to cached mount or raw angles (0.0, 1.0) when TF is not yet
    available (startup or TF-less unit tests), while rejecting an explicitly
    tilted sensor mount (|r_zz| < 0.95).
    """
    override = getattr(node, 'scan_mount_orientation', None)
    if override is not None:
        try:
            yaw, r_zz = float(override[0]), float(override[1])
        except (TypeError, ValueError, IndexError):
            return None, True
        if not (math.isfinite(yaw) and math.isfinite(r_zz)) or abs(r_zz) < SCAN_MIN_PLANAR_RZZ:
            return None, True
        return (yaw, r_zz), False
    mapping = getattr(node, 'mapping', None)
    tf_buf = getattr(mapping, 'tf', None) if mapping is not None else None
    lookup = getattr(tf_buf, 'lookup_transform', None) if tf_buf is not None else None
    if callable(lookup) and isinstance(frame_id, str) and frame_id:
        try:
            matrix = np.asarray(transform_matrix(lookup(_base_frame(node), frame_id, Time())), dtype=float)
        except Exception:
            matrix = None
        if matrix is not None:
            mount = _scan_mount_from_matrix(matrix)
            if mount is None:
                return None, True
            return mount, False
    cached = getattr(node, '_last_scan_mount', None)
    if isinstance(cached, tuple) and len(cached) == 2:
        return cached, False
    return (0.0, 1.0), False


def _merge_obstacle_points(front, rear):
    """Merge front/rear obstacle point sequences (list or ndarray) outside lock."""
    if isinstance(front, list) and isinstance(rear, list):
        if not front:
            return rear
        if not rear:
            return front
        return front + rear
    try:
        parts = []
        for pts in (front, rear):
            if pts is None or len(pts) == 0:
                continue
            arr = pts if isinstance(pts, np.ndarray) else np.asarray(pts, dtype=np.float64)
            if arr.size == 0:
                continue
            if arr.ndim != 2 or arr.shape[1] != 2:
                return np.array([[float('nan'), float('nan')]], dtype=np.float64)
            parts.append(arr)
        if not parts:
            return _EMPTY_OBSTACLE_POINTS
        if len(parts) == 1:
            return parts[0]
        return np.vstack(parts)
    except (TypeError, ValueError):
        return np.array([[float('nan'), float('nan')]], dtype=np.float64)


# ==============================================================================
# Nó ROS 2 da Cadeira NARA com Odometria e Sensores
# ==============================================================================
class NaraRosNode(Node):
    def __init__(self, robot_codename: str = "alfa"):
        # Resolved once, before the ROS node exists: an invalid deployment
        # setting raises ValueError instead of selecting a permissive profile.
        self.runtime_profile = RobotRuntimeProfile.from_env(robot_codename)
        profile = self.runtime_profile
        super().__init__("nara_agent_node", parameter_overrides=[
            Parameter("use_sim_time", value=bool(profile.use_sim_time))])
        self.robot_codename = robot_codename
        # Small camera/geometry operations must not fan out over every host CPU
        # and starve the sensor/authorization threads under concurrent mapping.
        cv2.setNumThreads(1)
        try:
            if sys.getswitchinterval() > 0.002:
                sys.setswitchinterval(0.002)
        except Exception:
            pass
        self.bridge = CvBridge()
        self.sensor_callbacks = MutuallyExclusiveCallbackGroup()
        self.lidar_callbacks = MutuallyExclusiveCallbackGroup()
        self.camera_callbacks = MutuallyExclusiveCallbackGroup()

        # Leaf locks: never nest self.lock inside them (or vice versa).
        self._battery_lock = threading.Lock()
        self._battery_state: Optional[Dict[str, Any]] = None
        self._user_cam_lock = threading.Lock()
        self.latest_user_cam_frame: Optional[bytes] = None
        self.user_cam_format: str = ''
        self.last_user_cam_time: float = 0.0
        self._primary_scan_time = 0.0
        self._primary_odom_time = 0.0

        # Tópicos (perfil sim reproduz exatamente /noblenara/<codename>/...)
        cmd_topic = profile.cmd_vel_raw_topic
        scan_topic = profile.scan_topic
        camera_topic = profile.camera_rgb_topic
        odom_topic = profile.odom_topic
        may_publish = bool(profile.may_publish_cmd_vel)
        # Real drivers (RPLiDAR, EKF, micro-ROS) commonly publish Best Effort;
        # a Best Effort reader also matches Reliable writers.
        sensor_qos = qos_profile_sensor_data if profile.is_real_chair else 1
        camera_qos = 1 if profile.rgbd_reliable else qos_profile_sensor_data

        # Shadow mode / base-owned actuation: no Twist or lease writer exists at all.
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 1) if may_publish else None
        self.lease_pub = (self.create_publisher(String, f"/noblenara/{robot_codename}/safety/lease", 1)
                          if may_publish else None)
        if profile.shadow_mode:
            self.safety_bridge_status = "shadow_readonly"
        elif not may_publish:
            self.safety_bridge_status = "external_base_nav2"
        else:
            self.safety_bridge_status = "waiting"
        self.safety_bridge_time=0.
        self.safety_bridge_last_veto=None
        self.safety_bridge_sensor_ages={}
        self.bridge_ack_epoch=-1;self.bridge_ack_enabled=False;self.bridge_ack_time=0.
        self._last_odom_stamp_ns=None
        if may_publish:
            self.create_subscription(String,f"/noblenara/{robot_codename}/safety/ack",self._bridge_ack,1,callback_group=self.sensor_callbacks)
            self.create_subscription(String,f"/noblenara/{robot_codename}/safety/status",self._bridge_status,1,callback_group=self.sensor_callbacks)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self._scan_primary_callback, sensor_qos,
                                                 callback_group=self.lidar_callbacks)
        scan_fallback = profile.scan_fallback_topic
        self.scan_fallback_sub = (
            self.create_subscription(LaserScan, scan_fallback, self._scan_fallback_callback, sensor_qos,
                                     callback_group=self.lidar_callbacks)
            if scan_fallback and scan_fallback != scan_topic else None)
        self.camera_sub = self.create_subscription(Image, camera_topic, self.camera_callback, camera_qos,
                                                   callback_group=self.camera_callbacks)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self._odom_primary_callback, sensor_qos,
                                                 callback_group=self.sensor_callbacks)
        odom_fallback = profile.odom_fallback_topic
        self.odom_fallback_sub = (
            self.create_subscription(Odometry, odom_fallback, self._odom_fallback_callback, sensor_qos,
                                     callback_group=self.sensor_callbacks)
            if odom_fallback and odom_fallback != odom_topic else None)
        self.battery_sub = (
            self.create_subscription(BatteryState, profile.battery_topic, self.battery_callback,
                                     qos_profile_sensor_data, callback_group=self.sensor_callbacks)
            if BatteryState is not None else None)
        self.user_cam_sub = (
            self.create_subscription(CompressedImage, profile.user_cam_topic, self.user_cam_callback,
                                     qos_profile_sensor_data, callback_group=self.camera_callbacks)
            if profile.user_cam_topic and CompressedImage is not None else None)
        self.odom_received=0.
        self.motion_progress={'status':'idle','requested_m':None,'traveled_m':0.}
        self._cruise_cancel = threading.Event()
        self._cruise_thread: Optional[threading.Thread] = None
        self._cruise_active: bool = False
        self._cruise_epoch: Optional[int] = None
        self._cruise_linear_x: float = 0.25
        self._cruise_steer_remaining_rad: float = 0.0
        
        # Estado interno do hardware
        self.lock = threading.RLock()
        # Leaf locks: NEVER acquire self.lock while holding _lease_lock or _cmd_pub_lock.
        self._lease_lock = threading.Lock()
        self._cmd_pub_lock = threading.Lock()
        self._lease_jitter_lock = threading.Lock()
        self._lease_gaps_ms = deque(maxlen=400)
        self._lease_over_250ms: int = 0
        self._lease_max_ms: float = 0.0
        self._lease_max_publish_ms: float = 0.0
        self._lease_max_lock_wait_ms: float = 0.0
        self._lease_max_sleep_overshoot_ms: float = 0.0
        self._lease_tick_count: int = 0
        self.frontal_distance: float = 999.0
        self.rear_distance: float = 999.0
        self.rear_left_distance: float = 999.0
        self.rear_right_distance: float = 999.0
        self.left_distance: float = 999.0
        self.right_distance: float = 999.0
        self.raw_ranges: List[float] = []
        
        self.current_x: float = 0.0
        self.current_y: float = 0.0
        self.current_yaw: float = 0.0
        self.current_linear_speed: float = 0.0
        self.current_angular_speed: float = 0.0
        self.last_recorded_pos = (0.0, 0.0)
        self.last_landmark_pos = (0.0, 0.0)
        
        self.latest_cv_frame = None
        self._latest_jpeg_bytes: Optional[bytes] = None
        self._latest_raw_camera_seq: int = 0
        self._last_mjpeg_encode_time: float = 0.0
        self.latest_camera_frame: Optional[tuple] = None
        self.camera_frame_seq: int = 0
        self.last_camera_time = 0.0
        self._camera_viewers: int = 0
        self._camera_viewers_lock = threading.Lock()
        self._camera_viewer_qualities: List[int] = []
        self._camera_wakeups = set()
        self.last_vision = {}
        self.last_decision = {}
        self.mission_proposal = None
        self.safety_reason = "Parada inicial"
        self.obstacle_points = {"front": [], "rear": []}
        self.scan_times = {"front": 0.0, "rear": 0.0}
        self.safety_rays = {}
        self.manual_command = Twist()
        
        # Mapeamento e Trajetória
        self.trajectory_points: List[Dict[str, float]] = []
        self.semantic_landmarks: List[Dict[str, Any]] = []
        
        # Flag de interrupção
        self.stop_requested = True  # Reinício exige liberação explícita; nunca retoma missão antiga.
        self.reset_in_progress = False
        self.map_backup_in_progress = False
        # Fresh process must invalidate old HTTP/DDS commands, even when the
        # independent safety bridge remains alive across a gateway restart.
        self.motion_epoch = time.monotonic_ns()//1000
        self.last_scan_time = 0.0
        self.last_command_time = 0.0
        self.mapping = MappingService(self)
        self.navigation = NavigationService(self)
        self.manual_pull_adapter = None
        self.manual_pull_session = None
        # The simulated study arm (Gazebo) never exists on the physical chair.
        study_arm = (not profile.is_real_chair and self.get_parameter('use_sim_time').value
                     and os.getenv('NARA_ASSISTANCE_ARM') == '1')
        if study_arm:
            from nara_assistance_preflight import StudyArmPreflight
            self.handle_preflight = StudyArmPreflight(self)
        adapter_mode = os.getenv('NARA_ASSISTANCE_ADAPTER', '').strip().lower()
        if not adapter_mode and study_arm:
            adapter_mode = 'study_gazebo'
        if profile.is_real_chair and adapter_mode == 'study_gazebo':
            self.get_logger().warn('NARA_ASSISTANCE_ADAPTER=study_gazebo ignorado no perfil real_chair')
            adapter_mode = ''
        if adapter_mode in {'study_gazebo', 'human_occupant'}:
            from nara_manual_pull_adapter import ManualPullAdapter
            self.manual_pull_adapter = ManualPullAdapter(self, mode=adapter_mode)
            self.manual_pull_session = self.manual_pull_adapter.session
        # Single 360° LiDAR: no rear scanner exists, so never subscribe/wait for it.
        rear_topic = profile.scan_rear_topic
        self.rear_sub = (
            self.create_subscription(LaserScan, rear_topic, lambda msg: self.update_safety_scan(msg, "rear"),
                                     sensor_qos, callback_group=self.lidar_callbacks)
            if rear_topic and not profile.single_lidar_360 else None)
        # Wall-clock lease and 30 Hz safety command stream must not wait for
        # simulation time, ROS executor thread starvation, or image callbacks.
        self.safety_callbacks = MutuallyExclusiveCallbackGroup()
        self.lease_shutdown = threading.Event()
        self.lease_thread = threading.Thread(target=self._lease_loop, name='nara-motion-lease', daemon=True)
        self.safety_cmd_thread = threading.Thread(target=self._safety_cmd_loop, name='nara-safety-cmd', daemon=True)
        self.lease_thread.start()
        self.safety_cmd_thread.start()
        
        self.get_logger().info(
            f"NaraRosNode inicializado para [{robot_codename}] perfil={profile.mode} "
            f"shadow={profile.shadow_mode} atuação={profile.actuation_owner} "
            f"lidar_unico={profile.single_lidar_360} use_sim_time={profile.use_sim_time}")
        self.get_logger().info(
            f"Tópicos conectados: cmd={cmd_topic if may_publish else '(sem publicação)'}, "
            f"scan={scan_topic} (fallback={scan_fallback}), câmera={camera_topic}, "
            f"odom={odom_topic} (fallback={odom_fallback}), bateria={profile.battery_topic}")

    # ------------------------------------------------------------------
    # Primary/fallback sensor sources (primary always wins while fresh)
    # ------------------------------------------------------------------
    def _scan_primary_callback(self, msg):
        self._primary_scan_time = time.monotonic()
        self.scan_callback(msg)

    def _scan_fallback_callback(self, msg):
        if time.monotonic() - getattr(self, '_primary_scan_time', 0.0) <= FALLBACK_SOURCE_TIMEOUT_S:
            return
        self.scan_callback(msg)

    def _odom_primary_callback(self, msg):
        self._primary_odom_time = time.monotonic()
        self.odom_callback(msg)

    def _odom_fallback_callback(self, msg):
        if time.monotonic() - getattr(self, '_primary_odom_time', 0.0) <= FALLBACK_SOURCE_TIMEOUT_S:
            return
        self.odom_callback(msg)

    # ------------------------------------------------------------------
    # Real battery telemetry (sensor_msgs/BatteryState)
    # ------------------------------------------------------------------
    def battery_callback(self, msg):
        voltage = _battery_voltage(getattr(msg, 'voltage', None))
        percentage = _battery_percentage(getattr(msg, 'percentage', None))
        if percentage == 0.0 and voltage is not None and voltage >= BATTERY_UNPOPULATED_ZERO_MIN_VOLTAGE:
            # Real ESP32 firmware zero-initializes percentage = 0.0f on a healthy
            # 24 V pack; preserve voltage without fabricating "0 % · Depletada".
            percentage = None
        # float32 0.70 arrives as 69.99999...; classify the value that is displayed.
        if percentage is not None:
            percentage = round(percentage, 2)
        status = _battery_status(getattr(msg, 'power_supply_status', None), percentage)
        state = {
            'voltage': round(voltage, 3) if voltage is not None else None,
            'percentage': percentage,
            'status': status,
            'received': time.monotonic(),
        }
        with getattr(self, '_battery_lock', None) or nullcontext():
            self._battery_state = state

    def battery_snapshot(self, max_age_s: float = BATTERY_DEFAULT_MAX_AGE_S) -> Dict[str, Any]:
        """Latest BatteryState; missing or stale data is 'Sem dados', never a stale/fake 0 %."""
        with getattr(self, '_battery_lock', None) or nullcontext():
            state = getattr(self, '_battery_state', None)
            state = dict(state) if isinstance(state, dict) else None
        if state is None:
            return {'voltage': None, 'percentage': None, 'status': 'Sem dados', 'source': None, 'age_s': None}
        try:
            limit = float(max_age_s)
        except (TypeError, ValueError):
            limit = BATTERY_DEFAULT_MAX_AGE_S
        if not math.isfinite(limit) or limit < 0.0:
            limit = BATTERY_DEFAULT_MAX_AGE_S
        age = max(0.0, time.monotonic() - float(state['received']))
        if age > limit:
            return {'voltage': None, 'percentage': None, 'status': 'Sem dados', 'source': None,
                    'age_s': round(age, 2)}
        return {
            'voltage': state['voltage'],
            'percentage': state['percentage'],
            'status': state['status'],
            'source': 'ros_battery_state',
            'age_s': round(age, 2),
        }

    # ------------------------------------------------------------------
    # Optional occupant-facing compressed camera (never replaces primary RGB)
    # ------------------------------------------------------------------
    def user_cam_callback(self, msg):
        try:
            data = bytes(msg.data)
        except (TypeError, ValueError, AttributeError):
            return
        if not data:
            return
        fmt = str(getattr(msg, 'format', '') or '')[:64]
        with getattr(self, '_user_cam_lock', None) or nullcontext():
            self.latest_user_cam_frame = data
            self.user_cam_format = fmt
            self.last_user_cam_time = time.monotonic()

    def user_cam_snapshot(self, max_age_s: float = 2.0) -> Optional[Dict[str, Any]]:
        with getattr(self, '_user_cam_lock', None) or nullcontext():
            data = getattr(self, 'latest_user_cam_frame', None)
            fmt = getattr(self, 'user_cam_format', '')
            at = float(getattr(self, 'last_user_cam_time', 0.0) or 0.0)
        if not data or at <= 0.0:
            return None
        age = max(0.0, time.monotonic() - at)
        if age > max_age_s:
            return None
        return {'data': data, 'format': fmt, 'age_s': round(age, 3)}

    def _sector_min(self, ranges, start_idx, end_idx, r_min, r_max):
        valid = [r for r in ranges[start_idx:end_idx] if r_min < r < r_max]
        return min(valid) if valid else 999.0

    def begin_manual_grip(self, owner, door_id, scene, navigation_token=None, *,
                          observed_portal_id=None, distance_m=None, direction=1):
        adapter = getattr(self, 'manual_pull_adapter', None)
        if adapter is not None:
            return adapter.begin_manual_grip(
                owner, door_id, scene, navigation_token,
                observed_portal_id=observed_portal_id,
                distance_m=distance_m,
                direction=direction,
            )
        preflight = getattr(self, 'handle_preflight', None)
        if preflight is not None:
            return preflight(door_id, scene, navigation_token)
        return (
            'A chegada junto ao puxador está confirmada com a cadeira parada, mas falta '
            'configurar um adaptador calibrado de assistência para iniciar a pegada.'
        )

    def request_manual_pull_release(self, owner, operation_id, scene):
        adapter = getattr(self, 'manual_pull_adapter', None)
        if adapter is not None:
            return adapter.request_manual_pull_release(owner, operation_id, scene)
        return (
            'Pedido de soltura registrado. A condução normal permanece bloqueada até '
            'confirmação pelos sensores.'
        )

    def update_safety_scan(self, msg, side="front"):
        try:
            if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                        for v in (msg.range_min, msg.range_max, msg.angle_min, msg.angle_increment))
                    or msg.angle_increment == 0.0
                    or msg.range_min < 0.0
                    or msg.range_max <= msg.range_min):
                return False
            matrix = np.asarray(transform_matrix(self.mapping.tf.lookup_transform(
                _base_frame(self), msg.header.frame_id, Time())), dtype=float)
            mount = _scan_mount_from_matrix(matrix)
            if mount is None:
                return False
            mount_yaw, r_zz = mount
            values = np.array(msg.ranges, dtype=float)
            if not len(values):
                return False
            angles = msg.angle_min + np.arange(len(values), dtype=float) * msg.angle_increment
            angle_sign = -1.0 if r_zz < 0.0 else 1.0
            body_angles = mount_yaw + angle_sign * angles
            usable = ((np.isfinite(values) & (values >= msg.range_min) & (values <= msg.range_max))
                      | np.isposinf(values))
            # Contiguous close-range (< range_min, > 0) returns indicate a very
            # close obstacle; treat >=3 contiguous rays as obstacles at range_min.
            close_mask = np.isfinite(values) & (values > 0.0) & (values < msg.range_min)
            if len(values) >= 3 and close_mask.any():
                kernel = np.ones(3, dtype=int)
                runs = np.convolve(close_mask.astype(int), kernel, mode='same') >= 3
                close_cluster = close_mask & (np.convolve(runs.astype(int), kernel, mode='same') > 0)
            else:
                close_cluster = np.zeros_like(close_mask)
            ray_mask = usable | close_cluster
            if _single_lidar(self):
                # LaserScanBoxFilter replaces the ~31 % rear chair/occupant cone
                # with NaN: allow >= 50 % overall while requiring >= 70 % usable
                # rays in the unoccluded forward [-pi/2, +pi/2] body hemisphere.
                if np.count_nonzero(ray_mask) / len(values) < SINGLE_LIDAR_MIN_USABLE_RATIO:
                    return False
                wrapped_body = np.arctan2(np.sin(body_angles), np.cos(body_angles))
                forward_sector = np.abs(wrapped_body) <= (math.pi / 2.0)
                fwd_total = int(np.count_nonzero(forward_sector))
                if (fwd_total == 0
                        or np.count_nonzero(ray_mask & forward_sector) / fwd_total
                        < SINGLE_LIDAR_MIN_FORWARD_USABLE_RATIO):
                    return False
            elif np.count_nonzero(ray_mask) / len(values) < DUAL_LIDAR_MIN_USABLE_RATIO:
                return False  # Invalid scans cannot refresh the watchdog.
            valid = np.isfinite(values) & (values >= msg.range_min) & (values < min(6, msg.range_max))
            combined = valid | close_cluster
            eff_values = np.where(close_cluster, float(msg.range_min), values)
            xyz = np.column_stack((eff_values[combined] * np.cos(angles[combined]),
                                   eff_values[combined] * np.sin(angles[combined]),
                                   np.zeros(np.count_nonzero(combined))))
            points = (xyz @ matrix[:3, :3].T + matrix[:3, 3])[:, :2]
            xmin, xmax, ymin, ymax = FOOTPRINT
            # Remove returns on the robot itself, never on external objects.
            own = (points[:, 0] >= xmin) & (points[:, 0] <= xmax) & (points[:, 1] >= ymin) & (points[:, 1] <= ymax)
            distances = np.minimum(np.where(np.isposinf(eff_values), msg.range_max, eff_values), 4.0)
            endpoints = np.column_stack((distances[ray_mask] * np.cos(angles[ray_mask]),
                                         distances[ray_mask] * np.sin(angles[ray_mask]),
                                         np.zeros(np.count_nonzero(ray_mask))))
            endpoints = (endpoints @ matrix[:3, :3].T + matrix[:3, 3])[:, :2]
            hits = (np.isfinite(values[ray_mask]) & (values[ray_mask] < 4.0)) | close_cluster[ray_mask]
            self_hit = hits & (endpoints[:, 0] >= xmin) & (endpoints[:, 0] <= xmax) & (endpoints[:, 1] >= ymin) & (endpoints[:, 1] <= ymax)
            filtered_pts = np.ascontiguousarray(points[~own], dtype=np.float64)
            filtered_pts.setflags(write=False)
            rear_clear = None
            rear_left_clear = None
            rear_right_clear = None
            if side == "rear":
                max_rear = float(min(6.0, msg.range_max))
                if len(filtered_pts) > 0:
                    # Measure exact clearance from the rear bumper & rear corners across a wide
                    # ±75° rear sector so angled walls and swinging rear corners during reverse
                    # turns are NEVER missed outside a narrow centerline cone.
                    behind_mask = filtered_pts[:, 0] < xmin
                    if np.any(behind_mask):
                        behind = filtered_pts[behind_mask]
                        dx_rear = xmin - behind[:, 0]
                        dy_raw = behind[:, 1]
                        cone_mask = np.abs(np.arctan2(dy_raw, np.maximum(dx_rear, 1e-6))) <= math.radians(75.0)
                        if np.any(cone_mask):
                            cone_pts = behind[cone_mask]
                            dx_edge = np.maximum(0.0, xmin - cone_pts[:, 0])
                            dy_edge = np.maximum(0.0, np.maximum(ymin - cone_pts[:, 1], cone_pts[:, 1] - ymax))
                            edge_dist = np.hypot(dx_edge, dy_edge)
                            rear_clear = float(np.min(edge_dist))
                            left_mask = cone_pts[:, 1] >= 0.0
                            right_mask = cone_pts[:, 1] <= 0.0
                            if np.any(left_mask):
                                rear_left_clear = float(np.min(edge_dist[left_mask]))
                            if np.any(right_mask):
                                rear_right_clear = float(np.min(edge_dist[right_mask]))
                    # Also cover rear-quarter lateral corners just behind the axle (x < xmin + 0.15)
                    quarter_mask = (filtered_pts[:, 0] < (xmin + 0.15)) & (filtered_pts[:, 0] >= xmin)
                    if np.any(quarter_mask):
                        q_pts = filtered_pts[quarter_mask]
                        q_left = q_pts[q_pts[:, 1] > ymax]
                        q_right = q_pts[q_pts[:, 1] < ymin]
                        if len(q_left) > 0:
                            ql_min = float(np.min(q_left[:, 1] - ymax))
                            rear_left_clear = ql_min if rear_left_clear is None else min(rear_left_clear, ql_min)
                        if len(q_right) > 0:
                            qr_min = float(np.min(ymin - q_right[:, 1]))
                            rear_right_clear = qr_min if rear_right_clear is None else min(rear_right_clear, qr_min)
                if rear_clear is None:
                    rear_clear = max_rear
                if rear_left_clear is None:
                    rear_left_clear = max_rear
                if rear_right_clear is None:
                    rear_right_clear = max_rear
            ray_snapshot = {
                'origin': matrix[:2, 3].tolist(),
                'ends': endpoints[~self_hit].tolist(),
                'hits': hits[~self_hit].tolist(),
            }
            now = time.monotonic()
            with self.lock:
                if side == "front":
                    self._last_scan_mount = (mount_yaw, r_zz)
                elif rear_clear is not None:
                    self.rear_distance = rear_clear
                    self.rear_left_distance = rear_left_clear
                    self.rear_right_distance = rear_right_clear
                self.obstacle_points[side] = filtered_pts
                self.safety_rays[side] = ray_snapshot
                self.scan_times[side] = now
            return True
        except Exception:
            return False  # Missing TF expires the watchdog, not an approval to move.

    def guarded_command(self, command):
        if command.linear.x == 0 and command.angular.z == 0:
            return Twist()
        with self.lock:
            stopped=self.stop_requested or self.reset_in_progress or self.map_backup_in_progress
            scan_times=dict(self.scan_times)
            front_pts=self.obstacle_points['front']
            rear_pts=self.obstacle_points['rear']
            has_odom = hasattr(self, 'odom_received')
            odom_received = getattr(self, 'odom_received', 0.0) if has_odom else None
            pull_session = getattr(self, 'manual_pull_session', None)
            pull_active = bool(pull_session is not None and pull_session.active)
        now=time.monotonic()
        single_lidar = _single_lidar(self)
        if single_lidar:
            # The single 360° LiDAR is authoritative; there is no rear scanner to wait for.
            required = ["front"]
        else:
            required=["front", "rear"] if command.linear.x < 0 or command.angular.z else ["front"]
        result = Twist()
        if stopped:
            reason="Parada travada"
        elif pull_active:
            reason="Assistência manual de porta ativa; solte e recolha o braço antes de mover"
        elif single_lidar and not (command.linear.x >= SINGLE_LIDAR_REVERSE_EPS):
            reason = SINGLE_LIDAR_REVERSE_REASON
        elif any(now-scan_times[side]>.5 for side in required):
            reason="Sensor/TF de segurança ausente ou desatualizado"
        elif has_odom and (odom_received is None or not (0.0 <= now - odom_received <= .5)):
            reason="Odometria de segurança ausente ou desatualizada"
        else:
            from nara_safety import limit_velocity
            points = _merge_obstacle_points(front_pts, rear_pts)
            linear,angular,decision=limit_velocity(points,command.linear.x,command.angular.z)
            if decision=='blocked':
                reason="Trajeto bloqueado: tente ré reta lenta se a traseira estiver livre"
            elif single_lidar and not (linear >= SINGLE_LIDAR_REVERSE_EPS):
                reason = SINGLE_LIDAR_REVERSE_REASON
            elif decision in {'slow_reverse','slow_motion'}:
                limited=Twist();limited.linear.x=linear;limited.angular.z=angular
                reason=("Ré reta limitada a 0,08 m/s para afastar do obstáculo frontal" if decision=='slow_reverse'
                        else "Velocidade reduzida após verificar novamente a trajetória e a margem de colisão")
                result = limited
            else:
                reason="Comando autorizado pelos sensores"
                result = command
        with self.lock:
            self.safety_reason = reason
        return result

    def scan_callback(self, msg: LaserScan):
        updated = self.update_safety_scan(msg, "front")
        raw_ranges = list(msg.ranges)
        ranges = np.asarray(raw_ranges, dtype=np.float64)
        frame_id = getattr(getattr(msg, 'header', None), 'frame_id', '') or ''
        mount, tilted_rejected = _resolve_scan_mount(self, frame_id)
        if (not tilted_rejected
                and mount is not None
                and len(ranges) > 0
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                        for v in (msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max))):
            mount_yaw, r_zz = mount
            angle_sign = -1.0 if r_zz < 0.0 else 1.0
            sensor_angles = msg.angle_min + np.arange(len(ranges), dtype=np.float64) * msg.angle_increment
            # Transform into base_frame so an upside-down RPLiDAR (r_zz < 0)
            # never swaps left (+pi/2) and right (-pi/2).
            angles = mount_yaw + angle_sign * sensor_angles
            half_cone = math.radians(25)
            finite_valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
            posinf_valid = np.isposinf(ranges)
            valid_mask = finite_valid | posinf_valid
            eff = np.where(posinf_valid, float(msg.range_max), ranges)

            def _sector_min_vec(center: float) -> float:
                diff = angles - center
                wrapped = np.abs(np.arctan2(np.sin(diff), np.cos(diff)))
                mask = (wrapped <= half_cone) & valid_mask
                return float(np.min(eff[mask])) if np.any(mask) else 0.0

            frontal = _sector_min_vec(0.0)
            left = _sector_min_vec(math.pi / 2.0)
            right = _sector_min_vec(-math.pi / 2.0)
        else:
            frontal = left = right = 0.0
        with self.lock:
            self.raw_ranges = raw_ranges
            if updated:
                self.last_scan_time = self.scan_times["front"]
            self.frontal_distance = frontal
            self.left_distance = left
            self.right_distance = right

    def _bridge_status(self,msg):
        with getattr(self,'lock',nullcontext()):
            if getattr(self,'bridge_ack_epoch',-1)>=0:return
            self.safety_bridge_status=msg.data;self.safety_bridge_time=time.monotonic()

    def _bridge_ack(self,msg):
        try:
            data=json.loads(msg.data)
            epoch=int(data['epoch']);enabled=data['enabled'] is True
            status=str(data['status'])
        except (ValueError,TypeError,KeyError):return
        prev_status = None
        last_veto = data.get('last_veto') if isinstance(data.get('last_veto'), dict) else None
        sensor_ages = dict(data['sensor_ages_s']) if isinstance(data.get('sensor_ages_s'), dict) else None
        with self.lock:
            if epoch<self.bridge_ack_epoch:return
            prev_status = self.safety_bridge_status
            self.bridge_ack_epoch=epoch;self.bridge_ack_enabled=enabled;self.bridge_ack_time=time.monotonic()
            # ACK and status describe the same control generation.
            self.safety_bridge_status=status;self.safety_bridge_time=self.bridge_ack_time
            if last_veto is not None:
                self.safety_bridge_last_veto=dict(last_veto)
            if sensor_ages is not None:
                self.safety_bridge_sensor_ages=sensor_ages
            # When the independent SafetyNavigationBridge hard-latches the active
            # motion epoch (e.g. gateway_watchdog_latched), reflect the latch in
            # stop_requested so the HMI, context, and safety guard stay honest
            # and expose the one-click release handshake immediately.
            if (not enabled
                    and status in BRIDGE_EXTERNAL_LATCH_STATUSES
                    and epoch == getattr(self, 'motion_epoch', -1)
                    and getattr(self, 'stop_requested', True) is False):
                self.stop_requested = True
                self.last_control_release = None
                self.manual_command = Twist()
                self.safety_reason = (
                    f'Ponte de segurança travou a parada ({status}); libere o controle para continuar.'
                )
        if status not in {'ready', 'idle'} and status != prev_status:
            try:
                from nara_web_server import record_explain_event
                record_explain_event(
                    layer='safety_bridge',
                    verdict='veto',
                    veto_code=last_veto.get('code', status) if last_veto else status,
                    human_explanation_pt=(
                        last_veto.get('reason', f'SafetyNavigationBridge bloqueou tração ({status})')
                        if last_veto else f'SafetyNavigationBridge bloqueou tração ({status})'
                    ),
                    measured_evidence={'bridge_status': status, 'enabled': enabled, **(sensor_ages or {})},
                    motion_epoch=epoch,
                )
            except Exception:
                pass

    def safety_tick(self):
        cmd_pub_lock = getattr(self, '_cmd_pub_lock', None) or nullcontext()
        with self.lock:
            # A lost Action/cancel response is not proof that Nav2 stopped.
            # Revoke the independent actuator lease on the safety executor.
            with self.navigation.lock:
                nav_fault = getattr(self.navigation, 'requires_stop', False)
                self.navigation.requires_stop = False
            if nav_fault:
                self.stop_robot()
            if not _may_publish_cmd(self):
                return  # shadow_mode / base_nav2: this process never writes Twist
            if self.navigation.active:
                return  # Nav2 -> raw -> Collision Monitor -> independent Safety Bridge
            elif time.monotonic() - self.last_command_time <= .3:
                command = self.manual_command
            else:
                command = Twist()
            epoch = self.motion_epoch
            command_time = self.last_command_time
        safe = self.guarded_command(command)
        with self.lock:
            if epoch != self.motion_epoch or command_time != self.last_command_time:
                return
            if self.stop_requested or self.navigation.active:
                safe = Twist()
        with cmd_pub_lock:
            _publish_cmd(self, safe)

    def _safety_cmd_loop(self):
        # Steady wall-clock 30 Hz publisher isolated from ROS executor stalls.
        period = 1.0 / 30.0
        next_tick = time.monotonic() + period
        while True:
            wait_s = max(0.0, next_tick - time.monotonic())
            if self.lease_shutdown.wait(wait_s):
                return
            now = time.monotonic()
            next_tick = now + period if now - next_tick > period * 2.0 else next_tick + period
            try:
                self.safety_tick()
            except Exception as exc:
                if not rclpy.ok():
                    return
                try:
                    self.get_logger().warn(f"Falha transitória no tick de comando de segurança: {exc}")
                except Exception:
                    pass

    def _record_lease_gap_ms(
        self,
        gap_ms: float,
        *,
        publish_ms: float = 0.0,
        lock_wait_ms: float = 0.0,
        sleep_overshoot_ms: float = 0.0,
    ) -> None:
        if not (isinstance(gap_ms, (int, float)) and math.isfinite(gap_ms) and gap_ms >= 0.0):
            return
        jitter_lock = getattr(self, '_lease_jitter_lock', None) or nullcontext()
        with jitter_lock:
            gaps = getattr(self, '_lease_gaps_ms', None)
            if gaps is None:
                gaps = deque(maxlen=400)
                self._lease_gaps_ms = gaps
            gaps.append(float(gap_ms))
            self._lease_tick_count = int(getattr(self, '_lease_tick_count', 0)) + 1
            if gap_ms > float(getattr(self, '_lease_max_ms', 0.0)):
                self._lease_max_ms = float(gap_ms)
            if gap_ms > 250.0:
                self._lease_over_250ms = int(getattr(self, '_lease_over_250ms', 0)) + 1
            if math.isfinite(publish_ms) and publish_ms > float(getattr(self, '_lease_max_publish_ms', 0.0)):
                self._lease_max_publish_ms = float(publish_ms)
            if math.isfinite(lock_wait_ms) and lock_wait_ms > float(getattr(self, '_lease_max_lock_wait_ms', 0.0)):
                self._lease_max_lock_wait_ms = float(lock_wait_ms)
            if math.isfinite(sleep_overshoot_ms) and sleep_overshoot_ms > float(getattr(self, '_lease_max_sleep_overshoot_ms', 0.0)):
                self._lease_max_sleep_overshoot_ms = float(sleep_overshoot_ms)

    def lease_jitter_snapshot(self) -> Dict[str, Any]:
        """Return rolling safety_lease tick-gap percentiles (ms) without touching self.lock."""
        jitter_lock = getattr(self, '_lease_jitter_lock', None) or nullcontext()
        with jitter_lock:
            samples = list(getattr(self, '_lease_gaps_ms', ()) or ())
            over_250 = int(getattr(self, '_lease_over_250ms', 0))
            max_all = float(getattr(self, '_lease_max_ms', 0.0))
            max_pub = float(getattr(self, '_lease_max_publish_ms', 0.0))
            max_lock = float(getattr(self, '_lease_max_lock_wait_ms', 0.0))
            max_sleep = float(getattr(self, '_lease_max_sleep_overshoot_ms', 0.0))
            total_ticks = int(getattr(self, '_lease_tick_count', 0))
        if not samples:
            return {
                'p50_ms': 0.0,
                'p95_ms': 0.0,
                'p99_ms': 0.0,
                'max_ms': round(max_all, 2),
                'window_max_ms': 0.0,
                'max_publish_ms': round(max_pub, 2),
                'max_lock_wait_ms': round(max_lock, 2),
                'max_sleep_overshoot_ms': round(max_sleep, 2),
                'count_over_250ms': over_250,
                'samples': 0,
                'total_ticks': total_ticks,
            }
        ordered = sorted(samples)
        n = len(ordered)

        def _pct(p: float) -> float:
            idx = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
            return round(ordered[idx], 2)

        return {
            'p50_ms': _pct(0.50),
            'p95_ms': _pct(0.95),
            'p99_ms': _pct(0.99),
            'max_ms': round(max(max_all, ordered[-1]), 2),
            'window_max_ms': round(ordered[-1], 2),
            'max_publish_ms': round(max_pub, 2),
            'max_lock_wait_ms': round(max_lock, 2),
            'max_sleep_overshoot_ms': round(max_sleep, 2),
            'count_over_250ms': over_250,
            'samples': n,
            'total_ticks': total_ticks,
        }

    def _lease_loop(self):
        # Authorization is independent from ROS callback scheduling and from
        # self.lock contention (mapping, perception, HTTP snapshots). Still a 100%
        # genuine deadman bound to live control state, stop_requested, and motion_epoch.
        if getattr(self, 'lease_pub', None) is None or not _may_publish_cmd(self):
            return  # shadow_mode / base_nav2: no safety-bridge lease is ever published
        period = 0.04  # 25 Hz (7.5x margin below 300 ms safety_bridge gateway_watchdog)
        next_tick = time.monotonic() + period
        last_publish_at = None
        last_warn_at = 0.0
        cached_key = None
        cached_msg = None
        lease_lock = getattr(self, '_lease_lock', None) or nullcontext()
        while True:
            target_tick = next_tick
            wait_s = max(0.0, target_tick - time.monotonic())
            if self.lease_shutdown.wait(wait_s):
                return
            now = time.monotonic()
            sleep_overshoot_ms = max(0.0, (now - target_tick) * 1000.0)
            next_tick = now + period if now - target_tick > period * 2.0 else target_tick + period
            try:
                t_pre_lock = time.monotonic()
                with lease_lock:
                    t_locked = time.monotonic()
                    enabled = (
                        not self.stop_requested
                        and not self.reset_in_progress
                        and not self.map_backup_in_progress
                    )
                    epoch = self.motion_epoch
                    key = (enabled, epoch)
                    if key != cached_key:
                        cached_key = key
                        cached_msg = String(data=json.dumps({'enabled': enabled, 'epoch': epoch}, separators=(',', ':')))
                    _publish_lease(self, cached_msg)
                    t_done = time.monotonic()
                if last_publish_at is not None:
                    gap_s = t_done - last_publish_at
                    recorder = getattr(self, '_record_lease_gap_ms', None)
                    if callable(recorder):
                        recorder(
                            gap_s * 1000.0,
                            publish_ms=(t_done - t_locked) * 1000.0,
                            lock_wait_ms=(t_locked - t_pre_lock) * 1000.0,
                            sleep_overshoot_ms=sleep_overshoot_ms,
                        )
                    if gap_s > 0.50 and (t_done - last_warn_at) >= 5.0:
                        last_warn_at = t_done
                        try:
                            self.get_logger().warn(
                                f"Atraso no loop de lease de segurança: {gap_s:.2f}s "
                                f"(sleep={sleep_overshoot_ms:.0f}ms lock={(t_locked - t_pre_lock)*1000.0:.0f}ms pub={(t_done - t_locked)*1000.0:.0f}ms)"
                            )
                        except Exception:
                            pass
                last_publish_at = t_done
            except Exception as exc:
                if not rclpy.ok():
                    return
                if (time.monotonic() - last_warn_at) >= 5.0:
                    last_warn_at = time.monotonic()
                    try:
                        self.get_logger().warn(f"Falha transitória ao publicar lease de segurança: {exc}")
                    except Exception:
                        pass

    def destroy_node(self):
        self.cancel_continuous_motion()
        self.lease_shutdown.set()
        self.lease_thread.join(timeout=1)
        cmd_thread = getattr(self, 'safety_cmd_thread', None)
        if cmd_thread is not None:
            cmd_thread.join(timeout=1)
        adapter = getattr(self, 'manual_pull_adapter', None)
        if adapter is not None:
            try:
                adapter.close()
            except Exception:
                pass
        return super().destroy_node()

    def register_camera_viewer(self, quality: Optional[int] = None) -> int:
        lock = getattr(self, "_camera_viewers_lock", None)
        with (lock if lock is not None else nullcontext()):
            prev = int(getattr(self, "_camera_viewers", 0))
            self._camera_viewers = prev + 1
            if quality is not None:
                q = max(45, min(95, int(quality)))
                quals = getattr(self, "_camera_viewer_qualities", None)
                if quals is None:
                    quals = []
                    self._camera_viewer_qualities = quals
                quals.append(q)
            count = self._camera_viewers
        if prev == 0:
            with getattr(self, "lock", nullcontext()):
                self._last_mjpeg_encode_time = 0.0
        return count

    def unregister_camera_viewer(self, quality: Optional[int] = None) -> int:
        lock = getattr(self, "_camera_viewers_lock", None)
        with (lock if lock is not None else nullcontext()):
            curr = int(getattr(self, "_camera_viewers", 0))
            self._camera_viewers = max(0, curr - 1)
            if quality is not None:
                q = max(45, min(95, int(quality)))
                quals = getattr(self, "_camera_viewer_qualities", None)
                if quals and q in quals:
                    quals.remove(q)
            return self._camera_viewers

    def _effective_mjpeg_quality(self) -> int:
        default_q = _mjpeg_quality_from_env()
        lock = getattr(self, "_camera_viewers_lock", None)
        with (lock if lock is not None else nullcontext()):
            quals = getattr(self, "_camera_viewer_qualities", None)
            if quals:
                return max(45, min(95, max(quals)))
        return default_q

    def add_camera_wakeup(self, callback) -> None:
        lock = getattr(self, "_camera_viewers_lock", None)
        with (lock if lock is not None else nullcontext()):
            listeners = getattr(self, "_camera_wakeups", None)
            if listeners is None:
                listeners = set()
                self._camera_wakeups = listeners
            listeners.add(callback)

    def remove_camera_wakeup(self, callback) -> None:
        lock = getattr(self, "_camera_viewers_lock", None)
        with (lock if lock is not None else nullcontext()):
            listeners = getattr(self, "_camera_wakeups", None)
            if listeners is not None:
                listeners.discard(callback)

    def _notify_camera_frame(self) -> None:
        lock = getattr(self, "_camera_viewers_lock", None)
        with (lock if lock is not None else nullcontext()):
            listeners = tuple(getattr(self, "_camera_wakeups", ()))
        for cb in listeners:
            try:
                cb()
            except Exception:
                pass

    @property
    def latest_jpeg_bytes(self) -> Optional[bytes]:
        lock = getattr(self, "lock", nullcontext())
        with lock:
            cached = getattr(self, "_latest_jpeg_bytes", None)
            if cached is not None:
                return cached
            frame = getattr(self, "latest_cv_frame", None)
            if frame is None:
                return None
            raw_seq = getattr(self, "_latest_raw_camera_seq", 0)
            frame_ref = frame
        quality = self._effective_mjpeg_quality()
        try:
            ret, buf = cv2.imencode(".jpg", frame_ref, [cv2.IMWRITE_JPEG_QUALITY, quality])
        except Exception as e:
            get_logger = getattr(self, "get_logger", None)
            if callable(get_logger):
                get_logger().warn(f"Erro ao codificar frame JPEG sob demanda: {e}")
            return None
        if not ret:
            return None
        jpeg = buf.tobytes()
        with lock:
            if getattr(self, "_latest_raw_camera_seq", 0) == raw_seq:
                self._latest_jpeg_bytes = jpeg
                self.camera_frame_seq = getattr(self, "camera_frame_seq", 0) + 1
                self._last_mjpeg_encode_time = time.monotonic()
                self.latest_camera_frame = (self.camera_frame_seq, jpeg)
        return jpeg

    @latest_jpeg_bytes.setter
    def latest_jpeg_bytes(self, value: Optional[bytes]) -> None:
        lock = getattr(self, "lock", nullcontext())
        with lock:
            self._latest_jpeg_bytes = value
            if value is not None:
                seq = getattr(self, "camera_frame_seq", 0)
                self.latest_camera_frame = (seq, value)
            else:
                self.latest_camera_frame = None

    def camera_callback(self, msg: Image):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            now = time.monotonic()
            viewers_lock = getattr(self, "_camera_viewers_lock", None)
            with (viewers_lock if viewers_lock is not None else nullcontext()):
                active_viewers = int(getattr(self, "_camera_viewers", 0))
            wants_encode = active_viewers > 0 or _mjpeg_always_encode()
            should_encode = wants_encode
            if should_encode:
                min_interval = 1.0 / float(_mjpeg_fps_from_env())
                last_enc = float(getattr(self, "_last_mjpeg_encode_time", 0.0))
                if last_enc > 0.0 and (now - last_enc) < min_interval:
                    should_encode = False
            if should_encode:
                quality = self._effective_mjpeg_quality()
                ret, buf = cv2.imencode(".jpg", cv_img, [cv2.IMWRITE_JPEG_QUALITY, quality])
                jpeg = buf.tobytes() if ret else None
                with getattr(self, "lock", nullcontext()):
                    self.latest_cv_frame = cv_img
                    self.last_camera_time = now
                    self._latest_raw_camera_seq = getattr(self, "_latest_raw_camera_seq", 0) + 1
                    if jpeg is not None:
                        self._latest_jpeg_bytes = jpeg
                        self.camera_frame_seq = getattr(self, "camera_frame_seq", 0) + 1
                        self._last_mjpeg_encode_time = now
                        self.latest_camera_frame = (self.camera_frame_seq, jpeg)
                    else:
                        self._latest_jpeg_bytes = None
                if jpeg is not None:
                    self._notify_camera_frame()
            else:
                with getattr(self, "lock", nullcontext()):
                    self.latest_cv_frame = cv_img
                    self.last_camera_time = now
                    self._latest_raw_camera_seq = getattr(self, "_latest_raw_camera_seq", 0) + 1
                    self._latest_jpeg_bytes = None
                    if not wants_encode:
                        self.latest_camera_frame = None
        except Exception as e:
            get_logger = getattr(self, "get_logger", None)
            if callable(get_logger):
                get_logger().warn(f"Erro no frame da câmera: {e}")

    def get_latest_frame_b64(self, width: int = 640, height: int = 480, quality: int = 75) -> Optional[str]:
        with self.lock:
            if self.latest_cv_frame is None:
                return None
            frame = self.latest_cv_frame.copy()
        try:
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            return base64.b64encode(buffer).decode("utf-8")
        except Exception as e:
            self.get_logger().warn(f"Erro ao codificar frame para base64: {e}")
            return None

    @property
    def latest_frame_b64(self) -> Optional[str]:
        return self.get_latest_frame_b64()

    def odom_callback(self, msg: Odometry):
        try:
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            lin_x = msg.twist.twist.linear.x
            ang_z = msg.twist.twist.angular.z
            vals = (p.x, p.y, p.z, q.x, q.y, q.z, q.w, lin_x, ang_z)
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
                return
            q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
            if not math.isfinite(q_norm) or abs(q_norm - 1.0) > 0.05:
                return
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            yaw = math.atan2(siny_cosp, cosy_cosp)
            if not math.isfinite(yaw):
                return
            stamp_ns = None
            stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
            if stamp is not None:
                sec = getattr(stamp, 'sec', None)
                nanosec = getattr(stamp, 'nanosec', None)
                if isinstance(sec, int) and isinstance(nanosec, int) and not isinstance(sec, bool) and not isinstance(nanosec, bool):
                    if sec < 0 or not 0 <= nanosec < 1_000_000_000:
                        return
                    candidate = sec * 1_000_000_000 + nanosec
                    if candidate > 0:
                        stamp_ns = candidate
        except AttributeError:
            return
        with self.lock:
            prev_stamp = getattr(self, '_last_odom_stamp_ns', None)
            if stamp_ns is not None and prev_stamp is not None and stamp_ns <= prev_stamp:
                return
            if stamp_ns is not None:
                self._last_odom_stamp_ns = stamp_ns
            self.odom_received = time.monotonic()
            x, y = float(p.x), float(p.y)
            self.current_x = x
            self.current_y = y
            self.current_yaw = yaw
            self.current_linear_speed = float(lin_x)
            self.current_angular_speed = float(ang_z)

            # Registra ponto de trajetória se deslocou pelo menos 0.20m
            dist = math.hypot(x - self.last_recorded_pos[0], y - self.last_recorded_pos[1])
            if dist >= 0.20 or not self.trajectory_points:
                self.last_recorded_pos = (x, y)
                self.trajectory_points.append({
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "yaw": round(yaw, 3),
                    "t": round(time.time(), 1)
                })
                if isinstance(self.trajectory_points, list) and len(self.trajectory_points) > 5000:
                    del self.trajectory_points[:-5000]

    def publish_twist(self, linear_x: float, angular_z: float, expected_epoch=None):
        cmd_pub_lock = getattr(self, '_cmd_pub_lock', None) or nullcontext()
        if not _may_publish_cmd(self):
            moving = bool(linear_x or angular_z)
            with self.lock:
                self.manual_command = Twist()
                if moving:
                    self.safety_reason = _direct_motion_block_reason(self)
            return not moving
        with self.lock:
            if expected_epoch is not None and expected_epoch!=self.motion_epoch:return False
            if self.navigation.active:
                return False
            pull_session = getattr(self, 'manual_pull_session', None)
            if pull_session is not None and pull_session.active and (linear_x or angular_z):
                self.safety_reason = "Assistência manual de porta ativa; solte e recolha o braço antes de mover"
                self.manual_command = Twist()
                with cmd_pub_lock:
                    _publish_cmd(self, Twist())
                return False
            twist = Twist()
            if not all(math.isfinite(v) for v in (linear_x, angular_z)):
                self.manual_command=twist
                with cmd_pub_lock:
                    _publish_cmd(self, twist)
                return False
            # ROS's native serializer requires built-in floats even for zero.
            # Skills/recovery may pass integer 0; do not let it reach Vector3.
            twist.linear.x=float(max(-.25,min(.35,linear_x)))
            twist.angular.z=float(max(-.5,min(.5,angular_z)))
            self.last_command_time=time.monotonic()
            self.manual_command=twist
            epoch=self.motion_epoch
        safe=self.guarded_command(twist)
        with self.lock:
            if epoch!=self.motion_epoch or self.manual_command is not twist:return False
            if self.stop_requested or self.navigation.active:safe=Twist()
            with cmd_pub_lock:
                _publish_cmd(self, safe)
            return (not (linear_x or angular_z)) or bool(safe.linear.x or safe.angular.z)

    def stop_robot(self):
        # Signal continuous cruise cancellation non-blockingly FIRST, revoke lease &
        # zero velocity immediately (< 1 ms), then join cruise thread cleanly.
        cancel_ev = getattr(self, '_cruise_cancel', None)
        if cancel_ev is not None:
            cancel_ev.set()
        lease_lock = getattr(self, '_lease_lock', None) or nullcontext()
        cmd_pub_lock = getattr(self, '_cmd_pub_lock', None) or nullcontext()
        with self.lock:
            self._cruise_active = False
            with lease_lock:
                self.stop_requested = True
                revoked_epoch = self.motion_epoch
                self.motion_epoch += 1
                _publish_lease(self, {'enabled': False, 'epoch': revoked_epoch})
            self.last_control_release = None
            adapter = getattr(self, 'manual_pull_adapter', None)
            if adapter is not None:
                adapter.on_estop()
            else:
                pull_session = getattr(self, 'manual_pull_session', None)
                if pull_session is not None:
                    pull_session.interrupt('estop')
            self.safety_reason = "Parada travada"
            if hasattr(self, "exploration"):
                self.exploration.cancel_event.set()
            self.manual_command = Twist()
            self.mission_proposal = None
            with cmd_pub_lock:
                _publish_cmd(self, Twist())
            self.navigation.cancel()
        if callable(getattr(self, 'cancel_continuous_motion', None)):
            self.cancel_continuous_motion(join_timeout=0.25)

    def resume_robot(self):
        if callable(getattr(self, 'cancel_continuous_motion', None)):
            self.cancel_continuous_motion()
        lease_lock = getattr(self, '_lease_lock', None) or nullcontext()
        with self.lock:
            if getattr(self, 'reset_in_progress', False) or getattr(self,'map_backup_in_progress',False) or time.monotonic() - self.last_scan_time > .5 or self.navigation.active:
                return False
            # Bridge heartbeat gates release only when the bridge owns actuation;
            # with base_nav2/shadow the HMI writes no Twist and no lease.
            if _bridge_required(self) and time.monotonic()-self.safety_bridge_time>.5:return False
            with lease_lock:
                released_from = self.motion_epoch if self.stop_requested else None
                self.stop_requested = False
                self.motion_epoch+=1
                self.last_control_release = (released_from,self.motion_epoch) if released_from is not None else None
                _publish_lease(self, {'enabled':True,'epoch':self.motion_epoch})
            self.safety_reason = "Controle liberado; sensores serão reavaliados a cada comando"
            return True

    def is_continuous_motion_active(self) -> bool:
        with self.lock:
            return bool(
                getattr(self, '_cruise_active', False)
                and not self.stop_requested
                and getattr(self, '_cruise_epoch', None) == self.motion_epoch
            )

    def cancel_continuous_motion(self, *, join_timeout: float = 0.0) -> None:
        thread = None
        with self.lock:
            ev = getattr(self, '_cruise_cancel', None)
            if ev is not None:
                ev.set()
            self._cruise_active = False
            self._cruise_epoch = None
            self._cruise_steer_remaining_rad = 0.0
            thread = getattr(self, '_cruise_thread', None)
        if join_timeout > 0.0 and thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=join_timeout)

    def steer_continuous(self, angle_rad: float, expected_epoch=None):
        """Queue an odometry-closed steering adjustment into an active continuous cruise."""
        if not math.isfinite(angle_rad) or not (0.0 < abs(angle_rad) <= math.pi):
            return False, "Ângulo de direção inválido."
        with self.lock:
            epoch = self.motion_epoch
            if expected_epoch is not None and epoch != expected_epoch:
                return False, "Comando anterior à parada descartado."
            if not (getattr(self, '_cruise_active', False) and getattr(self, '_cruise_epoch', None) == epoch):
                return False, "Nenhum deslocamento contínuo ativo."
            cur = float(getattr(self, '_cruise_steer_remaining_rad', 0.0))
            self._cruise_steer_remaining_rad = max(-math.pi, min(math.pi, cur + float(angle_rad)))
            total_deg = abs(math.degrees(self._cruise_steer_remaining_rad))
        direction = "esquerda" if angle_rad > 0 else "direita"
        return True, f"Ajustando {abs(math.degrees(angle_rad)):.0f}° para a {direction} (acumulado {total_deg:.0f}°) em movimento contínuo."

    def start_continuous_motion(
        self,
        linear_x: float = 0.25,
        angular_z: float = 0.0,
        expected_epoch=None,
        on_stop=None,
    ):
        """Drive continuously until stopped by the user or by safety/obstacle sensors."""
        if not all(math.isfinite(v) for v in (linear_x, angular_z)):
            return False, "Velocidade inválida para deslocamento contínuo."
        if not _may_publish_cmd(self):
            reason = _direct_motion_block_reason(self)
            with self.lock:
                self.safety_reason = reason
            return False, reason
        single_lidar = _single_lidar(self)
        if single_lidar and not (linear_x >= SINGLE_LIDAR_REVERSE_EPS):
            with self.lock:
                self.safety_reason = SINGLE_LIDAR_REVERSE_REASON
            return False, SINGLE_LIDAR_REVERSE_REASON
        with self.lock:
            epoch = self.motion_epoch
            if expected_epoch is not None and epoch != expected_epoch:
                return False, "Comando anterior à parada descartado."
            if self.stop_requested:
                return False, "Parada ativa; libere o controle explicitamente."
            if self.navigation.active:
                return False, "Nav2 está navegando; o movimento contínuo foi bloqueado."
            bridge_status = getattr(self, 'safety_bridge_status', None)
            if bridge_status in BRIDGE_EXTERNAL_LATCH_STATUSES:
                return False, f"Ponte de segurança travou a parada ({bridge_status}); libere o controle."
            if linear_x > 0.0 and self.frontal_distance < 0.80:
                return False, f"Obstáculo detectado a {self.frontal_distance:.2f} m à frente; movimento bloqueado."

        self.cancel_continuous_motion(join_timeout=0.4)

        try:
            _publish_accepts_epoch = 'expected_epoch' in inspect.signature(self.publish_twist).parameters
        except (TypeError, ValueError):
            _publish_accepts_epoch = False

        def _publish(vx, wz):
            if _publish_accepts_epoch:
                return self.publish_twist(vx, wz, expected_epoch=epoch)
            return self.publish_twist(vx, wz)

        cancel_ev = threading.Event()
        with self.lock:
            if self.stop_requested or self.motion_epoch != epoch:
                return False, "Comando anterior à parada descartado."
            self._cruise_cancel = cancel_ev
            self._cruise_active = True
            self._cruise_epoch = epoch
            self._cruise_linear_x = float(linear_x)
            self._cruise_steer_remaining_rad = 0.0
            self.motion_progress = {
                'status': 'running',
                'mode': 'continuous',
                'requested_m': None,
                'traveled_m': 0.0,
                'detail': 'Avançando continuamente até ordem de parada ou sensor de obstáculo',
            }

        def _cruise_loop():
            rate = 10.0
            interval = 1.0 / rate
            with self.lock:
                prev_x, prev_y, prev_yaw = self.current_x, self.current_y, self.current_yaw
            travelled = 0.0
            waiting_since = None
            stop_notice = None
            stopped_ok = False
            try:
                while not cancel_ev.is_set():
                    tick_start = time.monotonic()
                    with self.lock:
                        if self.stop_requested or self.motion_epoch != epoch or self.navigation.active:
                            stopped_ok = True
                            break
                        dist = self.frontal_distance
                        left_d = float(getattr(self, 'left_distance', 999.0))
                        right_d = float(getattr(self, 'right_distance', 999.0))
                        cx, cy, cyaw = self.current_x, self.current_y, self.current_yaw
                        odom_at = self.odom_received
                        scans_snap = dict(self.scan_times)
                        bridge_status = self.safety_bridge_status
                        bridge_time = self.safety_bridge_time
                        steer_rem = float(getattr(self, '_cruise_steer_remaining_rad', 0.0))
                        base_vx = float(getattr(self, '_cruise_linear_x', linear_x))

                    step_dist = math.hypot(cx - prev_x, cy - prev_y)
                    dyaw = math.atan2(math.sin(cyaw - prev_yaw), math.cos(cyaw - prev_yaw))
                    prev_x, prev_y, prev_yaw = cx, cy, cyaw
                    if step_dist < 1.5:
                        travelled += step_dist
                    if abs(steer_rem) > 0.0:
                        if (steer_rem > 0 and dyaw > 0) or (steer_rem < 0 and dyaw < 0):
                            new_rem = steer_rem - dyaw
                            if (steer_rem > 0 and new_rem <= math.radians(1.5)) or (
                                steer_rem < 0 and new_rem >= -math.radians(1.5)
                            ):
                                new_rem = 0.0
                        else:
                            new_rem = steer_rem
                        with self.lock:
                            # Preserve any concurrent steer added during this tick
                            delta_applied = new_rem - steer_rem
                            updated = float(getattr(self, '_cruise_steer_remaining_rad', 0.0)) + delta_applied
                            if abs(updated) <= math.radians(1.5):
                                updated = 0.0
                            self._cruise_steer_remaining_rad = updated
                            steer_rem = updated

                    with self.lock:
                        self.motion_progress['traveled_m'] = round(travelled, 3)

                    now = time.monotonic()
                    turning = abs(steer_rem) > math.radians(1.5)
                    required = ('front',) if single_lidar else (('front', 'rear') if base_vx < 0 or turning else ('front',))
                    stale = (now - odom_at > 0.5) or any(now - scans_snap.get(k, 0.0) > 0.5 for k in required)
                    if stale:
                        _publish(0.0, 0.0)
                        waiting_since = waiting_since or now
                        with self.lock:
                            self.motion_progress.update(
                                status='waiting_sensors',
                                detail='Parado aguardando odometria e sensores recentes',
                            )
                        if now - waiting_since > 5.0:
                            stop_notice = f"Sensores indisponíveis por 5 s; parei após {travelled:.2f} m."
                            break
                        cancel_ev.wait(interval)
                        continue
                    waiting_since = None

                    if bridge_status in BRIDGE_EXTERNAL_LATCH_STATUSES:
                        stop_notice = f"Ponte de segurança interrompeu o movimento após {travelled:.2f} m: {bridge_status}. Libere o controle para continuar."
                        break

                    if now - bridge_time > 0.5 or bridge_status in {
                        'gateway_watchdog', 'recovering_link', 'sensor_watchdog',
                        'odom_watchdog', 'odom_tf_watchdog', 'command_watchdog', 'raw_command_watchdog',
                    }:
                        with self.lock:
                            self.motion_progress.update(
                                status='waiting_control',
                                detail='Ponte mantém os motores parados até comunicação e sensores estabilizarem',
                            )
                    else:
                        with self.lock:
                            self.motion_progress.update(
                                status='running',
                                detail=(
                                    f'Ajustando direção ({abs(math.degrees(steer_rem)):.0f}°) em movimento contínuo'
                                    if turning else 'Avançando continuamente até ordem de parada ou sensor'
                                ),
                            )

                    if base_vx > 0.0 and dist < 0.80:
                        self.get_logger().warn(f"Obstáculo próximo a {dist:.2f}m no modo contínuo! Parando.")
                        stop_notice = f"🛑 Frenagem automática ativada: obstáculo a {dist:.2f} m à frente após {travelled:.2f} m."
                        break

                    if turning:
                        sign = 1.0 if steer_rem > 0.0 else -1.0
                        wz_cmd = sign * min(0.38, max(0.14, abs(steer_rem) * 1.4))
                        # Keep gentle forward roll while steering when corridor ahead is clear.
                        vx_cmd = min(base_vx, 0.14) if (base_vx > 0.0 and dist >= 1.15) else 0.0
                    else:
                        vx_cmd = base_vx
                        wz_cmd = float(angular_z)
                        # Gentle doorway/corridor lateral centering assist during straight forward cruise:
                        # compensates asymmetric left FOOTPRINT (+0.42 m vs -0.33 m right) when one jamb
                        # is tight (< 0.28 m margin) while the opposite side has ample clearance (>= 0.45 m).
                        # Never triggers in narrow doorways where BOTH sides are tight, and every Twist
                        # remains strictly collision-checked by guarded_command + SafetyNavigationBridge.
                        if base_vx > 0.0 and abs(wz_cmd) < 1e-4 and dist >= 1.10:
                            if math.isfinite(left_d) and math.isfinite(right_d) and left_d > 0.0 and right_d > 0.0:
                                left_margin = left_d - float(FOOTPRINT[3])
                                right_margin = right_d - abs(float(FOOTPRINT[2]))
                                if left_margin < 0.28 and right_margin >= 0.45 and (right_margin - left_margin) >= 0.22:
                                    bias = min(0.16, max(0.06, (0.28 - left_margin) * 0.8))
                                    wz_cmd = -bias  # gently steer right away from tight left jamb
                                    vx_cmd = min(vx_cmd, 0.18)
                                elif right_margin < 0.28 and left_margin >= 0.45 and (left_margin - right_margin) >= 0.22:
                                    bias = min(0.16, max(0.06, (0.28 - right_margin) * 0.8))
                                    wz_cmd = bias  # gently steer left away from tight right jamb
                                    vx_cmd = min(vx_cmd, 0.18)

                    if not _publish(vx_cmd, wz_cmd):
                        recovered_nudge = False
                        if turning and vx_cmd > 0.0 and _publish(0.0, wz_cmd):
                            recovered_nudge = True
                        elif not turning and base_vx > 0.0 and dist >= 1.05:
                            if math.isfinite(left_d) and math.isfinite(right_d) and left_d > 0.0 and right_d > 0.0:
                                left_margin = left_d - float(FOOTPRINT[3])
                                right_margin = right_d - abs(float(FOOTPRINT[2]))
                                if left_margin < 0.24 and right_margin >= 0.45 and _publish(min(base_vx, 0.12), -0.18):
                                    recovered_nudge = True
                                elif right_margin < 0.24 and left_margin >= 0.45 and _publish(min(base_vx, 0.12), 0.18):
                                    recovered_nudge = True
                        if not recovered_nudge:
                            with self.lock:
                                reason = self.safety_reason
                            stop_notice = f"🛑 Frenagem de segurança após {travelled:.2f} m: {reason}"
                            break

                    elapsed = time.monotonic() - tick_start
                    wait_s = max(0.0, interval - elapsed)
                    if wait_s > 0.0:
                        cancel_ev.wait(wait_s)
            finally:
                try:
                    _publish(0.0, 0.0)
                except Exception:
                    pass
                with self.lock:
                    if getattr(self, '_cruise_cancel', None) is cancel_ev:
                        self._cruise_active = False
                        self._cruise_epoch = None
                        self._cruise_steer_remaining_rad = 0.0
                    self.last_decision['traveled_distance_m'] = round(travelled, 3)
                    final_detail = stop_notice or (
                        f"Movimento contínuo encerrado após {travelled:.2f} m."
                    )
                    self.motion_progress.update(
                        status='completed' if stopped_ok else 'interrupted',
                        traveled_m=round(travelled, 3),
                        detail=final_detail,
                    )
                if stop_notice and callable(on_stop):
                    try:
                        on_stop(stop_notice)
                    except Exception:
                        pass

        thread = threading.Thread(target=_cruise_loop, name='nara-continuous-cruise', daemon=True)
        with self.lock:
            self._cruise_thread = thread
        thread.start()
        return True, (
            "▶️ Avançando continuamente para frente. Diga \"pare\" para parar ou "
            "\"esquerda\"/\"direita\" para ajustar a direção (os sensores param automaticamente diante de obstáculos)."
        )

    def execute_motion(self, linear_x: float, angular_z: float, duration: float,
                       distance_m: Optional[float] = None, expected_epoch=None):
        if hasattr(self, 'cancel_continuous_motion'):
            self.cancel_continuous_motion(join_timeout=0.3)
        with self.lock:
            epoch = self.motion_epoch
            if expected_epoch is not None and epoch != expected_epoch:
                return False, "Comando anterior à parada descartado."
            start_x, start_y, start_yaw = self.current_x, self.current_y, self.current_yaw
        if not _may_publish_cmd(self):
            reason = _direct_motion_block_reason(self)
            with self.lock:
                self.safety_reason = reason
            return False, reason
        single_lidar = _single_lidar(self)
        if single_lidar and not (linear_x >= SINGLE_LIDAR_REVERSE_EPS):
            with self.lock:
                self.safety_reason = SINGLE_LIDAR_REVERSE_REASON
            return False, SINGLE_LIDAR_REVERSE_REASON
        try:
            _publish_accepts_epoch = 'expected_epoch' in inspect.signature(self.publish_twist).parameters
        except (TypeError, ValueError):
            _publish_accepts_epoch = False

        def _publish(vx, wz):
            if _publish_accepts_epoch:
                return self.publish_twist(vx, wz, expected_epoch=epoch)
            return self.publish_twist(vx, wz)

        if distance_m is not None:
            from backend.agent.units import MAX_DISTANCE_M
            distance_m = float(distance_m)
            if not math.isfinite(distance_m) or distance_m < 0 or distance_m > MAX_DISTANCE_M:
                return False, f"Distância rejeitada pelo limite do controlador (0 a {MAX_DISTANCE_M:g} m)."
            if distance_m == 0:
                _publish(0.0, 0.0)
                return True, "Movimento concluído: 0,00 m de 0,00 m."
        rate = 10
        # Giros continuam sendo temporizados. Movimentos lineares com uma
        # distância explícita encerram pela odometria, nunca pelo tempo.
        # O valor publicado é um limite de velocidade; a dinâmica simulada
        # pode entregar menos velocidade por ciclo. Use uma expectativa
        # conservadora de 0,08 m/s e margem de 15 s para que a meta de 4 m
        # não seja encerrada na metade por um timeout de 24 s.
        timeout = max(float(duration), distance_m / .08 + 15.0) if distance_m is not None else float(duration)
        steps = max(1, int(timeout * rate))
        interval = 1.0 / rate
        travelled = 0.0
        waiting_since=None
        last_progress=time.monotonic();last_distance=0.
        next_step = last_progress
        def _sleep_step():
            nonlocal next_step
            now_sleep = time.monotonic()
            next_step += interval
            if next_step <= now_sleep:
                next_step = now_sleep
                return
            sleep_s = min(interval, next_step - now_sleep)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
        with self.lock:
            self.motion_progress={'status':'running','requested_m':distance_m,'traveled_m':0.}
        def finish(ok, message):
            _publish(0.,0.)
            with self.lock:
                self.last_decision['traveled_distance_m']=round(travelled,3)
                self.motion_progress.update(status='completed' if ok else 'interrupted',traveled_m=round(travelled,3),detail=message)
            return ok,message
        for _ in range(steps):
            with self.lock:
                stopped_now = self.stop_requested or epoch != self.motion_epoch
                dist = self.frontal_distance
                dx = self.current_x - start_x
                dy = self.current_y - start_y
                yaw0 = start_yaw
                odom_at = self.odom_received
                scans_snap = dict(self.scan_times)
                bridge_status = self.safety_bridge_status
                bridge_time = self.safety_bridge_time
            if stopped_now:
                return finish(False, f"Movimento cancelado pela parada após {travelled:.2f} m de {distance_m if distance_m is not None else 0:.2f} m.")
            # Projeção no eixo inicial evita contar uma rotação ou um desvio
            # lateral como se fosse avanço solicitado.
            signed_progress = dx * math.cos(yaw0) + dy * math.sin(yaw0)
            travelled = max(0.0, signed_progress if linear_x >= 0 else -signed_progress)
            with self.lock:
                self.motion_progress['traveled_m']=round(travelled,3)
            now=time.monotonic()
            if travelled-last_distance>.02:last_progress=now;last_distance=travelled
            required=('front',) if single_lidar else (('front','rear') if linear_x<0 or angular_z else ('front',))
            stale=(now-odom_at>.5 or any(now-scans_snap[k]>.5 for k in required))
            if stale:
                _publish(0.,0.)
                waiting_since=waiting_since or now
                with self.lock:
                    self.motion_progress.update(status='waiting_sensors',detail='Parado aguardando odometria e sensores recentes')
                if now-waiting_since>5:
                    return finish(False,f'Sensores indisponíveis por 5 s; avancei {travelled:.2f} m de {distance_m or 0:.2f} m.')
                _sleep_step();continue
            waiting_since=None
            with self.lock:
                self.motion_progress.update(status='running',detail='Executando a distância solicitada')
            if bridge_status in {'estop', 'estop_handshake_required', 'gateway_watchdog_latched', 'rogue_cmd_vel_publisher'}:
                return finish(False,f'Ponte de segurança interrompeu o movimento após {travelled:.2f} m: {bridge_status}. Libere o controle para uma nova missão.')
            if now-bridge_time>.5 or bridge_status in {
                'gateway_watchdog', 'recovering_link', 'sensor_watchdog',
                'odom_watchdog', 'odom_tf_watchdog', 'command_watchdog', 'raw_command_watchdog',
            }:
                with self.lock:
                    self.motion_progress.update(status='waiting_control',detail='Ponte mantém os motores parados até comunicação e sensores estabilizarem')
            if distance_m is not None and now-last_progress>10:
                return finish(False,f'Sem progresso por 10 s; avancei {travelled:.2f} m de {distance_m:.2f} m. Verifique a passagem e o estado do controlador.')
            if distance_m is not None and travelled >= distance_m:
                return finish(True, f"Movimento concluído: {travelled:.2f} m de {distance_m:.2f} m.")
            # Trava reflexiva de frenagem de emergência (frontal e traseira)
            if linear_x > 0.0 and dist < 0.80:
                self.get_logger().warn(f"Obstáculo próximo a {dist:.2f}m! Parando.")
                # Obstacle braking stops this action. It does not consume an
                # emergency latch: a subsequent reverse remains independently
                # checked against fresh rear sensors and the swept footprint.
                return finish(False, f"Frenagem automática ativada (obstáculo a {dist:.2f}m); avanço medido {travelled:.2f} m de {distance_m or 0:.2f} m.")
            if linear_x < 0.0 and not single_lidar:
                with self.lock:
                    rear_dist = float(getattr(self, 'rear_distance', 999.0))
                if math.isfinite(rear_dist) and rear_dist < 0.55:
                    self.get_logger().warn(f"Obstáculo traseiro próximo a {rear_dist:.2f}m! Parando ré.")
                    return finish(False, f"Frenagem automática traseira ativada (obstáculo a {rear_dist:.2f}m atrás); recuo medido {travelled:.2f} m de {distance_m or 0:.2f} m.")
                
            if not _publish(linear_x, angular_z):
                with self.lock:
                    reason=self.safety_reason
                return finish(False, f"Movimento interrompido após {travelled:.2f} m de {distance_m or 0:.2f} m: {reason}")
            _sleep_step()
        _publish(0.0, 0.0)
        with self.lock:
            self.last_decision["traveled_distance_m"] = round(travelled, 3)
        if distance_m is not None:
            return finish(False, f"Tempo limite atingido: percorri {travelled:.2f} m de {distance_m:.2f} m.")
        return finish(True, "Movimento temporizado concluído.")

    def execute_arc_motion(
        self,
        linear_direction: Literal['forward', 'backward'],
        turn_direction: Literal['left', 'right'],
        distance_m: float = 0.70,
        angle_deg: float = 35.0,
        expected_epoch=None,
    ):
        """Execute a collision-gated 2-DOF curved arc (forward or reverse + left/right).

        Continuously enforces rear-LiDAR & lateral obstacle clearance plus swept-box
        collision gating on every 10 Hz control tick, closing on real odometry.
        """
        if hasattr(self, 'cancel_continuous_motion'):
            self.cancel_continuous_motion(join_timeout=0.3)
        is_reverse = linear_direction == 'backward'
        with self.lock:
            epoch = self.motion_epoch
            if expected_epoch is not None and epoch != expected_epoch:
                return False, "Comando anterior à parada descartado."
            start_x, start_y, start_yaw = self.current_x, self.current_y, self.current_yaw
        if not _may_publish_cmd(self):
            reason = _direct_motion_block_reason(self)
            with self.lock:
                self.safety_reason = reason
            return False, reason
        single_lidar = _single_lidar(self)
        if single_lidar and is_reverse:
            with self.lock:
                self.safety_reason = SINGLE_LIDAR_REVERSE_REASON
            return False, SINGLE_LIDAR_REVERSE_REASON
        if not (isinstance(distance_m, (int, float)) and math.isfinite(distance_m) and 0.25 <= float(distance_m) <= 3.0):
            return False, "Distância de curva fora do limite seguro (0,25 a 3,0 m)."
        if not (isinstance(angle_deg, (int, float)) and math.isfinite(angle_deg) and 15.0 <= float(angle_deg) <= 90.0):
            return False, "Ângulo de curva fora do limite seguro (15° a 90°)."

        target_dist = float(distance_m)
        target_rad = math.radians(float(angle_deg))
        linear_x = -0.18 if is_reverse else 0.22
        w_mag = max(0.18, min(0.42, abs(linear_x) * target_rad / max(0.30, target_dist)))
        # Differential-drive curvature sign: y(t) ~ 0.5 * v * w * t^2
        # Forward + left -> v>0, w>0; Reverse + left -> v<0, w<0 (swings rear to +y left!).
        if is_reverse:
            angular_z = -w_mag if turn_direction == 'left' else w_mag
        else:
            angular_z = w_mag if turn_direction == 'left' else -w_mag

        try:
            _publish_accepts_epoch = 'expected_epoch' in inspect.signature(self.publish_twist).parameters
        except (TypeError, ValueError):
            _publish_accepts_epoch = False

        def _publish(vx, wz):
            if _publish_accepts_epoch:
                return self.publish_twist(vx, wz, expected_epoch=epoch)
            return self.publish_twist(vx, wz)

        rate = 10
        interval = 1.0 / rate
        timeout = max(10.0, target_dist / 0.08 + 12.0)
        steps = max(1, int(timeout * rate))
        prev_x, prev_y, prev_yaw = start_x, start_y, start_yaw
        arc_travelled = 0.0
        turned_rad = 0.0
        waiting_since = None
        last_progress = time.monotonic()
        last_arc = 0.0
        last_yaw_prog = 0.0
        next_step = last_progress

        def _sleep_step():
            nonlocal next_step
            now_sleep = time.monotonic()
            next_step += interval
            if next_step <= now_sleep:
                next_step = now_sleep
                return
            sleep_s = min(interval, next_step - now_sleep)
            if sleep_s > 0.0:
                time.sleep(sleep_s)

        with self.lock:
            self.motion_progress = {
                'status': 'running',
                'requested_m': round(target_dist, 2),
                'traveled_m': 0.0,
                'detail': 'Executando manobra curva controlada',
            }

        def finish(ok, message):
            _publish(0.0, 0.0)
            with self.lock:
                chord = math.hypot(self.current_x - start_x, self.current_y - start_y)
                self.last_decision['traveled_distance_m'] = round(arc_travelled, 3)
                self.last_decision['arc_chord_m'] = round(chord, 3)
                self.last_decision['turned_angle_deg'] = round(math.degrees(turned_rad), 2)
                self.motion_progress.update(
                    status='completed' if ok else 'interrupted',
                    traveled_m=round(arc_travelled, 3),
                    detail=message,
                )
            return ok, message

        side_pt = 'esquerda' if turn_direction == 'left' else 'direita'
        dir_pt = 'de ré' if is_reverse else 'para frente'
        for _ in range(steps):
            with self.lock:
                stopped_now = self.stop_requested or epoch != self.motion_epoch
                cur_x, cur_y, cur_yaw = self.current_x, self.current_y, self.current_yaw
                front_dist = float(getattr(self, 'frontal_distance', 999.0))
                rear_dist = float(getattr(self, 'rear_distance', 999.0))
                rear_left_dist = float(getattr(self, 'rear_left_distance', 999.0))
                rear_right_dist = float(getattr(self, 'rear_right_distance', 999.0))
                left_dist = float(getattr(self, 'left_distance', 999.0))
                right_dist = float(getattr(self, 'right_distance', 999.0))
                odom_at = self.odom_received
                scans_snap = dict(self.scan_times)
                bridge_status = self.safety_bridge_status
                bridge_time = self.safety_bridge_time
            if stopped_now:
                return finish(False, f"Manobra curva cancelada pela parada após {arc_travelled:.2f} m e {math.degrees(turned_rad):.1f}°.")
            step_ds = math.hypot(cur_x - prev_x, cur_y - prev_y)
            step_dyaw = abs(math.atan2(math.sin(cur_yaw - prev_yaw), math.cos(cur_yaw - prev_yaw)))
            arc_travelled += step_ds
            turned_rad += step_dyaw
            prev_x, prev_y, prev_yaw = cur_x, cur_y, cur_yaw
            with self.lock:
                self.motion_progress['traveled_m'] = round(arc_travelled, 3)

            now = time.monotonic()
            if (arc_travelled - last_arc > 0.02) or (turned_rad - last_yaw_prog > 0.02):
                last_progress = now
                last_arc = arc_travelled
                last_yaw_prog = turned_rad

            required = ('front',) if single_lidar else ('front', 'rear')
            stale = (now - odom_at > 0.5 or any(now - scans_snap.get(k, 0.0) > 0.5 for k in required))
            if stale:
                _publish(0.0, 0.0)
                waiting_since = waiting_since or now
                if now - waiting_since > 5.0:
                    return finish(False, f"Sensores indisponíveis por 5 s; manobra interrompida após {arc_travelled:.2f} m e {math.degrees(turned_rad):.1f}°.")
                _sleep_step()
                continue
            waiting_since = None

            if bridge_status in {'estop', 'estop_handshake_required', 'gateway_watchdog_latched', 'rogue_cmd_vel_publisher'}:
                return finish(False, f"Ponte de segurança interrompeu a manobra curva após {arc_travelled:.2f} m: {bridge_status}.")
            if now - last_progress > 8.0:
                return finish(False, f"Sem progresso na manobra curva por 8 s após {arc_travelled:.2f} m e {math.degrees(turned_rad):.1f}°.")

            # Completion check: require both real linear arc and real yaw progress
            if (
                (arc_travelled >= target_dist and turned_rad >= target_rad * 0.75)
                or (turned_rad >= target_rad and arc_travelled >= target_dist * 0.75)
                or arc_travelled >= target_dist * 1.35
                or turned_rad >= target_rad * 1.35
            ):
                return finish(
                    True,
                    f"Manobra {dir_pt} para a {side_pt} concluída: {arc_travelled:.2f} m e {math.degrees(turned_rad):.1f}°.",
                )

            # Mandatory obstacle braking (rear ±75° bumper + swinging rear corner + lateral on reverse; frontal on forward)
            if is_reverse:
                if math.isfinite(rear_dist) and rear_dist < 0.55:
                    self.get_logger().warn(f"Obstáculo traseiro a {rear_dist:.2f}m durante curva de ré! Parando.")
                    return finish(
                        False,
                        f"Frenagem automática traseira ativada (obstáculo a {rear_dist:.2f}m atrás); manobra medida {arc_travelled:.2f} m e {math.degrees(turned_rad):.1f}°.",
                    )
                rear_corner = rear_left_dist if turn_direction == 'left' else rear_right_dist
                if math.isfinite(rear_corner) and rear_corner < 0.45:
                    self.get_logger().warn(f"Obstáculo no canto traseiro ({side_pt}) a {rear_corner:.2f}m durante curva de ré! Parando.")
                    return finish(
                        False,
                        f"Frenagem automática traseira ativada (obstáculo no canto traseiro à {side_pt} a {rear_corner:.2f}m); manobra medida {arc_travelled:.2f} m e {math.degrees(turned_rad):.1f}°.",
                    )
                side_clear = left_dist if turn_direction == 'left' else right_dist
                if math.isfinite(side_clear) and 0.0 < side_clear < 0.40:
                    self.get_logger().warn(f"Obstáculo lateral ({side_pt}) a {side_clear:.2f}m durante curva de ré! Parando.")
                    return finish(
                        False,
                        f"Frenagem automática lateral ativada (obstáculo à {side_pt} a {side_clear:.2f}m); manobra medida {arc_travelled:.2f} m e {math.degrees(turned_rad):.1f}°.",
                    )
            else:
                if math.isfinite(front_dist) and front_dist < 0.80:
                    self.get_logger().warn(f"Obstáculo frontal a {front_dist:.2f}m durante curva! Parando.")
                    return finish(
                        False,
                        f"Frenagem automática frontal ativada (obstáculo a {front_dist:.2f}m); manobra medida {arc_travelled:.2f} m e {math.degrees(turned_rad):.1f}°.",
                    )

            if not _publish(linear_x, angular_z):
                with self.lock:
                    reason = self.safety_reason
                return finish(
                    False,
                    f"Manobra curva interrompida após {arc_travelled:.2f} m e {math.degrees(turned_rad):.1f}°: {reason}",
                )
            _sleep_step()

        return finish(False, f"Tempo limite da manobra curva atingido: {arc_travelled:.2f} m e {math.degrees(turned_rad):.1f}°.")


# ==============================================================================
# Orquestrador LangGraph com Ollama + Servidor Web Integrado
# ==============================================================================
from backend.agent.graph import NaraAgentSystem

# ==============================================================================
# Execução Principal (CLI Interativo + Web Server)
# ==============================================================================
def main():
    rclpy.init()
    robot_name = sys.argv[1] if len(sys.argv) > 1 else "alfa"
    
    ros_node = NaraRosNode(robot_codename=robot_name)
    
    def spin_ros():
        # All heavy work (door CV, RGB-D fusion, VLM, lease/cmd loops, HTTP) runs
        # in dedicated worker threads; SingleThreadedExecutor eliminates Jazzy
        # MultiThreadedExecutor's GIL-thrashing ~30-60% spin under /clock + /tf.
        executor = SingleThreadedExecutor()
        executor.add_node(ros_node)
        try:
            executor.spin()
        except Exception as exc:
            ros_node.get_logger().error(f'ROS executor stopped: {exc}')
        finally:
            executor.shutdown()
            
    spin_thread = threading.Thread(target=spin_ros, daemon=True)
    spin_thread.start()
    
    from backend.people import PEOPLE
    PEOPLE.start(ros_node)
    agent_system = NaraAgentSystem(ros_node)
    
    # Inicia o Servidor Web com Dashboard em Tempo Real (Three.js 3D + LangGraph Visualizer)
    bind_host = os.getenv("NARA_BIND_HOST", "127.0.0.1")
    start_web_server(ros_node, agent_system, host=bind_host, port=8000)
    
    print("\n" + "=" * 70)
    print("🤖 NOBLENARA AGENT PLATFORM - LangGraph + ROS 2 + VLM + 3D Dashboard")
    print("=" * 70)
    print(f"📊 Dashboard Web em Tempo Real: http://localhost:8000")
    print("Comandos suportados (no CLI ou via Chat Web):")
    print("  - Movimento básico: 'ande para frente', 'vire à esquerda', 'pare'")
    print("  - Percepção Visual: 'o que você está vendo?', 'descreva o ambiente'")
    print("  - Mapeamento Autônomo: 'explore o museu', 'inicie o mapeamento'")
    print("  - Mapa Semântico 3D: 'gere o mapa 3D', 'exporte o mapa'")
    print("  - Sair: 'sair' ou 'exit'")
    print("=" * 70 + "\n")
    
    try:
        if sys.stdin.isatty():
            while rclpy.ok():
                try:
                    user_text = input("\n👤 Você > ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                    
                if not user_text:
                    continue
                if user_text.lower() in ["sair", "exit", "quit"]:
                    break
                    
                print("⏳ Processando com LangGraph...")
                resposta = agent_system.process_command(user_text)
                print(f"\n🤖 NARA > {resposta}")
        else:
            # Modo background / servidor headless: mantém o nó vivo atendendo ao servidor Web
            print("🚀 Modo servidor web ativo. Escutando em http://localhost:8000 (Ctrl+C para encerrar)")
            while rclpy.ok():
                time.sleep(1.0)
            
    except KeyboardInterrupt:
        pass
    finally:
        print("\nEncerrando Nara Agent Node...")
        try:
            ros_node.stop_robot()
            ros_node.mapping.close()
        except Exception:
            pass
        finally:
            from backend.doors import close_runtime
            close_runtime()


if __name__ == "__main__":
    main()
