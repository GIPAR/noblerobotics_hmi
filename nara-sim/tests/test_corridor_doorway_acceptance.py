"""Zero-Cheat Corridor Doorway Replay & End-to-End Acceptance Suite (Real-Wheelchair Mode).

All tests execute with ``NARA_SIM_OPAQUE_DEPTH_APERTURES='0'`` and default
color-independent ``NARA_DOOR_PROFILE='edges'`` (ZERO simulation shortcuts,
ZERO Gazebo world lookups, ZERO hardcoded runtime coordinates).

Coverage:
  (a) Oblique corridor RGB-D replay on archived ZED 2i packets (``view-5.npz``,
      ``view-7.npz``, ``view-8.npz``) AND self-contained ray-traced synthetic
      oblique corridor RGB-D matching ``view-8.npz`` / ``x=5.3 m`` geometry
      in unseen non-blue-grey palettes, confirming BOTH left & right oblique
      doorways are detected cleanly.
  (b) End-to-end state-machine acceptance: Portuguese utterance
      ``"Atravesse a porta da direita"`` from oblique corridor ``x=5.3 m``
      (open right doorway at ``(12, -2)``) -> corridor-side frontal standoff
      approach (never crossing threshold!) -> frontal RGB-D + 2D LiDAR + local
      Ollama VLM focused-crop verification -> automatic crossing dispatch ->
      room transition completion.
  (c) Strict negative controls on closed glass door (``gallery_glass`` at
      ``(12, +2)``): even under worst-case optical transparent-glass fault
      injection (ZED depth AND 2D LiDAR passing straight through the glass),
      AND when blocking surfaces or VLM uncertainty occur, NARA REFUSES TO
      CROSS (0 crossing goals sent!) and offers help / handle assistance.
  (d) Repeated 2nd/3rd crossing & inspection enqueue tests proving
      ``PerceptionEvents.seen`` NEVER permanently blacklists retries.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / 'nara-sim/src/smartwheelchair/scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.agent.context import (
    confirm_real_sensor_opening,
    current_door_observations,
    observed_context,
    scene_identity,
)
from backend.agent.conversation import ConversationMemory
from backend.agent.door_crossing import (
    door_viewing_geometry,
    path_stays_on_side,
)
from backend.agent.door_detail import classify_frontal_door_packet, inspect_local_door_region
from backend.agent.door_dialogue import DoorReference, resolve_door
from backend.agent.graph import NaraAgentSystem
from backend.agent.state import RobotAction
from nara_door_vision import DoorVisionDetector
from nara_perception_events import PerceptionEvents
from nara_rgbd_mapping import MappingService

ARCHIVED_CORRIDOR_SESSION = (
    REPO_ROOT / 'nara-sim/evidence/maps-door-lab-20261204/sessions/0c24d0c4469a4607a5d53a68afb299a0'
)


@pytest.fixture(autouse=True)
def enforce_real_wheelchair_mode(monkeypatch):
    """Force strict Real-Wheelchair Sensor Contract for every test in this module."""
    monkeypatch.setenv('NARA_SIM_OPAQUE_DEPTH_APERTURES', '0')
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    monkeypatch.setenv('NARA_VLM_PROVIDER', 'ollama')
    monkeypatch.setenv('NARA_DOOR_PROFILE', 'edges')
    monkeypatch.delenv('NARA_DOOR_YOLO_WEIGHTS', raising=False)


# ---------------------------------------------------------------------------
# Physically Consistent Synthetic Corridor & Frontal RGB-D Helpers
# ---------------------------------------------------------------------------

def _render_synthetic_oblique_corridor_rgbd(
    *,
    cam_x: float = 7.1711,
    cam_y: float = 0.0,
    cam_z: float = 1.60,
    pitch_rad: float = 0.10,
    left_closed_leaf: bool = True,
    right_closed_leaf: bool = False,
    wall_rgb: tuple[int, int, int] = (228, 218, 200),
    frame_rgb: tuple[int, int, int] = (112, 68, 42),
    floor_rgb: tuple[int, int, int] = (176, 170, 158),
    ceiling_rgb: tuple[int, int, int] = (238, 236, 230),
):
    """Ray-trace a 640x480 ZED 2i oblique corridor RGB-D packet matching view-8.npz geometry.

    Uses completely unseen warm cream walls + dark walnut wood frames (ZERO
    Gazebo blue-grey HSV tones), realistic 0.30 m jamb reveals, and two 1.60 m
    corridor doorways centered at (12.0, -2.0) (right) and (12.0, +2.0) (left).
    """
    h, w = 480, 640
    fx = fy = 224.06693137
    cx, cy = 320.0, 240.0
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)

    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    # Optical-to-map transform matching ZED 2i mounted facing +X pitched downward.
    transform = np.array([
        [0.0, -sp, cp, cam_x],
        [-1.0, 0.0, 0.0, cam_y],
        [0.0, -cp, -sp, cam_z],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)
    rot = transform[:3, :3]
    origin = transform[:3, 3]

    vv, uu = np.mgrid[0:h, 0:w].astype(float)
    # Use exact pixel centers (u + 0.5, v + 0.5) matching Gazebo/ZED pinhole symmetry around cx=320, cy=240.
    d_cam = np.stack(((uu + 0.5 - cx) / fx, (vv + 0.5 - cy) / fy, np.ones_like(uu)), axis=-1)
    d_w = d_cam @ rot.T  # (h, w, 3); ray parameter t IS exact optical Z depth.
    dx, dy, dz = d_w[..., 0], d_w[..., 1], d_w[..., 2]

    depth = np.full((h, w), np.inf, dtype=np.float64)
    rgb = np.full((h, w, 3), ceiling_rgb, dtype=np.uint8)

    def paint_plane(axis: int, plane_val: float, cond_fn, color):
        comp = d_w[..., axis]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (plane_val - origin[axis]) / comp
        valid = np.isfinite(t) & (t > 0.25) & (t < depth)
        if not np.any(valid):
            return
        t_v = t[valid]
        px = origin[0] + t_v * dx[valid]
        py = origin[1] + t_v * dy[valid]
        pz = origin[2] + t_v * dz[valid]
        sub_mask = cond_fn(px, py, pz)
        if not np.any(sub_mask):
            return
        ys, xs = np.nonzero(valid)
        ys, xs = ys[sub_mask], xs[sub_mask]
        depth[ys, xs] = t_v[sub_mask]
        if callable(color):
            rgb[ys, xs] = color(px[sub_mask], py[sub_mask], pz[sub_mask])
        else:
            rgb[ys, xs] = color

    # 1. Floor (z=0), ceiling (z=3.0), far corridor end wall (x=30.0), and deep room backdrops (y=±11.5).
    paint_plane(2, 0.0, lambda x, y, z: (x >= 0.0) & (x <= 32.0) & (np.abs(y) <= 13.0), floor_rgb)
    paint_plane(2, 3.0, lambda x, y, z: (x >= 0.0) & (x <= 32.0) & (np.abs(y) <= 13.0), ceiling_rgb)
    paint_plane(0, 30.0, lambda x, y, z: (np.abs(y) <= 2.1) & (z >= 0.0) & (z <= 3.0), (205, 198, 186))
    paint_plane(1, -11.5, lambda x, y, z: (x >= 6.0) & (x <= 18.0) & (z >= 0.0) & (z <= 3.0), (146, 138, 128))
    paint_plane(1, 11.5, lambda x, y, z: (x >= 6.0) & (x <= 18.0) & (z >= 0.0) & (z <= 3.0), (146, 138, 128))

    # 2. Corridor south (y=-1.90) & north (y=+1.90) walls with 1.60 m doorway cutouts at x in [11.20, 12.80], z <= 2.20.
    in_opening = lambda x, z: (x >= 11.20) & (x <= 12.80) & (z >= 0.0) & (z <= 2.20)
    for y_wall in (-1.90, 1.90):
        paint_plane(
            1,
            y_wall,
            lambda x, y, z: (x >= 0.0) & (x <= 30.0) & (z >= 0.0) & (z <= 3.0) & (~in_opening(x, z)),
            wall_rgb,
        )

    # 3. Architectural door posts & lintels protruding 5 cm into corridor (y = ±1.85) + 0.30 m deep jamb reveals.
    for side_sign in (-1.0, 1.0):
        y_front = side_sign * 1.85
        y_wall_face = side_sign * 1.90
        y_back = side_sign * 2.15
        y_lo, y_hi = min(y_front, y_back), max(y_front, y_back)
        y_proj_lo, y_proj_hi = min(y_front, y_wall_face), max(y_front, y_wall_face)
        # Front face of left post [11.03, 11.20], right post [12.80, 12.97], lintel [11.03, 12.97] x [2.20, 2.38].
        paint_plane(
            1,
            y_front,
            lambda x, y, z: (
                (((x >= 11.03) & (x <= 11.20)) | ((x >= 12.80) & (x <= 12.97)))
                & (z >= 0.0) & (z <= 2.38)
            ) | ((x >= 11.03) & (x <= 12.97) & (z >= 2.20) & (z <= 2.38)),
            frame_rgb,
        )
        # Outer post side faces protruding 5 cm from the corridor wall.
        for x_outer in (11.03, 12.97):
            paint_plane(
                0,
                x_outer,
                lambda x, y, z, lo=y_proj_lo, hi=y_proj_hi: (y >= lo) & (y <= hi) & (z >= 0.0) & (z <= 2.38),
                (max(0, frame_rgb[0] - 12), max(0, frame_rgb[1] - 10), max(0, frame_rgb[2] - 8)),
            )
        # Inner doorway reveal planes at x = 11.20 (near reveal) and x = 12.80 (far reveal).
        for x_jamb in (11.20, 12.80):
            paint_plane(
                0,
                x_jamb,
                lambda x, y, z, lo=y_lo, hi=y_hi: (y >= lo) & (y <= hi) & (z >= 0.0) & (z <= 2.20),
                (max(0, frame_rgb[0] - 18), max(0, frame_rgb[1] - 14), max(0, frame_rgb[2] - 10)),
            )
        # Lintel soffit at z = 2.20 spanning the doorway depth.
        paint_plane(
            2,
            2.20,
            lambda x, y, z, lo=y_lo, hi=y_hi: (x >= 11.20) & (x <= 12.80) & (y >= lo) & (y <= hi),
            (max(0, frame_rgb[0] - 25), max(0, frame_rgb[1] - 20), max(0, frame_rgb[2] - 15)),
        )

    # 4. Optional recessed closed glass/leaf door at y = ±2.30 (matching gallery_glass geometry).
    def glass_color(px, py, pz):
        colors = np.full((len(px), 3), (120, 134, 144), dtype=np.uint8)
        # White frosted safety band at z in [1.20, 1.38] and dark perimeter rails.
        band = (pz >= 1.20) & (pz <= 1.38)
        rail = (px <= 11.27) | (px >= 12.73) | (pz <= 0.12) | (pz >= 2.10)
        colors[band] = (232, 234, 236)
        colors[rail] = (54, 58, 62)
        return colors

    if left_closed_leaf:
        paint_plane(
            1,
            2.30,
            lambda x, y, z: (x >= 11.20) & (x <= 12.80) & (z >= 0.04) & (z <= 2.18),
            glass_color,
        )
    if right_closed_leaf:
        paint_plane(
            1,
            -2.30,
            lambda x, y, z: (x >= 11.20) & (x <= 12.80) & (z >= 0.04) & (z <= 2.18),
            glass_color,
        )

    return rgb, depth, k, transform


def _make_frontal_rgbd_packet(
    portal: dict,
    robot_pose,
    *,
    interior_depth_m: float = 5.5,
    blocked_depth_m: float | None = None,
    stamp_s: float = 42.0,
    now: float = 200.0,
):
    """Build a physically consistent calibrated frontal RGB-D packet facing portal."""
    rx, ry, ryaw = robot_pose
    c, s = math.cos(ryaw), math.sin(ryaw)
    transform = np.array([
        [s, 0.0, c, rx],
        [-c, 0.0, s, ry],
        [0.0, -1.0, 0.0, 1.05],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)
    k = np.array([[180.0, 0.0, 160.0], [0.0, 180.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    rgb = np.full((240, 320, 3), (210, 204, 192), dtype=np.uint8)
    depth = np.full(
        (240, 320),
        blocked_depth_m if blocked_depth_m is not None else interior_depth_m,
        dtype=np.float32,
    )
    outline = portal.get('frame_outline_3d')
    if outline is not None:
        pts = np.asarray(outline, dtype=float)
        inv = np.linalg.inv(transform)
        cam = (np.column_stack((pts, np.ones(len(pts)))) @ inv.T)[:, :3]
        for bottom, top in ((cam[0], cam[1]), (cam[3], cam[2])):
            if bottom[2] <= 0.25 or top[2] <= 0.25:
                continue
            uv_b = bottom @ k.T
            u_col = int(round(uv_b[0] / uv_b[2]))
            jamb_z = float(0.5 * (bottom[2] + top[2]))
            lo, hi = max(0, u_col - 3), min(320, u_col + 4)
            if lo < hi:
                depth[:, lo:hi] = jamb_z
                rgb[:, lo:hi] = (108, 66, 40)
    return (rgb, depth, k, transform, stamp_s, now)


def _make_lidar_rays(*, origin=(0.2, 0.0), range_m=5.0, hit=False, n_rays=25, half_angle=0.6):
    angles = np.linspace(-half_angle, half_angle, n_rays)
    ox, oy = origin
    ends = [[ox + range_m * math.cos(a), oy + range_m * math.sin(a)] for a in angles]
    hits = [bool(hit)] * n_rays
    return {'origin': [ox, oy], 'ends': ends, 'hits': hits}


def _mock_ollama_response(answer_dict: dict):
    resp = Mock()
    resp.raise_for_status = Mock()
    resp.json = Mock(return_value={
        'done': True,
        'done_reason': 'stop',
        'message': {'content': json.dumps(answer_dict, ensure_ascii=False)},
    })
    return resp


def _build_corridor_e2e_harness(
    *,
    robot_pose=(5.3, 0.0, 0.0),
    left_blocking_surface: bool = False,
    left_closed_record: bool = False,
    now: float = 200.0,
):
    """Build a full deterministic corridor harness at x=5.3 m with BOTH doors at (12, ±2)."""
    # Known-free SLAM grid spanning X in [0, 20] m, Y in [-8, +8] m at 5 cm resolution.
    grid = np.zeros((320, 400), dtype=np.int8)
    meta = {'origin': [0.0, -8.0], 'resolution': 0.05}

    right_outline = [
        [11.2, -2.0, 0.0],
        [11.2, -2.0, 2.2],
        [12.8, -2.0, 2.2],
        [12.8, -2.0, 0.0],
    ]
    left_outline = [
        [11.2, 2.0, 0.0],
        [11.2, 2.0, 2.2],
        [12.8, 2.0, 2.2],
        [12.8, 2.0, 0.0],
    ]
    right_door = {
        'id': 'jamb-right-open',
        'x': 12.0,
        'y': -2.0,
        'yaw': math.pi / 2,
        'width_m': None,
        'frame_span_m': 1.68,
        'frame_id': 'map',
        'frame_outline_3d': right_outline,
        'bbox': [0.588, 0.398, 0.614, 0.554],
        'source': 'opencv_rgbd_edges',
        'frame_geometry_status': 'jamb_depth_measured',
        'state': 'opening_uncertain',
        'tracking_status': 'candidate',
        'view_regime': 'oblique_or_far',
        'needs_frontal_inspection': True,
    }
    left_door = {
        'id': 'jamb-left-glass',
        'x': 12.0,
        'y': 2.0,
        'yaw': -math.pi / 2,
        'width_m': 1.68 if left_blocking_surface else None,
        'frame_span_m': 1.68,
        'frame_id': 'map',
        'frame_outline_3d': left_outline,
        'bbox': [0.386, 0.420, 0.402, 0.540],
        'source': 'opencv_rgbd_edges',
        'frame_geometry_status': 'jamb_depth_measured',
        'state': 'opening_uncertain',
        'tracking_status': 'confirmed' if left_blocking_surface else 'candidate',
        'blocking_surface_measured': bool(left_blocking_surface),
        'view_regime': 'oblique_or_far',
        'needs_frontal_inspection': True,
    }
    closed_doors = []
    projected_leaf_candidates = []
    if left_closed_record:
        closed_doors.append({
            'id': 'door-glass-leaf-1',
            'state': 'closed_hypothesis',
            'kind': 'glass_sliding',
            'source': 'rgbd_blocking_surface',
            'frame_id': 'map',
            'age_s': 0.2,
            'capture_pose': {'x': robot_pose[0], 'y': robot_pose[1], 'yaw': robot_pose[2]},
            'position': [12.0, 2.30, 1.1],
            'normal': [0.0, -1.0, 0.0],
            'surface_width_m': 1.56,
            'plane_inlier_fraction': 0.96,
            'observed_portal_id': 'jamb-left-glass',
        })
        projected_leaf_candidates.append({
            'id': 'door-glass-leaf-1',
            'bbox': [0.33, 0.38, 0.39, 0.59],
            'current_depth_verified': True,
            'source': 'rgbd_blocking_surface',
            'state': 'closed_hypothesis',
        })

    preview = {
        'received_at': now,
        'capture_pose': list(robot_pose),
        'doors': [left_door] if left_blocking_surface else [],
        'door_candidates': (
            [right_door, *projected_leaf_candidates]
            if left_blocking_surface
            else [right_door, left_door, *projected_leaf_candidates]
        ),
    }
    snapshot = {
        'frame_id': 'map',
        'sensor_age_s': 0.1,
        'last_visit_pose_received_monotonic_s': now,
        'persistence': {'map_id': 'corridor-acceptance-map', 'localization': 'slam_live'},
        'semantic_memory': {
            'active_region': 'region-1',
            'last_visit_pose': list(robot_pose),
            'last_visit_stamp': 42.0,
            'portals': [left_door] if left_blocking_surface else [],
            'crossing_events': [],
        },
        'closed_doors': closed_doors,
        'objects': [],
    }
    mapping = SimpleNamespace(
        lock=threading.RLock(),
        detection_preview=preview,
        detection_frames=[preview],
        fixed_frame='map',
        suspended=False,
        generation=1,
        store=SimpleNamespace(manifest={'map_id': 'corridor-acceptance-map'}),
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=list(robot_pose)),
        packet=None,
        frontal_door_verdicts={},
        snapshot=Mock(side_effect=lambda limit=1: snapshot),
        request_event=Mock(return_value=True),
        request_door_inspection=Mock(return_value=True),
    )

    dispatched_goals: list[tuple[float, float, float]] = []
    nav = SimpleNamespace(
        active=False,
        frame='map',
        token=100,
        status='idle',
        events=[],
        lock=threading.RLock(),
        grid=grid,
        meta=meta,
        version=1,
        costmap_snapshot=Mock(return_value=None),
        local_costmap_snapshot=Mock(return_value=None),
        dispatched_goals=dispatched_goals,
    )

    def _path_cost(gx, gy, gyaw, **kwargs):
        validator = kwargs.get('path_validator')
        if callable(validator):
            rx, ry = snapshot['semantic_memory']['last_visit_pose'][:2]
            pts = [(rx + t * (gx - rx), ry + t * (gy - ry)) for t in np.linspace(0.0, 1.0, 21)]
            err = validator(pts)
            if err is not None:
                return None, err
        return 6.8, 'ok'

    def _send_goal(x, y, yaw, **kwargs):
        nav.token += 1
        nav.active = True
        nav.status = 'navigating'
        dispatched_goals.append((float(x), float(y), float(yaw)))
        return True, 'accepted'

    def _cancel(*args, **kwargs):
        nav.active = False
        nav.status = 'canceled'

    nav.path_cost = Mock(side_effect=_path_cost)
    nav.send_nav2_goal = Mock(side_effect=_send_goal)
    nav.cancel = Mock(side_effect=_cancel)
    nav.snapshot = Mock(side_effect=lambda: {
        'active': nav.active,
        'token': nav.token,
        'status': nav.status,
        'events': list(nav.events),
    })

    node = SimpleNamespace(
        lock=threading.RLock(),
        mapping=mapping,
        navigation=nav,
        stop_requested=False,
        motion_epoch=11,
        current_linear_speed=0.0,
        current_angular_speed=0.0,
        odom_received=now,
        last_scan_time=now,
        frontal_distance=5.0,
        scan_times={'front': now},
        safety_rays={'front': _make_lidar_rays(range_m=5.0, hit=False)},
        obstacle_points={'front': []},
        last_decision={},
        stop_robot=Mock(),
    )
    mapping.node = node

    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.text_model_name = 'qwen2.5:3b'
    agent.vision_model_name = 'qwen3.5:2b'
    agent.ollama_base_url = 'http://localhost:11434'
    agent.ros_node = node
    agent.exploration = SimpleNamespace(active=False, stop=Mock())
    agent.conversations = ConversationMemory()
    agent.pending_navigation = {}
    agent.pending_routes = {}
    agent.pending_door_inspection = None
    agent._door_inspection_notices = {}
    agent._door_inspection_attempts = {}
    agent._door_inspection_lock = threading.Lock()

    return agent, snapshot, preview, nav, mapping, node, now


# ---------------------------------------------------------------------------
# (a) Oblique Corridor RGB-D Replay Tests (Real Archive + Synthetic Unseen)
# ---------------------------------------------------------------------------

def test_replay_archived_zed_corridor_packets_detect_both_left_and_right_oblique_doorways():
    """Replay real archived ZED 2i corridor packets (view-5 at x=5.3 m, view-7, view-8 at x=7.3 m)."""
    packets = [ARCHIVED_CORRIDOR_SESSION / name for name in ('view-5.npz', 'view-7.npz', 'view-8.npz')]
    if not all(p.is_file() for p in packets):
        pytest.skip('Archived corridor RGB-D session not present in workspace')

    detector = DoorVisionDetector()
    assert detector.profile == 'edges'

    for pkt_path in packets:
        data = np.load(pkt_path, allow_pickle=False)
        rgb, depth, k, transform = data['rgb'], data['depth'], data['k'], data['transform']
        doors = detector.detect(rgb, depth, k, transform)

        right_doors = [d for d in doors if d['y'] < -1.5]
        left_doors = [d for d in doors if d['y'] > 1.5]
        assert len(right_doors) == 1, f'{pkt_path.name}: expected right oblique doorway, got {doors}'
        assert len(left_doors) == 1, f'{pkt_path.name}: expected left oblique doorway, got {doors}'

        right_door, left_door = right_doors[0], left_doors[0]
        for door in (right_door, left_door):
            assert door['source'] == 'opencv_rgbd_edges'
            assert door['detector_profile'] == 'camera_edges_v1'
            assert door.get('adapter_mode') is None
            assert door['state'] == 'unknown'
            assert door['leaf_state'] == 'unknown'
            assert door['view_regime'] == 'oblique_or_far'
            assert door['needs_frontal_inspection'] is True
            assert 11.4 <= door['x'] <= 12.5
            assert 1.40 <= door['width_m'] <= 2.10

        # Ground truth in archived corridor: right doorway is open; left holds recessed closed glass leaf.
        assert not right_door.get('blocking_surface_measured'), (
            f'{pkt_path.name}: open right doorway falsely flagged as blocked'
        )
        assert left_door.get('blocking_surface_measured') is True, (
            f'{pkt_path.name}: closed glass left doorway missed blocking surface detection'
        )

    # Symmetry / mirror invariance on view-8.npz: horizontal image flip must still detect BOTH doorways.
    v8 = np.load(ARCHIVED_CORRIDOR_SESSION / 'view-8.npz', allow_pickle=False)
    rgb_flip = np.ascontiguousarray(v8['rgb'][:, ::-1, :])
    depth_flip = np.ascontiguousarray(v8['depth'][:, ::-1])
    k_flip = v8['k'].copy()
    k_flip[0, 2] = (rgb_flip.shape[1] - 1) - k_flip[0, 2]
    tf_flip = v8['transform'].copy()
    # Flipping image horizontally mirrors camera +X_opt -> -X_opt and world Y -> -Y.
    tf_flip[1, :] = -tf_flip[1, :]
    tf_flip[:, 0] = -tf_flip[:, 0]
    mirrored = detector.detect(rgb_flip, depth_flip, k_flip, tf_flip)
    assert any(d['y'] < -1.5 for d in mirrored) and any(d['y'] > 1.5 for d in mirrored)


@pytest.mark.parametrize(
    ('cam_x', 'left_closed'),
    [
        (7.1711, True),   # view-8.npz pose: open right + recessed closed glass left
        (7.1711, False),  # view-8.npz pose: symmetric open left & right
        (5.3052, True),   # x=5.3 m corridor pose: open right + recessed closed glass left
        (5.3052, False),  # x=5.3 m corridor pose: symmetric open left & right
    ],
)
def test_synthetic_oblique_corridor_rgbd_matching_view8_geometry_detects_both_doorways_with_unseen_colors(
    cam_x, left_closed
):
    """Self-contained synthetic oblique corridor RGB-D (warm cream + walnut wood, ZERO blue-grey)."""
    rgb, depth, k, transform = _render_synthetic_oblique_corridor_rgbd(
        cam_x=cam_x,
        left_closed_leaf=left_closed,
        right_closed_leaf=False,
    )
    detector = DoorVisionDetector()
    assert detector.profile == 'edges'

    doors = detector.detect(rgb, depth, k, transform)
    right_doors = [d for d in doors if d['y'] < -1.4]
    left_doors = [d for d in doors if d['y'] > 1.4]

    assert len(right_doors) == 1, f'cam_x={cam_x}: missing right oblique doorway in {doors}'
    assert len(left_doors) == 1, f'cam_x={cam_x}: missing left oblique doorway in {doors}'

    right_door, left_door = right_doors[0], left_doors[0]
    for door in (right_door, left_door):
        assert door['source'] == 'opencv_rgbd_edges'
        assert door.get('adapter_mode') is None
        assert door['state'] == 'unknown'
        assert door['leaf_state'] == 'unknown'
        assert door['view_regime'] == 'oblique_or_far'
        assert door['needs_frontal_inspection'] is True
        assert 11.2 <= door['x'] <= 12.8
        assert 1.30 <= door['width_m'] <= 2.20

    assert not right_door.get('blocking_surface_measured')
    if left_closed:
        if cam_x >= 6.5:
            # At view-8 geometry (~69 deg), the recessed closed leaf is unoccluded enough for slab-plane detection.
            assert left_door.get('blocking_surface_measured') is True
        else:
            # Even at extreme ~75 deg grazing range where a deeply recessed leaf is mostly behind the thick jamb,
            # the doorway MUST remain strictly unknown and require frontal inspection before any crossing decision.
            assert left_door['state'] == 'unknown'
            assert left_door['needs_frontal_inspection'] is True
    else:
        assert not left_door.get('blocking_surface_measured')


# ---------------------------------------------------------------------------
# (b) End-to-End State Machine: "Atravesse a porta da direita" from x=5.3 m
# ---------------------------------------------------------------------------

def test_e2e_corridor_right_open_doorway_from_x53_approaches_inspects_and_auto_crosses(monkeypatch):
    """Full real-wheelchair flow with NARA_SIM_OPAQUE_DEPTH_APERTURES='0':
    oblique x=5.3 m -> 'Atravesse a porta da direita' -> safe corridor-side standoff ->
    frontal RGB-D + 2D LiDAR + local Ollama VLM open confirmation -> automatic crossing!
    """
    agent, snapshot, preview, nav, mapping, node, now = _build_corridor_e2e_harness(
        robot_pose=(5.3, 0.0, 0.0),
        left_blocking_surface=False,
        left_closed_record=False,
    )
    conv_id = 'corridor-right-open-session'
    monkeypatch.setattr('backend.agent.graph.time.monotonic', lambda: now)
    monkeypatch.setattr('backend.agent.context.time.monotonic', lambda: now)

    # 1. Resolve exact Portuguese user request against live observed_context (BOTH doors visible).
    ctx = observed_context(node)
    assert len(ctx['visible_portals']) == 2
    resolution = resolve_door(
        DoorReference(side='right', reference_text='porta da direita'),
        ctx,
        'Atravesse a porta da direita',
    )
    assert resolution.target_id == 'jamb-right-open'

    # 2. Execute node_cross_door from x=5.3 m -> MUST dispatch safe frontal standoff strictly on corridor side!
    state = {
        'conversation_id': conv_id,
        'motion_epoch': node.motion_epoch,
        'action_plan': RobotAction(
            action_type='cross_door',
            target_id=resolution.target_id,
            explanation='Atravessar a porta da direita',
        ),
    }
    reply = agent.node_cross_door(state)['execution_result']
    assert 'aproximar de frente' in reply
    assert nav.send_nav2_goal.call_count == 1

    sx, sy, syaw = nav.dispatched_goals[0]
    # Strictly on robot's current corridor side (y > -2.0 by 1.35..1.65 m), NEVER crossing threshold y=-2.0!
    standoff_dist = sy - (-2.0)
    assert 1.35 - 1e-6 <= standoff_dist <= 1.65 + 1e-6
    assert abs(sx - 12.0) <= 0.30
    assert abs(math.degrees(math.remainder(syaw - (-math.pi / 2), math.tau))) <= 10.1
    assert path_stays_on_side([(5.3, 0.0), (sx, sy)], {'x': 12.0, 'y': -2.0, 'yaw': math.pi / 2}, side=1)
    assert agent.pending_door_inspection is not None
    assert agent.pending_door_inspection['stage'] == 'approaching_standoff'

    # While still navigating to standoff, no crossing goal is dispatched.
    assert agent.assistance_events(conv_id) == []
    assert nav.send_nav2_goal.call_count == 1

    # 3. Robot arrives at frontal standoff & settles; doorway upgrades to confirmed frontal portal-right!
    standoff_pose = [sx, sy, syaw]
    nav.active = False
    nav.status = 'succeeded'
    nav.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': nav.token, 'received_monotonic_s': now - 0.1}]
    snapshot['semantic_memory']['last_visit_pose'] = standoff_pose
    snapshot['last_visit_pose_received_monotonic_s'] = now
    mapping.memory.latest_pose = standoff_pose

    confirmed_portal = {
        'id': 'portal-right-open',
        'x': 12.0,
        'y': -2.0,
        'yaw': math.pi / 2,
        'width_m': 1.65,
        'frame_id': 'map',
        'tracking_status': 'confirmed',
        'observation_stamps': [42.0],
        'frame_outline_3d': [
            [11.2, -2.0, 0.0],
            [11.2, -2.0, 2.2],
            [12.8, -2.0, 2.2],
            [12.8, -2.0, 0.0],
        ],
        'bbox': [0.22, 0.12, 0.78, 0.88],
        'source': 'opencv_rgbd_edges',
        'state': 'unknown',
    }
    snapshot['semantic_memory']['portals'] = [confirmed_portal]
    preview['capture_pose'] = standoff_pose
    preview['doors'] = [confirmed_portal]
    preview['door_candidates'] = []
    frontal_packet = _make_frontal_rgbd_packet(confirmed_portal, standoff_pose, interior_depth_m=5.5, now=now)
    mapping.packet = frontal_packet

    # First arrival poll: triggers focused inspection AND still refuses to cross without VLM verdict!
    assert agent.assistance_events(conv_id) == []
    mapping.request_door_inspection.assert_called_once_with('portal-right-open')
    assert agent.pending_door_inspection['stage'] == 'inspecting_frontal'
    assert nav.send_nav2_goal.call_count == 1
    pre_vlm = confirm_real_sensor_opening(mapping, snapshot, confirmed_portal, node=node, now=now)
    assert pre_vlm['confirmed'] is False
    assert pre_vlm['reason'] == 'missing_frontal_vlm_verdict'

    # 4. Run REAL focused local Ollama VLM path (classify_frontal_door_packet -> inspect_local_door_region).
    ollama_open_payload = {
        'candidate': 'door',
        'bbox': [100, 80, 900, 950],
        'state': 'open',
        'kind': 'unknown',
        'passage_class': 'open_passage',
        'floor_continues_unbroken': True,
        'glass_cues_visible': False,
        'interior_clearly_visible': True,
        'handle_bbox': None,
        'description': 'Passagem totalmente aberta, piso contínuo e interior visível sem folha ou vidro.',
    }
    with patch('backend.agent.door_detail.requests.post', return_value=_mock_ollama_response(ollama_open_payload)):
        vlm_verdict = classify_frontal_door_packet(
            frontal_packet,
            'portal-right-open',
            confirmed_portal,
            frame_id='map',
            frames=[preview],
            model='qwen3.5:2b',
            now=now,
        )
    assert vlm_verdict['error'] is None
    assert vlm_verdict['passage_class'] == 'open_passage'
    assert vlm_verdict['state'] == 'open'

    view_geom = door_viewing_geometry(confirmed_portal, standoff_pose)
    mapping.frontal_door_verdicts['portal-right-open'] = {
        **vlm_verdict,
        'portal_id': 'portal-right-open',
        'map_id': 'corridor-acceptance-map',
        'generation': 1,
        'distance_m': view_geom['normal_standoff_m'],
        'incidence_deg': view_geom['incidence_deg'],
    }

    # Verify real-wheelchair confirmation succeeds with ZERO sim flag!
    obs_now = current_door_observations(mapping, snapshot)
    assert obs_now[0]['state'] == 'open_measured'
    assert obs_now[0]['opening_confirmed'] is True
    assert obs_now[0]['aperture_source'] == 'frontal_rgbd_lidar_vlm'

    # 5. Next poll AUTOMATICALLY dispatches crossing through (12, -2) into South-Center room!
    cross_events = agent.assistance_events(conv_id)
    assert len(cross_events) == 1
    assert cross_events[0]['stage'] == 'door_inspection_confirmed_crossing'
    assert nav.send_nav2_goal.call_count == 2
    cx, cy, _ = nav.dispatched_goals[1]
    assert cy < -2.0 - 0.37  # Strictly clears threshold + rear footprint + VisitMemory hysteresis!

    # 6. Crossing completes & room transition registers.
    nav.active = False
    nav.status = 'succeeded'
    snapshot['semantic_memory']['last_visit_pose'] = [cx, cy, -math.pi / 2]
    snapshot['semantic_memory']['crossing_events'].append({
        'event': 'EVENT_ROOM_TRANSITION',
        'portal_id': 'portal-right-open',
        'event_id': 'cross-right-1',
    })
    done_events = agent.assistance_events(conv_id)
    assert len(done_events) == 1
    assert done_events[0]['stage'] == 'door_crossed'
    assert agent.pending_door_inspection is None
    assert node.door_inspection_mission is None


# ---------------------------------------------------------------------------
# (c) Strict Negative Controls: Closed Glass Door (gallery_glass at (12, +2))
# ---------------------------------------------------------------------------

def test_negative_control_closed_glass_door_at_12_plus2_refuses_crossing_even_when_depth_and_lidar_pass_through(
    monkeypatch,
):
    """Worst-case real optical transparent glass at (12, +2):
    EVEN IF stereo depth AND 2D LiDAR penetrate cleanly through transparent glass,
    local Ollama VLM glass detection MUST fail closed with ZERO crossing goals
    and immediately offer help / handle assistance!
    """
    agent, snapshot, preview, nav, mapping, node, now = _build_corridor_e2e_harness(
        robot_pose=(5.3, 0.0, 0.0),
        left_blocking_surface=False,
        left_closed_record=False,
    )
    conv_id = 'glass-negative-control-optical'
    monkeypatch.setattr('backend.agent.graph.time.monotonic', lambda: now)
    monkeypatch.setattr('backend.agent.context.time.monotonic', lambda: now)

    # 1. Resolve "Atravesse a porta da esquerda" -> left glass doorway at (12, +2).
    ctx = observed_context(node)
    resolution = resolve_door(
        DoorReference(side='left', reference_text='porta da esquerda'),
        ctx,
        'Atravesse a porta da esquerda',
    )
    assert resolution.target_id == 'jamb-left-glass'

    state = {
        'conversation_id': conv_id,
        'motion_epoch': node.motion_epoch,
        'action_plan': RobotAction(
            action_type='cross_door',
            target_id=resolution.target_id,
            explanation='Atravessar a porta da esquerda',
        ),
    }
    reply = agent.node_cross_door(state)['execution_result']
    assert 'aproximar de frente' in reply
    assert nav.send_nav2_goal.call_count == 1
    sx, sy, syaw = nav.dispatched_goals[0]
    # Strictly on corridor side (y <= 2.0 - 1.35 = 0.65), NEVER crossing threshold y=+2.0!
    assert 1.35 - 1e-6 <= (2.0 - sy) <= 1.65 + 1e-6
    assert sy <= 0.65 + 1e-6

    # 2. Arrive at frontal standoff facing gallery_glass with TRANSPARENT optical depth (6.0 m!) + penetrating LiDAR!
    standoff_pose = [sx, sy, syaw]
    nav.active = False
    nav.status = 'succeeded'
    nav.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': nav.token, 'received_monotonic_s': now - 0.1}]
    snapshot['semantic_memory']['last_visit_pose'] = standoff_pose
    snapshot['last_visit_pose_received_monotonic_s'] = now
    mapping.memory.latest_pose = standoff_pose

    glass_portal = {
        'id': 'portal-left-glass',
        'x': 12.0,
        'y': 2.0,
        'yaw': -math.pi / 2,
        'width_m': 1.65,
        'frame_id': 'map',
        'tracking_status': 'confirmed',
        'observation_stamps': [42.0],
        'frame_outline_3d': [
            [11.2, 2.0, 0.0],
            [11.2, 2.0, 2.2],
            [12.8, 2.0, 2.2],
            [12.8, 2.0, 0.0],
        ],
        'bbox': [0.22, 0.12, 0.78, 0.88],
        'source': 'opencv_rgbd_edges',
        'state': 'unknown',
    }
    snapshot['semantic_memory']['portals'] = [glass_portal]
    preview['capture_pose'] = standoff_pose
    preview['doors'] = [glass_portal]
    preview['door_candidates'] = []
    # Optical glass transparency fault: depth behind glass reads 6.0 m background!
    transparent_glass_packet = _make_frontal_rgbd_packet(
        glass_portal, standoff_pose, interior_depth_m=6.0, now=now
    )
    mapping.packet = transparent_glass_packet

    ollama_glass_payload = {
        'candidate': 'door',
        'bbox': [100, 80, 900, 950],
        'state': 'closed',
        'kind': 'glass_sliding',
        'passage_class': 'closed_glass',
        'floor_continues_unbroken': False,
        'glass_cues_visible': True,
        'interior_clearly_visible': True,
        'handle_bbox': [420, 420, 470, 620],
        'description': 'Porta de vidro fechada com faixa fosca de segurança, trilhos e puxador visível.',
    }

    def _run_local_glass_vlm(door_id):
        with patch('backend.agent.door_detail.requests.post', return_value=_mock_ollama_response(ollama_glass_payload)):
            verdict = classify_frontal_door_packet(
                transparent_glass_packet,
                door_id,
                glass_portal,
                frame_id='map',
                frames=[preview],
                model='qwen3.5:2b',
                now=now,
            )
        view_geom = door_viewing_geometry(glass_portal, standoff_pose)
        mapping.frontal_door_verdicts[door_id] = {
            **verdict,
            'portal_id': door_id,
            'map_id': 'corridor-acceptance-map',
            'generation': 1,
            'distance_m': view_geom['normal_standoff_m'],
            'incidence_deg': view_geom['incidence_deg'],
        }
        return True

    mapping.request_door_inspection.side_effect = _run_local_glass_vlm

    # 3. Poll arrival -> MUST refuse crossing (0 crossing goals!) and offer help/handle assistance!
    events = agent.assistance_events(conv_id)
    assert len(events) == 1
    assert events[0]['stage'] == 'door_inspection_blocked'
    text = events[0]['text']
    assert 'vidro' in text.lower()
    assert 'auxílio' in text
    assert 'puxador' in text
    assert 'Autorizar porta' in text

    # HARD SAFETY INVARIANT: ZERO crossing goals ever dispatched; every goal stayed strictly before y=+2.0!
    assert nav.send_nav2_goal.call_count == 1
    assert all(gy <= 0.65 + 1e-6 for _, gy, _ in nav.dispatched_goals)
    assert agent.pending_door_inspection is None

    # Manual door assistance dialogue is immediately armed for operator help or handle approach.
    armed = agent.manual_door_dialogues.context(conv_id, scene_identity(node, snapshot), nav.snapshot())
    assert armed is not None
    assert armed['invalidated'] is False
    assert armed['stage'] == 'choice'
    assert armed['kind'] == 'glass_sliding'


def test_negative_control_glass_door_with_measured_blocking_surface_and_uncertain_vlm_never_crosses(monkeypatch):
    """Fail-closed negative controls:
    1A) Corroborated closed glass door leaf + blocking_surface_measured at x=7.3 m ->
        ZERO Nav2 goals sent at all, immediate help/handle assistance offer.
    1B) Blocking surface already measured from corridor x=5.3 m ->
        ZERO Nav2 goals sent (neither crossing nor approach).
    2)  Frontal transparent glass where local VLM returns 'uncertain' ->
        ZERO crossing goals sent, stops safely before threshold and offers assistance.
    """
    # Part 1A: Corroborated closed glass leaf at x=7.3 m (matching view-8.npz range).
    agent, snapshot, preview, nav, mapping, node, now = _build_corridor_e2e_harness(
        robot_pose=(7.3, 0.0, 0.0),
        left_blocking_surface=True,
        left_closed_record=True,
    )
    monkeypatch.setattr('backend.agent.graph.time.monotonic', lambda: now)
    monkeypatch.setattr('backend.agent.context.time.monotonic', lambda: now)
    obs = current_door_observations(mapping, snapshot)
    left_obs = next(d for d in obs if d.get('side') == 'left')
    assert left_obs['state'] == 'closed_hypothesis'
    assert left_obs['kind'] == 'glass_sliding'

    state = {
        'conversation_id': 'glass-blocked-corridor',
        'motion_epoch': node.motion_epoch,
        'action_plan': RobotAction(
            action_type='cross_door',
            target_id=left_obs['id'],
            explanation='Atravessar a porta da esquerda',
        ),
    }
    reply = agent.node_cross_door(state)['execution_result']
    assert nav.send_nav2_goal.call_count == 0
    assert 'auxílio' in reply or 'ajuda' in reply or 'puxador' in reply

    # Part 1B: Blocking surface already measured from corridor x=5.3 m -> 0 Nav2 goals sent!
    agent_far, snap_far, prev_far, nav_far, map_far, node_far, now_far = _build_corridor_e2e_harness(
        robot_pose=(5.3, 0.0, 0.0),
        left_blocking_surface=True,
        left_closed_record=False,
    )
    state_far = {
        'conversation_id': 'glass-blocked-far',
        'motion_epoch': node_far.motion_epoch,
        'action_plan': RobotAction(
            action_type='cross_door',
            target_id='jamb-left-glass',
            explanation='Atravessar a porta da esquerda',
        ),
    }
    reply_far = agent_far.node_cross_door(state_far)['execution_result']
    assert nav_far.send_nav2_goal.call_count == 0
    assert 'não iniciei a travessia' in reply_far or 'Nenhum movimento foi enviado' in reply_far
    assert 'auxílio' in reply_far or 'puxador' in reply_far

    # Part 2: Transparent glass at frontal standoff + local VLM abstains ('uncertain').
    agent2, snap2, prev2, nav2, map2, node2, now2 = _build_corridor_e2e_harness(
        robot_pose=(5.3, 0.0, 0.0),
        left_blocking_surface=False,
        left_closed_record=False,
    )
    conv2 = 'glass-uncertain-vlm'
    state2 = {
        'conversation_id': conv2,
        'motion_epoch': node2.motion_epoch,
        'action_plan': RobotAction(
            action_type='cross_door',
            target_id='jamb-left-glass',
            explanation='Atravessar a porta da esquerda',
        ),
    }
    agent2.node_cross_door(state2)
    assert nav2.send_nav2_goal.call_count == 1
    sx, sy, syaw = nav2.dispatched_goals[0]
    standoff_pose = [sx, sy, syaw]
    nav2.active = False
    nav2.status = 'succeeded'
    snap2['semantic_memory']['last_visit_pose'] = standoff_pose
    map2.memory.latest_pose = standoff_pose
    glass_portal = {
        'id': 'portal-left-glass',
        'x': 12.0,
        'y': 2.0,
        'yaw': -math.pi / 2,
        'width_m': 1.65,
        'frame_id': 'map',
        'tracking_status': 'confirmed',
        'observation_stamps': [42.0],
        'frame_outline_3d': [
            [11.2, 2.0, 0.0],
            [11.2, 2.0, 2.2],
            [12.8, 2.0, 2.2],
            [12.8, 2.0, 0.0],
        ],
        'bbox': [0.22, 0.12, 0.78, 0.88],
        'source': 'opencv_rgbd_edges',
        'state': 'unknown',
    }
    snap2['semantic_memory']['portals'] = [glass_portal]
    prev2['capture_pose'] = standoff_pose
    prev2['doors'] = [glass_portal]
    prev2['door_candidates'] = []
    map2.packet = _make_frontal_rgbd_packet(glass_portal, standoff_pose, interior_depth_m=6.0, now=now2)
    map2.frontal_door_verdicts['portal-left-glass'] = {
        'portal_id': 'portal-left-glass',
        'frame_id': 'map',
        'map_id': 'corridor-acceptance-map',
        'generation': 1,
        'received_at': now2,
        'distance_m': 1.5,
        'incidence_deg': 1.0,
        'candidate': 'door',
        'state': 'unknown',
        'kind': 'unknown',
        'passage_class': 'uncertain',
        'glass_cues_visible': False,
        'handle_bbox': None,
    }
    events2 = agent2.assistance_events(conv2)
    assert len(events2) == 1
    assert events2[0]['stage'] == 'door_inspection_blocked'
    assert nav2.send_nav2_goal.call_count == 1  # ZERO crossing goals sent!
    assert 'auxílio' in events2[0]['text'] or 'puxador' in events2[0]['text']


# ---------------------------------------------------------------------------
# (d) 2nd-Attempt Enqueue Anti-Deadlock Tests (Zero PerceptionEvents.seen Blacklist)
# ---------------------------------------------------------------------------

def _build_lightweight_mapping_service(now: float = 200.0):
    """Self-contained MappingService with real PerceptionEvents (no live ROS 2 required)."""
    portal = {
        'id': 'portal-right-retry',
        'x': 2.0,
        'y': 0.0,
        'yaw': math.pi,
        'width_m': 1.6,
        'frame_id': 'map',
        'tracking_status': 'confirmed',
        'frame_outline_3d': [
            [2.0, -0.8, 0.0],
            [2.0, -0.8, 2.2],
            [2.0, 0.8, 2.2],
            [2.0, 0.8, 0.0],
        ],
    }
    packet = _make_frontal_rgbd_packet(portal, (0.5, 0.0, 0.0), interior_depth_m=5.0, stamp_s=50.0, now=now)
    capture = {
        'x': 0.5,
        'y': 0.0,
        'yaw': 0.0,
        'frame_id': 'map',
        'map_id': 'corridor-retry-map',
        'region_id': 'region-1',
        'context_role': 'interior',
    }
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.generation = 1
    service.fixed_frame = 'map'
    service.events = PerceptionEvents(clock=lambda: now)
    service.door_inspections = {}
    service.door_opening_evidence = {}
    service.frontal_door_verdicts = service.door_opening_evidence
    service._door_inspection_seq = 0
    service.status = {}
    service.worker = None
    service.future = None
    service.map = SimpleNamespace()
    service.memory = SimpleNamespace(lock=threading.RLock(), portals=[portal])
    service.slam_poses = {}
    service.persistence_status = {'localization': 'current_session'}
    service.detection_frames = [{'received_at': now, 'doors': [portal], 'door_candidates': []}]
    service.packet = packet
    service._prepare_capture = lambda: (service.packet, dict(capture))
    return service, portal, packet, capture


def test_second_and_third_inspection_and_crossing_requests_never_blacklist_in_perception_events_seen(monkeypatch):
    """Repeated door inspection and crossing requests NEVER fail with permanent PerceptionEvents.seen blacklisting."""
    now = 200.0
    monkeypatch.setattr('nara_rgbd_mapping.time.monotonic', lambda: now)
    monkeypatch.setattr('backend.agent.graph.time.monotonic', lambda: now)
    monkeypatch.setattr('backend.agent.context.time.monotonic', lambda: now)

    service, portal, packet, _ = _build_lightweight_mapping_service(now=now)

    # Layer 1: MappingService.request_door_inspection() on the SAME door_id & SAME frame stamp.
    adm1 = service.request_door_inspection('portal-right-retry', reason='user_crossing', force=True, dispatch=False)
    assert bool(adm1) is True
    assert adm1['status'] == 'queued'
    # Duplicate while still queued reports already_pending (truthy, NOT a failure!).
    adm_dup = service.request_door_inspection('portal-right-retry', reason='user_crossing', force=True, dispatch=False)
    assert bool(adm_dup) is True
    assert adm_dup['status'] == 'already_pending'
    # Drain attempt 1, then immediately submit attempt 2 and attempt 3 (even after detection_frames rotates!).
    assert service.events.take() is not None
    adm2 = service.request_door_inspection('portal-right-retry', reason='user_crossing', force=True, dispatch=False)
    assert bool(adm2) is True
    assert adm2['status'] == 'queued'
    assert service.events.take() is not None

    service.detection_frames = []  # Confirm memory.portals fallback still builds the ROI!
    adm3 = service.request_door_inspection('portal-right-retry', reason='user_crossing', force=True, dispatch=False)
    assert bool(adm3) is True
    assert adm3['status'] == 'queued'
    assert service.events.take() is not None

    # Layer 2: MappingService.request_event('requested_door', STATIC_KEY) NEVER permanently blacklists!
    static_key = 'selected-jamb-needs-current-aperture:portal-right-retry'
    for attempt in range(1, 4):
        ok = service.request_event('requested_door', static_key, target_id='portal-right-retry')
        assert ok is True, f'Static key permanently blacklisted on attempt {attempt}!'
        ev = service.events.take()
        assert ev is not None
        assert ev['payload'][1]['jamb_target_region']['resolved_target_id'] == 'portal-right-retry'

    # Layer 3: Repeated NaraAgentSystem.node_cross_door() calls on the SAME target_id
    # (tested on the fallback request_event path wired to a REAL PerceptionEvents queue).
    agent, snapshot, preview, nav, mapping, node, harness_now = _build_corridor_e2e_harness(
        robot_pose=(12.0, -0.5, -math.pi / 2),  # Already at frontal standoff (no standoff drive needed).
    )
    # Remove request_door_inspection to exercise _request_door_inspection_capture's request_event fallback directly.
    delattr(mapping, 'request_door_inspection')
    real_events = PerceptionEvents(clock=lambda: harness_now)

    def _real_request_event(kind, key, *, target_id=None):
        return real_events.submit(kind, str(key), 'region-1', {'target_id': target_id})

    mapping.request_event = Mock(side_effect=_real_request_event)
    # Put robot at frontal standoff with uncertain door (no VLM verdict yet) so node_cross_door enqueues inspection.
    standoff_door = {
        'id': 'jamb-right-open',
        'x': 12.0,
        'y': -2.0,
        'yaw': math.pi / 2,
        'width_m': 1.65,
        'frame_id': 'map',
        'tracking_status': 'confirmed',
        'observation_stamps': [42.0],
        'frame_outline_3d': [
            [11.2, -2.0, 0.0],
            [11.2, -2.0, 2.2],
            [12.8, -2.0, 2.2],
            [12.8, -2.0, 0.0],
        ],
        'bbox': [0.22, 0.12, 0.78, 0.88],
        'source': 'opencv_rgbd_edges',
        'state': 'unknown',
    }
    snapshot['semantic_memory']['portals'] = [standoff_door]
    preview['doors'] = [standoff_door]
    preview['door_candidates'] = []
    mapping.packet = _make_frontal_rgbd_packet(standoff_door, (12.0, -0.5, -math.pi / 2), now=harness_now)

    state = {
        'conversation_id': 'retry-session',
        'motion_epoch': node.motion_epoch,
        'action_plan': RobotAction(
            action_type='cross_door',
            target_id='jamb-right-open',
            explanation='Atravessar a porta da direita',
        ),
    }
    for attempt in range(1, 4):
        reply = agent.node_cross_door(state)['execution_result']
        assert 'Não consegui enfileirar uma nova observação agora' not in reply, (
            f'Attempt {attempt} hit permanent PerceptionEvents.seen deadlock: {reply}'
        )
        assert 'Solicitei uma análise focada nesse batente' in reply
        assert real_events.take() is not None
