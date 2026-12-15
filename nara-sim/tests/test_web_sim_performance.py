"""Regression and performance tests for Plan 007 (Rust wiring, SurfaceMesh cache, lock contention, MJPEG gating, detections ETag)."""
from __future__ import annotations

from collections import deque
import asyncio
import gc
import gzip
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / 'nara-sim' / 'src' / 'smartwheelchair' / 'scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core.fast_kernels as fk
import nara_mapping
import nara_navigation
import nara_safety
import nara_surface_mesh
from nara_mapping import RGBDMap
from nara_navigation import local_path_hits_obstacle
from nara_surface_mesh import SurfaceMesh


def _run_with_backend(backend_env: str, snippet: str) -> str:
    existing_pp = os.environ.get('PYTHONPATH', '')
    pp = f'{REPO_ROOT}:{SCRIPTS_DIR}:{existing_pp}' if existing_pp else f'{REPO_ROOT}:{SCRIPTS_DIR}'
    env = {
        **os.environ,
        'NARA_FAST_KERNELS_BACKEND': backend_env,
        'PYTHONPATH': pp,
        'PYTHONDONTWRITEBYTECODE': '1',
    }
    return subprocess.check_output([sys.executable, '-c', snippet], env=env, text=True).strip()


# ---------------------------------------------------------------------------
# 1. nara_safety.swept_collision: Rust vs Python & fallback parity
# ---------------------------------------------------------------------------

def test_swept_collision_uses_fast_kernel_and_matches_python_backend():
    rng = np.random.default_rng(707)
    cases = [
        (np.array([[1.25, 0.0]]), 0.25, 0.0, 1.2, nara_safety.SAFETY_MARGIN),
        (np.array([[-0.45, 0.0]]), -0.15, 0.0, 1.2, nara_safety.SAFETY_MARGIN),
        (np.array([[0.83, 0.70]]), 0.0, 0.5, 1.2, nara_safety.SAFETY_MARGIN),
        (np.array([[0.97 + 0.06, 0.42 + 0.06]]), -0.08, 0.0, 1.2, nara_safety.SAFETY_MARGIN),
        (np.array([[0.97 + 0.06, 0.42 + 0.06]]), 0.08, 0.0, 1.2, nara_safety.SAFETY_MARGIN),
        (np.array([[0.25, 1.35]]), 0.25, 0.45, 4.0, nara_safety.SAFETY_MARGIN),
        (np.array([[0.5, 0.0]]), 0.1, 0.0, 1.2, 0.0),
        (np.empty((0, 2), dtype=np.float64), 0.2, 0.1, 1.2, nara_safety.SAFETY_MARGIN),
    ]
    for _ in range(40):
        pts = rng.uniform([-1.5, -1.5], [2.5, 1.5], size=(36, 2))
        v, w = map(float, rng.uniform([-0.25, -0.5], [0.35, 0.5]))
        cases.append((pts, v, w, 1.2, nara_safety.SAFETY_MARGIN))

    # Active kernel vs pure-NumPy fallback (_fast_kernels=None)
    for pts, v, w, horizon, margin in cases:
        active_res = nara_safety.swept_collision(pts, v, w, horizon=horizon, margin=margin)
        with patch.object(nara_safety, '_fast_kernels', None):
            fallback_res = nara_safety.swept_collision(pts, v, w, horizon=horizon, margin=margin)
        assert active_res is fallback_res

    # Verify wiring calls core.fast_kernels.swept_box_collision
    with patch.object(fk, 'swept_box_collision', wraps=fk.swept_box_collision) as spy:
        assert nara_safety.swept_collision([[1.25, 0.0]], 0.25, 0.0) is True
        assert spy.call_count == 1

    # Subprocess parity: NARA_FAST_KERNELS_BACKEND=rust vs python
    so_path = REPO_ROOT / 'native' / 'nara_fast_core' / 'libnara_fast_core.so'
    if so_path.is_file():
        probe = (
            'import json, numpy as np, core.fast_kernels as fk, nara_safety as ns; '
            'rng = np.random.default_rng(7071); '
            'out = [ns.swept_collision(rng.uniform([-1.5,-1.5],[2.5,1.5],(40,2)), '
            'float(rng.uniform(-0.25,0.35)), float(rng.uniform(-0.5,0.5))) for _ in range(50)]; '
            'print(json.dumps({"backend": fk.backend_name(), "out": out}))'
        )
        res_rust = json.loads(_run_with_backend('rust', probe))
        res_py = json.loads(_run_with_backend('python', probe))
        assert res_rust['backend'] == 'rust'
        assert res_py['backend'] == 'python'
        assert res_rust['out'] == res_py['out']


# ---------------------------------------------------------------------------
# 2. SafetyNavigationBridge.on_scan: Rust vs Python parity
# ---------------------------------------------------------------------------

def test_safety_bridge_on_scan_rust_vs_python_parity():
    so_path = REPO_ROOT / 'native' / 'nara_fast_core' / 'libnara_fast_core.so'
    probe = (
        'import json, math, threading, time; '
        'from types import SimpleNamespace; '
        'import numpy as np; '
        'from geometry_msgs.msg import TransformStamped; '
        'from sensor_msgs.msg import LaserScan; '
        'import core.fast_kernels as fk; '
        'from core.safety_bridge import SafetyNavigationBridge; '
        'tf = TransformStamped(); '
        'tf.header.stamp.sec = 10; '
        'tf.transform.translation.x = 0.59; tf.transform.translation.y = -0.05; '
        'yaw = 0.35; tf.transform.rotation.z = math.sin(yaw/2); tf.transform.rotation.w = math.cos(yaw/2); '
        'node = SimpleNamespace(lock=threading.RLock(), base="noblenara/alfa/robot_footprint", '
        'max_sensor_age_s=0.5, ros_clock_ns=lambda: 10_000_000_000, source_stamps={}, '
        'points={"front": np.empty((0,2)), "rear": np.empty((0,2))}, scans={"front": 0.0, "rear": 0.0}, '
        'tf=SimpleNamespace(lookup_transform=lambda *_a, **_kw: tf)); '
        'ranges = [2.5] * 60; '
        'ranges[5:9] = [0.04, 0.05, 0.06, 0.05]; '  # >=3 contiguous close cluster -> hazard at range_min
        'ranges[15:17] = [0.04, 0.05]; '           # <3 contiguous -> ignored
        'ranges[20] = float("inf"); '
        'ranges[25] = 0.25; '                      # inside robot footprint after transform -> self-filtered
        'msg = LaserScan(); msg.header.frame_id = "hokuyo_link"; msg.header.stamp.sec = 10; '
        'msg.angle_min = -1.5; msg.angle_increment = 0.05; msg.range_min = 0.10; msg.range_max = 10.0; '
        'msg.ranges = ranges; '
        'SafetyNavigationBridge.on_scan(node, msg, "front"); '
        'pts = node.points["front"]; '
        'assert isinstance(pts, np.ndarray) and not pts.flags.writeable; '
        'bad = LaserScan(); bad.header.frame_id = "hokuyo_link"; bad.header.stamp.sec = 11; '
        'bad.angle_min = -1.5; bad.angle_increment = 0.05; bad.range_min = 0.10; bad.range_max = 10.0; '
        'bad.ranges = [float("nan")] * 30 + [2.0] * 30; '
        'prev_t = node.scans["front"]; '
        'SafetyNavigationBridge.on_scan(node, bad, "front"); '
        'assert node.scans["front"] == prev_t; '
        'print(json.dumps({"backend": fk.backend_name(), "pts": np.round(pts, 10).tolist(), "n": int(len(pts))}))'
    )
    res_py = json.loads(_run_with_backend('python', probe))
    assert res_py['backend'] == 'python'
    assert res_py['n'] > 0
    if so_path.is_file():
        res_rust = json.loads(_run_with_backend('rust', probe))
        assert res_rust['backend'] == 'rust'
        assert res_rust['n'] == res_py['n']
        np.testing.assert_allclose(res_rust['pts'], res_py['pts'], rtol=0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. RGBDMap.fuse: Rust vs Python parity
# ---------------------------------------------------------------------------

def test_rgbd_map_fuse_rust_vs_python_parity():
    rng = np.random.default_rng(7072)
    h, w = 48, 64
    rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    depth = rng.uniform(0.3, 6.0, size=(h, w)).astype(np.float32)
    depth[0:8, 0:8] = np.nan
    depth[8:12, 0:8] = 0.1  # out of range (< 0.25)
    depth[12:16, 0:8] = 12.0  # out of range (> 8.0)
    k = np.array([[260.0, 0.0, 32.0], [0.0, 260.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    theta = 0.42
    tf = np.array([
        [math.cos(theta), -math.sin(theta), 0.0, 1.25],
        [math.sin(theta), math.cos(theta), 0.0, -0.75],
        [0.0, 0.0, 1.0, 0.85],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # In-process check: active backend vs pure-Python fallback
    m_active = RGBDMap(voxel_m=0.07, max_voxels=5000, stride=4)
    n_active = m_active.fuse(rgb, depth, k, tf, 'map', 1.0)
    assert n_active > 0

    m_fallback = RGBDMap(voxel_m=0.07, max_voxels=5000, stride=4)
    with patch.object(nara_mapping, '_fast_kernels', None):
        n_fallback = m_fallback.fuse(rgb, depth, k, tf, 'map', 1.0)
    assert n_active == n_fallback
    assert set(m_active.voxels.keys()) == set(m_fallback.voxels.keys())
    for key in m_active.voxels:
        assert m_active.voxels[key].base is None, 'Stored voxel must own its 6-float buffer (no frame view pinning)'
        assert m_fallback.voxels[key].base is None
        np.testing.assert_allclose(m_active.voxels[key], m_fallback.voxels[key], rtol=0.0, atol=1e-9)

    # Subprocess parity: Rust vs Python backend (including key order & EMA second fuse)
    so_path = REPO_ROOT / 'native' / 'nara_fast_core' / 'libnara_fast_core.so'
    if so_path.is_file():
        probe = (
            'import json, math, numpy as np, core.fast_kernels as fk; '
            'from nara_mapping import RGBDMap; '
            'rng = np.random.default_rng(7072); '
            'rgb = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8); '
            'depth = rng.uniform(0.3, 6.0, size=(48, 64)).astype(np.float32); '
            'depth[0:8, 0:8] = np.nan; '
            'k = np.array([[260.0, 0.0, 32.0], [0.0, 260.0, 24.0], [0.0, 0.0, 1.0]]); '
            'tf = np.eye(4); tf[:3, 3] = [1.25, -0.75, 0.85]; '
            'm = RGBDMap(voxel_m=0.07, max_voxels=5000, stride=4); '
            'c1 = m.fuse(rgb, depth, k, tf, "map", 1.0); '
            'c2 = m.fuse(rgb, depth, k, tf, "map", 2.0); '
            'items = [(list(key), np.round(val, 10).tolist()) for key, val in m.voxels.items()]; '
            'print(json.dumps({"backend": fk.backend_name(), "c1": c1, "c2": c2, "items": items}))'
        )
        res_rust = json.loads(_run_with_backend('rust', probe))
        res_py = json.loads(_run_with_backend('python', probe))
        assert res_rust['backend'] == 'rust'
        assert res_py['backend'] == 'python'
        assert res_rust['c1'] == res_py['c1']
        assert res_rust['c2'] == res_py['c2']
        assert [k for k, _ in res_rust['items']] == [k for k, _ in res_py['items']]
        for (_, vr), (_, vp) in zip(res_rust['items'], res_py['items']):
            np.testing.assert_allclose(vr, vp, rtol=0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 4. SurfaceMesh per-patch decimation cache (PERF-01)
# ---------------------------------------------------------------------------

def test_surface_mesh_decimation_cache_avoids_disk_reads_on_slam_rebase(tmp_path):
    rgb = np.full((64, 80, 3), 140, dtype=np.uint8)
    depth = np.ones((64, 80), dtype=np.float32) * 1.5
    k = np.array([[140.0, 0.0, 40.0], [0.0, 140.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    base_tf = np.eye(4)

    mesh = SurfaceMesh(max_patches=1, stride=4, archive_dir=tmp_path)
    anchors = [
        {'id': 1, 'pose': {'x': 0.0, 'y': 0.0, 'yaw': 0.0}},
        {'id': 2, 'pose': {'x': 2.0, 'y': 0.0, 'yaw': 0.0}},
        {'id': 3, 'pose': {'x': 4.0, 'y': 0.0, 'yaw': 0.0}},
    ]
    for idx, anchor in enumerate(anchors):
        tf = base_tf.copy()
        tf[0, 3] = float(idx * 2.0)
        assert mesh.add(rgb, depth, k, tf, 'map', float(idx + 1), anchor=anchor)

    # Confirm archive evicted first 2 patches from hot list (only 1 hot patch left)
    assert len(mesh.patches) == 1
    assert len(mesh.archive) == 3

    # First snapshot warms the per-patch decimation cache (reads 2 archived .json.gz files)
    with patch.object(nara_surface_mesh.gzip, 'open', wraps=gzip.open) as gz_spy, \
            patch.object(nara_surface_mesh, '_decimate_patch_triangles', wraps=nara_surface_mesh._decimate_patch_triangles) as dec_spy:
        snap1 = mesh.snapshot({1: {'x': 0.0, 'y': 0.0, 'yaw': 0.0}}, max_triangles=60)
        assert gz_spy.call_count == 2
        assert dec_spy.call_count == 3
        assert len(snap1['triangles']) <= 60

    # Subsequent SLAM pose updates (> 1 mm) invalidate the top-level snapshot cache,
    # yet MUST hit _decimation_cache with ZERO disk reads and ZERO re-decimation!
    with patch.object(nara_surface_mesh.gzip, 'open', wraps=gzip.open) as gz_spy, \
            patch.object(nara_surface_mesh, '_decimate_patch_triangles', wraps=nara_surface_mesh._decimate_patch_triangles) as dec_spy:
        snap2 = mesh.snapshot({1: {'x': 0.05, 'y': -0.02, 'yaw': 0.04}}, max_triangles=60)
        snap3 = mesh.snapshot({1: {'x': 0.15, 'y': 0.10, 'yaw': -0.08}}, max_triangles=60)
        assert gz_spy.call_count == 0
        assert dec_spy.call_count == 0
        assert snap2['version'] != snap1['version']
        assert snap3['version'] != snap2['version']
        assert snap2['vertex_count'] == snap1['vertex_count']
        assert snap2['triangles'] == snap1['triangles']
        # Patch 0 was anchored to id=1 so its vertices must shift accurately
        p0_count = snap1['patch_ranges'][0]['vertex_count']
        assert snap2['patch_ranges'][0]['rebased'] is True
        v1_p0 = np.asarray(snap1['vertices'][:p0_count])
        v2_p0 = np.asarray(snap2['vertices'][:p0_count])
        assert not np.allclose(v1_p0[:, :2], v2_p0[:, :2])
        np.testing.assert_allclose(v1_p0[:, 2], v2_p0[:, 2], atol=1e-4)

    # restore() clears _decimation_cache cleanly
    assert len(mesh._decimation_cache) == 3
    mesh.restore(mesh.persist())
    assert len(mesh._decimation_cache) == 0


# ---------------------------------------------------------------------------
# 5. Viewer-gated MJPEG encoding (nara_agent_node + nara_web_server)
# ---------------------------------------------------------------------------

def test_camera_callback_skips_jpeg_encode_without_viewers_and_resumes_on_register(monkeypatch):
    import nara_agent_node as nan

    monkeypatch.delenv('NARA_MJPEG_ALWAYS_ENCODE', raising=False)
    monkeypatch.setenv('NARA_MJPEG_FPS', '15')
    monkeypatch.setenv('NARA_MJPEG_QUALITY', '78')

    node = nan.NaraRosNode.__new__(nan.NaraRosNode)
    node.lock = threading.RLock()
    node._camera_viewers_lock = threading.Lock()
    node._camera_viewers = 0
    node._camera_viewer_qualities = []
    node._camera_wakeups = set()
    node.latest_cv_frame = None
    node._latest_jpeg_bytes = None
    node._latest_raw_camera_seq = 0
    node._last_mjpeg_encode_time = 0.0
    node.latest_camera_frame = None
    node.camera_frame_seq = 0
    node.last_camera_time = 0.0

    frame = np.full((60, 80, 3), 120, dtype=np.uint8)
    node.bridge = SimpleNamespace(imgmsg_to_cv2=lambda _msg, desired_encoding='bgr8': frame)
    node.get_logger = lambda: SimpleNamespace(warn=lambda *_a, **_kw: None)

    woken = []
    node.add_camera_wakeup(lambda: woken.append(True))

    with patch.object(nan.cv2, 'imencode', wraps=cv2.imencode) as enc_spy:
        # 0 viewers: ZERO cv2.imencode calls, yet latest_cv_frame & last_camera_time update!
        node.camera_callback(object())
        node.camera_callback(object())
        assert enc_spy.call_count == 0
        assert node.latest_cv_frame is frame
        assert node.last_camera_time > 0.0
        assert node.latest_camera_frame is None
        assert woken == []

        # VLM base64 snapshot still works even with 0 MJPEG viewers
        b64 = node.get_latest_frame_b64(width=80, height=60)
        assert isinstance(b64, str) and len(b64) > 20
        assert enc_spy.call_count == 1

        # Backwards-compatible lazy latest_jpeg_bytes encodes on demand if read directly
        lazy_jpg = node.latest_jpeg_bytes
        assert isinstance(lazy_jpg, bytes) and lazy_jpg.startswith(b'\xff\xd8')
        assert enc_spy.call_count == 2
        # Repeated read hits cache without re-encoding
        assert node.latest_jpeg_bytes is lazy_jpg
        assert enc_spy.call_count == 2

        # Register viewer -> camera_callback encodes immediately and fires wakeup!
        assert node.register_camera_viewer() == 1
        node.camera_callback(object())
        assert enc_spy.call_count == 3
        assert isinstance(node.latest_camera_frame, tuple)
        assert node.latest_camera_frame[1].startswith(b'\xff\xd8')
        assert len(woken) == 1

        # Unregister viewer -> back to 0 encodes on subsequent callbacks!
        assert node.unregister_camera_viewer() == 0
        node.camera_callback(object())
        assert enc_spy.call_count == 3

        # NARA_MJPEG_ALWAYS_ENCODE=1 forces eager encoding even with 0 viewers
        monkeypatch.setenv('NARA_MJPEG_ALWAYS_ENCODE', '1')
        node._last_mjpeg_encode_time = 0.0
        node.camera_callback(object())
        assert enc_spy.call_count == 4


def test_camera_stream_enforces_viewer_cap_and_returns_429():
    from fastapi.testclient import TestClient
    import nara_web_server as web

    with patch.object(web, '_ACTIVE_CAMERA_VIEWERS', web.MAX_CAMERA_VIEWERS), \
            patch.dict(web.SHARED_STATE, {'ros_node': None, 'agent_system': None}), \
            TestClient(web.app) as client:
        resp = client.get('/api/camera_stream?fps=10&quality=75')
        assert resp.status_code == 429


# ---------------------------------------------------------------------------
# 6. /api/perception/detections ETag & 304 Not Modified
# ---------------------------------------------------------------------------

def test_perception_detections_etag_and_304_not_modified():
    from fastapi.testclient import TestClient
    import nara_web_server as web

    now = time.monotonic()
    mapping = SimpleNamespace(
        lock=threading.RLock(),
        detection_preview={
            'jpeg': b'\xff\xd8\xff\xd9',
            'stamp_s': 42.5,
            'received_at': now,
            'image_size': [640, 480],
            'capture_pose': [1.0, 2.0, 0.0],
            'doors': [{'id': 'portal-1', 'bbox': [0.2, 0.1, 0.5, 0.9], 'door_status': 'open'}],
            'door_candidates': [],
            'objects': [{'id': 'obj-1', 'label': 'cadeira', 'bbox': [0.6, 0.5, 0.8, 0.9], 'score': 0.88}],
            'object_detector_enabled': True,
            'object_detector_error': None,
        },
        detection_frames=deque(maxlen=4),
        packet=None,
        slam_poses={},
        persistence_status={'map_id': 'map-perf-1', 'localization': 'current_session'},
        status={'handle_observation': {'door_id': 'portal-1', 'state': 'observing', 'active_views': 2, 'required_views': 3}},
        generation=1,
        memory=None,
        map=None,
        closed_doors=None,
        door_inspections={},
        door_opening_evidence={},
        frontal_door_verdicts={},
        door_visual_states={},
    )
    mapping.detection_frames.append(mapping.detection_preview)
    node = SimpleNamespace(mapping=mapping)

    view_payload = {
        'valid': True,
        'doors': [{'id': 'portal-1', 'bbox': [0.2, 0.1, 0.5, 0.9], 'opening_state': 'open_confirmed'}],
        'door_candidates': [],
    }

    with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': None}), \
            patch('nara_detection_preview.door_camera_view', return_value=view_payload), \
            TestClient(web.app) as client:
        r1 = client.get('/api/perception/detections')
        assert r1.status_code == 200
        etag1 = r1.headers.get('etag')
        assert etag1 is not None and etag1.startswith('"')
        body1 = r1.json()
        assert body1['ready'] is True
        assert body1['stamp_s'] == 42.5
        assert len(body1['doors']) == 1

        # Even after received_at ages by 0.4s (so age_s ticks), semantic ETag stays identical -> 304!
        mapping.detection_preview['received_at'] = now - 0.4
        r_304 = client.get('/api/perception/detections', headers={'If-None-Match': etag1})
        assert r_304.status_code == 304
        assert r_304.content == b''
        assert r_304.headers.get('etag') == etag1

        # New detector frame stamp_s -> ETag changes -> 200 with fresh JSON!
        mapping.detection_preview['stamp_s'] = 43.0
        r2 = client.get('/api/perception/detections', headers={'If-None-Match': etag1})
        assert r2.status_code == 200
        etag2 = r2.headers.get('etag')
        assert etag2 != etag1
        assert r2.json()['stamp_s'] == 43.0

        # Active handle view change -> ETag changes -> 200!
        mapping.status['handle_observation']['active_views'] = 3
        r3 = client.get('/api/perception/detections', headers={'If-None-Match': etag2})
        assert r3.status_code == 200
        assert r3.headers.get('etag') != etag2


# ---------------------------------------------------------------------------
# 7. nara_navigation.local_path_hits_obstacle: exact parity with Rust pre-filter
# ---------------------------------------------------------------------------

def test_local_path_hits_obstacle_parity_across_free_occupied_unknown_and_boundary():
    meta = {'origin': [0.0, 0.0], 'resolution': 0.05}
    scenarios = []

    # (a) Completely free grid
    g_free = np.zeros((160, 160), dtype=np.int16)
    scenarios.append(('free_straight', g_free, [(2.0, 2.0, 0.0), (5.0, 2.0, 0.0)]))
    scenarios.append(('free_turn', g_free, [(3.0, 3.0, 0.0), (4.0, 4.5, 1.4)]))

    # (b) Obstacle directly in path
    g_occ = np.zeros((160, 160), dtype=np.int16)
    g_occ[60, 75] = 100  # (x=3.75, y=3.0)
    scenarios.append(('hit_straight', g_occ, [(2.0, 3.0, 0.0), (5.0, 3.0, 0.0)]))

    # (c) Obstacle inside circumscribed disk, OUTSIDE rotated rectangle -> MUST NOT false-positive!
    g_corner = np.zeros((160, 160), dtype=np.int16)
    # Robot at (3.0, 3.0, yaw=0): FOOTPRINT x in [-0.21, 0.97], y in [-0.33, 0.42], SAFETY_MARGIN=0.12
    # Center is (3.38, 3.045), circumscribed radius ~0.88. Put obstacle at (3.38, 3.70):
    # dist from center = 0.655 < 0.88 (inside disk!) but y=3.70 > 3.0 + 0.42 + 0.12 = 3.54 (outside box!)
    g_corner[int(3.70 / 0.05), int(3.38 / 0.05)] = 100
    scenarios.append(('disk_only_no_box_hit', g_corner, [(3.0, 3.0, 0.0), (3.05, 3.0, 0.0)]))

    # (d) Unknown (-1) cells along path -> MUST NOT report obstacle hit
    g_unk = np.full((160, 160), -1, dtype=np.int16)
    scenarios.append(('unknown_only', g_unk, [(2.0, 2.0, 0.0), (4.0, 2.0, 0.5)]))

    # (e) Map boundary / out-of-bounds path without occupied cells -> MUST NOT report hit
    scenarios.append(('boundary_free', g_free, [(0.1, 0.1, 0.0), (0.3, 0.1, 0.2)]))

    # (f) Map boundary path WITH an occupied cell inside the map
    g_edge_occ = np.zeros((160, 160), dtype=np.int16)
    g_edge_occ[2, 4] = 80
    scenarios.append(('boundary_hit', g_edge_occ, [(0.1, 0.1, 0.0), (0.3, 0.1, 0.0)]))

    # (g) Randomized grids & turning paths
    rng = np.random.default_rng(7073)
    for idx in range(20):
        g = np.zeros((120, 120), dtype=np.int16)
        ys = rng.integers(0, 120, size=15)
        xs = rng.integers(0, 120, size=15)
        g[ys, xs] = rng.choice([-1, 10, 24, 25, 100], size=15)
        p0 = (float(rng.uniform(0.5, 5.0)), float(rng.uniform(0.5, 5.0)), float(rng.uniform(-math.pi, math.pi)))
        p1 = (float(rng.uniform(0.5, 5.0)), float(rng.uniform(0.5, 5.0)), float(rng.uniform(-math.pi, math.pi)))
        scenarios.append((f'rand_{idx}', g, [p0, p1]))

    for name, grid, poses in scenarios:
        res_fast = local_path_hits_obstacle(poses, grid, meta)
        with patch.object(nara_navigation, '_fast_kernels', None):
            res_exact = local_path_hits_obstacle(poses, grid, meta)
        assert res_fast is res_exact, f'Mismatch on scenario {name}: fast={res_fast}, exact={res_exact}'

    # Confirm free path actually skips _footprint_indices via the circular batch pre-filter
    with patch.object(nara_navigation, '_footprint_indices', wraps=nara_navigation._footprint_indices) as idx_spy:
        assert local_path_hits_obstacle([(2.0, 2.0, 0.0), (5.0, 2.0, 0.0)], g_free, meta) is False
        assert idx_spy.call_count == 0


# ---------------------------------------------------------------------------
# 8. BUG-05 lock contention regression: MappingService releases self.lock
# ---------------------------------------------------------------------------

def test_mapping_service_releases_lock_across_tf_and_memory_calls():
    from nara_rgbd_mapping import MappingService

    def _assert_unlocked(lock_obj, flag_list):
        # Verify a different thread can acquire mapping.lock immediately!
        acquired = []
        def _probe():
            ok = lock_obj.acquire(blocking=False)
            acquired.append(ok)
            if ok:
                lock_obj.release()
        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=2.0)
        flag_list.append(bool(acquired and acquired[0]))

    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.generation = 1
    service.fixed_frame = 'map'
    service.slam_poses = {}
    service.persistence_status = {'map_id': 'm1', 'localization': 'current_session'}
    service.node = SimpleNamespace(robot_codename='alfa')

    unlocked_checks = []
    mem_lock = threading.RLock()

    class _ProbeMap:
        def surface_objects(self):
            _assert_unlocked(service.lock, unlocked_checks)
            return []

    class _ProbeMem:
        lock = mem_lock
        regions = []
        def reserve(self, _cap):
            _assert_unlocked(service.lock, unlocked_checks)

    service.map = _ProbeMap()
    service.memory = _ProbeMem()
    service.surface = SimpleNamespace(snapshot=lambda _poses: {'version': 'v1', 'frame_id': 'map', 'vertices': []})

    snap = service.surface_snapshot(annotations=True)
    assert snap is not None
    assert unlocked_checks == [True]

    # Verify _schedule_doors calls tf.lookup_transform & memory.reserve OUTSIDE self.lock
    from geometry_msgs.msg import TransformStamped
    tf_msg = TransformStamped()
    tf_msg.transform.rotation.w = 1.0
    service.door_future = None
    service.last_door_stamp = 0.0
    service.packet = (np.zeros((8, 8, 3), dtype=np.uint8), np.ones((8, 8), dtype=np.float32), np.eye(3), np.eye(4), 10.0, time.monotonic())
    service._stamp_ns_for_packet = lambda _pkt: 10_000_000_000
    tf_unlocked = []
    def _lookup(*_a, **_kw):
        _assert_unlocked(service.lock, tf_unlocked)
        return tf_msg
    service.tf = SimpleNamespace(lookup_transform=_lookup)
    submitted = []
    service.door_worker = SimpleNamespace(submit=lambda *a: submitted.append(a) or SimpleNamespace(done=lambda: True))
    unlocked_checks.clear()
    service._schedule_doors()
    assert tf_unlocked == [True]
    assert unlocked_checks == [True]
    assert len(submitted) == 1


# ---------------------------------------------------------------------------
# 9. Adversarial regressions (SurfaceMesh rollover, MJPEG leaks/freshness,
#    MappingService concurrent reset TOCTOU, detections ETag coverage)
# ---------------------------------------------------------------------------

def test_surface_mesh_non_archived_rollover_has_zero_id_reuse_collisions(tmp_path):
    rgb = np.full((48, 64, 3), 120, dtype=np.uint8)
    depth = np.ones((48, 64), dtype=np.float32) * 1.0
    k = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mesh = SurfaceMesh(max_patches=1, stride=8, archive_dir=None)

    for step in range(1, 26):
        tf = np.eye(4)
        tf[0, 3] = float(step * 3.0)
        assert mesh.add(rgb, depth, k, tf, 'map', float(step))
        gc.collect()
        snap = mesh.snapshot()
        assert snap['patches'] == 1
        assert snap['patch_ranges'][0]['stamp_s'] == float(step)
        mean_x = float(np.asarray(snap['vertices'])[:, 0].mean())
        assert abs(mean_x - float(step * 3.0)) < 0.6, (
            f'Step {step}: expected mean_x near {step * 3.0}, got {mean_x} (stale cache collision!)'
        )

    # Cached arrays must be read-only and persist() must NOT leak internal _cache_id
    for entry in mesh._decimation_cache.values():
        assert not entry[0].flags.writeable
        assert not entry[1].flags.writeable
        assert not entry[2].flags.writeable
    persisted = mesh.persist()
    assert all('_cache_id' not in p for p in persisted['patches'])

    # Migrating persisted legacy patches to an archived mesh still succeeds cleanly
    migrated = SurfaceMesh(max_patches=1, stride=8, archive_dir=tmp_path)
    migrated.restore(persisted)
    assert migrated.snapshot()['patches'] == 1
    assert migrated.snapshot()['archive_error'] is None

    # Concurrent restore() during snapshot() must not allow stale snapshot to overwrite cache
    orig_dec = nara_surface_mesh._decimate_patch_triangles
    restored_once = [False]
    fresh_payload = SurfaceMesh(max_patches=1, stride=8, archive_dir=None)
    tf_fresh = np.eye(4)
    tf_fresh[0, 3] = 99.0
    fresh_payload.add(rgb, depth, k, tf_fresh, 'map', 999.0)
    fresh_data = fresh_payload.persist()

    def _dec_with_concurrent_restore(tris, target):
        if not restored_once[0]:
            restored_once[0] = True
            mesh.restore(fresh_data)
        return orig_dec(tris, target)

    with patch.object(nara_surface_mesh, '_decimate_patch_triangles', side_effect=_dec_with_concurrent_restore):
        mesh.snapshot(max_triangles=8)
    assert mesh.cache_key is None
    assert len(mesh._decimation_cache) == 0
    post_snap = mesh.snapshot()
    assert post_snap['patch_ranges'][0]['stamp_s'] == 999.0


def test_camera_stream_live_unregister_early_asgi_cancel_and_idle_freshness(monkeypatch):
    import nara_agent_node as nan
    import nara_web_server as web

    monkeypatch.delenv('NARA_MJPEG_ALWAYS_ENCODE', raising=False)
    monkeypatch.setenv('NARA_MJPEG_FPS', '15')
    monkeypatch.setenv('NARA_MJPEG_QUALITY', '78')

    def _make_node(frame_ref):
        node = nan.NaraRosNode.__new__(nan.NaraRosNode)
        node.lock = threading.RLock()
        node._camera_viewers_lock = threading.Lock()
        node._camera_viewers = 0
        node._camera_viewer_qualities = []
        node._camera_wakeups = set()
        node.latest_cv_frame = None
        node._latest_jpeg_bytes = None
        node._latest_raw_camera_seq = 0
        node._last_mjpeg_encode_time = 0.0
        node.latest_camera_frame = None
        node.camera_frame_seq = 0
        node.last_camera_time = 0.0
        node.bridge = SimpleNamespace(imgmsg_to_cv2=lambda _msg, desired_encoding='bgr8': frame_ref[0])
        node.get_logger = lambda: SimpleNamespace(warn=lambda *_a, **_kw: None)
        return node

    black = np.zeros((48, 64, 3), dtype=np.uint8)
    white = np.full((48, 64, 3), 255, dtype=np.uint8)
    frame_box = [black]
    node = _make_node(frame_box)

    async def _exercise():
        # 1. Early drop of 20 unstarted StreamingResponses (> MAX_CAMERA_VIEWERS=16) leaks 0 slots/viewers
        for _ in range(20):
            resp = await web.camera_stream(fps=10, quality=80)
            del resp
            gc.collect()
        assert web._ACTIVE_CAMERA_VIEWERS == 0
        assert node._camera_viewers == 0
        assert node._camera_viewer_qualities == []

        # 2a. Immediate ASGI http.disconnect inside __call__ before generator yields leaks 0 slots/viewers
        resp_disc = await web.camera_stream(fps=10, quality=82)
        async def _noop_send(_message):
            await asyncio.sleep(0.05)
        async def _immediate_disconnect():
            return {'type': 'http.disconnect'}
        await resp_disc({'type': 'http'}, _immediate_disconnect, _noop_send)
        assert web._ACTIVE_CAMERA_VIEWERS == 0
        assert node._camera_viewers == 0
        assert node._camera_viewer_qualities == []

        # 2b. Task cancellation of ASGI __call__ while send blocks leaks 0 slots/viewers
        resp_cancel = await web.camera_stream(fps=10, quality=83)
        send_started = asyncio.Event()
        async def _blocking_send(_message):
            send_started.set()
            await asyncio.sleep(10.0)
        async def _blocking_receive():
            await asyncio.sleep(10.0)
            return {'type': 'http.disconnect'}
        task = asyncio.create_task(resp_cancel({'type': 'http'}, _blocking_receive, _blocking_send))
        await asyncio.wait_for(send_started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert web._ACTIVE_CAMERA_VIEWERS == 0
        assert node._camera_viewers == 0
        assert node._camera_viewer_qualities == []

        # 3. Live Viewer 1 streams black frame, disconnects cleanly (0 viewers, 0 wakeups)
        node.camera_callback(object())  # 0 viewers -> stores black raw frame, no JPEG yet
        resp1 = await web.camera_stream(fps=15, quality=80)
        assert web._ACTIVE_CAMERA_VIEWERS == 1
        assert node._camera_viewers == 1
        chunk1 = await resp1.body_iterator.__anext__()
        await resp1.body_iterator.aclose()
        assert b'--frame\r\n' in chunk1 and b'\xff\xd8' in chunk1
        jpg1 = chunk1.split(b'\r\n\r\n', 1)[1].rstrip(b'\r\n')
        img1 = cv2.imdecode(np.frombuffer(jpg1, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert float(img1.mean()) < 15.0
        assert web._ACTIVE_CAMERA_VIEWERS == 0
        assert node._camera_viewers == 0
        assert node._camera_viewer_qualities == []
        assert len(node._camera_wakeups) == 0

        # 4. While 0 viewers are connected, white frames arrive -> ZERO imencode & clears stale latest_camera_frame
        frame_box[0] = white
        with patch.object(nan.cv2, 'imencode', wraps=cv2.imencode) as enc_spy:
            for _ in range(5):
                node.camera_callback(object())
            assert enc_spy.call_count == 0
        assert node.latest_camera_frame is None

        # 5. Viewer 2 connects -> immediately receives FRESH white frame, never stale black JPEG
        resp2 = await web.camera_stream(fps=15, quality=85)
        chunk2 = await resp2.body_iterator.__anext__()
        await resp2.body_iterator.aclose()
        jpg2 = chunk2.split(b'\r\n\r\n', 1)[1].rstrip(b'\r\n')
        img2 = cv2.imdecode(np.frombuffer(jpg2, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert float(img2.mean()) > 240.0
        assert web._ACTIVE_CAMERA_VIEWERS == 0
        assert node._camera_viewers == 0
        assert len(node._camera_wakeups) == 0

    with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': None}):
        asyncio.run(_exercise())


def test_mapping_service_detect_doors_track_visits_inspect_region_reset_isolation(monkeypatch):
    from geometry_msgs.msg import TransformStamped
    from nara_closed_doors import ClosedDoorObservations
    from nara_perception_events import ViewRequestBudget
    from nara_rgbd_mapping import MappingService

    def _is_unlocked(lock_obj) -> bool:
        acquired = []
        def _probe():
            ok = lock_obj.acquire(blocking=False)
            acquired.append(ok)
            if ok:
                lock_obj.release()
        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=2.0)
        return bool(acquired and acquired[0])

    # (a) _detect_doors(): concurrent begin_reset() mid-_invalidate_opening_evidence_for_blocking
    #     must NOT forge Gen-1 blocking evidence into Gen-2!
    service = MappingService.__new__(MappingService)
    service.lock = threading.RLock()
    service.suspended = False
    service.generation = 1
    service.fixed_frame = 'map'
    service.slam_poses = {}
    service.closed_doors = ClosedDoorObservations()
    service.persistence_status = {'map_id': 'map-GEN-1', 'localization': 'slam_live'}
    service.status = {}
    service.detection_preview = None
    service.detection_frames = deque(maxlen=8)
    service.door_opening_evidence = {}
    service.map = SimpleNamespace()
    service._emit_room_transitions = Mock()

    detect_unlocked = []
    mem_lock = threading.RLock()

    class _ResetRacingMemory:
        lock = mem_lock
        def __init__(self):
            self.portals = [{'id': 'portal-1', 'frame_id': 'map', 'x': 2.0, 'y': 0.0}]
        def register_doors(self, *_a, **_kw):
            detect_unlocked.append(('register_doors', _is_unlocked(service.lock)))
        def corroborate_jambs(self, *_a, **_kw):
            detect_unlocked.append(('corroborate_jambs', _is_unlocked(service.lock)))

    mem1 = _ResetRacingMemory()
    service.memory = mem1

    orig_invalidate = MappingService._invalidate_opening_evidence_for_blocking
    def _racing_invalidate(doors, blocked_frames, packet, capture, memory=None, *, expected_generation=None):
        detect_unlocked.append(('invalidate', _is_unlocked(service.lock)))
        # Simulate concurrent begin_reset() right before _invalidate commits under self.lock
        with service.lock:
            service.generation = 2
            service.suspended = True
            service.door_opening_evidence.clear()
            service.persistence_status = {'map_id': 'map-GEN-2', 'localization': 'current_session'}
        return orig_invalidate(
            service, doors, blocked_frames, packet, capture, memory=memory, expected_generation=expected_generation
        )

    service._invalidate_opening_evidence_for_blocking = _racing_invalidate
    service._current_map_id = lambda: service.persistence_status.get('map_id')
    door_entry = {
        'id': 'portal-1',
        'frame_id': 'map',
        'x': 2.0,
        'y': 0.0,
        'width_m': 0.92,
        'target_width_80_100_cm': True,
        'blocking_surface_measured': True,
        'bbox': [0.2, 0.1, 0.8, 0.9],
    }
    service.door_detector = SimpleNamespace(
        detect=lambda *_a: [dict(door_entry)],
        visual_candidates=[],
        blocked_frames=[],
        model=None,
        profile='edges',
        error=None,
    )
    service.object_preview_detector = SimpleNamespace(detect=lambda _rgb: [], model=None, error=None)
    pkt = (np.zeros((32, 32, 3), dtype=np.uint8), np.ones((32, 32), dtype=np.float32), np.eye(3), np.eye(4), 5.0, time.monotonic())
    cap = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map', 'stamp_s': 5.0}
    with patch('nara_detection_preview.annotate', return_value=b'\xff\xd8\xff\xd9'), \
            patch('nara_detection_preview.separate_partial_apertures', side_effect=lambda d, *_a: (d, [])), \
            patch('nara_detection_preview.bind_door_ids'):
        service._detect_doors(pkt, cap, mem1, 1)

    assert ('register_doors', True) in detect_unlocked
    assert ('invalidate', True) in detect_unlocked
    assert service.door_opening_evidence == {}, f'Stale Gen-1 evidence forged into Gen-2: {service.door_opening_evidence}'
    assert service.detection_preview is None

    # (b) _track_visits(): concurrent begin_reset() mid-TF-lookup prevents memory.track_pose()
    s2 = MappingService.__new__(MappingService)
    s2.lock = threading.RLock()
    s2.suspended = False
    s2.generation = 1
    s2.fixed_frame = 'map'
    s2.persistence_status = {'localization': 'slam_live'}
    s2.node = SimpleNamespace(
        robot_codename='alfa',
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(__sub__=lambda _self, _o: SimpleNamespace(nanoseconds=0))),
    )
    track_pose_calls = []
    s2.memory = SimpleNamespace(track_pose=lambda *a, **kw: track_pose_calls.append(a))
    tf_msg = TransformStamped()
    tf_msg.header.stamp.sec = 10
    tf_msg.transform.rotation.w = 1.0
    tf_unlocked = []
    def _racing_tf(*_a, **_kw):
        tf_unlocked.append(_is_unlocked(s2.lock))
        with s2.lock:
            s2.suspended = True
            s2.generation = 2
        return tf_msg
    s2.tf = SimpleNamespace(lookup_transform=_racing_tf)
    s2._track_visits()
    assert tf_unlocked == [True]
    assert track_pose_calls == []

    # (c) _inspect_region(): concurrent begin_reset() mid-analyzed_coverage() queues ZERO events into Gen-2
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    s3 = MappingService.__new__(MappingService)
    s3.lock = threading.RLock()
    s3.suspended = False
    s3.generation = 1
    s3.inspection_region = 'region-A'
    s3.inspection_views = 3
    s3.inspection_pose = None
    s3.last_coverage_check = 0.0
    s3.slam_poses = {}
    s3.status = {}
    s3.packet = pkt
    s3.pending_room_entries = deque()
    s3.inspection_budget = ViewRequestBudget()
    s3.memory = SimpleNamespace(
        lock=threading.RLock(),
        active_region='region-A',
        current_stamp=10.0,
        keyframes=[],
    )
    nav_grid = np.zeros((10, 10), dtype=np.int16)
    s3.node = SimpleNamespace(
        navigation=SimpleNamespace(
            lock=threading.RLock(),
            grid=nav_grid,
            meta={'resolution': 0.1, 'origin': [0.0, 0.0]},
            status='idle',
        )
    )
    queued_events = []
    s3.request_event = lambda *a, **kw: queued_events.append(a) or True
    cov_unlocked = []

    def _racing_coverage(*_a, **_kw):
        cov_unlocked.append(_is_unlocked(s3.lock))
        with s3.lock:
            s3.suspended = True
            s3.generation = 2
            s3.inspection_region = None
            s3.inspection_views = 0
            s3.memory = SimpleNamespace(lock=threading.RLock(), active_region=None, current_stamp=0.0, keyframes=[])
        return np.zeros((10, 10), dtype=bool)

    with patch('nara_view_coverage.analyzed_coverage', side_effect=_racing_coverage), \
            patch('nara_view_coverage.capture_visibility', return_value=None), \
            patch('nara_view_coverage.visible_mask', return_value=np.ones((10, 10), dtype=bool)):
        s3._inspect_region(np.eye(4))

    assert cov_unlocked == [True]
    assert queued_events == []
    assert s3.inspection_views == 0
    assert s3.inspection_region is None
    assert 'view_coverage' not in s3.status


def test_detections_etag_invalidates_on_all_rendered_fields():
    import copy
    import nara_web_server as web

    base = {
        'ready': True,
        'age_s': 0.12,
        'overlay_valid': True,
        'stamp_s': 100.0,
        'image_size': [640, 480],
        'object_detector_enabled': True,
        'object_detector_error': None,
        'doors': [{
            'id': 'portal-1',
            'door_status': 'uncertain',
            'opening_state': 'needs_approach',
            'aperture_state': 'needs_approach',
            'state': 'unknown',
            'leaf_state': 'unknown',
            'inspection_stage': 'idle',
            'blocking_surface_measured': False,
            'glass_detected': False,
            'width_m': 0.90,
            'bbox': [0.2, 0.1, 0.5, 0.9],
            'frame_outline': [[0.2, 0.1], [0.5, 0.1], [0.5, 0.9], [0.2, 0.9]],
        }],
        'door_candidates': [{
            'id': 'jamb-2',
            'door_status': 'uncertain',
            'opening_state': 'needs_approach',
            'aperture_state': 'needs_approach',
            'bbox': [0.6, 0.2, 0.7, 0.8],
        }],
        'objects': [{
            'id': 'obj-1',
            'label': 'cadeira',
            'bbox': [0.1, 0.4, 0.3, 0.8],
            'confidence': 0.72,
            'source': 'rgbd_single_view',
            'depth_m': 2.10,
            'views': 1,
        }],
        'door_inspection': None,
        'handle_telemetry': {
            'active': True,
            'door_id': 'portal-1',
            'state': 'observing',
            'stage': 'observing',
            'multi_view_count': 2,
            'required_views': 3,
            'visual_age_s': 1.5,
            'oldest_view_age_s': 2.0,
            'oldest_confirmed_view_age_s': 2.0,
            'newest_view_age_s': 0.5,
            'remaining_freshness_s': 118.0,
        },
    }
    base_etag = web._detections_etag(base)

    # Volatile sub-second ages MUST NOT churn ETag
    aged = copy.deepcopy(base)
    aged['age_s'] = 0.85
    aged['handle_telemetry']['visual_age_s'] = 4.2
    aged['handle_telemetry']['oldest_view_age_s'] = 5.1
    aged['handle_telemetry']['newest_view_age_s'] = 3.2
    aged['handle_telemetry']['remaining_freshness_s'] = 114.9
    assert web._detections_etag(aged) == base_etag

    # Every rendered field mutation MUST change the ETag
    mutations = [
        ('obj_source', lambda s: s['objects'][0].__setitem__('source', 'rgbd_multiview')),
        ('obj_confidence', lambda s: s['objects'][0].__setitem__('confidence', 0.91)),
        ('obj_depth_m', lambda s: s['objects'][0].__setitem__('depth_m', 1.45)),
        ('obj_views', lambda s: s['objects'][0].__setitem__('views', 3)),
        ('door_width_m', lambda s: s['doors'][0].__setitem__('width_m', 1.05)),
        ('door_frame_outline', lambda s: s['doors'][0].__setitem__('frame_outline', [[0.21, 0.1], [0.5, 0.1], [0.5, 0.9], [0.2, 0.9]])),
        ('door_blocking', lambda s: s['doors'][0].__setitem__('blocking_surface_measured', True)),
        ('door_glass', lambda s: s['doors'][0].__setitem__('glass_detected', True)),
        ('door_state', lambda s: s['doors'][0].__setitem__('state', 'closed')),
        ('door_leaf_state', lambda s: s['doors'][0].__setitem__('leaf_state', 'closed')),
        ('door_inspection_stage', lambda s: s['doors'][0].__setitem__('inspection_stage', 'measuring_aperture')),
        ('cand_aperture_state', lambda s: s['door_candidates'][0].__setitem__('aperture_state', 'closed_or_glass')),
        ('image_size', lambda s: s.__setitem__('image_size', [320, 240])),
        ('obj_det_enabled', lambda s: s.__setitem__('object_detector_enabled', False)),
        ('obj_det_error', lambda s: s.__setitem__('object_detector_error', 'onnx_error')),
    ]
    for label, mutate in mutations:
        mutated = copy.deepcopy(base)
        mutate(mutated)
        assert web._detections_etag(mutated) != base_etag, f'ETag failed to invalidate on {label}'
