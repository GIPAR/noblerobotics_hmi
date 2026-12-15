"""Parity, fail-closed safety, and microbenchmark tests for `core.fast_kernels` (Rust vs Python)."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:  # pragma: no cover - allows standalone host benchmark without pytest
    class _PytestStub:
        class mark:
            @staticmethod
            def parametrize(*_args, **_kwargs):
                return lambda fn: fn

        @staticmethod
        def skip(msg: str = '') -> None:
            raise RuntimeError(msg)

    pytest = _PytestStub()  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / 'nara-sim' / 'src' / 'smartwheelchair' / 'scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core.fast_kernels as fk
import nara_safety


# ---------------------------------------------------------------------------
# Backend discovery & fallback behavior
# ---------------------------------------------------------------------------

def test_backend_loads_native_rust_or_clean_fallback():
    assert fk.backend_name() in {'rust', 'python'}
    so_path = REPO_ROOT / 'native' / 'nara_fast_core' / 'libnara_fast_core.so'
    if so_path.is_file() and os.getenv('NARA_FAST_KERNELS_BACKEND', '').lower() != 'python':
        assert fk.rust_available(), f'Expected Rust .so to load cleanly, error={fk.native_load_error()}'
        assert fk.backend_name() == 'rust'


def test_python_fallback_env_override_subprocess():
    env = {**os.environ, 'NARA_FAST_KERNELS_BACKEND': 'python', 'PYTHONPATH': str(REPO_ROOT)}
    out = subprocess.check_output(
        [sys.executable, '-c', 'import core.fast_kernels as fk; print(fk.backend_name(), fk.rust_available())'],
        env=env,
        text=True,
    ).strip()
    assert out == 'python False'


def test_missing_and_corrupt_library_path_fall_back_cleanly_to_python(tmp_path):
    # 1. Missing library via NARA_FAST_CORE_LIB must NOT silently load the repo .so;
    #    it must fail over to pure Python without mutating module globals.
    missing_env = {
        **os.environ,
        'NARA_FAST_CORE_LIB': str(tmp_path / 'does_not_exist_libnara_fast_core.so'),
        'PYTHONPATH': str(REPO_ROOT),
    }
    missing_env.pop('NARA_FAST_KERNELS_BACKEND', None)
    probe = (
        'import core.fast_kernels as fk; '
        'assert fk.backend_name() == "python", fk.backend_name(); '
        'assert not fk.rust_available(); '
        'assert fk.native_load_error() is not None; '
        'res = fk.swept_collision_min_clearance([[2.0, 0.0]], 0.5, 0.0, 1.0, 11, 0.4, 0.1); '
        'assert abs(res - 1.0) < 1e-9; '
        'print("OK")'
    )
    out_missing = subprocess.check_output([sys.executable, '-c', probe], env=missing_env, text=True).strip()
    assert out_missing == 'OK'

    # 2. Corrupt / foreign-arch .so via NARA_FAST_CORE_LIB must also fail over cleanly to Python.
    corrupt_so = tmp_path / 'corrupt_libnara_fast_core.so'
    corrupt_so.write_bytes(b'\x7fELFnot-a-valid-shared-object')
    corrupt_env = {
        **os.environ,
        'NARA_FAST_CORE_LIB': str(corrupt_so),
        'PYTHONPATH': str(REPO_ROOT),
    }
    corrupt_env.pop('NARA_FAST_KERNELS_BACKEND', None)
    out_corrupt = subprocess.check_output([sys.executable, '-c', probe], env=corrupt_env, text=True).strip()
    assert out_corrupt == 'OK'


def test_invalid_backend_name_raises_value_error():
    with pytest.raises(ValueError, match='Unsupported backend'):
        fk.swept_collision_min_clearance([[2.0, 0.0]], 0.5, 0.0, backend='invalid_backend')  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Kernel 1: filter_lidar_scan
# ---------------------------------------------------------------------------

def test_filter_lidar_scan_parity_with_clusters_and_self_filter():
    rng = np.random.default_rng(42)
    n = 720
    ranges = rng.uniform(0.5, 9.0, size=n).astype(np.float64)
    # Inject contiguous close-obstacle clusters (len=4 and len=3) + isolated close (len=2)
    ranges[10:14] = 0.04
    ranges[100:103] = 0.07
    ranges[200:202] = 0.05  # len=2 -> NOT a cluster
    ranges[300:320] = np.inf  # +Inf clear rays
    ranges[400:405] = np.nan  # 5 NaN rays (< 20% budget)
    ranges[410:412] = -np.inf  # 2 -Inf rays
    # Inject beams landing inside robot footprint [-0.21, 0.97] x [-0.33, 0.42]
    ranges[0:3] = 0.25

    yaw = 0.37
    kwargs = dict(
        range_min=0.10,
        range_max=30.0,
        angle_min=-math.pi,
        angle_increment=math.tau / n,
        cos_y=math.cos(yaw),
        sin_y=math.sin(yaw),
        tx=0.35,
        ty=-0.04,
        max_keep_range=6.0,
        footprint=nara_safety.FOOTPRINT,
        min_usable_ratio=0.8,
        close_cluster_min=3,
    )

    py_res = fk.filter_lidar_scan(ranges, backend='python', **kwargs)
    assert py_res.ok and py_res.status == fk.STATUS_OK
    assert py_res.close_hazard_count == 7  # 4 + 3 (isolated len=2 excluded)
    assert py_res.pos_inf_count == 20
    assert py_res.non_finite_count == 7  # 5 NaN + 2 -Inf
    assert py_res.points_xy.ndim == 2 and py_res.points_xy.shape[1] == 2

    if fk.rust_available():
        rs_res = fk.filter_lidar_scan(ranges, backend='rust', **kwargs)
        assert rs_res.ok == py_res.ok
        assert rs_res.status == py_res.status
        assert rs_res.usable_count == py_res.usable_count
        assert rs_res.close_hazard_count == py_res.close_hazard_count
        assert rs_res.non_finite_count == py_res.non_finite_count
        assert rs_res.pos_inf_count == py_res.pos_inf_count
        assert rs_res.self_filtered_count == py_res.self_filtered_count
        assert rs_res.points_xy.shape == py_res.points_xy.shape
        np.testing.assert_allclose(rs_res.points_xy, py_res.points_xy, atol=1e-12, rtol=1e-12)


def test_filter_lidar_scan_matches_safety_bridge_reference_semantics():
    """Verify exact equivalence to SafetyNavigationBridge.on_scan convolution logic."""
    ranges = np.array([0.05, 0.05, 0.05, 1.5, 2.0, np.inf, 0.04, 0.04, 3.0, 7.5], dtype=np.float64)
    rmin, rmax, amin, ainc = 0.10, 10.0, -0.5, 0.1
    yaw, tx, ty = -0.2, 0.9, 0.1

    # Reference logic from core/safety_bridge.py:596-619
    usable = ((np.isfinite(ranges) & (ranges >= rmin) & (ranges <= rmax)) | np.isposinf(ranges))
    close_mask = np.isfinite(ranges) & (ranges > 0.0) & (ranges < rmin)
    kernel = np.ones(3, dtype=int)
    runs = np.convolve(close_mask.astype(int), kernel, mode='same') >= 3
    close_cluster = close_mask & (np.convolve(runs.astype(int), kernel, mode='same') > 0)
    assert (usable | close_cluster).mean() >= 0.8
    valid = np.isfinite(ranges) & (ranges >= rmin) & (ranges < min(6.0, rmax))
    combined = valid | close_cluster
    eff_ranges = np.where(close_cluster, rmin, ranges)
    angles = amin + np.arange(len(ranges)) * ainc
    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.column_stack((eff_ranges[combined] * np.cos(angles[combined]), eff_ranges[combined] * np.sin(angles[combined])))
    pts = pts @ np.array([[c, s], [-s, c]]) + np.array([tx, ty])
    xmin, xmax, ymin, ymax = nara_safety.FOOTPRINT
    own = (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
    expected = pts[~own]

    for backend in (['python', 'rust'] if fk.rust_available() else ['python']):
        out = fk.filter_lidar_scan(
            ranges, rmin, rmax, amin, ainc,
            cos_y=c, sin_y=s, tx=tx, ty=ty,
            footprint=nara_safety.FOOTPRINT,
            backend=backend,
        )
        assert out.ok
        np.testing.assert_allclose(out.points_xy, expected, atol=1e-12)


@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_filter_lidar_scan_fail_closed_edge_cases(backend):
    if backend == 'rust' and not fk.rust_available():
        pytest.skip('Rust native library not loaded')

    # Low usable ratio (< 80%)
    bad_scan = np.array([np.nan, np.nan, -np.inf, 1.0, 1.0], dtype=np.float64)
    out = fk.filter_lidar_scan(bad_scan, 0.1, 10.0, 0.0, 0.1, backend=backend)
    assert not out.ok and out.status == fk.STATUS_LOW_USABLE_RATIO
    assert out.non_finite_count == 3 and out.points_xy.shape == (0, 2)

    # Empty array
    out_empty = fk.filter_lidar_scan([], 0.1, 10.0, 0.0, 0.1, backend=backend)
    assert not out_empty.ok and out_empty.status == fk.STATUS_INVALID_INPUT

    # Non-finite scalar parameters
    good = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    for bad_kw in (
        dict(range_min=float('nan')),
        dict(range_max=float('inf')),
        dict(angle_min=float('nan')),
        dict(angle_increment=0.0),
        dict(cos_y=2.0, sin_y=0.0),  # non-unit rotation
        dict(tx=float('nan')),
        dict(range_min=5.0, range_max=2.0),
        dict(min_usable_ratio=1.5),
        dict(close_cluster_min=0),
    ):
        params = dict(range_min=0.1, range_max=10.0, angle_min=0.0, angle_increment=0.1)
        params.update(bad_kw)
        res = fk.filter_lidar_scan(good, backend=backend, **params)
        assert not res.ok and res.status == fk.STATUS_INVALID_INPUT


# ---------------------------------------------------------------------------
# Kernel 2: swept_collision_min_clearance & swept_box_collision
# ---------------------------------------------------------------------------

def test_swept_collision_min_clearance_parity_randomized():
    rng = np.random.default_rng(123)
    pts = rng.uniform(-4.0, 5.0, size=(600, 2)).astype(np.float64)
    cases = [
        (0.35, 0.0, 1.2, 40, 0.45, 0.12),
        (-0.20, 0.0, 1.2, 30, 0.45, 0.12),
        (0.30, 0.45, 1.2, 50, 0.45, 0.12),
        (0.25, -0.50, 1.5, 60, 0.30, 0.05),
        (0.0, 0.40, 1.0, 25, 0.50, 0.10),
        (0.0, 0.0, 1.2, 25, 0.50, 0.10),
        (0.30, 0.20, 0.0, 10, 0.50, 0.10),
        (0.30, 1e-9, 1.2, 25, 0.40, 0.10),
    ]
    for params in cases:
        py_val = fk.swept_collision_min_clearance(pts, *params, backend='python')
        assert py_val >= 0.0
        if fk.rust_available():
            rs_val = fk.swept_collision_min_clearance(pts, *params, backend='rust')
            assert math.isclose(rs_val, py_val, abs_tol=1e-12, rel_tol=1e-12), f'{params}: rust={rs_val} py={py_val}'


@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_swept_collision_min_clearance_fail_closed_and_edges(backend):
    if backend == 'rust' and not fk.rust_available():
        pytest.skip('Rust native library not loaded')

    # Exact straight-line analytical result
    c = fk.swept_collision_min_clearance([[2.0, 0.0]], 0.5, 0.0, 1.0, 11, 0.4, 0.1, backend=backend)
    assert math.isclose(c, 1.0, abs_tol=1e-12)

    # Penetration / collision clamps to 0.0 (never negative)
    c_hit = fk.swept_collision_min_clearance([[0.6, 0.0]], 0.5, 0.0, 1.0, 11, 0.4, 0.1, backend=backend)
    assert c_hit == 0.0

    # Empty obstacle list -> +inf
    assert math.isinf(fk.swept_collision_min_clearance([], 0.3, 0.2, 1.2, 25, 0.5, 0.1, backend=backend))

    # Fail-closed (-1.0) on NaN/Inf/invalid
    assert fk.swept_collision_min_clearance([[1.0, float('nan')]], 0.3, 0.0, 1.0, 10, 0.4, 0.1, backend=backend) == -1.0
    assert fk.swept_collision_min_clearance([[float('inf'), 0.0]], 0.3, 0.0, 1.0, 10, 0.4, 0.1, backend=backend) == -1.0
    assert fk.swept_collision_min_clearance([[2.0, 0.0]], float('nan'), 0.0, 1.0, 10, 0.4, 0.1, backend=backend) == -1.0
    assert fk.swept_collision_min_clearance([[2.0, 0.0]], 0.3, float('inf'), 1.0, 10, 0.4, 0.1, backend=backend) == -1.0
    assert fk.swept_collision_min_clearance([[2.0, 0.0]], 0.3, 0.0, -0.5, 10, 0.4, 0.1, backend=backend) == -1.0
    assert fk.swept_collision_min_clearance([[2.0, 0.0]], 0.3, 0.0, 1.0, 0, 0.4, 0.1, backend=backend) == -1.0
    assert fk.swept_collision_min_clearance([[2.0, 0.0]], 0.3, 0.0, 1.0, 10, -0.1, 0.1, backend=backend) == -1.0
    assert fk.swept_collision_min_clearance([[2.0, 0.0]], 0.3, 0.0, 1.0, 10, 0.4, -0.01, backend=backend) == -1.0
    assert fk.swept_collision_min_clearance([[1.0, 2.0, 3.0]], 0.3, 0.0, 1.0, 10, 0.4, 0.1, backend=backend) == -1.0


def test_swept_box_collision_exact_parity_with_nara_safety():
    rng = np.random.default_rng(77)
    test_clouds = [
        np.array([[1.05, 0.0]], dtype=np.float64),           # 8 cm ahead of xmax=0.97 (egress eligible)
        np.array([[0.985, 0.0]], dtype=np.float64),          # 1.5 cm ahead (< 2 cm -> egress blocked)
        np.array([[1.05, 0.0], [-0.30, 0.0]], dtype=np.float64),  # boxed front & rear
        np.array([[0.97 + 0.09, 0.42 + 0.09]], dtype=np.float64),  # corner crescent (outside L2 margin=0.12)
        rng.uniform(-3.0, 4.0, size=(300, 2)).astype(np.float64),
        np.empty((0, 2), dtype=np.float64),
        np.array([[float('nan'), 0.0]], dtype=np.float64),
    ]
    velocities = [
        (0.0, 0.0),
        (0.30, 0.0),
        (-0.08, 0.0),
        (-0.20, 0.0),
        (0.08, 0.0),
        (0.20, 0.35),
        (-0.05, 0.25),
        (float('nan'), 0.0),
    ]
    for cloud in test_clouds:
        for v, w in velocities:
            ref = nara_safety.swept_collision(cloud, v, w)
            py_out = fk.swept_box_collision(cloud, v, w, backend='python')
            assert py_out is ref, f'py mismatch for v={v}, w={w}'
            if fk.rust_available():
                rs_out = fk.swept_box_collision(cloud, v, w, backend='rust')
                assert rs_out is ref, f'rust mismatch for v={v}, w={w}'


# ---------------------------------------------------------------------------
# Kernel 3: rgbd_voxel_project
# ---------------------------------------------------------------------------

def test_rgbd_voxel_project_parity_and_non_finite_handling():
    rng = np.random.default_rng(99)
    h, w = 120, 160
    depth = rng.uniform(0.3, 6.5, size=(h, w)).astype(np.float32)
    # Inject NaN, +Inf, -Inf, too-close, and too-far depth values
    depth[0:10, 0:10] = np.nan
    depth[20:25, 20:25] = np.inf
    depth[30:35, 30:35] = -np.inf
    depth[40:45, 40:45] = 0.10
    depth[50:55, 50:55] = 12.0
    rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    k = np.array([[320.0, 0.0, 80.0], [0.0, 320.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    yaw = 0.42
    c, s = math.cos(yaw), math.sin(yaw)
    t = np.array([
        [s, 0.0, c, 1.25],
        [-c, 0.0, s, -0.75],
        [0.0, -1.0, 0.0, 0.92],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    py_out = fk.rgbd_voxel_project(depth, rgb, k, t, stride=2, min_depth=0.25, max_depth=8.0, voxel_m=0.07, backend='python')
    assert py_out.ok and py_out.status == fk.STATUS_OK
    assert py_out.skipped_non_finite > 0
    assert py_out.skipped_out_of_range > 0
    assert py_out.points_xyzrgb.shape == (py_out.total_unique, 6)
    assert py_out.voxel_keys.shape == (py_out.total_unique, 3)
    assert np.isfinite(py_out.points_xyzrgb).all()

    if fk.rust_available():
        rs_out = fk.rgbd_voxel_project(depth, rgb, k, t, stride=2, min_depth=0.25, max_depth=8.0, voxel_m=0.07, backend='rust')
        assert rs_out.ok == py_out.ok
        assert rs_out.status == py_out.status
        assert rs_out.total_unique == py_out.total_unique
        assert rs_out.valid_pixels == py_out.valid_pixels
        assert rs_out.skipped_non_finite == py_out.skipped_non_finite
        assert rs_out.skipped_out_of_range == py_out.skipped_out_of_range
        np.testing.assert_array_equal(rs_out.voxel_keys, py_out.voxel_keys)
        np.testing.assert_allclose(rs_out.points_xyzrgb, py_out.points_xyzrgb, atol=1e-12, rtol=1e-12)

        # Truncation parity when max_points < total_unique
        cap = 25
        py_cap = fk.rgbd_voxel_project(depth, rgb, k, t, stride=2, voxel_m=0.07, max_points=cap, backend='python')
        rs_cap = fk.rgbd_voxel_project(depth, rgb, k, t, stride=2, voxel_m=0.07, max_points=cap, backend='rust')
        assert not py_cap.ok and py_cap.status == fk.STATUS_BUFFER_TOO_SMALL
        assert not rs_cap.ok and rs_cap.status == fk.STATUS_BUFFER_TOO_SMALL
        assert rs_cap.total_unique == py_cap.total_unique
        np.testing.assert_array_equal(rs_cap.voxel_keys, py_cap.voxel_keys)
        np.testing.assert_allclose(rs_cap.points_xyzrgb, py_cap.points_xyzrgb, atol=1e-12)


@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_rgbd_voxel_project_fail_closed_invalid_inputs(backend):
    if backend == 'rust' and not fk.rust_available():
        pytest.skip('Rust native library not loaded')

    depth = np.full((16, 16), 2.0, dtype=np.float32)
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    k = np.array([[100.0, 0.0, 8.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = np.eye(4, dtype=np.float64)

    bad_k = k.copy()
    bad_k[0, 0] = 0.0
    assert not fk.rgbd_voxel_project(depth, rgb, bad_k, t, backend=backend).ok

    bad_t = t.copy()
    bad_t[0, 3] = float('nan')
    assert not fk.rgbd_voxel_project(depth, rgb, k, bad_t, backend=backend).ok

    assert not fk.rgbd_voxel_project(depth, np.zeros((8, 8, 3), dtype=np.uint8), k, t, backend=backend).ok
    assert not fk.rgbd_voxel_project(depth, rgb, k, t, voxel_m=0.0, backend=backend).ok
    assert not fk.rgbd_voxel_project(depth, rgb, k, t, stride=0, backend=backend).ok
    assert not fk.rgbd_voxel_project(depth, rgb, k, t, min_depth=5.0, max_depth=2.0, backend=backend).ok


# ---------------------------------------------------------------------------
# Kernel 4: footprint_batch_free
# ---------------------------------------------------------------------------

def test_footprint_batch_free_parity_and_boundaries():
    rng = np.random.default_rng(2026)
    h, w = 120, 140
    res = 0.05
    ox, oy = -2.5, -1.5
    grid = np.zeros((h, w), dtype=np.int16)
    # Border unknown cells, interior occupied walls, and soft sub-threshold cells (24)
    grid[0:5, :] = -1
    grid[50:54, 40:90] = 100
    grid[80:85, 20:30] = 25   # exact threshold -> blocked
    grid[20:30, 80:95] = 24   # below threshold -> free
    grid[90:96, 100:110] = -1  # unknown pocket -> blocked

    poses = rng.uniform([ox - 0.5, oy - 0.5], [ox + w * res + 0.5, oy + h * res + 0.5], size=(200, 2))
    # Inject explicit NaN, +Inf, -Inf, boundary, and exact-center cases
    special = np.array([
        [float('nan'), 0.0],
        [0.0, float('inf')],
        [float('-inf'), 0.0],
        [ox, oy],
        [ox + w * res, oy + h * res],
        [ox + 85 * res, oy + 25 * res],  # inside soft-24 patch -> free
        [ox + 25 * res, oy + 82 * res],  # inside threshold-25 patch -> blocked
        [ox + 105 * res, oy + 93 * res],  # inside unknown patch -> blocked
    ], dtype=np.float64)
    all_poses = np.vstack((poses, special))

    for radius in (0.0, 0.05, 0.35, 0.55):
        py_out = fk.footprint_batch_free(grid, ox, oy, res, radius, all_poses, occ_threshold=25, backend='python')
        assert py_out.dtype == np.uint8 and py_out.shape == (len(all_poses),)
        # NaN/Inf/OOB entries MUST be 0
        assert py_out[-8] == 0 and py_out[-7] == 0 and py_out[-6] == 0
        assert py_out[-2] == 0 and py_out[-1] == 0
        if fk.rust_available():
            rs_out = fk.footprint_batch_free(grid, ox, oy, res, radius, all_poses, occ_threshold=25, backend='rust')
            np.testing.assert_array_equal(rs_out, py_out)


@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_footprint_batch_free_fail_closed_invalid_grid(backend):
    if backend == 'rust' and not fk.rust_available():
        pytest.skip('Rust native library not loaded')

    grid = np.zeros((10, 10), dtype=np.int16)
    poses = np.array([[0.25, 0.25], [0.5, 0.5]], dtype=np.float64)
    assert np.all(fk.footprint_batch_free(grid, 0.0, 0.0, 0.0, 0.1, poses, backend=backend) == 0)
    assert np.all(fk.footprint_batch_free(grid, float('nan'), 0.0, 0.1, 0.1, poses, backend=backend) == 0)
    assert np.all(fk.footprint_batch_free(grid, 0.0, 0.0, 0.1, -0.05, poses, backend=backend) == 0)
    assert np.all(fk.footprint_batch_free(np.empty((0, 0), dtype=np.int16), 0.0, 0.0, 0.1, 0.1, poses, backend=backend) == 0)
    assert fk.footprint_batch_free(grid, 0.0, 0.0, 0.1, 0.1, [], backend=backend).shape == (0,)


# ---------------------------------------------------------------------------
# Adversarial Regression Tests (overflow, dtype coercion, size_t bounds, views)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_adversarial_swept_box_extreme_velocity_overflow_fails_closed(backend):
    if backend == 'rust' and not fk.rust_available():
        pytest.skip('Rust native library not loaded')

    # Obstacle inside body with extreme v/w ratio causing r_turn = inf MUST fail closed (True)!
    assert fk.swept_box_collision([[0.0, 0.0]], 1e305, 1e-5, 1.2, 0.12, backend=backend) is True
    # Extreme swept_arc overflowing float MUST fail closed (True), never raise OverflowError!
    assert fk.swept_box_collision([[2.0, 0.0]], 1e308, 0.0, 10.0, 0.12, backend=backend) is True
    assert fk.swept_box_collision([[2.0, 0.0]], 0.5, 1e308, 10.0, 0.12, backend=backend) is True
    # Non-sized footprint=None MUST fail closed (True), never raise TypeError!
    assert fk.swept_box_collision([[2.0, 0.0]], 0.2, 0.0, 1.2, 0.12, footprint=None, backend=backend) is True


@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_adversarial_footprint_grid_float_nan_and_wide_int_saturation(backend):
    if backend == 'rust' and not fk.rust_available():
        pytest.skip('Rust native library not loaded')

    poses = np.array([[0.5, 0.5]], dtype=np.float64)
    # Float NaN / Inf / float zeros grids MUST fail closed (0), never coerce to free space (1)!
    assert np.all(fk.footprint_batch_free(np.full((10, 10), np.nan), 0.0, 0.0, 0.1, 0.1, poses, backend=backend) == 0)
    assert np.all(fk.footprint_batch_free(np.zeros((10, 10), dtype=np.float32), 0.0, 0.0, 0.1, 0.1, poses, backend=backend) == 0)
    assert np.all(fk.footprint_batch_free(np.zeros((10, 10), dtype=bool), 0.0, 0.0, 0.1, 0.1, poses, backend=backend) == 0)

    # Wide int32(65536) and uint64(2**63) MUST saturate to 32767 (occupied/0), NEVER wrap to 0 (free/1)!
    assert np.all(fk.footprint_batch_free(np.full((10, 10), 65536, dtype=np.int32), 0.0, 0.0, 0.1, 0.1, poses, backend=backend) == 0)
    assert np.all(fk.footprint_batch_free(np.full((10, 10), -100000, dtype=np.int32), 0.0, 0.0, 0.1, 0.1, poses, backend=backend) == 0)
    assert np.all(fk.footprint_batch_free(np.full((10, 10), 1 << 63, dtype=np.uint64), 0.0, 0.0, 0.1, 0.1, poses, backend=backend) == 0)

    # Valid int8 occupancy grid works cleanly
    i8_grid = np.zeros((10, 10), dtype=np.int8)
    assert int(fk.footprint_batch_free(i8_grid, 0.0, 0.0, 0.1, 0.1, poses, backend=backend)[0]) == 1


@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_adversarial_size_t_overflow_inverted_footprint_and_equal_depth_bounds(backend):
    if backend == 'rust' and not fk.rust_available():
        pytest.skip('Rust native library not loaded')

    huge = (1 << 64) + 1
    # c_size_t overflow in steps -> fail closed (-1.0) instead of wrapping to steps=1!
    assert fk.swept_collision_min_clearance([[1.0, 0.0]], 0.5, 0.0, 1.0, huge, 0.4, 0.1, backend=backend) == -1.0

    # c_size_t overflow in close_cluster_min -> fail closed
    good_scan = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    out_cl = fk.filter_lidar_scan(good_scan, 0.1, 10.0, 0.0, 0.1, close_cluster_min=huge, backend=backend)
    assert not out_cl.ok and out_cl.status == fk.STATUS_INVALID_INPUT

    # Inverted non-None footprint in filter_lidar_scan -> fail closed (does NOT silently disable self-filter)
    out_inv = fk.filter_lidar_scan(
        good_scan, 0.1, 10.0, 0.0, 0.1, footprint=(0.97, -0.21, -0.33, 0.42), backend=backend
    )
    assert not out_inv.ok and out_inv.status == fk.STATUS_INVALID_INPUT

    # rgbd_voxel_project: stride > c_size_t max -> fail closed; min_depth == max_depth -> fail closed
    depth = np.full((8, 8), 2.0, dtype=np.float32)
    rgb = np.full((8, 8, 3), 120, dtype=np.uint8)
    k = np.array([[100.0, 0.0, 4.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = np.eye(4, dtype=np.float64)
    assert not fk.rgbd_voxel_project(depth, rgb, k, t, stride=huge, backend=backend).ok
    assert not fk.rgbd_voxel_project(depth, rgb, k, t, min_depth=0.0, max_depth=0.0, backend=backend).ok
    assert not fk.rgbd_voxel_project(depth, rgb, k, t, min_depth=2.0, max_depth=2.0, backend=backend).ok


@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_adversarial_steps_bound_1e308_footprint_and_no_runtime_warnings(backend):
    import warnings

    if backend == 'rust' and not fk.rust_available():
        pytest.skip('Rust native library not loaded')

    pts = np.array([[2.0, 0.0], [3.0, 1.0]], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)

        # 1. steps bound 1..=4096 fail-closed in swept_collision_min_clearance (including steps=10_000_000)
        val_max = fk.swept_collision_min_clearance(pts, 0.5, 0.0, 1.0, 4096, 0.4, 0.1, backend=backend)
        assert math.isclose(val_max, 1.0, abs_tol=1e-12)

        t0 = time.perf_counter()
        for bad_steps in (0, -5, 4097, 10_000_000):
            assert fk.swept_collision_min_clearance(pts, 0.5, 0.0, 1.0, bad_steps, 0.4, 0.1, backend=backend) == -1.0
            assert fk.swept_collision_min_clearance([], 0.5, 0.0, 1.0, bad_steps, 0.4, 0.1, backend=backend) == -1.0
        assert (time.perf_counter() - t0) < 0.25, 'Huge steps took too long instead of failing closed immediately!'

        if backend == 'python':
            assert fk._py_swept_collision_min_clearance(pts, 0.5, 0.0, 1.0, 10_000_000, 0.4, 0.1) == -1.0

        # 2. swept_box_collision trajectories requiring > 4096 steps fail closed (True) instead of tunneling
        mid_obs = np.array([[250.0, 0.0]], dtype=np.float64)
        assert fk.swept_box_collision(mid_obs, 500.0, 0.0, 1.0, 0.12, backend=backend) is True
        assert fk.swept_box_collision(mid_obs, 300_000.0, 0.0, 1.0, 0.12, backend=backend) is True
        assert fk.swept_box_collision(np.empty((0, 2), dtype=np.float64), 300_000.0, 0.0, 1.0, 0.12, backend=backend) is True

        # 3. 1e308 / -1e308 in footprint_batch_free and _py_footprint_batch_free returns 0 (never OverflowError)
        grid = np.zeros((16, 16), dtype=np.int16)
        extreme_poses = np.array([
            [1e308, 0.2],
            [-1e308, 0.2],
            [0.2, 1e308],
            [0.2, -1e308],
            [1e308, -1e308],
            [0.4, 0.4],
        ], dtype=np.float64)
        fp_res = fk.footprint_batch_free(grid, 0.0, 0.0, 0.05, 0.10, extreme_poses, backend=backend)
        np.testing.assert_array_equal(fp_res, np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8))

        far_pts = np.array([[1e308, 0.0], [1.5e308, 1.5e308]], dtype=np.float64)
        assert fk.swept_collision_min_clearance(far_pts, -1e308, 0.0, 1.0, 10, 0.4, 0.1, backend=backend) == -1.0
        assert fk.swept_collision_min_clearance(far_pts, 0.5, 0.0, 1.0, 10, 0.4, 0.1, backend=backend) == -1.0

        if backend == 'python':
            direct_py = fk._py_footprint_batch_free(grid, 0.0, 0.0, 0.05, 0.10, 25, extreme_poses)
            np.testing.assert_array_equal(direct_py, np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8))

            # 4. Extreme float inputs in _py_filter_lidar_scan and _py_swept_collision_min_clearance emit zero RuntimeWarnings
            huge_ranges = np.full(16, 1e308, dtype=np.float64)
            lidar_overflow_tx = fk._py_filter_lidar_scan(
                huge_ranges, 0.1, 1.79e308, 0.0, 0.1, 1.0, 0.0, 1e308, 1e308,
                1.79e308, -0.21, 0.97, -0.33, 0.42, 0.8, 3,
            )
            assert not lidar_overflow_tx.ok and lidar_overflow_tx.status == fk.STATUS_INVALID_INPUT

            lidar_overflow_ang = fk._py_filter_lidar_scan(
                np.full(16, 1.0, dtype=np.float64), 0.1, 10.0, 1e308, 1e308, 1.0, 0.0, 0.0, 0.0,
                6.0, -0.21, 0.97, -0.33, 0.42, 0.8, 3,
            )
            assert not lidar_overflow_ang.ok and lidar_overflow_ang.status == fk.STATUS_INVALID_INPUT

            assert fk._py_swept_collision_min_clearance(far_pts, -1e308, 0.0, 1.0, 10, 0.4, 0.1) == -1.0
            assert fk._py_swept_collision_min_clearance(far_pts, 0.5, 0.0, 1.0, 10, 0.4, 0.1) == -1.0

            # Direct _py_swept_box_collision NaN/Inf scalar entry checks fail closed even at (0, 0) / horizon=0 / empty pts
            empty_xy = np.empty((0, 2), dtype=np.float64)
            assert fk._py_swept_box_collision(empty_xy, 0.0, 0.0, float('nan'), 0.12, -0.21, 0.97, -0.33, 0.42) is True
            assert fk._py_swept_box_collision(empty_xy, 0.1, float('nan'), 0.0, 0.12, -0.21, 0.97, -0.33, 0.42) is True
            assert fk._py_swept_box_collision(empty_xy, 0.0, 0.0, 1.2, 0.12, float('nan'), 0.97, -0.33, 0.42) is True

        # 5. Extreme horizon = f64::MAX parity (k / denom order + np.linspace errstate under -W error)
        fmax = 1.7976931348623157e308
        assert fk.swept_box_collision([[2.0, 0.0]], 1e-310, 0.0, fmax, 0.12, backend=backend) is False
        c_fmax = fk.swept_collision_min_clearance(
            [[1e150, -1e150], [2.0, 0.0]], 0.5, 0.0, fmax, 25, 0.4, 0.1, backend=backend
        )
        assert math.isclose(c_fmax, 1.5, abs_tol=1e-12)
        if backend == 'python':
            from unittest.mock import patch
            with patch.object(nara_safety, '_fast_kernels', None):
                assert nara_safety.swept_collision([[2.0, 0.0]], 1e-310, 0.0, horizon=fmax, margin=0.12) is False
            with patch.object(nara_safety, '_fast_kernels', None), patch.object(nara_safety, '_py_swept_box_collision', None):
                assert nara_safety.swept_collision([[2.0, 0.0]], 0.1, 0.0) is True


def test_non_contiguous_fortran_and_rgba_parity_across_kernels():
    if not fk.rust_available():
        pytest.skip('Rust native library not loaded')

    # Strided non-contiguous 1D ranges
    raw_ranges = np.linspace(0.5, 4.0, 40, dtype=np.float64)
    sliced_ranges = raw_ranges[::2]
    assert not sliced_ranges.flags['C_CONTIGUOUS']
    r_py = fk.filter_lidar_scan(sliced_ranges, 0.1, 10.0, -1.0, 0.1, backend='python')
    r_rs = fk.filter_lidar_scan(sliced_ranges, 0.1, 10.0, -1.0, 0.1, backend='rust')
    assert r_rs.ok == r_py.ok
    np.testing.assert_allclose(r_rs.points_xy, r_py.points_xy, atol=1e-12)

    # Fortran-ordered 2D points
    pts_f = np.asfortranarray(np.array([[1.2, 0.3], [2.5, -0.4], [-0.8, 0.2]], dtype=np.float64))
    assert not pts_f.flags['C_CONTIGUOUS']
    assert math.isclose(
        fk.swept_collision_min_clearance(pts_f, 0.3, 0.2, 1.2, 25, 0.4, 0.1, backend='rust'),
        fk.swept_collision_min_clearance(pts_f, 0.3, 0.2, 1.2, 25, 0.4, 0.1, backend='python'),
        abs_tol=1e-12,
    )
    assert fk.swept_box_collision(pts_f, 0.3, 0.2, backend='rust') is fk.swept_box_collision(pts_f, 0.3, 0.2, backend='python')

    # RGBA 4-channel + Fortran-ordered depth image
    depth_f = np.asfortranarray(np.full((16, 20), 2.5, dtype=np.float32))
    rgba = np.full((16, 20, 4), 180, dtype=np.uint8)
    k = np.array([[120.0, 0.0, 10.0], [0.0, 120.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = np.eye(4, dtype=np.float64)
    v_py = fk.rgbd_voxel_project(depth_f, rgba, k, t, stride=2, voxel_m=0.1, backend='python')
    v_rs = fk.rgbd_voxel_project(depth_f, rgba, k, t, stride=2, voxel_m=0.1, backend='rust')
    assert v_rs.ok and v_py.ok
    np.testing.assert_array_equal(v_rs.voxel_keys, v_py.voxel_keys)
    np.testing.assert_allclose(v_rs.points_xyzrgb, v_py.points_xyzrgb, atol=1e-12)

    # Fortran-ordered int8 grid + Fortran poses
    grid_f = np.asfortranarray(np.zeros((20, 20), dtype=np.int8))
    grid_f[10, 10] = 100
    poses_f = np.asfortranarray(np.array([[0.3, 0.3], [0.55, 0.55]], dtype=np.float64))
    np.testing.assert_array_equal(
        fk.footprint_batch_free(grid_f, 0.0, 0.0, 0.05, 0.1, poses_f, backend='rust'),
        fk.footprint_batch_free(grid_f, 0.0, 0.0, 0.05, 0.1, poses_f, backend='python'),
    )


# ---------------------------------------------------------------------------
# Microbenchmark runner (invoked directly via `python3 test_rust_fast_kernels.py`)
# ---------------------------------------------------------------------------

def _bench(fn, iters: int) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def run_microbenchmark() -> dict[str, dict[str, float]]:
    if not fk.rust_available():
        raise RuntimeError(f'Rust backend unavailable: {fk.native_load_error()}')

    rng = np.random.default_rng(7)
    results: dict[str, dict[str, float]] = {}

    # 1. LiDAR 720 beams (20 Hz front Hokuyo)
    ranges = rng.uniform(0.3, 12.0, size=720).astype(np.float64)
    ranges[100:105] = 0.05
    ranges[400:430] = np.inf
    lidar_kw = dict(range_min=0.10, range_max=30.0, angle_min=-math.pi, angle_increment=math.tau / 720,
                    cos_y=math.cos(0.3), sin_y=math.sin(0.3), tx=0.35, ty=0.0)
    py_ms = _bench(lambda: fk.filter_lidar_scan(ranges, backend='python', **lidar_kw), 500)
    rs_ms = _bench(lambda: fk.filter_lidar_scan(ranges, backend='rust', **lidar_kw), 500)
    results['filter_lidar_scan (720 rays)'] = {'python_ms': py_ms, 'rust_ms': rs_ms, 'speedup': py_ms / rs_ms}

    # 2. Swept collision min clearance (720 obstacle pts, 45 arc steps, 30 Hz safety tick)
    pts = rng.uniform(-3.0, 5.0, size=(720, 2)).astype(np.float64)
    py_ms = _bench(lambda: fk.swept_collision_min_clearance(pts, 0.30, 0.40, 1.2, 45, 0.55, 0.12, backend='python'), 400)
    rs_ms = _bench(lambda: fk.swept_collision_min_clearance(pts, 0.30, 0.40, 1.2, 45, 0.55, 0.12, backend='rust'), 400)
    results['swept_collision_min_clearance (720 pts x 45 steps)'] = {'python_ms': py_ms, 'rust_ms': rs_ms, 'speedup': py_ms / rs_ms}

    # 2b. Exact rectangular swept box collision (nara_safety.swept_collision drop-in, realistic corridor walls)
    xs = np.linspace(-2.0, 4.0, 360)
    corridor_pts = np.ascontiguousarray(
        np.vstack((np.column_stack((xs, np.full(360, 0.95))), np.column_stack((xs, np.full(360, -0.85))))),
        dtype=np.float64,
    )
    py_ms = _bench(lambda: fk.swept_box_collision(corridor_pts, 0.30, 0.08, 1.2, 0.12, backend='python'), 400)
    rs_ms = _bench(lambda: fk.swept_box_collision(corridor_pts, 0.30, 0.08, 1.2, 0.12, backend='rust'), 400)
    results['swept_box_collision (720 corridor pts, full horizon)'] = {'python_ms': py_ms, 'rust_ms': rs_ms, 'speedup': py_ms / rs_ms}

    # 3. RGB-D voxel project (640x480 ZED 2i, stride=4, voxel=0.07m)
    depth = rng.uniform(0.4, 7.0, size=(480, 640)).astype(np.float32)
    depth[::17, ::19] = np.nan
    rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    k = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = np.array([
        [0.0, 0.0, 1.0, 1.5],
        [-1.0, 0.0, 0.0, 0.2],
        [0.0, -1.0, 0.0, 0.95],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    py_ms = _bench(lambda: fk.rgbd_voxel_project(depth, rgb, k, t, stride=4, voxel_m=0.07, backend='python'), 60)
    rs_ms = _bench(lambda: fk.rgbd_voxel_project(depth, rgb, k, t, stride=4, voxel_m=0.07, backend='rust'), 60)
    results['rgbd_voxel_project (640x480, stride=4, 7cm voxel)'] = {'python_ms': py_ms, 'rust_ms': rs_ms, 'speedup': py_ms / rs_ms}

    # 4. Footprint batch free (400x400 occupancy grid, 256 candidate poses, radius=0.45m)
    grid = np.zeros((400, 400), dtype=np.int16)
    grid[150:160, 100:300] = 100
    grid[0:10, :] = -1
    poses = rng.uniform([-8.0, -8.0], [8.0, 8.0], size=(256, 2)).astype(np.float64)
    py_ms = _bench(lambda: fk.footprint_batch_free(grid, -10.0, -10.0, 0.05, 0.45, poses, backend='python'), 50)
    rs_ms = _bench(lambda: fk.footprint_batch_free(grid, -10.0, -10.0, 0.05, 0.45, poses, backend='rust'), 50)
    results['footprint_batch_free (400x400 grid, 256 poses, r=0.45m)'] = {'python_ms': py_ms, 'rust_ms': rs_ms, 'speedup': py_ms / rs_ms}

    return results


if __name__ == '__main__':
    print(f'Active backend: {fk.backend_name()} (rust_available={fk.rust_available()})')
    stats = run_microbenchmark()
    for name, row in stats.items():
        print(f'  {name:54s} | py={row["python_ms"]:8.4f} ms | rust={row["rust_ms"]:8.4f} ms | speedup={row["speedup"]:6.1f}x')
