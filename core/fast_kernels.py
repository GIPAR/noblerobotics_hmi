"""Typed ctypes bridge to `native/nara_fast_core` with bit-for-bit Python/NumPy fallback.

Strictly independent of LLM/VLM/HTTP/agent packages so safety and perception
modules remain deterministic, offline-capable, and portable across both x86_64
simulation containers and ARM64 NVIDIA Jetson Orin AGX (ROS 2 Jazzy).
"""
from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

BackendName = Literal['rust', 'python']
BackendChoice = Literal['auto', 'rust', 'python']

STATUS_OK = 0
STATUS_INVALID_INPUT = -1
STATUS_LOW_USABLE_RATIO = -2
STATUS_BUFFER_TOO_SMALL = -3
EXPECTED_ABI_VERSION = 1
MAX_SWEPT_STEPS = 4096

_MAX_SIZE_T = (1 << (ctypes.sizeof(ctypes.c_size_t) * 8)) - 1

_EMPTY_XY = np.empty((0, 2), dtype=np.float64)
_EMPTY_XY.setflags(write=False)
_EMPTY_XYZRGB = np.empty((0, 6), dtype=np.float64)
_EMPTY_XYZRGB.setflags(write=False)
_EMPTY_KEYS = np.empty((0, 3), dtype=np.int64)
_EMPTY_KEYS.setflags(write=False)


class _CLidarFilterResult(ctypes.Structure):
    _fields_ = [
        ('status', ctypes.c_int32),
        ('out_count', ctypes.c_size_t),
        ('usable_count', ctypes.c_size_t),
        ('close_hazard_count', ctypes.c_size_t),
        ('non_finite_count', ctypes.c_size_t),
        ('pos_inf_count', ctypes.c_size_t),
        ('self_filtered_count', ctypes.c_size_t),
    ]


class _CRgbdProjectResult(ctypes.Structure):
    _fields_ = [
        ('status', ctypes.c_int32),
        ('out_count', ctypes.c_size_t),
        ('total_unique', ctypes.c_size_t),
        ('valid_pixels', ctypes.c_size_t),
        ('skipped_non_finite', ctypes.c_size_t),
        ('skipped_out_of_range', ctypes.c_size_t),
    ]


@dataclass(frozen=True)
class LidarScanFilterOutput:
    ok: bool
    status: int
    points_xy: np.ndarray
    usable_count: int
    close_hazard_count: int
    non_finite_count: int
    pos_inf_count: int
    self_filtered_count: int


@dataclass(frozen=True)
class RgbdVoxelProjectOutput:
    ok: bool
    status: int
    points_xyzrgb: np.ndarray
    voxel_keys: np.ndarray
    total_unique: int
    valid_pixels: int
    skipped_non_finite: int
    skipped_out_of_range: int


def _is_finite_real(value: object) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_valid_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_valid_size_t(value: object, *, min_value: int = 0) -> bool:
    if not _is_valid_int(value):
        return False
    iv = int(value)
    return min_value <= iv <= _MAX_SIZE_T


def _candidate_library_paths() -> list[Path]:
    override = os.getenv('NARA_FAST_CORE_LIB')
    if override is not None and override.strip():
        return [Path(override.strip())]
    repo_root = Path(__file__).resolve().parents[1]
    return [repo_root / 'native' / 'nara_fast_core' / 'libnara_fast_core.so']


def _configure_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i16_p = ctypes.POINTER(ctypes.c_int16)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.nara_fast_core_abi_version.argtypes = []
    lib.nara_fast_core_abi_version.restype = ctypes.c_uint32
    abi = int(lib.nara_fast_core_abi_version())
    if abi != EXPECTED_ABI_VERSION:
        raise OSError(f'Incompatible nara_fast_core ABI version: expected {EXPECTED_ABI_VERSION}, got {abi}')

    lib.nara_filter_lidar_scan.argtypes = [
        c_f64_p,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_size_t,
        c_f64_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CLidarFilterResult),
    ]
    lib.nara_filter_lidar_scan.restype = ctypes.c_int32

    lib.nara_swept_collision_min_clearance.argtypes = [
        c_f64_p,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.nara_swept_collision_min_clearance.restype = ctypes.c_double

    lib.nara_swept_box_collision.argtypes = [
        c_f64_p,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.nara_swept_box_collision.restype = ctypes.c_int32

    lib.nara_rgbd_voxel_project.argtypes = [
        c_f32_p,
        c_u8_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_f64_p,
        c_f64_p,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CRgbdProjectResult),
    ]
    lib.nara_rgbd_voxel_project.restype = ctypes.c_int32

    lib.nara_footprint_batch_free.argtypes = [
        c_i16_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int16,
        c_f64_p,
        ctypes.c_size_t,
        c_u8_p,
    ]
    lib.nara_footprint_batch_free.restype = ctypes.c_int32

    return lib


def _load_native_library() -> tuple[ctypes.CDLL | None, str | None]:
    if os.getenv('NARA_FAST_KERNELS_BACKEND', '').strip().lower() == 'python':
        return None, 'disabled_by_env'
    last_error: str | None = None
    for candidate in _candidate_library_paths():
        if not candidate.is_file():
            last_error = f'{candidate}: file not found'
            continue
        try:
            lib = ctypes.CDLL(str(candidate))
            return _configure_library(lib), None
        except (OSError, AttributeError) as exc:
            last_error = f'{candidate}: {exc}'
    return None, last_error or 'library_not_found'


_NATIVE_LIB, _NATIVE_LOAD_ERROR = _load_native_library()


def rust_available() -> bool:
    """Return True when the native Rust `libnara_fast_core.so` library is loaded."""
    return _NATIVE_LIB is not None


def native_load_error() -> str | None:
    """Return diagnostic reason when the native library is inactive, else None."""
    return _NATIVE_LOAD_ERROR


def backend_name() -> BackendName:
    """Return the active default execution backend (`'rust'` or `'python'`)."""
    return 'rust' if _NATIVE_LIB is not None else 'python'


def _use_rust(backend: BackendChoice) -> bool:
    if backend == 'python':
        return False
    if backend == 'rust':
        if _NATIVE_LIB is None:
            raise RuntimeError(f'Rust backend explicitly requested but unavailable: {_NATIVE_LOAD_ERROR}')
        return True
    if backend == 'auto':
        return _NATIVE_LIB is not None
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'rust', or 'python'")


# ============================================================================
# Kernel 1: filter_lidar_scan
# ============================================================================

def _empty_lidar_error(status: int = STATUS_INVALID_INPUT) -> LidarScanFilterOutput:
    return LidarScanFilterOutput(
        ok=False,
        status=status,
        points_xy=_EMPTY_XY,
        usable_count=0,
        close_hazard_count=0,
        non_finite_count=0,
        pos_inf_count=0,
        self_filtered_count=0,
    )


def _py_filter_lidar_scan(
    ranges: np.ndarray,
    range_min: float,
    range_max: float,
    angle_min: float,
    angle_increment: float,
    cos_y: float,
    sin_y: float,
    tx: float,
    ty: float,
    max_keep_range: float,
    fp_xmin: float,
    fp_xmax: float,
    fp_ymin: float,
    fp_ymax: float,
    min_usable_ratio: float,
    close_cluster_min: int,
) -> LidarScanFilterOutput:
    n = int(ranges.size)
    if n == 0 or ranges.ndim != 1:
        return _empty_lidar_error(STATUS_INVALID_INPUT)
    if (
        angle_increment == 0.0
        or range_min < 0.0
        or range_max <= range_min
        or max_keep_range <= 0.0
        or not (0.0 <= min_usable_ratio <= 1.0)
        or close_cluster_min <= 0
    ):
        return _empty_lidar_error(STATUS_INVALID_INPUT)
    rot_norm = math.hypot(cos_y, sin_y)
    if not math.isfinite(rot_norm) or abs(rot_norm - 1.0) > 0.05:
        return _empty_lidar_error(STATUS_INVALID_INPUT)

    is_finite = np.isfinite(ranges)
    is_pos_inf = np.isposinf(ranges)
    pos_inf_count = int(np.count_nonzero(is_pos_inf))
    non_finite_count = int(np.count_nonzero((~is_finite) & (~is_pos_inf)))

    with np.errstate(over='ignore', invalid='ignore'):
        close_mask = is_finite & (ranges > 0.0) & (ranges < range_min)
        close_cluster = np.zeros(n, dtype=bool)
        if np.any(close_mask):
            padded = np.empty(n + 2, dtype=np.int8)
            padded[0] = 0
            padded[1:-1] = close_mask
            padded[-1] = 0
            diff = np.diff(padded)
            starts = np.flatnonzero(diff == 1)
            ends = np.flatnonzero(diff == -1)
            for s_idx, e_idx in zip(starts, ends):
                if int(e_idx - s_idx) >= close_cluster_min:
                    close_cluster[s_idx:e_idx] = True
        close_hazard_count = int(np.count_nonzero(close_cluster))

        usable = (is_finite & (ranges >= range_min) & (ranges <= range_max)) | is_pos_inf | close_cluster
        usable_count = int(np.count_nonzero(usable))
        if (usable_count / n) < min_usable_ratio:
            return LidarScanFilterOutput(
                ok=False,
                status=STATUS_LOW_USABLE_RATIO,
                points_xy=_EMPTY_XY,
                usable_count=usable_count,
                close_hazard_count=close_hazard_count,
                non_finite_count=non_finite_count,
                pos_inf_count=pos_inf_count,
                self_filtered_count=0,
            )

        keep_limit = min(max_keep_range, range_max)
        valid = is_finite & (ranges >= range_min) & (ranges < keep_limit)
        combined = valid | close_cluster
        if not np.any(combined):
            return LidarScanFilterOutput(
                ok=True,
                status=STATUS_OK,
                points_xy=_EMPTY_XY,
                usable_count=usable_count,
                close_hazard_count=close_hazard_count,
                non_finite_count=non_finite_count,
                pos_inf_count=pos_inf_count,
                self_filtered_count=0,
            )

        idx = np.flatnonzero(combined)
        eff_ranges = np.where(close_cluster[idx], range_min, ranges[idx])
        angles = angle_min + idx.astype(np.float64) * angle_increment
        if not np.isfinite(angles).all():
            return _empty_lidar_error(STATUS_INVALID_INPUT)
        lx = eff_ranges * np.cos(angles)
        ly = eff_ranges * np.sin(angles)
        rx = lx * cos_y - ly * sin_y + tx
        ry = lx * sin_y + ly * cos_y + ty
    if not (np.isfinite(rx).all() and np.isfinite(ry).all()):
        return _empty_lidar_error(STATUS_INVALID_INPUT)

    filter_self = fp_xmin <= fp_xmax and fp_ymin <= fp_ymax
    if filter_self:
        own = (rx >= fp_xmin) & (rx <= fp_xmax) & (ry >= fp_ymin) & (ry <= fp_ymax)
        self_filtered_count = int(np.count_nonzero(own))
        keep = ~own
        points = np.ascontiguousarray(np.column_stack((rx[keep], ry[keep])), dtype=np.float64)
    else:
        self_filtered_count = 0
        points = np.ascontiguousarray(np.column_stack((rx, ry)), dtype=np.float64)

    return LidarScanFilterOutput(
        ok=True,
        status=STATUS_OK,
        points_xy=points,
        usable_count=usable_count,
        close_hazard_count=close_hazard_count,
        non_finite_count=non_finite_count,
        pos_inf_count=pos_inf_count,
        self_filtered_count=self_filtered_count,
    )


def filter_lidar_scan(
    ranges: np.ndarray | Sequence[float],
    range_min: float,
    range_max: float,
    angle_min: float,
    angle_increment: float,
    *,
    cos_y: float = 1.0,
    sin_y: float = 0.0,
    tx: float = 0.0,
    ty: float = 0.0,
    max_keep_range: float = 6.0,
    footprint: tuple[float, float, float, float] | None = (-0.21, 0.97, -0.33, 0.42),
    min_usable_ratio: float = 0.8,
    close_cluster_min: int = 3,
    backend: BackendChoice = 'auto',
) -> LidarScanFilterOutput:
    """Filter `LaserScan` ranges, preserve contiguous `< range_min` close-obstacle clusters,
    transform valid beams into the robot frame, and optionally drop self-footprint returns."""
    use_rust = _use_rust(backend)

    scalars = (range_min, range_max, angle_min, angle_increment, cos_y, sin_y, tx, ty, max_keep_range, min_usable_ratio)
    if not all(_is_finite_real(v) for v in scalars) or not _is_valid_size_t(close_cluster_min, min_value=1):
        return _empty_lidar_error(STATUS_INVALID_INPUT)

    if footprint is None:
        fp_xmin, fp_xmax, fp_ymin, fp_ymax = 1.0, -1.0, 1.0, -1.0
    else:
        if not isinstance(footprint, (tuple, list, np.ndarray)) or len(footprint) != 4:
            return _empty_lidar_error(STATUS_INVALID_INPUT)
        if not all(_is_finite_real(v) for v in footprint):
            return _empty_lidar_error(STATUS_INVALID_INPUT)
        fp_xmin, fp_xmax, fp_ymin, fp_ymax = (float(v) for v in footprint)
        if fp_xmin > fp_xmax or fp_ymin > fp_ymax:
            return _empty_lidar_error(STATUS_INVALID_INPUT)

    try:
        arr = np.ascontiguousarray(ranges, dtype=np.float64)
    except (TypeError, ValueError):
        return _empty_lidar_error(STATUS_INVALID_INPUT)
    if arr.ndim != 1 or arr.size == 0:
        return _empty_lidar_error(STATUS_INVALID_INPUT)

    f_rmin = float(range_min)
    f_rmax = float(range_max)
    f_amin = float(angle_min)
    f_ainc = float(angle_increment)
    f_cos = float(cos_y)
    f_sin = float(sin_y)
    f_tx = float(tx)
    f_ty = float(ty)
    f_keep = float(max_keep_range)
    f_ratio = float(min_usable_ratio)
    i_cluster = int(close_cluster_min)

    if not use_rust:
        return _py_filter_lidar_scan(
            arr, f_rmin, f_rmax, f_amin, f_ainc, f_cos, f_sin, f_tx, f_ty,
            f_keep, fp_xmin, fp_xmax, fp_ymin, fp_ymax, f_ratio, i_cluster,
        )

    assert _NATIVE_LIB is not None
    n = int(arr.size)
    out_xy = np.empty((n, 2), dtype=np.float64)
    c_res = _CLidarFilterResult()
    status = int(
        _NATIVE_LIB.nara_filter_lidar_scan(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            f_rmin,
            f_rmax,
            f_amin,
            f_ainc,
            f_keep,
            f_cos,
            f_sin,
            f_tx,
            f_ty,
            fp_xmin,
            fp_xmax,
            fp_ymin,
            fp_ymax,
            f_ratio,
            i_cluster,
            out_xy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            ctypes.byref(c_res),
        )
    )
    out_count = int(c_res.out_count)
    if status == STATUS_OK and out_count > 0:
        points = out_xy[:out_count].copy() if out_count < n else out_xy
    else:
        points = _EMPTY_XY
    return LidarScanFilterOutput(
        ok=(status == STATUS_OK),
        status=status,
        points_xy=points,
        usable_count=int(c_res.usable_count),
        close_hazard_count=int(c_res.close_hazard_count),
        non_finite_count=int(c_res.non_finite_count),
        pos_inf_count=int(c_res.pos_inf_count),
        self_filtered_count=int(c_res.self_filtered_count),
    )


# ============================================================================
# Kernel 2: swept_collision_min_clearance (+ swept_box_collision)
# ============================================================================

def _parse_points_xy(points_xy: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray | None:
    try:
        arr = np.asarray(points_xy, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 2):
            return _EMPTY_XY
        return None
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None
    return np.ascontiguousarray(arr, dtype=np.float64)


def _py_swept_collision_min_clearance(
    points: np.ndarray,
    v: float,
    w: float,
    horizon_s: float,
    steps: int,
    robot_radius: float,
    margin: float,
) -> float:
    if not all(_is_finite_real(val) for val in (v, w, horizon_s, robot_radius, margin)):
        return -1.0
    if not _is_valid_int(steps) or not (1 <= int(steps) <= MAX_SWEPT_STEPS):
        return -1.0
    v = float(v)
    w = float(w)
    horizon_s = float(horizon_s)
    robot_radius = float(robot_radius)
    margin = float(margin)
    steps = int(steps)
    if horizon_s < 0.0 or robot_radius < 0.0 or margin < 0.0:
        return -1.0
    inflated = robot_radius + margin
    if not math.isfinite(inflated):
        return -1.0
    if points.shape[0] == 0:
        return float('inf')
    if not np.isfinite(points).all():
        return -1.0

    eff_steps = 1 if (horizon_s == 0.0 or (v == 0.0 and w == 0.0)) else steps
    curved = eff_steps > 1 and abs(w) > 1e-6
    r_turn = (v / w) if curved else 0.0
    if curved and (not math.isfinite(r_turn) or not math.isfinite(w * horizon_s) or not math.isfinite(2.0 * abs(r_turn))):
        return -1.0
    if eff_steps > 1 and not curved and not math.isfinite(v * horizon_s):
        return -1.0

    with np.errstate(over='ignore', invalid='ignore'):
        if eff_steps == 1:
            ax = np.array([0.0], dtype=np.float64)
            ay = np.array([0.0], dtype=np.float64)
        else:
            times = np.linspace(0.0, horizon_s, steps, dtype=np.float64)
            if not np.isfinite(times).all():
                return -1.0
            if curved:
                theta = w * times
                ax = r_turn * np.sin(theta)
                ay = r_turn * (1.0 - np.cos(theta))
            else:
                ax = v * times
                ay = np.zeros_like(times)
            if not (np.isfinite(ax).all() and np.isfinite(ay).all()):
                return -1.0

        px = points[:, 0]
        py = points[:, 1]
        max_abs = max(float(np.max(np.abs(points))), float(np.max(np.abs(ax))), float(np.max(np.abs(ay))))
        if max_abs < 1e140:
            min_d2 = float('inf')
            for x_k, y_k in zip(ax, ay):
                dx = px - x_k
                dy = py - y_k
                d2 = float(np.min(dx * dx + dy * dy))
                if d2 < min_d2:
                    min_d2 = d2
            min_dist = math.sqrt(min_d2)
        else:
            min_dist = float('inf')
            for x_k, y_k in zip(ax, ay):
                dx = px - x_k
                dy = py - y_k
                if not (np.isfinite(dx).all() and np.isfinite(dy).all()):
                    return -1.0
                dists = np.hypot(dx, dy)
                if not np.isfinite(dists).all():
                    return -1.0
                d = float(np.min(dists))
                if d < min_dist:
                    min_dist = d
    if not math.isfinite(min_dist):
        return -1.0
    clearance = min_dist - inflated
    return 0.0 if clearance <= 0.0 else float(clearance)


def swept_collision_min_clearance(
    points_xy: np.ndarray | Sequence[Sequence[float]],
    v: float,
    w: float,
    horizon_s: float = 1.2,
    steps: int = 25,
    robot_radius: float = 0.55,
    margin: float = 0.12,
    *,
    backend: BackendChoice = 'auto',
) -> float:
    """Evaluate differential-drive swept-footprint arc `(v, w, horizon_s, steps, robot_radius, margin)`
    against 2D obstacle points. Returns exact Euclidean clearance (`>= 0.0`, `+inf` if no obstacles),
    or `-1.0` fail-closed on any `NaN`/`Inf`/invalid input."""
    use_rust = _use_rust(backend)

    if not all(_is_finite_real(val) for val in (v, w, horizon_s, robot_radius, margin)):
        return -1.0
    if not _is_valid_size_t(steps, min_value=1) or int(steps) > MAX_SWEPT_STEPS:
        return -1.0
    points = _parse_points_xy(points_xy)
    if points is None:
        return -1.0

    f_v = float(v)
    f_w = float(w)
    f_h = float(horizon_s)
    f_r = float(robot_radius)
    f_m = float(margin)
    i_steps = int(steps)

    if not use_rust:
        return _py_swept_collision_min_clearance(points, f_v, f_w, f_h, i_steps, f_r, f_m)

    assert _NATIVE_LIB is not None
    ptr = points.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if points.shape[0] > 0 else ctypes.POINTER(ctypes.c_double)()
    return float(
        _NATIVE_LIB.nara_swept_collision_min_clearance(
            ptr,
            int(points.shape[0]),
            f_v,
            f_w,
            f_h,
            i_steps,
            f_r,
            f_m,
        )
    )


def _py_swept_box_collision(
    points: np.ndarray,
    linear: float,
    angular: float,
    horizon: float,
    margin: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> bool:
    if not all(_is_finite_real(val) for val in (linear, angular, horizon, margin, xmin, xmax, ymin, ymax)):
        return True
    linear = float(linear)
    angular = float(angular)
    horizon = float(horizon)
    margin = float(margin)
    xmin = float(xmin)
    xmax = float(xmax)
    ymin = float(ymin)
    ymax = float(ymax)
    if horizon < 0.0 or margin < 0.0 or xmin > xmax or ymin > ymax:
        return True
    if linear == 0.0 and angular == 0.0:
        return False

    max_x = max(abs(xmin), abs(xmax))
    max_y = max(abs(ymin), abs(ymax))
    max_body_radius = math.hypot(max_x, max_y)
    pad_x = max_x + margin
    pad_y = max_y + margin
    bx_min = xmin - margin
    bx_max = xmax + margin
    by_min = ymin - margin
    by_max = ymax + margin
    travel_bound = abs(linear) * horizon
    radius = math.hypot(pad_x, pad_y) + travel_bound
    if not all(
        math.isfinite(val)
        for val in (max_body_radius, pad_x, pad_y, bx_min, bx_max, by_min, by_max, travel_bound, radius)
    ):
        return True

    curved = abs(angular) > 1e-6
    r_turn = (linear / angular) if curved else 0.0
    if curved and (not math.isfinite(r_turn) or not math.isfinite(angular * horizon)):
        return True

    if horizon == 0.0:
        steps = 1
        times: tuple[float, ...] | np.ndarray = (0.0,)
    else:
        swept_arc = (abs(linear) + max_body_radius * abs(angular)) * horizon
        raw_steps = swept_arc / 0.03
        if (
            not (math.isfinite(swept_arc) and math.isfinite(raw_steps))
            or raw_steps < 0.0
            or math.ceil(raw_steps) > (MAX_SWEPT_STEPS - 1)
        ):
            return True
        steps = max(25, math.ceil(raw_steps) + 1)
        if not (1 <= steps <= MAX_SWEPT_STEPS):
            return True
        with np.errstate(over='ignore', invalid='ignore'):
            times = np.linspace(0.0, horizon, steps, dtype=np.float64)
        if not np.isfinite(times).all():
            return True

    if points.ndim != 2 or points.shape[1] != 2:
        return True
    if points.shape[0] == 0:
        return False
    if not np.isfinite(points).all():
        return True

    radius_sq = radius * radius
    with np.errstate(over='ignore', invalid='ignore'):
        if math.isfinite(radius_sq):
            p2 = np.sum(points * points, axis=1)
            if np.isfinite(p2).all():
                near = points[p2 <= radius_sq]
            else:
                dists = np.hypot(points[:, 0], points[:, 1])
                if not np.isfinite(dists).all():
                    return True
                near = points[dists <= radius]
        else:
            dists = np.hypot(points[:, 0], points[:, 1])
            if not np.isfinite(dists).all():
                return True
            near = points[dists <= radius]
    if near.shape[0] == 0:
        return False

    def clearance(px: np.ndarray, py: np.ndarray) -> np.ndarray | None:
        with np.errstate(over='ignore', invalid='ignore'):
            d_left = xmin - px
            d_right = px - xmax
            d_bot = ymin - py
            d_top = py - ymax
            if not (
                np.isfinite(d_left).all()
                and np.isfinite(d_right).all()
                and np.isfinite(d_bot).all()
                and np.isfinite(d_top).all()
            ):
                return None
            out = np.hypot(
                np.maximum(np.maximum(d_left, d_right), 0.0),
                np.maximum(np.maximum(d_bot, d_top), 0.0),
            )
            if not np.isfinite(out).all():
                return None
            return out

    def in_margin(dist: np.ndarray) -> np.ndarray:
        return (dist < margin) if margin > 0.0 else (dist <= 0.0)

    initial_clearance = clearance(near[:, 0], near[:, 1])
    if initial_clearance is None:
        return True
    initial_margin = in_margin(initial_clearance)
    egress = (
        angular == 0.0
        and abs(linear) <= 0.10
        and bool(np.all(initial_clearance[initial_margin] >= 0.02))
    )
    previous_clearance = initial_clearance

    for t in times:
        t_f = float(t)
        theta = angular * t_f
        if not math.isfinite(theta):
            return True
        if curved:
            x = r_turn * math.sin(theta)
            y = r_turn * (1.0 - math.cos(theta))
        else:
            x, y = linear * t_f, 0.0
        if not (math.isfinite(x) and math.isfinite(y)):
            return True
        c, s = math.cos(theta), math.sin(theta)
        with np.errstate(over='ignore', invalid='ignore'):
            dx, dy = near[:, 0] - x, near[:, 1] - y
            px, py = c * dx + s * dy, -s * dx + c * dy
        if not (np.isfinite(dx).all() and np.isfinite(dy).all() and np.isfinite(px).all() and np.isfinite(py).all()):
            return True
        box = (px >= bx_min) & (px <= bx_max) & (py >= by_min) & (py <= by_max)
        if np.any(box):
            distances = clearance(px, py)
            if distances is None:
                return True
            overlap = box & in_margin(distances)
            if np.any(overlap):
                if (
                    not egress
                    or np.any(overlap & ~initial_margin)
                    or np.any(distances[initial_margin] < previous_clearance[initial_margin] - 1e-6)
                ):
                    return True
                if t_f > 0.0 and np.any(distances[initial_margin] <= initial_clearance[initial_margin]):
                    return True
            if egress and np.any(initial_margin):
                previous_clearance = distances
    return False


def swept_box_collision(
    points_xy: np.ndarray | Sequence[Sequence[float]],
    linear: float,
    angular: float,
    horizon: float = 1.2,
    margin: float = 0.12,
    footprint: tuple[float, float, float, float] | None = (-0.21, 0.97, -0.33, 0.42),
    *,
    backend: BackendChoice = 'auto',
) -> bool:
    """Drop-in rectangular rounded-footprint swept collision check matching `nara_safety.swept_collision`."""
    use_rust = _use_rust(backend)

    if not all(_is_finite_real(val) for val in (linear, angular, horizon, margin)):
        return True
    if not isinstance(footprint, (tuple, list, np.ndarray)) or len(footprint) != 4:
        return True
    if not all(_is_finite_real(val) for val in footprint):
        return True
    f_lin, f_ang, f_hor, f_mar = float(linear), float(angular), float(horizon), float(margin)
    xmin, xmax, ymin, ymax = (float(val) for val in footprint)
    if f_hor < 0.0 or f_mar < 0.0 or xmin > xmax or ymin > ymax:
        return True
    if f_lin == 0.0 and f_ang == 0.0:
        return False
    points = _parse_points_xy(points_xy)
    if points is None:
        return True

    if not use_rust:
        return _py_swept_box_collision(points, f_lin, f_ang, f_hor, f_mar, xmin, xmax, ymin, ymax)

    assert _NATIVE_LIB is not None
    ptr = points.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if points.shape[0] > 0 else ctypes.POINTER(ctypes.c_double)()
    return bool(
        _NATIVE_LIB.nara_swept_box_collision(
            ptr,
            int(points.shape[0]),
            f_lin,
            f_ang,
            f_hor,
            f_mar,
            xmin,
            xmax,
            ymin,
            ymax,
        )
    )


# ============================================================================
# Kernel 3: rgbd_voxel_project
# ============================================================================

def _empty_rgbd_error(status: int = STATUS_INVALID_INPUT) -> RgbdVoxelProjectOutput:
    return RgbdVoxelProjectOutput(
        ok=False,
        status=status,
        points_xyzrgb=_EMPTY_XYZRGB,
        voxel_keys=_EMPTY_KEYS,
        total_unique=0,
        valid_pixels=0,
        skipped_non_finite=0,
        skipped_out_of_range=0,
    )


def _py_rgbd_voxel_project(
    depth_f32: np.ndarray,
    rgb_u8: np.ndarray,
    k_f64: np.ndarray,
    t_f64: np.ndarray,
    stride: int,
    min_depth: float,
    max_depth: float,
    voxel_m: float,
    max_points: int | None,
) -> RgbdVoxelProjectOutput:
    h, w = depth_f32.shape
    v_idx = np.arange(0, h, min(stride, h), dtype=np.intp)
    u_idx = np.arange(0, w, min(stride, w), dtype=np.intp)
    v_grid, u_grid = np.meshgrid(v_idx, u_idx, indexing='ij')
    z_raw = depth_f32[v_grid, u_grid]
    non_finite_mask = ~np.isfinite(z_raw)
    skipped_non_finite = int(np.count_nonzero(non_finite_mask))

    with np.errstate(over='ignore', invalid='ignore'):
        z_f64 = z_raw.astype(np.float64)
        in_range = (~non_finite_mask) & (z_f64 >= min_depth) & (z_f64 <= max_depth)
    skipped_out_of_range = int(z_raw.size - skipped_non_finite - int(np.count_nonzero(in_range)))
    if not np.any(in_range):
        return RgbdVoxelProjectOutput(
            ok=True,
            status=STATUS_OK,
            points_xyzrgb=_EMPTY_XYZRGB,
            voxel_keys=_EMPTY_KEYS,
            total_unique=0,
            valid_pixels=0,
            skipped_non_finite=skipped_non_finite,
            skipped_out_of_range=skipped_out_of_range,
        )

    u_sel = u_grid[in_range].astype(np.float64)
    v_sel = v_grid[in_range].astype(np.float64)
    z_sel = z_f64[in_range]

    fx, cx = float(k_f64[0, 0]), float(k_f64[0, 2])
    fy, cy = float(k_f64[1, 1]), float(k_f64[1, 2])
    with np.errstate(over='ignore', invalid='ignore'):
        xc = (u_sel - cx) * z_sel / fx
        yc = (v_sel - cy) * z_sel / fy

        wx = t_f64[0, 0] * xc + t_f64[0, 1] * yc + t_f64[0, 2] * z_sel + t_f64[0, 3]
        wy = t_f64[1, 0] * xc + t_f64[1, 1] * yc + t_f64[1, 2] * z_sel + t_f64[1, 3]
        wz = t_f64[2, 0] * xc + t_f64[2, 1] * yc + t_f64[2, 2] * z_sel + t_f64[2, 3]

        finite_world = np.isfinite(wx) & np.isfinite(wy) & np.isfinite(wz)
        qx = np.floor(wx / voxel_m)
        qy = np.floor(wy / voxel_m)
        qz = np.floor(wz / voxel_m)
    finite_q = (
        finite_world
        & np.isfinite(qx)
        & np.isfinite(qy)
        & np.isfinite(qz)
        & (np.abs(qx) < 9.0e18)
        & (np.abs(qy) < 9.0e18)
        & (np.abs(qz) < 9.0e18)
    )
    extra_non_finite = int(np.count_nonzero(~finite_q))
    skipped_non_finite += extra_non_finite
    valid_pixels = int(np.count_nonzero(finite_q))
    if valid_pixels == 0:
        return RgbdVoxelProjectOutput(
            ok=True,
            status=STATUS_OK,
            points_xyzrgb=_EMPTY_XYZRGB,
            voxel_keys=_EMPTY_KEYS,
            total_unique=0,
            valid_pixels=0,
            skipped_non_finite=skipped_non_finite,
            skipped_out_of_range=skipped_out_of_range,
        )

    colors_all = rgb_u8[v_grid[in_range], u_grid[in_range], :3].astype(np.float64) / 255.0
    if extra_non_finite:
        wx = wx[finite_q]
        wy = wy[finite_q]
        wz = wz[finite_q]
        qx = qx[finite_q]
        qy = qy[finite_q]
        qz = qz[finite_q]
        colors_all = colors_all[finite_q]

    keys_all = np.column_stack((qx.astype(np.int64), qy.astype(np.int64), qz.astype(np.int64)))
    _, first_idx = np.unique(keys_all, axis=0, return_index=True)
    # Sort first-occurrence indices to preserve exact row-major first-seen order matching Rust.
    first_idx.sort()
    total_unique = int(first_idx.size)

    overflow = max_points is not None and total_unique > max_points
    if overflow and max_points is not None:
        first_idx = first_idx[:max_points]

    pts = np.ascontiguousarray(
        np.column_stack((wx[first_idx], wy[first_idx], wz[first_idx], colors_all[first_idx])),
        dtype=np.float64,
    )
    keys = np.ascontiguousarray(keys_all[first_idx], dtype=np.int64)
    status = STATUS_BUFFER_TOO_SMALL if overflow else STATUS_OK
    return RgbdVoxelProjectOutput(
        ok=(status == STATUS_OK),
        status=status,
        points_xyzrgb=pts,
        voxel_keys=keys,
        total_unique=total_unique,
        valid_pixels=valid_pixels,
        skipped_non_finite=skipped_non_finite,
        skipped_out_of_range=skipped_out_of_range,
    )


def rgbd_voxel_project(
    depth: np.ndarray,
    rgb: np.ndarray,
    k: np.ndarray,
    optical_to_fixed: np.ndarray,
    *,
    stride: int = 4,
    min_depth: float = 0.25,
    max_depth: float = 8.0,
    voxel_m: float = 0.07,
    max_points: int | None = None,
    backend: BackendChoice = 'auto',
) -> RgbdVoxelProjectOutput:
    """Project strided `(H, W)` float32 depth + `(H, W, 3)` uint8 RGB into voxel-deduplicated
    `(x, y, z, r, g, b)` points in the fixed frame, skipping non-finite and out-of-range depths."""
    use_rust = _use_rust(backend)

    if (
        not _is_valid_size_t(stride, min_value=1)
        or not all(_is_finite_real(v) for v in (min_depth, max_depth, voxel_m))
        or float(min_depth) < 0.0
        or float(max_depth) <= float(min_depth)
        or float(voxel_m) <= 0.0
    ):
        return _empty_rgbd_error(STATUS_INVALID_INPUT)
    if max_points is not None and not _is_valid_size_t(max_points, min_value=0):
        return _empty_rgbd_error(STATUS_INVALID_INPUT)

    try:
        depth_arr = np.ascontiguousarray(depth, dtype=np.float32)
        rgb_raw = np.asarray(rgb)
        k_arr = np.ascontiguousarray(k, dtype=np.float64)
        t_arr = np.ascontiguousarray(optical_to_fixed, dtype=np.float64)
    except (TypeError, ValueError):
        return _empty_rgbd_error(STATUS_INVALID_INPUT)

    if (
        depth_arr.ndim != 2
        or depth_arr.shape[0] == 0
        or depth_arr.shape[1] == 0
        or rgb_raw.ndim != 3
        or rgb_raw.shape[:2] != depth_arr.shape
        or rgb_raw.shape[2] < 3
        or k_arr.shape != (3, 3)
        or t_arr.shape != (4, 4)
    ):
        return _empty_rgbd_error(STATUS_INVALID_INPUT)
    if not (np.isfinite(k_arr).all() and np.isfinite(t_arr).all()):
        return _empty_rgbd_error(STATUS_INVALID_INPUT)
    if float(k_arr[0, 0]) <= 0.0 or float(k_arr[1, 1]) <= 0.0:
        return _empty_rgbd_error(STATUS_INVALID_INPUT)

    rgb_arr = np.ascontiguousarray(rgb_raw[:, :, :3], dtype=np.uint8)
    i_stride = int(stride)
    f_min = float(min_depth)
    f_max = float(max_depth)
    f_vox = float(voxel_m)
    i_cap = int(max_points) if max_points is not None else None

    if not use_rust:
        return _py_rgbd_voxel_project(depth_arr, rgb_arr, k_arr, t_arr, i_stride, f_min, f_max, f_vox, i_cap)

    assert _NATIVE_LIB is not None
    h, w = int(depth_arr.shape[0]), int(depth_arr.shape[1])
    sampled_max = ((h + i_stride - 1) // i_stride) * ((w + i_stride - 1) // i_stride)
    out_cap = min(sampled_max, i_cap) if i_cap is not None else sampled_max
    out_pts = np.empty((out_cap, 6), dtype=np.float64)
    out_keys = np.empty((out_cap, 3), dtype=np.int64)
    c_res = _CRgbdProjectResult()

    pts_ptr = out_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if out_cap > 0 else ctypes.POINTER(ctypes.c_double)()
    keys_ptr = out_keys.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if out_cap > 0 else ctypes.POINTER(ctypes.c_int64)()

    status = int(
        _NATIVE_LIB.nara_rgbd_voxel_project(
            depth_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rgb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            h,
            w,
            k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            i_stride,
            f_min,
            f_max,
            f_vox,
            pts_ptr,
            keys_ptr,
            out_cap,
            ctypes.byref(c_res),
        )
    )
    count = int(c_res.out_count)
    if status in (STATUS_OK, STATUS_BUFFER_TOO_SMALL) and count > 0:
        # Copy tightly when sparse so a small output does not pin the full scratch buffer.
        pts_view = out_pts[:count].copy() if count < out_cap else out_pts
        keys_view = out_keys[:count].copy() if count < out_cap else out_keys
    else:
        pts_view = _EMPTY_XYZRGB
        keys_view = _EMPTY_KEYS
    return RgbdVoxelProjectOutput(
        ok=(status == STATUS_OK),
        status=status,
        points_xyzrgb=pts_view,
        voxel_keys=keys_view,
        total_unique=int(c_res.total_unique),
        valid_pixels=int(c_res.valid_pixels),
        skipped_non_finite=int(c_res.skipped_non_finite),
        skipped_out_of_range=int(c_res.skipped_out_of_range),
    )


# ============================================================================
# Kernel 4: footprint_batch_free
# ============================================================================

def _coerce_occupancy_grid_i16(grid: np.ndarray) -> np.ndarray | None:
    """Strictly validate an integer 2D occupancy grid and saturate wider ints to int16.

    Rejects float/bool/object grids fail-closed so `NaN`/`Inf` or overflowing integers
    (such as `int32(65536)`) can NEVER silently wrap or coerce to `0` (free space).
    """
    try:
        raw = np.asarray(grid)
    except (TypeError, ValueError):
        return None
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] == 0:
        return None
    if not np.issubdtype(raw.dtype, np.integer):
        return None
    if raw.dtype in (np.int16, np.int8, np.uint8):
        return np.ascontiguousarray(raw, dtype=np.int16)
    if np.issubdtype(raw.dtype, np.unsignedinteger):
        return np.ascontiguousarray(np.minimum(raw, 32767), dtype=np.int16)
    return np.ascontiguousarray(np.clip(raw, -32768, 32767), dtype=np.int16)


def _py_footprint_batch_free(
    grid: np.ndarray,
    origin_x: float,
    origin_y: float,
    resolution: float,
    footprint_radius: float,
    occ_threshold: int,
    poses: np.ndarray,
) -> np.ndarray:
    n_poses = int(poses.shape[0])
    out = np.zeros((n_poses,), dtype=np.uint8)
    if n_poses == 0:
        return out
    if not all(_is_finite_real(v) for v in (origin_x, origin_y, resolution, footprint_radius)):
        return out
    origin_x = float(origin_x)
    origin_y = float(origin_y)
    resolution = float(resolution)
    footprint_radius = float(footprint_radius)
    height, width = int(grid.shape[0]), int(grid.shape[1])
    if height == 0 or width == 0 or resolution <= 0.0 or footprint_radius < 0.0:
        return out

    r_sq = footprint_radius * footprint_radius
    if not math.isfinite(r_sq):
        return out

    for m in range(n_poses):
        px = float(poses[m, 0])
        py = float(poses[m, 1])
        if not (math.isfinite(px) and math.isfinite(py)):
            continue
        raw_min_gx = (px - footprint_radius - origin_x) / resolution
        raw_max_gx = (px + footprint_radius - origin_x) / resolution
        raw_min_gy = (py - footprint_radius - origin_y) / resolution
        raw_max_gy = (py + footprint_radius - origin_y) / resolution
        if not (
            math.isfinite(raw_min_gx)
            and math.isfinite(raw_max_gx)
            and math.isfinite(raw_min_gy)
            and math.isfinite(raw_max_gy)
        ):
            continue

        min_gx = math.floor(raw_min_gx)
        max_gx = math.floor(raw_max_gx)
        min_gy = math.floor(raw_min_gy)
        max_gy = math.floor(raw_max_gy)
        if min_gx < 0 or min_gy < 0 or min_gx > max_gx or min_gy > max_gy or max_gx >= width or max_gy >= height:
            continue

        if footprint_radius == 0.0:
            cell = int(grid[min_gy, min_gx])
            out[m] = 1 if (0 <= cell < occ_threshold) else 0
            continue

        is_free = True
        for gy in range(min_gy, max_gy + 1):
            y0 = origin_y + gy * resolution
            y1 = y0 + resolution
            if not (math.isfinite(y0) and math.isfinite(y1) and y0 <= y1):
                is_free = False
                break
            cy = min(max(py, y0), y1)
            dy = py - cy
            dy_sq = dy * dy
            if not math.isfinite(dy_sq):
                is_free = False
                break
            if dy_sq > r_sq:
                continue
            for gx in range(min_gx, max_gx + 1):
                x0 = origin_x + gx * resolution
                x1 = x0 + resolution
                if not (math.isfinite(x0) and math.isfinite(x1) and x0 <= x1):
                    is_free = False
                    break
                cx = min(max(px, x0), x1)
                dx = px - cx
                d2 = dx * dx + dy_sq
                if not math.isfinite(d2):
                    is_free = False
                    break
                if d2 <= r_sq:
                    cell = int(grid[gy, gx])
                    if cell < 0 or cell >= occ_threshold:
                        is_free = False
                        break
            if not is_free:
                break
        out[m] = 1 if is_free else 0
    return out


def footprint_batch_free(
    grid: np.ndarray,
    origin_x: float,
    origin_y: float,
    resolution: float,
    footprint_radius: float,
    poses_xy: np.ndarray | Sequence[Sequence[float]],
    *,
    occ_threshold: int = 25,
    backend: BackendChoice = 'auto',
) -> np.ndarray:
    """Evaluate 2D circular footprint occupancy clearance across `M` candidate `(x, y)` poses.

    Returns a `uint8` array of length `M` where `1` means completely free inside the map
    and `0` means blocked, unknown (`< 0`), out-of-bounds, non-integer grid, or `NaN`/`Inf`.
    """
    use_rust = _use_rust(backend)

    poses = _parse_points_xy(poses_xy)
    if poses is None:
        raise ValueError('poses_xy must be an array-like of shape (M, 2)')
    n_poses = int(poses.shape[0])
    if n_poses == 0:
        return np.empty((0,), dtype=np.uint8)

    if (
        not all(_is_finite_real(v) for v in (origin_x, origin_y, resolution, footprint_radius))
        or not _is_valid_int(occ_threshold)
    ):
        return np.zeros((n_poses,), dtype=np.uint8)

    grid_arr = _coerce_occupancy_grid_i16(grid)
    if grid_arr is None:
        return np.zeros((n_poses,), dtype=np.uint8)

    f_ox = float(origin_x)
    f_oy = float(origin_y)
    f_res = float(resolution)
    f_rad = float(footprint_radius)
    i_occ = max(-32768, min(32767, int(occ_threshold)))

    if f_res <= 0.0 or f_rad < 0.0:
        return np.zeros((n_poses,), dtype=np.uint8)

    if not use_rust:
        return _py_footprint_batch_free(grid_arr, f_ox, f_oy, f_res, f_rad, i_occ, poses)

    assert _NATIVE_LIB is not None
    out = np.zeros((n_poses,), dtype=np.uint8)
    status = int(
        _NATIVE_LIB.nara_footprint_batch_free(
            grid_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            int(grid_arr.shape[0]),
            int(grid_arr.shape[1]),
            f_ox,
            f_oy,
            f_res,
            f_rad,
            ctypes.c_int16(i_occ),
            poses.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_poses,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
    )
    if status != STATUS_OK:
        return np.zeros((n_poses,), dtype=np.uint8)
    return out
