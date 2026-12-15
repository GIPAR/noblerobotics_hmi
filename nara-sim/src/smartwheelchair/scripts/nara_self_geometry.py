"""Calibrated kinematic self-geometry for the NARA wheelchair and study avatar.

All primitives are expressed in ``base_link`` directly from the calibrated URDF
dimensions (``narawheelchair.xacro``, ``seated_occupant.xacro``,
``occupant_arm.xacro``, and the ``base_link.stl`` envelope). No world pose,
scenario label, room name, door color, LLM/VLM input, or actuator authority
ever enters this module.

Safety invariants:
- Only articulated distal links (``L_distal``) may ever be attributed as
  foreground self-returns, and only when every guard passes:
  1. Front-Guard (Case A): measured depth in front of all self-links is NEVER
     masked.
  2. All-hit distal match within ``tol_arm_m`` (default 4 mm) using pixel-center
     rays ``(u + pixel_center_offset, v + pixel_center_offset)``.
  3. Silhouette-Edge Guard: secondary (non-closest) distal link matches are
     accepted ONLY if at least one of the 4 pixel corners misses the closer
     occluding link ``k*`` (ruling out interior adversarial returns).
  4. Self-Presence Calibration Guard (Case C): if >15% of non-silhouette
     interior distal pixels measure ``Z_m > Z_self + 0.015 m`` (arm absent
     where encoders claim it is), self-masking is DISABLED for that view and
     callers fail closed to raw depth classification.
- Static partitions (``proximal``, ``occupant``, ``chair``) are attributed for
  diagnostics and analytical self-collision checking ONLY — never to waive
  foreground surface vetoes or 3x3 neighbor bleeds.
- Rays terminating on static or distal self-links strictly BEHIND a query point
  (``d < z - margin_m``) preserve free-space certification in the caller.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from nara_arm_geometry import JOINTS, LENGTHS, LIMITS, SHOULDER, forward

WRIST_LIMIT = (-1.8, 1.8)
CLAMP_LIMITS = ((-.02, .04), (-.04, .02))
ALL_ARM_JOINTS = (*JOINTS, 'occupant_wrist_pitch', 'occupant_front_clamp', 'occupant_back_clamp')
ALL_JOINT_LIMITS = (*LIMITS, WRIST_LIMIT, *CLAMP_LIMITS)

DISTAL_PARTITIONS = frozenset({'distal'})
STATIC_PARTITIONS = frozenset({'proximal', 'occupant', 'chair'})
VALID_PARTITIONS = DISTAL_PARTITIONS | STATIC_PARTITIONS

DEFAULT_TOL_ARM_M = .004
DEFAULT_TOL_STATIC_M = .006
DEFAULT_ABSENCE_MARGIN_M = .015
DEFAULT_MAX_ABSENCE_RATIO = .15
DEFAULT_MIN_INTERIOR_PIXELS = 8


@dataclass(frozen=True)
class SelfPrimitive:
    """Calibrated analytic primitive in ``base_link``."""
    name: str
    partition: str  # 'distal' | 'proximal' | 'occupant' | 'chair'
    kind: str       # 'sphere' | 'cylinder' | 'box'
    center: np.ndarray
    rotation: np.ndarray
    radius: float = 0.0
    half_length: float = 0.0
    half_size: np.ndarray | None = None

    def local_bounds_half_extent(self) -> np.ndarray:
        if self.kind == 'sphere':
            return np.array([self.radius, self.radius, self.radius], dtype=float)
        if self.kind == 'cylinder':
            return np.array([self.radius, self.radius, self.half_length], dtype=float)
        if self.kind == 'box' and self.half_size is not None:
            return np.asarray(self.half_size, dtype=float)
        raise ValueError(f'Unsupported primitive kind: {self.kind}')


@dataclass(frozen=True)
class SelfDepthBuffer:
    """Per-camera self-geometry depth buffer and fail-closed classification masks."""
    shape: tuple[int, int]
    t_min: np.ndarray
    min_link_index: np.ndarray
    primitives: tuple[SelfPrimitive, ...]
    is_self_distal: np.ndarray
    is_self_static: np.ndarray
    is_foreign_front: np.ndarray
    is_distal_silhouette_match: np.ndarray
    calibration_ok: bool
    calibration_reason: str
    interior_distal_pixels: int
    absent_distal_pixels: int
    absence_ratio: float
    pixel_center_offset: float
    tol_arm_m: float
    z_min_m: float
    z_max_m: float


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF intrinsic Z-Y-X (extrinsic R-P-Y) rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1., 0., 0.], [0., cr, -sr], [0., sr, cr]], dtype=float)
    ry = np.array([[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]], dtype=float)
    rz = np.array([[cy, -sy, 0.], [sy, cy, 0.], [0., 0., 1.]], dtype=float)
    return rz @ ry @ rx


def arm_rotation(yaw: float, pitch: float) -> np.ndarray:
    """Rotation matrix R_z(yaw) @ R_y(pitch) matching occupant_arm.xacro."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array([[cy, -sy, 0.], [sy, cy, 0.], [0., 0., 1.]], dtype=float) @ np.array(
        [[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]], dtype=float
    )


def _box_from_bounds(name: str, partition: str, low: Sequence[float], high: Sequence[float]) -> SelfPrimitive:
    lo = np.asarray(low, dtype=float)
    hi = np.asarray(high, dtype=float)
    return SelfPrimitive(
        name=name,
        partition=partition,
        kind='box',
        center=0.5 * (lo + hi),
        rotation=np.eye(3, dtype=float),
        half_size=0.5 * (hi - lo),
    )


def validate_arm_joints(joints: Mapping[str, float]) -> tuple[float, float, float, float, float, float]:
    """Validate and unpack the 6 calibrated study arm/gripper joint values."""
    values = [float(joints[name]) for name in ALL_ARM_JOINTS]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Non-finite joint measurement')
    if any(v < low - .002 or v > high + .002 for v, (low, high) in zip(values, ALL_JOINT_LIMITS)):
        raise ValueError('Joint outside study calibration')
    return tuple(values)  # type: ignore[return-value]


def distal_arm_primitives(joints: Mapping[str, float], *, gripper: bool = True) -> tuple[SelfPrimitive, ...]:
    """Build articulated distal arm primitives ``L_distal(q)`` in ``base_link``."""
    yaw, pitch, elbow, wrist, front, back = validate_arm_joints(joints)
    r_upper = arm_rotation(yaw, pitch)
    r_forearm = arm_rotation(yaw, pitch + elbow)
    r_hand = arm_rotation(yaw, pitch + elbow + wrist)

    elbow_pos = SHOULDER + r_upper @ np.array([0., 0., -LENGTHS[0]], dtype=float)
    forearm_center = elbow_pos + r_forearm @ np.array([0., 0., -.12], dtype=float)
    wrist_pos = forward(joints)
    palm_offset = np.array([0., .005, 0.], dtype=float) if gripper else np.zeros(3, dtype=float)
    palm_radius = .024 if gripper else .038
    palm_center = wrist_pos + r_hand @ palm_offset

    primitives = [
        SelfPrimitive(
            name='occupant_forearm',
            partition='distal',
            kind='cylinder',
            center=forearm_center,
            rotation=r_forearm,
            radius=.034,
            half_length=.12,
        ),
        SelfPrimitive(
            name='occupant_hand',
            partition='distal',
            kind='sphere',
            center=palm_center,
            rotation=r_hand,
            radius=palm_radius,
        ),
    ]
    if gripper:
        pad_half = np.array([.06, .035, .004], dtype=float)
        for name, offset, slide in (('occupant_front_finger', -.055, front), ('occupant_back_finger', .043, back)):
            primitives.append(
                SelfPrimitive(
                    name=name,
                    partition='distal',
                    kind='box',
                    center=wrist_pos + r_hand @ np.array([0., .08, offset + slide], dtype=float),
                    rotation=r_hand,
                    half_size=pad_half,
                )
            )
    return tuple(primitives)


def proximal_arm_primitives(joints: Mapping[str, float]) -> tuple[SelfPrimitive, ...]:
    """Build articulated proximal arm primitives ``L_proximal(q)`` in ``base_link``."""
    yaw, pitch, _elbow, _wrist, _front, _back = validate_arm_joints(joints)
    r_upper = arm_rotation(yaw, pitch)
    upper_center = SHOULDER + r_upper @ np.array([0., 0., -.13], dtype=float)
    return (
        SelfPrimitive(
            name='occupant_shoulder',
            partition='proximal',
            kind='sphere',
            center=SHOULDER.copy(),
            rotation=np.eye(3, dtype=float),
            radius=.045,
        ),
        SelfPrimitive(
            name='occupant_upper_arm',
            partition='proximal',
            kind='cylinder',
            center=upper_center,
            rotation=r_upper,
            radius=.043,
            half_length=.13,
        ),
    )


def occupant_static_primitives() -> tuple[SelfPrimitive, ...]:
    """Fixed seated-occupant links ``L_occupant`` from ``seated_occupant.xacro``."""
    ident = np.eye(3, dtype=float)
    rot_y_half_pi = rpy_matrix(0., 1.5708, 0.)
    return (
        SelfPrimitive('hips', 'occupant', 'box', np.array([-.10, 0., .62]), ident,
                      half_size=np.array([.10, .155, .08])),
        SelfPrimitive('torso', 'occupant', 'cylinder', np.array([-.16, 0., .86]), rpy_matrix(0., -.10, 0.),
                      radius=.145, half_length=.17),
        SelfPrimitive('neck', 'occupant', 'cylinder', np.array([-.18, 0., 1.065]), ident,
                      radius=.042, half_length=.045),
        SelfPrimitive('head', 'occupant', 'sphere', np.array([-.18, 0., 1.18]), ident, radius=.105),
        SelfPrimitive('hair', 'occupant', 'sphere', np.array([-.22, 0., 1.22]), ident, radius=.103),
        SelfPrimitive('hair_back', 'occupant', 'box', np.array([-.25, 0., 1.10]), ident,
                      half_size=np.array([.03, .085, .11])),
        SelfPrimitive('nose', 'occupant', 'cylinder', np.array([-.067, 0., 1.18]), rot_y_half_pi,
                      radius=.017, half_length=.014),
        SelfPrimitive('left_thigh', 'occupant', 'cylinder', np.array([.10, .105, .63]), rot_y_half_pi,
                      radius=.073, half_length=.18),
        SelfPrimitive('right_thigh', 'occupant', 'cylinder', np.array([.10, -.105, .63]), rot_y_half_pi,
                      radius=.073, half_length=.18),
        SelfPrimitive('left_shin', 'occupant', 'cylinder', np.array([.30, .105, .40]), ident,
                      radius=.052, half_length=.175),
        SelfPrimitive('right_shin', 'occupant', 'cylinder', np.array([.30, -.105, .40]), ident,
                      radius=.052, half_length=.175),
        SelfPrimitive('left_shoe', 'occupant', 'box', np.array([.36, .105, .205]), ident,
                      half_size=np.array([.11, .05, .035])),
        SelfPrimitive('right_shoe', 'occupant', 'box', np.array([.36, -.105, .205]), ident,
                      half_size=np.array([.11, .05, .035])),
        SelfPrimitive('left_upper_arm', 'occupant', 'cylinder', np.array([-.12, .195, .86]), ident,
                      radius=.043, half_length=.125),
        SelfPrimitive('left_forearm', 'occupant', 'cylinder', np.array([.005, .195, .735]), rot_y_half_pi,
                      radius=.034, half_length=.12),
        SelfPrimitive('left_hand', 'occupant', 'sphere', np.array([.15, .195, .735]), ident, radius=.038),
    )


def wheelchair_static_primitives(*, camera_height: float = 1.60) -> tuple[SelfPrimitive, ...]:
    """Tight multi-primitive decomposition ``L_chair`` calibrated to ``narawheelchair.xacro`` and ``base_link.stl``.

    Never uses the coarse ``FOOTPRINT`` AABB (which would enclose the lap
    workspace above the thighs and armrests).
    """
    ident = np.eye(3, dtype=float)
    wheel_rot = rpy_matrix(math.pi / 2., 0., 0.)
    primitives = [
        _box_from_bounds('chair_chassis_lower', 'chair', [-.432, -.295, .070], [.164, .295, .450]),
        _box_from_bounds('chair_seat', 'chair', [-.216, -.210, .414], [.160, .210, .520]),
        _box_from_bounds('chair_backrest', 'chair', [-.441, -.210, .626], [-.208, .210, 1.050]),
        _box_from_bounds('chair_headrest_mast', 'chair', [-.441, -.035, 1.050], [-.208, .035, 1.320]),
        # Right armrest decomposed tightly from base_link.stl (pad + rear/front supports + compact joystick)
        _box_from_bounds('chair_right_armrest_pad', 'chair', [-.100, -.325, .720], [.405, -.245, .760]),
        _box_from_bounds('chair_right_armrest_rear_post', 'chair', [-.198, -.320, .500], [-.028, -.245, .720]),
        _box_from_bounds('chair_right_armrest_front_post', 'chair', [.195, -.320, .500], [.285, -.245, .720]),
        _box_from_bounds('chair_right_joystick', 'chair', [.200, -.310, .760], [.300, -.260, .817]),
        _box_from_bounds('chair_left_armrest', 'chair', [-.093, .250, .550], [.272, .416, .820]),
        _box_from_bounds('chair_footrest', 'chair', [.276, -.230, .090], [.700, .230, .449]),
        SelfPrimitive('left_rear_wheel', 'chair', 'cylinder', np.array([-.25395, .24952, .1778]),
                      wheel_rot, radius=.1776, half_length=.04065),
        SelfPrimitive('right_rear_wheel', 'chair', 'cylinder', np.array([-.25395, -.24952, .1778]),
                      wheel_rot, radius=.1776, half_length=.04065),
        SelfPrimitive('left_front_wheel', 'chair', 'cylinder', np.array([.254274, .185219, .1143]),
                      wheel_rot, radius=.1143, half_length=.04065),
        SelfPrimitive('right_front_wheel', 'chair', 'cylinder', np.array([.254274, -.179919, .1143]),
                      wheel_rot, radius=.1143, half_length=.04065),
        SelfPrimitive('left_caster', 'chair', 'box', np.array([.272874, .185219, .189]),
                      ident, half_size=np.array([.039, .044, .065])),
        SelfPrimitive('right_caster', 'chair', 'box', np.array([.272874, -.179919, .189]),
                      ident, half_size=np.array([.039, .044, .065])),
        SelfPrimitive('hokuyo_link', 'chair', 'box', np.array([.59, 0., .065]),
                      ident, half_size=np.array([.05, .05, .05])),
    ]
    if math.isfinite(camera_height) and camera_height > 1.34:
        extension = camera_height - 1.34
        primitives.append(
            SelfPrimitive(
                name='camera_extension_mast',
                partition='chair',
                kind='cylinder',
                center=np.array([-.41, 0., 1.34 + 0.5 * extension]),
                rotation=ident,
                radius=.012,
                half_length=0.5 * extension,
            )
        )
    return tuple(primitives)


def build_self_model(
    joints: Mapping[str, float],
    *,
    include_occupant: bool = True,
    include_chair: bool = True,
    gripper: bool = True,
    camera_height: float = 1.60,
) -> tuple[SelfPrimitive, ...]:
    """Assemble the complete 4-partition kinematic self-geometry model in ``base_link``."""
    primitives: list[SelfPrimitive] = []
    primitives.extend(distal_arm_primitives(joints, gripper=gripper))
    primitives.extend(proximal_arm_primitives(joints))
    if include_occupant:
        primitives.extend(occupant_static_primitives())
    if include_chair:
        primitives.extend(wheelchair_static_primitives(camera_height=camera_height))
    return tuple(primitives)


# ---------------------------------------------------------------------------
# Vectorized Analytic Ray-Primitive Intersections
# ---------------------------------------------------------------------------

def sphere_ray_depth(origin_local: np.ndarray, rays_local: np.ndarray, radius: float) -> np.ndarray:
    """Entry depth ``t > 0`` along ``origin_local + t * rays_local`` for a centered sphere."""
    scale = (rays_local ** 2).sum(axis=1)
    lateral = rays_local @ origin_local
    disc = lateral ** 2 - scale * (float(origin_local @ origin_local) - radius * radius)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (-lateral - np.sqrt(np.maximum(disc, 0.))) / scale
    return np.where((disc >= 0.) & (t > 0.), t, np.inf)


def cylinder_ray_depth(
    origin_local: np.ndarray,
    rays_local: np.ndarray,
    radius: float,
    half_length: float,
) -> np.ndarray:
    """Entry depth ``t > 0`` for a closed finite Z-aligned cylinder."""
    flat = rays_local[:, :2]
    a = (flat ** 2).sum(axis=1)
    b = flat @ origin_local[:2]
    c = float(origin_local[:2] @ origin_local[:2]) - radius * radius
    d = b ** 2 - a * c
    root = np.sqrt(np.maximum(d, 0.))
    nearest = np.full(len(rays_local), np.inf, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        for sign in (-1., 1.):
            side_t = (-b + sign * root) / a
            hit_side = (
                (a > 1e-18)
                & (d >= 0.)
                & (side_t > 0.)
                & (np.abs(origin_local[2] + side_t * rays_local[:, 2]) <= half_length)
            )
            cap_t = (sign * half_length - origin_local[2]) / rays_local[:, 2]
            xy_at_cap = origin_local[:2] + cap_t[:, None] * flat
            hit_cap = (
                (np.abs(rays_local[:, 2]) > 1e-12)
                & (cap_t > 0.)
                & ((xy_at_cap ** 2).sum(axis=1) <= radius * radius)
            )
            nearest = np.minimum(nearest, np.where(hit_side, side_t, np.inf))
            nearest = np.minimum(nearest, np.where(hit_cap, cap_t, np.inf))
    return nearest


def box_ray_depth(origin_local: np.ndarray, rays_local: np.ndarray, half_size: np.ndarray) -> np.ndarray:
    """Entry depth ``t > 0`` for an axis-aligned box in local frame."""
    active = np.abs(rays_local) > 1e-12
    divisor = np.where(active, rays_local, 1.)
    a = (-half_size - origin_local) / divisor
    b = (half_size - origin_local) / divisor
    near = np.where(active, np.minimum(a, b), -np.inf).max(axis=1)
    far = np.where(active, np.maximum(a, b), np.inf).min(axis=1)
    missed = np.any(~active & (np.abs(origin_local) > half_size), axis=1)
    return np.where((near > 0.) & (far >= near) & ~missed, near, np.inf)


def ray_primitive_depth(origin_base: np.ndarray, rays_base: np.ndarray, primitive: SelfPrimitive) -> np.ndarray:
    """Entry depth ``t > 0`` along ``origin_base + t * rays_base`` for any ``SelfPrimitive``."""
    if not len(rays_base):
        return np.empty(0, dtype=float)
    delta = origin_base - primitive.center
    if primitive.kind == 'sphere':
        return sphere_ray_depth(delta, rays_base, primitive.radius)
    origin_local = delta @ primitive.rotation
    rays_local = rays_base @ primitive.rotation
    if primitive.kind == 'cylinder':
        return cylinder_ray_depth(origin_local, rays_local, primitive.radius, primitive.half_length)
    if primitive.kind == 'box' and primitive.half_size is not None:
        return box_ray_depth(origin_local, rays_local, primitive.half_size)
    raise ValueError(f'Unsupported primitive kind: {primitive.kind}')


def distal_all_hit_depths(
    origin_base: np.ndarray,
    rays_base: np.ndarray,
    joints: Mapping[str, float],
    *,
    gripper: bool = True,
) -> tuple[np.ndarray, tuple[SelfPrimitive, ...]]:
    """Return per-link entry depths ``(num_distal, N)`` for all distal links."""
    distal = distal_arm_primitives(joints, gripper=gripper)
    depths = np.stack([ray_primitive_depth(origin_base, rays_base, p) for p in distal], axis=0)
    return depths, distal


# ---------------------------------------------------------------------------
# Fast Bounding-Box-Culled Self-Depth Renderer & Fail-Closed Classifier
# ---------------------------------------------------------------------------

def _primitive_pixel_bbox(
    primitive: SelfPrimitive,
    k: np.ndarray,
    base_to_optical: np.ndarray,
    width: int,
    height: int,
    *,
    pad_px: int = 2,
) -> tuple[int, int, int, int] | None:
    """Project primitive local AABB corners into image bounds to cull raycasts."""
    ext = primitive.local_bounds_half_extent()
    signs = np.array(
        [[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
         [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]],
        dtype=float,
    )
    corners_base = (signs * ext) @ primitive.rotation.T + primitive.center
    corners_cam = corners_base @ base_to_optical[:3, :3].T + base_to_optical[:3, 3]
    z = corners_cam[:, 2]
    if np.all(z <= 1e-3):
        return None
    if np.any(z <= 1e-3):
        return 0, width, 0, height
    proj = corners_cam @ k.T
    u = proj[:, 0] / proj[:, 2]
    v = proj[:, 1] / proj[:, 2]
    u0 = max(0, int(math.floor(float(np.min(u)))) - pad_px)
    u1 = min(width, int(math.ceil(float(np.max(u)))) + pad_px + 1)
    v0 = max(0, int(math.floor(float(np.min(v)))) - pad_px)
    v1 = min(height, int(math.ceil(float(np.max(v)))) + pad_px + 1)
    if u0 >= u1 or v0 >= v1:
        return None
    return u0, u1, v0, v1


def _pixel_rays_base(
    u: np.ndarray,
    v: np.ndarray,
    k_inv: np.ndarray,
    rot_cam_to_base: np.ndarray,
    offset: float,
) -> np.ndarray:
    """Compute base-frame optical-unit rays for pixel arrays ``(u, v)``."""
    optics = np.column_stack((u + offset, v + offset, np.ones(len(u), dtype=float))) @ k_inv.T
    return optics @ rot_cam_to_base.T


def render_self_depth_map(
    shape: tuple[int, int],
    k: np.ndarray,
    optical_to_base: np.ndarray,
    joints: Mapping[str, float],
    *,
    pixel_center_offset: float = .5,
    include_occupant: bool = True,
    include_chair: bool = True,
    gripper: bool = True,
    camera_height: float = 1.60,
    primitives: Sequence[SelfPrimitive] | None = None,
    clip_static_to_distal_bbox: bool = False,
) -> dict[str, object]:
    """Render exact vectorized self-depth, winning link ID, and all distal link depths.

    Uses tight 2D bounding-box culling per primitive so ``480x360`` renders in a
    few milliseconds with zero geometric approximation. Exact analytic URDF
    visuals (``distal``, ``proximal``, ``occupant``, ``camera_extension_mast``)
    populate ``t_min`` for Front-Guard and Silhouette-Edge Guard; mesh-envelope
    ``chair_*`` boxes populate ``t_min_static_envelope`` for diagnostics only so
    concave STL air gaps never cause phantom occlusion or weaken Front-Guard.
    """
    h, w = int(shape[0]), int(shape[1])
    k = np.asarray(k, dtype=float)
    matrix = np.asarray(optical_to_base, dtype=float)
    k_inv = np.linalg.inv(k)
    base_to_optical = np.linalg.inv(matrix)
    origin = matrix[:3, 3]
    rot = matrix[:3, :3]

    prims = tuple(
        build_self_model(
            joints,
            include_occupant=include_occupant,
            include_chair=include_chair,
            gripper=gripper,
            camera_height=camera_height,
        )
        if primitives is None
        else primitives
    )
    distal_indices = [idx for idx, p in enumerate(prims) if p.partition == 'distal']
    t_min = np.full((h, w), np.inf, dtype=float)
    min_link_index = np.full((h, w), -1, dtype=np.int16)
    t_min_static = np.full((h, w), np.inf, dtype=float)
    distal_depths = np.full((len(distal_indices), h, w), np.inf, dtype=float)
    distal_slot = {idx: slot for slot, idx in enumerate(distal_indices)}

    # Pass 1: render distal primitives first and compute their union 2D pixel bbox
    distal_union_bbox: list[int] | None = None
    for idx in distal_indices:
        prim = prims[idx]
        bbox = _primitive_pixel_bbox(prim, k, base_to_optical, w, h, pad_px=2)
        if bbox is None:
            continue
        u0, u1, v0, v1 = bbox
        if distal_union_bbox is None:
            distal_union_bbox = [u0, u1, v0, v1]
        else:
            distal_union_bbox[0] = min(distal_union_bbox[0], u0)
            distal_union_bbox[1] = max(distal_union_bbox[1], u1)
            distal_union_bbox[2] = min(distal_union_bbox[2], v0)
            distal_union_bbox[3] = max(distal_union_bbox[3], v1)
        vv, uu = np.mgrid[v0:v1, u0:u1]
        rays = _pixel_rays_base(uu.ravel().astype(float), vv.ravel().astype(float), k_inv, rot, pixel_center_offset)
        hit = ray_primitive_depth(origin, rays, prim).reshape(v1 - v0, u1 - u0)
        distal_depths[distal_slot[idx], v0:v1, u0:u1] = hit
        sub_min = t_min[v0:v1, u0:u1]
        closer = hit < sub_min
        if np.any(closer):
            sub_min[closer] = hit[closer]
            min_link_index[v0:v1, u0:u1][closer] = idx

    # Pass 2: render static/proximal primitives (clipped to distal union bbox when requested)
    for idx, prim in enumerate(prims):
        if idx in distal_slot:
            continue
        is_exact_visual = prim.partition in ('proximal', 'occupant') or prim.name == 'camera_extension_mast'
        if clip_static_to_distal_bbox and not is_exact_visual:
            continue
        bbox = _primitive_pixel_bbox(prim, k, base_to_optical, w, h, pad_px=2)
        if bbox is None:
            continue
        u0, u1, v0, v1 = bbox
        if clip_static_to_distal_bbox:
            if distal_union_bbox is None:
                continue
            u0 = max(u0, distal_union_bbox[0])
            u1 = min(u1, distal_union_bbox[1])
            v0 = max(v0, distal_union_bbox[2])
            v1 = min(v1, distal_union_bbox[3])
            if u0 >= u1 or v0 >= v1:
                continue
        vv, uu = np.mgrid[v0:v1, u0:u1]
        rays = _pixel_rays_base(uu.ravel().astype(float), vv.ravel().astype(float), k_inv, rot, pixel_center_offset)
        hit = ray_primitive_depth(origin, rays, prim).reshape(v1 - v0, u1 - u0)
        sub_static = t_min_static[v0:v1, u0:u1]
        sub_static[:] = np.minimum(sub_static, hit)
        if is_exact_visual:
            sub_min = t_min[v0:v1, u0:u1]
            closer = hit < sub_min
            if np.any(closer):
                sub_min[closer] = hit[closer]
                min_link_index[v0:v1, u0:u1][closer] = idx

    return {
        't_min': t_min,
        't_min_static': t_min_static,
        'min_link_index': min_link_index,
        'distal_depths': distal_depths,
        'distal_indices': tuple(distal_indices),
        'primitives': prims,
    }


def evaluate_self_mask(
    depth: np.ndarray,
    k: np.ndarray,
    optical_to_base: np.ndarray,
    joints: Mapping[str, float],
    *,
    pixel_center_offset: float = .5,
    tol_arm_m: float = DEFAULT_TOL_ARM_M,
    tol_static_m: float = DEFAULT_TOL_STATIC_M,
    z_min_m: float = .25,
    z_max_m: float = 8.,
    absence_margin_m: float = DEFAULT_ABSENCE_MARGIN_M,
    max_absence_ratio: float = DEFAULT_MAX_ABSENCE_RATIO,
    min_interior_pixels: int = DEFAULT_MIN_INTERIOR_PIXELS,
    include_occupant: bool = True,
    include_chair: bool = True,
    gripper: bool = True,
    camera_height: float = 1.60,
    primitives: Sequence[SelfPrimitive] | None = None,
    compute_static_mask: bool = False,
) -> SelfDepthBuffer:
    """Evaluate all-hit self-occlusion attribution with Front-Guard, Silhouette-Edge Guard, and Case C.

    Returns a ``SelfDepthBuffer``. If Case C detects ``self_model_calibration_mismatch``,
    ``calibration_ok`` is ``False`` and ``is_self_distal`` is cleared to all-False
    so downstream classifiers strictly fail closed.
    """
    depth_arr = np.asarray(depth, dtype=float)
    k_arr = np.asarray(k, dtype=float)
    matrix = np.asarray(optical_to_base, dtype=float)
    h, w = depth_arr.shape
    k_inv = np.linalg.inv(k_arr)
    origin = matrix[:3, 3]
    rot = matrix[:3, :3]

    rendered = render_self_depth_map(
        (h, w),
        k_arr,
        matrix,
        joints,
        pixel_center_offset=pixel_center_offset,
        include_occupant=include_occupant,
        include_chair=include_chair,
        gripper=gripper,
        camera_height=camera_height,
        primitives=primitives,
        clip_static_to_distal_bbox=not compute_static_mask,
    )
    t_min: np.ndarray = rendered['t_min']  # type: ignore[assignment]
    t_min_static: np.ndarray = rendered['t_min_static']  # type: ignore[assignment]
    min_link_index: np.ndarray = rendered['min_link_index']  # type: ignore[assignment]
    distal_depths: np.ndarray = rendered['distal_depths']  # type: ignore[assignment]
    distal_indices: tuple[int, ...] = rendered['distal_indices']  # type: ignore[assignment]
    prims: tuple[SelfPrimitive, ...] = rendered['primitives']  # type: ignore[assignment]

    valid_z = np.isfinite(depth_arr) & (depth_arr >= z_min_m) & (depth_arr <= z_max_m)
    has_self = np.isfinite(t_min)

    with np.errstate(invalid='ignore'):
        # Case A — Front-Guard: any valid measurement strictly in front of ALL
        # exact analytic self-links is guaranteed to be an external obstacle and NEVER masked.
        is_foreign_front = valid_z & has_self & (depth_arr < t_min - tol_arm_m)
        passes_front_guard = valid_z & (~has_self | (depth_arr >= t_min - tol_arm_m))

        is_closest_distal = np.isin(min_link_index, distal_indices)

        # Primary distal match (k* is distal and |z - t_min| <= tol_arm_m).
        primary_distal = passes_front_guard & is_closest_distal & (np.abs(depth_arr - t_min) <= tol_arm_m)

        # Secondary (multi-link grazing silhouette) distal match:
        # exists k_j in L_distal with |z - t_{k_j}| <= tol_arm_m, z >= t_min - tol_arm_m,
        # and t_{k_j} > t_min + tol_arm_m -> MUST pass Silhouette-Edge Guard against the
        # union of ALL exact visual links strictly closer than candidate distal link k_j!
        is_distal_silhouette_match = np.zeros((h, w), dtype=bool)
        if len(distal_indices):
            any_distal_match = np.any(np.abs(distal_depths - depth_arr[None, :, :]) <= tol_arm_m, axis=0)
            secondary_candidates = passes_front_guard & ~primary_distal & any_distal_match & has_self
            if np.any(secondary_candidates):
                ys, xs = np.nonzero(secondary_candidates)
                py = ys.astype(float)
                px = xs.astype(float)
                corner_deltas = ((0., 0.), (1., 0.), (0., 1.), (1., 1.))
                corner_rays = [
                    (
                        np.column_stack((
                            px + (pixel_center_offset - 0.5) + du,
                            py + (pixel_center_offset - 0.5) + dv,
                            np.ones(len(py), dtype=float),
                        ))
                        @ k_inv.T
                    )
                    @ rot.T
                    for du, dv in corner_deltas
                ]
                exact_visual_indices = [
                    idx for idx, prim in enumerate(prims)
                    if prim.partition in ('distal', 'proximal', 'occupant') or prim.name == 'camera_extension_mast'
                ]
                corner_depths_by_link = {
                    idx: [ray_primitive_depth(origin, rays_c, prims[idx]) for rays_c in corner_rays]
                    for idx in exact_visual_indices
                }
                passed_any = np.zeros(len(ys), dtype=bool)
                for slot, distal_idx in enumerate(distal_indices):
                    tk = distal_depths[slot, ys, xs]
                    matched = np.isfinite(tk) & (np.abs(tk - depth_arr[ys, xs]) <= tol_arm_m)
                    if not np.any(matched):
                        continue
                    sel = np.flatnonzero(matched)
                    tk_sel = tk[sel]
                    any_corner_clear = np.zeros(len(sel), dtype=bool)
                    for corner_i in range(4):
                        corner_occluded = np.zeros(len(sel), dtype=bool)
                        for occ_idx in exact_visual_indices:
                            if occ_idx == distal_idx:
                                continue
                            tc = corner_depths_by_link[occ_idx][corner_i][sel]
                            corner_occluded |= np.isfinite(tc) & (tc <= tk_sel - tol_arm_m)
                        any_corner_clear |= ~corner_occluded
                    passed_any[sel] |= any_corner_clear
                if np.any(passed_any):
                    is_distal_silhouette_match[ys[passed_any], xs[passed_any]] = True

        is_self_distal = primary_distal | is_distal_silhouette_match

        # Diagnostic-only static self attribution (proximal | occupant | chair).
        # NEVER used to waive foreground surface vetoes or 3x3 neighbor bleeds!
        is_self_static = (
            valid_z
            & ~is_self_distal
            & np.isfinite(t_min_static)
            & (np.abs(depth_arr - t_min_static) <= tol_static_m)
        )

        # Case C — Self-Presence Calibration Guard on non-silhouette interior distal pixels.
        distal_in_range = is_closest_distal & (t_min >= z_min_m) & (t_min <= z_max_m)
        interior = np.zeros((h, w), dtype=bool)
        if h >= 3 and w >= 3 and np.any(distal_in_range):
            center_ok = distal_in_range[1:-1, 1:-1]
            n_up = distal_in_range[:-2, 1:-1] & (np.abs(t_min[:-2, 1:-1] - t_min[1:-1, 1:-1]) <= .02)
            n_dn = distal_in_range[2:, 1:-1] & (np.abs(t_min[2:, 1:-1] - t_min[1:-1, 1:-1]) <= .02)
            n_lt = distal_in_range[1:-1, :-2] & (np.abs(t_min[1:-1, :-2] - t_min[1:-1, 1:-1]) <= .02)
            n_rt = distal_in_range[1:-1, 2:] & (np.abs(t_min[1:-1, 2:] - t_min[1:-1, 1:-1]) <= .02)
            interior[1:-1, 1:-1] = center_ok & n_up & n_dn & n_lt & n_rt & valid_z[1:-1, 1:-1]

        interior_count = int(np.count_nonzero(interior))
        absent_mask = interior & (depth_arr > t_min + absence_margin_m)
        absent_count = int(np.count_nonzero(absent_mask))
        absence_ratio = (absent_count / interior_count) if interior_count > 0 else 0.0

    calibration_ok = True
    calibration_reason = 'calibrated_self_present'
    if interior_count < min_interior_pixels or absence_ratio > max_absence_ratio:
        calibration_ok = False
        calibration_reason = (
            'self_model_calibration_mismatch'
            if absence_ratio > max_absence_ratio
            else 'self_model_insufficient_interior'
        )
        # Fail closed: disable distal masking completely for this view.
        is_self_distal = np.zeros((h, w), dtype=bool)
        is_distal_silhouette_match = np.zeros((h, w), dtype=bool)

    return SelfDepthBuffer(
        shape=(h, w),
        t_min=t_min,
        min_link_index=min_link_index,
        primitives=prims,
        is_self_distal=is_self_distal,
        is_self_static=is_self_static,
        is_foreign_front=is_foreign_front,
        is_distal_silhouette_match=is_distal_silhouette_match,
        calibration_ok=calibration_ok,
        calibration_reason=calibration_reason,
        interior_distal_pixels=interior_count,
        absent_distal_pixels=absent_count,
        absence_ratio=float(absence_ratio),
        pixel_center_offset=float(pixel_center_offset),
        tol_arm_m=float(tol_arm_m),
        z_min_m=float(z_min_m),
        z_max_m=float(z_max_m),
    )


# ---------------------------------------------------------------------------
# Exact Signed Distance, Resting Pad Volume, & Analytical Self-Collision Check
# ---------------------------------------------------------------------------

def point_primitive_signed_distance(points_base: np.ndarray, primitive: SelfPrimitive) -> np.ndarray:
    """Exact signed Euclidean distance in metres (negative inside, positive outside)."""
    pts = np.asarray(points_base, dtype=float).reshape(-1, 3)
    if not len(pts):
        return np.empty(0, dtype=float)
    delta = pts - primitive.center
    if primitive.kind == 'sphere':
        return np.linalg.norm(delta, axis=1) - primitive.radius
    local = delta @ primitive.rotation
    if primitive.kind == 'box' and primitive.half_size is not None:
        q = np.abs(local) - primitive.half_size
        outside = np.linalg.norm(np.maximum(q, 0.), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.)
        return outside + inside
    if primitive.kind == 'cylinder':
        radial = np.hypot(local[:, 0], local[:, 1]) - primitive.radius
        axial = np.abs(local[:, 2]) - primitive.half_length
        outside = np.hypot(np.maximum(radial, 0.), np.maximum(axial, 0.))
        inside = np.minimum(np.maximum(radial, axial), 0.)
        return outside + inside
    raise ValueError(f'Unsupported primitive kind: {primitive.kind}')


def pad_volume_contains(
    points_base: np.ndarray,
    joints: Mapping[str, float],
    *,
    contract_m: float = 0.0,
) -> np.ndarray:
    """Return boolean mask for points strictly inside resting finger pads ``V_pads(q0)``.

    Zero outward padding is ever allowed: ``contract_m`` must be in ``[0.0, 0.003]``.
    """
    if not math.isfinite(contract_m) or contract_m < 0.0 or contract_m > .003:
        raise ValueError('contract_m must be in [0.0, 0.003] (outward padding is forbidden)')
    pts = np.asarray(points_base, dtype=float).reshape(-1, 3)
    inside = np.zeros(len(pts), dtype=bool)
    if not len(pts):
        return inside
    distal = distal_arm_primitives(joints, gripper=True)
    pads = [p for p in distal if p.name in ('occupant_front_finger', 'occupant_back_finger')]
    eps = 1e-9
    for pad in pads:
        assert pad.half_size is not None
        effective_half = np.maximum(pad.half_size - contract_m, 0.0)
        local = (pts - pad.center) @ pad.rotation
        inside |= np.all(np.abs(local) <= effective_half + eps, axis=1)
    return inside


def sample_primitive_surface(primitive: SelfPrimitive, *, step_m: float = .015) -> np.ndarray:
    """Generate deterministic surface boundary samples in ``base_link`` for a primitive."""
    if primitive.kind == 'sphere':
        r = primitive.radius
        # Deterministic Fibonacci-like latitude/longitude grid + 6 poles
        pts = [[0., 0., r], [0., 0., -r]]
        rings = max(4, int(math.ceil(math.pi * r / step_m)))
        for i in range(1, rings):
            phi = math.pi * i / rings
            ring_r = r * math.sin(phi)
            z = r * math.cos(phi)
            n_theta = max(6, int(math.ceil(math.tau * ring_r / step_m)))
            for j in range(n_theta):
                theta = math.tau * j / n_theta
                pts.append([ring_r * math.cos(theta), ring_r * math.sin(theta), z])
        return np.asarray(pts, dtype=float) @ primitive.rotation.T + primitive.center

    if primitive.kind == 'cylinder':
        r = primitive.radius
        hl = primitive.half_length
        n_theta = max(8, int(math.ceil(math.tau * r / step_m)))
        n_z = max(3, int(math.ceil(2. * hl / step_m)) + 1)
        thetas = np.linspace(0., math.tau, n_theta, endpoint=False)
        zs = np.linspace(-hl, hl, n_z)
        cos_t, sin_t = np.cos(thetas), np.sin(thetas)
        side = np.column_stack((
            np.tile(r * cos_t, n_z),
            np.tile(r * sin_t, n_z),
            np.repeat(zs, n_theta),
        ))
        caps = np.array([[0., 0., -hl], [0., 0., hl]], dtype=float)
        local = np.vstack((side, caps))
        return local @ primitive.rotation.T + primitive.center

    if primitive.kind == 'box' and primitive.half_size is not None:
        h = primitive.half_size
        axes = [np.linspace(-v, v, max(2, int(math.ceil(2. * v / step_m)) + 1)) for v in h]
        grid = np.array(np.meshgrid(*axes, indexing='ij')).reshape(3, -1).T
        # Keep only boundary points (at least one coordinate at +/- half_size)
        on_surface = np.any(np.isclose(np.abs(grid), h, atol=1e-9), axis=1)
        local = grid[on_surface]
        return local @ primitive.rotation.T + primitive.center

    raise ValueError(f'Unsupported primitive kind: {primitive.kind}')


def arm_envelope_samples(
    joints: Mapping[str, float],
    *,
    include_pads: bool = False,
    step_m: float = .016,
    gripper: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Sample outer envelope points of distal arm links (forearm, hand, optionally pads)."""
    distal = distal_arm_primitives(joints, gripper=gripper)
    points_list: list[np.ndarray] = []
    labels: list[str] = []
    for prim in distal:
        if not include_pads and prim.name in ('occupant_front_finger', 'occupant_back_finger'):
            continue
        pts = sample_primitive_surface(prim, step_m=step_m)
        points_list.append(pts)
        labels.extend([prim.name] * len(pts))
    if not points_list:
        return np.empty((0, 3), dtype=float), []
    return np.vstack(points_list), labels


def arm_self_collision_clearance(
    joints: Mapping[str, float],
    *,
    static_primitives: Sequence[SelfPrimitive] | None = None,
    min_distal_clearance_m: float = .020,
    min_forearm_clearance_m: float = .010,
    min_proximal_clearance_m: float = .003,
    camera_height: float = 1.60,
    gripper: bool = True,
) -> dict[str, object]:
    """Analytically check clearance of the full arm chain against ``L_occupant U L_chair``.

    - End-effector links (``occupant_hand``, ``occupant_front_finger``,
      ``occupant_back_finger``) must clear all occupant and wheelchair
      primitives by ``>= min_distal_clearance_m`` (default 20 mm).
    - ``occupant_forearm`` sits beside the right armrest/hips at rest (~16.5 mm
      URDF clearance) and must clear all static links by
      ``>= min_forearm_clearance_m`` (default 10 mm).
    - ``occupant_upper_arm`` sits anatomically beside ``torso`` and
      ``chair_right_armrest`` (~7 mm URDF gap at the shoulder cradle) and is
      checked for strict non-penetration (``>= min_proximal_clearance_m``,
      default 3 mm) against torso/right-armrest links and
      ``>= min_forearm_clearance_m`` against all other links.
    """
    statics = tuple(
        (*occupant_static_primitives(), *wheelchair_static_primitives(camera_height=camera_height))
        if static_primitives is None
        else static_primitives
    )
    arm_links: list[SelfPrimitive] = list(distal_arm_primitives(joints, gripper=gripper))
    for prim in proximal_arm_primitives(joints):
        if prim.name == 'occupant_upper_arm':
            arm_links.append(prim)

    min_end_effector = math.inf
    closest_end_effector_pair: tuple[str, str] | None = None
    min_distal = math.inf
    closest_distal_pair: tuple[str, str] | None = None
    min_overall = math.inf
    closest_overall_pair: tuple[str, str] | None = None
    violations: list[dict[str, object]] = []
    by_arm_link: dict[str, dict[str, object]] = {}

    proximal_adjacent = frozenset({'torso', 'chair_right_armrest_pad', 'chair_right_armrest_rear_post'})

    for arm in arm_links:
        if arm.kind == 'sphere':
            probe = arm.center.reshape(1, 3)
            radius_offset = arm.radius
        else:
            probe = sample_primitive_surface(arm, step_m=.012)
            radius_offset = 0.0

        link_min = math.inf
        link_closest = ''
        for static in statics:
            sd = float(np.min(point_primitive_signed_distance(probe, static))) - radius_offset
            if sd < link_min:
                link_min = sd
                link_closest = static.name
            if sd < min_overall:
                min_overall = sd
                closest_overall_pair = (arm.name, static.name)
            if arm.partition == 'distal' and sd < min_distal:
                min_distal = sd
                closest_distal_pair = (arm.name, static.name)
            if arm.name in ('occupant_hand', 'occupant_front_finger', 'occupant_back_finger') and sd < min_end_effector:
                min_end_effector = sd
                closest_end_effector_pair = (arm.name, static.name)

            if arm.name == 'occupant_upper_arm':
                req = min_proximal_clearance_m if static.name in proximal_adjacent else min_forearm_clearance_m
            elif arm.name == 'occupant_forearm':
                req = min_forearm_clearance_m
            else:
                req = min_distal_clearance_m

            if sd < req:
                violations.append({
                    'arm_link': arm.name,
                    'static_link': static.name,
                    'clearance_m': sd,
                    'required_m': req,
                })
        by_arm_link[arm.name] = {
            'min_clearance_m': link_min,
            'closest_static_link': link_closest,
        }

    return {
        'ok': len(violations) == 0,
        'min_end_effector_clearance_m': float(min_end_effector),
        'closest_end_effector_pair': list(closest_end_effector_pair) if closest_end_effector_pair else None,
        'min_distal_clearance_m': float(min_distal),
        'closest_distal_pair': list(closest_distal_pair) if closest_distal_pair else None,
        'min_overall_clearance_m': float(min_overall),
        'closest_overall_pair': list(closest_overall_pair) if closest_overall_pair else None,
        'violations': violations,
        'by_arm_link': by_arm_link,
    }


def trajectory_self_collision_clearance(
    poses: Iterable[Mapping[str, float]],
    *,
    min_distal_clearance_m: float = .020,
    min_forearm_clearance_m: float = .010,
    min_proximal_clearance_m: float = .003,
    camera_height: float = 1.60,
    gripper: bool = True,
) -> dict[str, object]:
    """Evaluate analytical arm-vs-occupant/chair self-collision across a pose sequence."""
    statics = (*occupant_static_primitives(), *wheelchair_static_primitives(camera_height=camera_height))
    worst_end_effector = math.inf
    worst_distal = math.inf
    worst_overall = math.inf
    worst_pose_index = -1
    worst_pair: list[str] | None = None
    first_violation: dict[str, object] | None = None
    checked = 0

    for idx, pose in enumerate(poses):
        report = arm_self_collision_clearance(
            pose,
            static_primitives=statics,
            min_distal_clearance_m=min_distal_clearance_m,
            min_forearm_clearance_m=min_forearm_clearance_m,
            min_proximal_clearance_m=min_proximal_clearance_m,
            camera_height=camera_height,
            gripper=gripper,
        )
        checked += 1
        e_clr = float(report['min_end_effector_clearance_m'])  # type: ignore[arg-type]
        d_clr = float(report['min_distal_clearance_m'])  # type: ignore[arg-type]
        o_clr = float(report['min_overall_clearance_m'])  # type: ignore[arg-type]
        if e_clr < worst_end_effector:
            worst_end_effector = e_clr
        if d_clr < worst_distal:
            worst_distal = d_clr
            worst_pose_index = idx
            worst_pair = report['closest_distal_pair']  # type: ignore[assignment]
        if o_clr < worst_overall:
            worst_overall = o_clr
        if not report['ok'] and first_violation is None:
            first_violation = {'pose_index': idx, 'violations': report['violations']}

    return {
        'ok': first_violation is None and checked > 0,
        'checked_poses': checked,
        'min_end_effector_clearance_m': float(worst_end_effector) if checked else 0.0,
        'min_distal_clearance_m': float(worst_distal) if checked else 0.0,
        'min_overall_clearance_m': float(worst_overall) if checked else 0.0,
        'worst_pose_index': worst_pose_index,
        'worst_distal_pair': worst_pair,
        'first_violation': first_violation,
    }
