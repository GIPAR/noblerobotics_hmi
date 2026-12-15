"""Choose observed, footprint-free table approach poses; never use world labels.

A detected table's grounded horizontal surface is required. A centre-point label
alone is insufficient. This does not certify knee clearance under a tabletop.
"""
from collections import deque
import math
import cv2
import numpy as np
from nara_navigation import footprint_is_free
from nara_safety import FOOTPRINT, SAFETY_MARGIN

# Preserve the 18 cm nominal gap if the standard Nav2 goal checker
# accepts an endpoint up to 25 cm closer to the table.
TABLE_STANDOFF_M = .18 + .25
# Tighter standoff when table_goal_checker (0.06 m xy / 0.08 rad yaw) is active.
TABLE_ALIGNED_STANDOFF_M = .18 + .08
TABLE_ENTRY_LENGTH_M = .60

# Lateral centre of the asymmetric NARA footprint: (-0.33 + 0.42) / 2 = +0.045 m.
FOOTPRINT_LATERAL_OFFSET_M = float((FOOTPRINT[2] + FOOTPRINT[3]) / 2.0)

# Stationary alignment-pose settling and verification bounds (LLM-independent).
SETTLE_MAX_LINEAR_SPEED_MPS = .015
SETTLE_MAX_ANGULAR_SPEED_RPS = .025
ALIGNMENT_MAX_POS_ERROR_M = .12
ALIGNMENT_MAX_YAW_ERROR_RAD = .12

EVENT_TABLE_KNEE_CLEAR = 'EVENT_TABLE_KNEE_CLEAR'
EVENT_TABLE_KNEE_BLOCKED = 'EVENT_TABLE_KNEE_BLOCKED'
EVENT_TABLE_KNEE_INCONCLUSIVE = 'EVENT_TABLE_KNEE_INCONCLUSIVE'

DEFAULT_MAX_EDGE_ATTEMPTS = 3
DEFAULT_LATERAL_EXCLUSION_RADIUS_M = .75
DEFAULT_SURVEY_CANDIDATES = 48

_KNEE_LOW_M = .15
_KNEE_HIGH_M = .71
_KNEE_INSERTION_M = .30
_KNEE_GRID_SHAPE = (12, 31, 24)
_KNEE_SAMPLED_POINTS = int(np.prod(_KNEE_GRID_SHAPE))

_CAUSE_INVALID = 1
_CAUSE_OUTSIDE_FOV = 2
_CAUSE_RANGE_OOB = 3
_CAUSE_NONFINITE = 4
_CAUSE_OCCLUDED = 5
_CAUSE_NAMES = (
    (_CAUSE_OUTSIDE_FOV, 'outside_fov'),
    (_CAUSE_NONFINITE, 'nonfinite_depth'),
    (_CAUSE_RANGE_OOB, 'range_oob'),
    (_CAUSE_OCCLUDED, 'occluded'),
)


def table_standoff_for_checker(goal_checker=None):
    """Select the standoff margin aligned with the active Nav2 goal checker."""
    if str(goal_checker or '').strip().casefold() == 'table_goal_checker':
        return TABLE_ALIGNED_STANDOFF_M
    return TABLE_STANDOFF_M


def _canonical_edge_id(normal):
    angle_deg = math.degrees(math.atan2(float(normal[1]), float(normal[0]))) % 360.0
    quantized = int(round(angle_deg / 15.0) * 15) % 360
    return f'normal_{quantized:03d}'


def _goal_edge_key(goal):
    if not isinstance(goal, dict):
        return None
    if goal.get('edge_index') is not None:
        return ('edge_index', int(goal['edge_index']))
    if goal.get('edge_id') is not None:
        return ('edge_id', str(goal['edge_id']))
    yaw = goal.get('yaw')
    if yaw is not None and math.isfinite(float(yaw)):
        # Outward edge normal points opposite to approach heading yaw.
        normal_deg = math.degrees(math.atan2(-math.sin(float(yaw)), -math.cos(float(yaw)))) % 360.0
        return ('yaw_bin', int(round(normal_deg / 15.0) * 15) % 360)
    return None


def build_knee_telemetry(
    measurement,
    *,
    goal=None,
    edge_index=None,
    camera_pair_skew_s=None,
    fallback_edges_remaining=None,
):
    """Build a schema-stable knee-clearance telemetry payload with no world metadata."""
    m = measurement if isinstance(measurement, dict) else {}
    resolved_edge = edge_index
    if resolved_edge is None:
        resolved_edge = m.get('edge_index')
    if resolved_edge is None and isinstance(goal, dict):
        resolved_edge = goal.get('edge_index')
    resolved_edge_id = m.get('edge_id')
    if resolved_edge_id is None and isinstance(goal, dict):
        resolved_edge_id = goal.get('edge_id')
    resolved_bay = m.get('bay_index')
    if resolved_bay is None and isinstance(goal, dict):
        resolved_bay = goal.get('bay_index')
    resolved_skew = (
        camera_pair_skew_s if camera_pair_skew_s is not None else m.get('camera_pair_skew_s')
    )
    if resolved_skew is not None:
        resolved_skew = round(float(resolved_skew), 6)
    resolved_remaining = (
        fallback_edges_remaining
        if fallback_edges_remaining is not None
        else m.get('fallback_edges_remaining')
    )
    breakdown = m.get('unknown_breakdown')
    return {
        'status': str(m.get('status', 'unknown')),
        'free_samples': int(m.get('free_samples', 0)),
        'surface_samples': int(m.get('surface_samples', 0)),
        'unknown_samples': int(m.get('unknown_samples', 0)),
        'sampled_points': int(m.get('sampled_points', 0)),
        'edge_index': resolved_edge,
        'edge_id': resolved_edge_id,
        'bay_index': resolved_bay,
        'camera_pair_skew_s': resolved_skew,
        'pair_skew_ms': round(resolved_skew * 1000.0, 2) if resolved_skew is not None else None,
        'fallback_edges_remaining': resolved_remaining,
        'camera_sources': list(m.get('camera_sources', ())),
        'unknown_breakdown': dict(breakdown) if isinstance(breakdown, dict) else None,
        'surface_local_bounds_m': m.get('surface_local_bounds_m'),
    }


def _breakdown_from_codes(codes, mask):
    subset = codes[mask]
    result = {name: int(np.count_nonzero(subset == code)) for code, name in _CAUSE_NAMES}
    invalid_count = int(np.count_nonzero(subset == _CAUSE_INVALID))
    if invalid_count:
        result['invalid_calibration'] = invalid_count
    return result


def _classify_unknown_causes(points, states, measurement):
    """Partition unknown samples into mutually exclusive sensor-geometry causes."""
    causes = np.zeros(len(points), dtype=np.uint8)
    unknown_mask = (states == 'unknown')
    if not np.any(unknown_mask):
        return causes, _breakdown_from_codes(causes, unknown_mask)
    unknown_idx = np.flatnonzero(unknown_mask)
    try:
        depth, k, optical_to_base = measurement
        depth = np.asarray(depth, dtype=float)
        k = np.asarray(k, dtype=float)
        matrix = np.asarray(optical_to_base, dtype=float)
        if depth.ndim != 2 or k.shape != (3, 3) or matrix.shape != (4, 4):
            raise ValueError('Invalid dimensions')
        if not np.isfinite([*k.ravel(), *matrix.ravel()]).all():
            raise ValueError('Invalid calibration')
        if min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError('Invalid camera intrinsics')
        if (not np.allclose(matrix[3], [0, 0, 0, 1])
                or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-5)):
            raise ValueError('Non-rigid camera transform')
        inverse = np.linalg.inv(matrix)
    except (ValueError, TypeError, IndexError, np.linalg.LinAlgError):
        causes[unknown_idx] = _CAUSE_INVALID
        return causes, _breakdown_from_codes(causes, unknown_mask)

    subset = points[unknown_idx]
    camera = np.column_stack((subset, np.ones(len(subset)))) @ inverse.T
    cz = camera[:, 2]
    finite_cam = np.isfinite(camera).all(axis=1)
    in_front = finite_cam & (cz > 0.)
    uv = np.full((len(subset), 2), -1., dtype=float)
    if np.any(in_front):
        pixels = camera[in_front, :3] @ k.T
        uv[in_front] = pixels[:, :2] / pixels[:, 2, None]
    h, w = depth.shape
    in_image = (in_front & (uv[:, 0] >= 1) & (uv[:, 0] < w - 1)
                & (uv[:, 1] >= 1) & (uv[:, 1] < h - 1))
    sample_in_range = in_image & (cz >= .25) & (cz <= 8.)

    local_causes = np.full(len(subset), _CAUSE_OUTSIDE_FOV, dtype=np.uint8)
    local_causes[in_image & ~sample_in_range] = _CAUSE_RANGE_OOB
    in_range_rows = np.flatnonzero(sample_in_range)
    if len(in_range_rows):
        ij = np.floor(uv[in_range_rows]).astype(int)
        offsets = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        patch = np.stack([depth[ij[:, 1] + dy, ij[:, 0] + dx] for dx, dy in offsets], axis=1)
        all_finite = np.isfinite(patch).all(axis=1)
        all_in_range = all_finite & (patch >= .25).all(axis=1) & (patch <= 8.).all(axis=1)
        patch_causes = np.full(len(in_range_rows), _CAUSE_OCCLUDED, dtype=np.uint8)
        patch_causes[all_finite & ~all_in_range] = _CAUSE_RANGE_OOB
        patch_causes[~all_finite] = _CAUSE_NONFINITE
        local_causes[in_range_rows] = patch_causes

    causes[unknown_idx] = local_causes
    return causes, _breakdown_from_codes(causes, unknown_mask)


def _ergonomic_band_report(z_flat, free_only, surfaces, unknown_mask):
    bands = (
        ('footrest', (z_flat >= _KNEE_LOW_M) & (z_flat < .30)),
        ('knee_thigh', (z_flat >= .30) & (z_flat < .65)),
        ('armrest_apron', (z_flat >= .65) & (z_flat <= _KNEE_HIGH_M + 1e-9)),
    )
    report = {}
    for name, mask in bands:
        surf = int(np.count_nonzero(surfaces & mask))
        unk = int(np.count_nonzero(unknown_mask & mask))
        free = int(np.count_nonzero(free_only & mask))
        status = 'occupied' if surf else 'unknown' if unk else 'observed_free'
        report[name] = {
            'status': status,
            'free_samples': free,
            'surface_samples': surf,
            'unknown_samples': unk,
        }
    return report


def knee_space(
    goal,
    view,
    *,
    additional_views=(),
    camera_sources=None,
    camera_pair_skew_s=None,
    fallback_edges_remaining=None,
):
    """Inspect the study chair's under-edge volume beside a parking pose.

    This is a sampled RGB-D observation for the NARA profile, not a motion
    envelope or an accessibility certificate. Multi-view fusion is strictly
    conservative: any single view observing a surface vetoes the volume as
    occupied; free requires zero surface hits across all views and >=1 view
    observing every sample free.
    """
    from nara_gripper_clearance import classify_space

    edge_index = goal.get('edge_index') if isinstance(goal, dict) else None
    edge_id = goal.get('edge_id') if isinstance(goal, dict) else None
    bay_index = goal.get('bay_index') if isinstance(goal, dict) else None
    skew = None
    if camera_pair_skew_s is not None and not isinstance(camera_pair_skew_s, bool):
        try:
            skew_val = float(camera_pair_skew_s)
            if math.isfinite(skew_val):
                skew = round(skew_val, 6)
        except (TypeError, ValueError):
            skew = None
    skew_ms = round(skew * 1000.0, 2) if skew is not None else None

    def _empty_result(status, reason, *, sources_out=()):
        return {
            'status': status,
            'reason': reason,
            'free_samples': 0,
            'surface_samples': 0,
            'unknown_samples': 0,
            'sampled_points': 0,
            'views_used': 0,
            'camera_sources': list(sources_out),
            'edge_index': edge_index,
            'edge_id': edge_id,
            'bay_index': bay_index,
            'camera_pair_skew_s': skew,
            'pair_skew_ms': skew_ms,
            'fallback_edges_remaining': fallback_edges_remaining,
            'unknown_breakdown': {'outside_fov': 0, 'nonfinite_depth': 0, 'range_oob': 0, 'occluded': 0},
            'surface_local_bounds_m': None,
            'per_view': [],
        }

    if view is None:
        return _empty_result('unknown', 'no_current_depth')

    # Width of the configured chair. The vertical band and insertion depth
    # define the simulated study volume; standing geometry is not inferred.
    low, high, insertion = _KNEE_LOW_M, _KNEE_HIGH_M, _KNEE_INSERTION_M
    sources_fallback = list(camera_sources) if camera_sources is not None else []
    table_height = goal.get('table_height_m') if isinstance(goal, dict) else None
    if (not isinstance(table_height, (int, float)) or isinstance(table_height, bool)
            or not math.isfinite(float(table_height))):
        return _empty_result('unknown', 'invalid_goal_geometry', sources_out=sources_fallback)
    if float(table_height) <= high + .015:
        return _empty_result('occupied', 'measured_top_intersects_band', sources_out=sources_fallback)

    try:
        gx = float(goal['x'])
        gy = float(goal['y'])
        yaw = float(goal['yaw'])
        standoff = float(goal['standoff_m'])
    except (KeyError, TypeError, ValueError):
        return _empty_result('unknown', 'invalid_goal_geometry', sources_out=sources_fallback)
    if not all(math.isfinite(v) for v in (gx, gy, yaw, standoff)):
        return _empty_result('unknown', 'invalid_goal_geometry', sources_out=sources_fallback)
    front = np.array([math.cos(yaw), math.sin(yaw)])
    side = np.array([-front[1], front[0]])
    edge = np.array([gx, gy], dtype=float) + (FOOTPRINT[1] + standoff) * front
    u, v, z = np.meshgrid(
        np.linspace(.025, insertion, _KNEE_GRID_SHAPE[0]),
        np.linspace(FOOTPRINT[2], FOOTPRINT[3], _KNEE_GRID_SHAPE[1]),
        np.linspace(low, high, _KNEE_GRID_SHAPE[2]),
        indexing='ij',
    )
    u_flat, v_flat, z_flat = u.ravel(), v.ravel(), z.ravel()
    xy = edge + u_flat[:, None] * front + v_flat[:, None] * side
    points = np.c_[xy, z_flat]
    if not np.isfinite(points).all():
        return _empty_result('unknown', 'invalid_goal_geometry', sources_out=sources_fallback)

    views = (view, *additional_views)
    sources = (
        list(camera_sources)
        if camera_sources is not None and len(camera_sources) == len(views)
        else [f'view_{idx}' for idx in range(len(views))]
    )

    free_mask = np.zeros(len(points), dtype=bool)
    surfaces = np.zeros(len(points), dtype=bool)
    fused_causes = np.zeros(len(points), dtype=np.uint8)
    per_view = []

    for idx, (measurement, source_name) in enumerate(zip(views, sources)):
        states = np.asarray(classify_space(points, *measurement)['states'])
        view_free = states == 'free'
        view_surface = states == 'surface'
        view_unknown = states == 'unknown'
        causes, breakdown = _classify_unknown_causes(points, states, measurement)
        free_mask |= view_free
        surfaces |= view_surface
        fused_causes = np.maximum(fused_causes, causes)
        per_view.append({
            'view_index': idx,
            'camera_source': source_name,
            'free_samples': int(np.count_nonzero(view_free)),
            'surface_samples': int(np.count_nonzero(view_surface)),
            'unknown_samples': int(np.count_nonzero(view_unknown)),
            'unknown_breakdown': breakdown,
        })

    free_only = free_mask & ~surfaces
    covered = free_mask | surfaces
    unknown_mask = ~covered
    surface = int(np.count_nonzero(surfaces))
    free = int(np.count_nonzero(free_only))
    unknown = int(np.count_nonzero(unknown_mask))
    status = 'occupied' if surface else 'unknown' if unknown else 'observed_free'

    surface_local_bounds = None
    if surface:
        su, sv, sz = u_flat[surfaces], v_flat[surfaces], z_flat[surfaces]
        surface_local_bounds = [
            [round(float(su.min()), 4), round(float(sv.min()), 4), round(float(sz.min()), 4)],
            [round(float(su.max()), 4), round(float(sv.max()), 4), round(float(sz.max()), 4)],
        ]

    return {
        'status': status,
        'free_samples': free,
        'surface_samples': surface,
        'unknown_samples': unknown,
        'sampled_points': len(points),
        'views_used': len(views),
        'camera_sources': sources,
        'edge_index': edge_index,
        'edge_id': edge_id,
        'bay_index': bay_index,
        'camera_pair_skew_s': skew,
        'pair_skew_ms': skew_ms,
        'fallback_edges_remaining': fallback_edges_remaining,
        'unknown_breakdown': _breakdown_from_codes(fused_causes, unknown_mask),
        'surface_local_bounds_m': surface_local_bounds,
        'per_view': per_view,
        'ergonomic_bands': _ergonomic_band_report(z_flat, free_only, surfaces, unknown_mask),
    }


class TableClearanceAccumulator:
    """Bounded, map-generation-scoped multi-pose RGB-D view accumulator.

    Stores up to `max_views` stationary captures across planning, alignment, and
    arrival for one table mission, rebasing optical transforms through SLAM pose
    updates and clearing immediately on map/generation/frame/table changes.
    """

    def __init__(self, *, max_views=4, map_id=None, generation=None, frame_id=None, table_id=None):
        self.max_views = max(1, int(max_views))
        self.map_id = map_id
        self.generation = generation
        self.frame_id = frame_id
        self.table_id = table_id
        self._views = deque(maxlen=self.max_views)
        self.last_pair_skew_s = None
        self.last_auxiliary_status = 'unconfigured'

    def __len__(self):
        return len(self._views)

    def reset(self):
        self._views.clear()
        self.last_pair_skew_s = None
        self.last_auxiliary_status = 'unconfigured'

    def _context_matches(self, *, map_id=None, generation=None, frame_id=None, table_id=None):
        for current, incoming in (
            (self.map_id, map_id),
            (self.generation, generation),
            (self.frame_id, frame_id),
            (self.table_id, table_id),
        ):
            if current is not None and incoming is not None and current != incoming:
                return False
        return True

    def ensure_context(self, *, map_id=None, generation=None, frame_id=None, table_id=None):
        """Clear accumulated views whenever map identity, generation, frame, or table changes."""
        changed = not self._context_matches(
            map_id=map_id, generation=generation, frame_id=frame_id, table_id=table_id
        )
        if changed:
            self.reset()
            self.map_id = map_id
            self.generation = generation
            self.frame_id = frame_id
            self.table_id = table_id
            return False
        if map_id is not None:
            self.map_id = map_id
        if generation is not None:
            self.generation = generation
        if frame_id is not None:
            self.frame_id = frame_id
        if table_id is not None:
            self.table_id = table_id
        return True

    def add_view(
        self,
        depth,
        k,
        optical_to_fixed,
        *,
        slam_anchor=None,
        stamp_ns=None,
        stamp_s=None,
        camera_source='primary_rgbd',
        phase='planning',
        map_id=None,
        generation=None,
        frame_id=None,
        table_id=None,
    ):
        self.ensure_context(map_id=map_id, generation=generation, frame_id=frame_id, table_id=table_id)
        depth_arr = np.asarray(depth, dtype=float)
        k_arr = np.asarray(k, dtype=float)
        tf_arr = np.asarray(optical_to_fixed, dtype=float)
        if depth_arr.ndim != 2 or k_arr.shape != (3, 3) or tf_arr.shape != (4, 4):
            return False
        if not np.isfinite(k_arr).all() or not np.isfinite(tf_arr).all():
            return False
        resolved_ns = (
            int(stamp_ns)
            if stamp_ns is not None
            else (int(round(float(stamp_s) * 1e9)) if stamp_s is not None else None)
        )
        anchor_copy = (
            {'id': slam_anchor['id'], 'pose': dict(slam_anchor['pose'])}
            if isinstance(slam_anchor, dict) and 'id' in slam_anchor and 'pose' in slam_anchor
            else None
        )
        self._views.append({
            'depth': depth_arr.copy(),
            'k': k_arr.copy(),
            'optical_to_fixed': tf_arr.copy(),
            'slam_anchor': anchor_copy,
            'stamp_ns': resolved_ns,
            'camera_source': str(camera_source),
            'phase': str(phase),
        })
        return True

    def add_pair(
        self,
        primary_view,
        auxiliary_view=None,
        *,
        primary_stamp_ns=None,
        auxiliary_stamp_ns=None,
        primary_source='primary_rgbd',
        auxiliary_source='low_rgbd',
        max_pair_skew_s=.20,
        captured_after_ns=None,
        slam_anchor=None,
        phase='alignment',
        map_id=None,
        generation=None,
        frame_id=None,
        table_id=None,
    ):
        """Add a synchronized primary + optional low auxiliary RGB-D pair."""
        self.ensure_context(map_id=map_id, generation=generation, frame_id=frame_id, table_id=table_id)
        if primary_view is None:
            return {'accepted': False, 'auxiliary_status': 'no_primary', 'camera_pair_skew_s': None}
        if (captured_after_ns is not None and primary_stamp_ns is not None
                and int(primary_stamp_ns) <= int(captured_after_ns)):
            return {'accepted': False, 'auxiliary_status': 'primary_before_cutoff', 'camera_pair_skew_s': None}

        if not self.add_view(
            *primary_view,
            slam_anchor=slam_anchor,
            stamp_ns=primary_stamp_ns,
            camera_source=primary_source,
            phase=phase,
        ):
            return {'accepted': False, 'auxiliary_status': 'invalid_primary', 'camera_pair_skew_s': None}

        aux_status = 'unconfigured'
        skew_s = None
        if auxiliary_view is not None:
            if (captured_after_ns is not None and auxiliary_stamp_ns is not None
                    and int(auxiliary_stamp_ns) <= int(captured_after_ns)):
                aux_status = 'before_cutoff'
            else:
                if primary_stamp_ns is not None and auxiliary_stamp_ns is not None:
                    skew_s = abs(int(primary_stamp_ns) - int(auxiliary_stamp_ns)) / 1e9
                if skew_s is not None and skew_s > float(max_pair_skew_s):
                    aux_status = 'skew_exceeded'
                elif self.add_view(
                    *auxiliary_view,
                    slam_anchor=slam_anchor,
                    stamp_ns=auxiliary_stamp_ns,
                    camera_source=auxiliary_source,
                    phase=phase,
                ):
                    aux_status = 'paired'
                else:
                    aux_status = 'invalid_auxiliary'

        self.last_pair_skew_s = skew_s if aux_status == 'paired' else None
        self.last_auxiliary_status = aux_status
        return {
            'accepted': True,
            'auxiliary_status': aux_status,
            'camera_pair_skew_s': self.last_pair_skew_s,
        }

    def views_for_map(self, slam_poses=None):
        """Return rebased (depth, k, optical_to_fixed) views and camera sources."""
        from nara_object_grounding import optical_transform_in_current_map

        views = []
        sources = []
        for entry in self._views:
            tf = optical_transform_in_current_map(
                entry['optical_to_fixed'], entry['slam_anchor'], slam_poses
            )
            views.append((entry['depth'], entry['k'], tf))
            sources.append(entry['camera_source'])
        return views, sources

    def evaluate(
        self,
        goal,
        *,
        slam_poses=None,
        extra_views=(),
        extra_sources=(),
        map_id=None,
        generation=None,
        frame_id=None,
        table_id=None,
        camera_pair_skew_s=None,
        fallback_edges_remaining=None,
    ):
        """Evaluate conservative multi-pose knee clearance for `goal`."""
        if not self._context_matches(
            map_id=map_id, generation=generation, frame_id=frame_id, table_id=table_id
        ):
            self.reset()
            return {
                **knee_space(
                    goal,
                    None,
                    camera_pair_skew_s=camera_pair_skew_s,
                    fallback_edges_remaining=fallback_edges_remaining,
                ),
                'reason': 'invalid_table_context',
                'accumulated_views': 0,
                'phases_fused': [],
            }
        views, sources = self.views_for_map(slam_poses)
        extra_list = list(extra_views)
        if extra_list:
            views.extend(extra_list)
            if len(extra_sources) == len(extra_list):
                sources.extend(str(s) for s in extra_sources)
            else:
                sources.extend(f'extra_{i}' for i in range(len(extra_list)))
        skew = self.last_pair_skew_s if camera_pair_skew_s is None else camera_pair_skew_s
        if not views:
            result = knee_space(
                goal,
                None,
                camera_pair_skew_s=skew,
                fallback_edges_remaining=fallback_edges_remaining,
            )
        else:
            result = knee_space(
                goal,
                views[0],
                additional_views=tuple(views[1:]),
                camera_sources=sources,
                camera_pair_skew_s=skew,
                fallback_edges_remaining=fallback_edges_remaining,
            )
        result['accumulated_views'] = len(self._views)
        result['phases_fused'] = sorted({entry['phase'] for entry in self._views})
        return result


def verify_alignment_entry_gate(
    goal,
    primary_view,
    *,
    auxiliary_view=None,
    accumulator=None,
    slam_poses=None,
    slam_anchor=None,
    robot_pose=None,
    linear_speed_mps=0.0,
    angular_speed_rps=0.0,
    pose_age_s=0.0,
    max_pose_age_s=.5,
    primary_stamp_ns=None,
    auxiliary_stamp_ns=None,
    max_pair_skew_s=.20,
    captured_after_ns=None,
    stop_requested=False,
    map_context_valid=True,
    map_id=None,
    generation=None,
    frame_id=None,
    table_id=None,
    grid=None,
    meta=None,
    costmap=None,
    fallback_edges_remaining=None,
    primary_source='primary_rgbd',
    auxiliary_source='low_rgbd',
):
    """Fail-closed settled alignment-pose verification gate prior to 0.60 m entry.

    Strictly geometric and LLM-independent: verifies e-stop/map continuity,
    stationary base settling, alignment pose accuracy, 2D entry corridor
    clearance (when provided), fresh synchronized primary+low RGB-D fusion,
    and conservative knee clearance before allowing the final 0.60 m FollowPath.
    """

    def _reject(decision, event, reason, *, measurement=None, aux_status='skipped', skew_s=None):
        tel = build_knee_telemetry(
            measurement,
            goal=goal,
            camera_pair_skew_s=skew_s,
            fallback_edges_remaining=fallback_edges_remaining,
        )
        return {
            'allow_entry': False,
            'decision': decision,
            'event': event,
            'reason': reason,
            'auxiliary_status': aux_status,
            'telemetry': tel,
            'status': tel['status'],
            'free_samples': tel['free_samples'],
            'surface_samples': tel['surface_samples'],
            'unknown_samples': tel['unknown_samples'],
            'sampled_points': tel['sampled_points'],
            'edge_index': tel['edge_index'],
            'edge_id': tel['edge_id'],
            'camera_pair_skew_s': tel['camera_pair_skew_s'],
            'fallback_edges_remaining': tel['fallback_edges_remaining'],
            'unknown_breakdown': tel['unknown_breakdown'],
            'surface_local_bounds_m': tel['surface_local_bounds_m'],
            'measurement': measurement,
        }

    if stop_requested:
        return _reject('abort_stop', EVENT_TABLE_KNEE_INCONCLUSIVE, 'stop_requested')
    if not map_context_valid:
        if accumulator is not None:
            accumulator.reset()
        return _reject('abort_map_changed', EVENT_TABLE_KNEE_INCONCLUSIVE, 'invalid_table_context')
    if (not math.isfinite(float(linear_speed_mps))
            or not math.isfinite(float(angular_speed_rps))
            or abs(float(linear_speed_mps)) > SETTLE_MAX_LINEAR_SPEED_MPS
            or abs(float(angular_speed_rps)) > SETTLE_MAX_ANGULAR_SPEED_RPS):
        return _reject('wait_settle', EVENT_TABLE_KNEE_INCONCLUSIVE, 'base_not_stationary')
    if not math.isfinite(float(pose_age_s)) or not (0.0 <= float(pose_age_s) <= float(max_pose_age_s)):
        return _reject('wait_settle', EVENT_TABLE_KNEE_INCONCLUSIVE, 'stale_pose')
    if robot_pose is not None:
        try:
            ax, ay, ayaw = table_alignment_pose(goal)
            rx, ry, ryaw = map(float, robot_pose[:3])
        except (TypeError, ValueError, KeyError, IndexError):
            return _reject('abort_misaligned', EVENT_TABLE_KNEE_INCONCLUSIVE, 'alignment_pose_error')
        if (not all(math.isfinite(v) for v in (rx, ry, ryaw, ax, ay, ayaw))
                or math.hypot(rx - ax, ry - ay) > ALIGNMENT_MAX_POS_ERROR_M
                or abs(math.remainder(ryaw - ayaw, math.tau)) > ALIGNMENT_MAX_YAW_ERROR_RAD):
            return _reject('abort_misaligned', EVENT_TABLE_KNEE_INCONCLUSIVE, 'alignment_pose_error')
    if grid is not None and meta is not None and not approach_is_free(goal, grid, meta):
        return _reject('abort_2d_blocked', EVENT_TABLE_KNEE_BLOCKED, 'approach_corridor_blocked')
    if costmap is not None and not approach_is_free(goal, *costmap):
        return _reject('abort_2d_blocked', EVENT_TABLE_KNEE_BLOCKED, 'costmap_corridor_blocked')
    if primary_view is None:
        return _reject('wait_depth', EVENT_TABLE_KNEE_INCONCLUSIVE, 'no_current_depth')
    if (captured_after_ns is not None and primary_stamp_ns is not None
            and int(primary_stamp_ns) <= int(captured_after_ns)):
        return _reject('wait_depth', EVENT_TABLE_KNEE_INCONCLUSIVE, 'no_current_depth')

    aux_status = 'unconfigured'
    skew_s = None
    paired_aux = None
    if auxiliary_view is not None:
        if (captured_after_ns is not None and auxiliary_stamp_ns is not None
                and int(auxiliary_stamp_ns) <= int(captured_after_ns)):
            aux_status = 'before_cutoff'
        else:
            if primary_stamp_ns is not None and auxiliary_stamp_ns is not None:
                skew_s = abs(int(primary_stamp_ns) - int(auxiliary_stamp_ns)) / 1e9
            if skew_s is not None and skew_s > float(max_pair_skew_s):
                aux_status = 'skew_exceeded'
            else:
                aux_status = 'paired'
                paired_aux = auxiliary_view

    effective_skew = skew_s if aux_status == 'paired' else None
    if accumulator is not None:
        if not accumulator._context_matches(
            map_id=map_id, generation=generation, frame_id=frame_id, table_id=table_id
        ):
            accumulator.reset()
            return _reject('abort_map_changed', EVENT_TABLE_KNEE_INCONCLUSIVE, 'invalid_table_context')
        pair_result = accumulator.add_pair(
            primary_view,
            paired_aux,
            primary_stamp_ns=primary_stamp_ns,
            auxiliary_stamp_ns=auxiliary_stamp_ns if paired_aux is not None else None,
            primary_source=primary_source,
            auxiliary_source=auxiliary_source,
            max_pair_skew_s=max_pair_skew_s,
            captured_after_ns=captured_after_ns,
            slam_anchor=slam_anchor,
            phase='alignment',
            map_id=map_id,
            generation=generation,
            frame_id=frame_id,
            table_id=table_id,
        )
        if not pair_result['accepted']:
            return _reject('wait_depth', EVENT_TABLE_KNEE_INCONCLUSIVE, 'no_current_depth', aux_status=aux_status)
        measurement = accumulator.evaluate(
            goal,
            slam_poses=slam_poses,
            map_id=map_id,
            generation=generation,
            frame_id=frame_id,
            table_id=table_id,
            camera_pair_skew_s=effective_skew,
            fallback_edges_remaining=fallback_edges_remaining,
        )
    else:
        extra = (paired_aux,) if paired_aux is not None else ()
        sources = [primary_source, auxiliary_source] if paired_aux is not None else [primary_source]
        measurement = knee_space(
            goal,
            primary_view,
            additional_views=extra,
            camera_sources=sources,
            camera_pair_skew_s=effective_skew,
            fallback_edges_remaining=fallback_edges_remaining,
        )

    status = measurement['status']
    if status == 'observed_free':
        tel = build_knee_telemetry(
            measurement,
            goal=goal,
            camera_pair_skew_s=effective_skew,
            fallback_edges_remaining=fallback_edges_remaining,
        )
        return {
            'allow_entry': True,
            'decision': 'proceed_entry',
            'event': EVENT_TABLE_KNEE_CLEAR,
            'reason': 'observed_free',
            'auxiliary_status': aux_status,
            'telemetry': tel,
            'status': tel['status'],
            'free_samples': tel['free_samples'],
            'surface_samples': tel['surface_samples'],
            'unknown_samples': tel['unknown_samples'],
            'sampled_points': tel['sampled_points'],
            'edge_index': tel['edge_index'],
            'edge_id': tel['edge_id'],
            'camera_pair_skew_s': tel['camera_pair_skew_s'],
            'fallback_edges_remaining': tel['fallback_edges_remaining'],
            'unknown_breakdown': tel['unknown_breakdown'],
            'surface_local_bounds_m': tel['surface_local_bounds_m'],
            'measurement': measurement,
        }
    if status == 'occupied':
        return _reject(
            'abort_blocked',
            EVENT_TABLE_KNEE_BLOCKED,
            measurement.get('reason', 'under_table_obstacle'),
            measurement=measurement,
            aux_status=aux_status,
            skew_s=effective_skew,
        )
    return _reject(
        'abort_inconclusive',
        EVENT_TABLE_KNEE_INCONCLUSIVE,
        measurement.get('reason', 'inconclusive_knee_clearance'),
        measurement=measurement,
        aux_status=aux_status,
        skew_s=effective_skew,
    )


def classify_lateral_obstruction(measurement, *, edge_clip_band_m=.08, min_shift_m=.15):
    """Distinguish a lateral corner-leg clip from a central under-table obstacle."""
    if not isinstance(measurement, dict) or measurement.get('status') != 'occupied':
        return {'kind': 'none', 'shift_direction': 0, 'min_shift_m': 0.0}
    bounds = measurement.get('surface_local_bounds_m')
    if not bounds or len(bounds) != 2 or len(bounds[0]) < 2 or len(bounds[1]) < 2:
        return {'kind': 'central_obstruction', 'shift_direction': 0, 'min_shift_m': 0.0}
    v_min = float(bounds[0][1])
    v_max = float(bounds[1][1])
    if v_min > FOOTPRINT[3] - edge_clip_band_m:
        shift = max(float(min_shift_m), (FOOTPRINT[3] - v_min) + edge_clip_band_m)
        return {'kind': 'left_edge_clip', 'shift_direction': -1, 'min_shift_m': round(shift, 4)}
    if v_max < FOOTPRINT[2] + edge_clip_band_m:
        shift = max(float(min_shift_m), (v_max - FOOTPRINT[2]) + edge_clip_band_m)
        return {'kind': 'right_edge_clip', 'shift_direction': 1, 'min_shift_m': round(shift, 4)}
    return {'kind': 'central_obstruction', 'shift_direction': 0, 'min_shift_m': 0.0}


def stratify_candidates(options, max_candidates=DEFAULT_SURVEY_CANDIDATES):
    """Select up to `max_candidates` fairly round-robin across every distinct free edge."""
    items = list(options)
    if max_candidates is None or len(items) <= int(max_candidates):
        return items
    limit = max(0, int(max_candidates))
    if limit == 0:
        return []
    buckets = {}
    edge_order = []
    for goal in items:
        key = _goal_edge_key(goal)
        if key not in buckets:
            buckets[key] = deque()
            edge_order.append(key)
        buckets[key].append(goal)
    selected = []
    while len(selected) < limit and edge_order:
        next_edges = []
        for key in edge_order:
            if len(selected) >= limit:
                break
            queue = buckets[key]
            if queue:
                selected.append(queue.popleft())
                if queue:
                    next_edges.append(key)
        edge_order = next_edges
    return selected


def rank_table_candidates_with_clearance(options, clearances, *, veto_occupied=True):
    """Rank table candidates by observed_free -> unknown, hard-vetoing occupied bays."""
    priority = {'observed_free': 0, 'unknown': 1, 'occupied': 2}
    pairs = []
    for index, option in enumerate(options):
        clr = (
            clearances[index]
            if clearances is not None and index < len(clearances) and isinstance(clearances[index], dict)
            else {'status': 'unknown'}
        )
        status = str(clr.get('status', 'unknown'))
        if veto_occupied and status == 'occupied':
            continue
        pairs.append((priority.get(status, 1), index, option, clr))
    pairs.sort(key=lambda item: (item[0], item[1]))
    return [(option, clr) for _, _, option, clr in pairs]


def _edge_descriptor(goal, *, reason='excluded'):
    return {
        'edge_index': goal.get('edge_index'),
        'edge_id': goal.get('edge_id'),
        'yaw': float(goal['yaw']) if 'yaw' in goal else None,
        'x': float(goal['x']) if 'x' in goal else None,
        'y': float(goal['y']) if 'y' in goal else None,
        'reason': str(reason),
    }


def _matches_excluded_edge(goal, excluded_edges, angle_tolerance_rad):
    g_idx = goal.get('edge_index')
    g_id = goal.get('edge_id')
    g_yaw = float(goal['yaw']) if 'yaw' in goal else None
    for entry in excluded_edges:
        if isinstance(entry, int):
            if g_idx is not None and int(g_idx) == entry:
                return True
            continue
        if isinstance(entry, str):
            if g_id is not None and str(g_id) == entry:
                return True
            continue
        if isinstance(entry, dict):
            if entry.get('edge_index') is not None and g_idx is not None and int(entry['edge_index']) == int(g_idx):
                return True
            if entry.get('edge_id') is not None and g_id is not None and str(entry['edge_id']) == str(g_id):
                return True
            e_yaw = entry.get('yaw')
            if e_yaw is not None and g_yaw is not None:
                if abs(math.remainder(g_yaw - float(e_yaw), math.tau)) <= angle_tolerance_rad:
                    return True
    return False


def _matches_excluded_bay(goal, excluded_bays, radius_m, angle_tolerance_rad):
    gx, gy, gyaw = float(goal['x']), float(goal['y']), float(goal['yaw'])
    for entry in excluded_bays:
        if not isinstance(entry, dict) or 'x' not in entry or 'y' not in entry:
            continue
        eyaw = entry.get('yaw')
        if eyaw is not None and abs(math.remainder(gyaw - float(eyaw), math.tau)) > angle_tolerance_rad:
            continue
        if math.hypot(gx - float(entry['x']), gy - float(entry['y'])) <= radius_m:
            return True
    return False


def _is_grid_admissible(goal, grid, meta, costmap):
    if grid is not None and meta is not None and not approach_is_free(goal, grid, meta):
        return False
    if costmap is not None and not approach_is_free(goal, *costmap):
        return False
    return True


def select_alternate_table_bay(
    candidates_list,
    *,
    failed_goal=None,
    failed_measurement=None,
    excluded_edges=(),
    excluded_bays=(),
    clearances=None,
    grid=None,
    meta=None,
    costmap=None,
    lateral_exclusion_radius_m=DEFAULT_LATERAL_EXCLUSION_RADIUS_M,
    allow_lateral_shift=True,
    edge_angle_tolerance_rad=.45,
    max_edge_attempts=DEFAULT_MAX_EDGE_ATTEMPTS,
    attempts_used=0,
):
    """Deterministically pick an alternate free table bay after block/unknown.

    LLM-independent and fail-closed:
    1) Never selects any candidate observed 'occupied'.
    2) If `failed_measurement` indicates a strict lateral corner-leg clip and
       the same bay has a safe shifted slot >= 0.15 m away from the leg, returns
       that shifted slot first (`strategy='in_bay_lateral_shift'`).
    3) Otherwise excludes the failed edge/bay and deterministically selects the
       highest-ranked remaining free edge (`observed_free` before `unknown`),
       re-verifying SLAM/costmap grids when provided.
    """
    updated_excluded_edges = list(excluded_edges)
    updated_excluded_bays = list(excluded_bays)

    if int(attempts_used) >= int(max_edge_attempts):
        tel = build_knee_telemetry(failed_measurement, goal=failed_goal, fallback_edges_remaining=0)
        return {
            'selected': None,
            'strategy': 'exhausted',
            'reason': 'max_edge_attempts_reached',
            'excluded_edges': updated_excluded_edges,
            'excluded_bays': updated_excluded_bays,
            'fallback_edges_remaining': 0,
            'clearance': None,
            'telemetry': tel,
        }

    paired_candidates = []
    for idx, cand in enumerate(candidates_list):
        clr = (
            clearances[idx]
            if clearances is not None and idx < len(clearances) and isinstance(clearances[idx], dict)
            else {'status': 'unknown'}
        )
        paired_candidates.append((idx, cand, clr))

    # Step 1: Attempt one safe in-bay lateral shift for strict corner-leg clips.
    if allow_lateral_shift and failed_goal is not None and failed_measurement is not None:
        obstruction = classify_lateral_obstruction(failed_measurement)
        if obstruction['kind'] in ('left_edge_clip', 'right_edge_clip'):
            fyaw = float(failed_goal['yaw'])
            side = np.array([-math.sin(fyaw), math.cos(fyaw)])
            fpos = np.array([float(failed_goal['x']), float(failed_goal['y'])])
            failed_pose_entry = _edge_descriptor(failed_goal, reason=obstruction['kind'])
            updated_bays_for_shift = [*updated_excluded_bays, failed_pose_entry]
            shift_dir = obstruction['shift_direction']
            min_shift = obstruction['min_shift_m']
            priority = {'observed_free': 0, 'unknown': 1}

            shift_options = []
            for idx, cand, clr in paired_candidates:
                status = str(clr.get('status', 'unknown'))
                if status == 'occupied':
                    continue
                if abs(math.remainder(float(cand['yaw']) - fyaw, math.tau)) > edge_angle_tolerance_rad:
                    continue
                if (failed_goal.get('bay_index') is not None and cand.get('bay_index') is not None
                        and int(cand['bay_index']) != int(failed_goal['bay_index'])):
                    continue
                if _matches_excluded_bay(cand, updated_bays_for_shift, .12, edge_angle_tolerance_rad):
                    continue
                if not _is_grid_admissible(cand, grid, meta, costmap):
                    continue
                delta = np.array([float(cand['x']), float(cand['y'])]) - fpos
                signed_shift = float(np.dot(delta, side)) * shift_dir
                if signed_shift < min_shift - 1e-6:
                    continue
                shift_options.append((priority.get(status, 1), signed_shift, idx, cand, clr))

            if shift_options:
                shift_options.sort(key=lambda item: (item[0], item[1], item[2]))
                _, _, _, chosen, chosen_clr = shift_options[0]
                # Count distinct OTHER free edges still available if this shift fails.
                other_edges = {
                    _goal_edge_key(c)
                    for _, c, cl in paired_candidates
                    if str(cl.get('status', 'unknown')) != 'occupied'
                    and not _matches_excluded_edge(c, updated_excluded_edges, edge_angle_tolerance_rad)
                    and not _matches_excluded_edge(c, [failed_pose_entry], edge_angle_tolerance_rad)
                    and _is_grid_admissible(c, grid, meta, costmap)
                }
                other_edges.discard(None)
                remaining = len(other_edges)
                return {
                    'selected': chosen,
                    'strategy': 'in_bay_lateral_shift',
                    'reason': obstruction['kind'],
                    'excluded_edges': updated_excluded_edges,
                    'excluded_bays': updated_bays_for_shift,
                    'fallback_edges_remaining': remaining,
                    'clearance': chosen_clr,
                    'telemetry': build_knee_telemetry(
                        chosen_clr, goal=chosen, fallback_edges_remaining=remaining
                    ),
                }

    # Step 2: Exclude the failed edge/bay and select the best alternate free edge.
    if failed_goal is not None:
        fail_reason = (
            str(failed_measurement.get('status', 'failed'))
            if isinstance(failed_measurement, dict)
            else 'failed'
        )
        descriptor = _edge_descriptor(failed_goal, reason=fail_reason)
        updated_excluded_edges.append(descriptor)
        updated_excluded_bays.append(descriptor)

    priority = {'observed_free': 0, 'unknown': 1}
    surviving = []
    for idx, cand, clr in paired_candidates:
        status = str(clr.get('status', 'unknown'))
        if status == 'occupied':
            continue
        if _matches_excluded_edge(cand, updated_excluded_edges, edge_angle_tolerance_rad):
            continue
        if _matches_excluded_bay(
            cand, updated_excluded_bays, float(lateral_exclusion_radius_m), edge_angle_tolerance_rad
        ):
            continue
        if not _is_grid_admissible(cand, grid, meta, costmap):
            continue
        surviving.append((priority.get(status, 1), idx, cand, clr))

    if not surviving:
        tel = build_knee_telemetry(failed_measurement, goal=failed_goal, fallback_edges_remaining=0)
        return {
            'selected': None,
            'strategy': 'no_free_edge',
            'reason': 'all_edges_blocked_or_excluded',
            'excluded_edges': updated_excluded_edges,
            'excluded_bays': updated_excluded_bays,
            'fallback_edges_remaining': 0,
            'clearance': None,
            'telemetry': tel,
        }

    surviving.sort(key=lambda item: (item[0], item[1]))
    _, _, best_goal, best_clr = surviving[0]
    distinct_edges = {_goal_edge_key(cand) for _, _, cand, _ in surviving}
    distinct_edges.discard(None)
    remaining_edges = max(0, len(distinct_edges) - 1)
    return {
        'selected': best_goal,
        'strategy': 'alternate_edge',
        'reason': 'excluded_failed_edge' if failed_goal is not None else 'best_available_edge',
        'excluded_edges': updated_excluded_edges,
        'excluded_bays': updated_excluded_bays,
        'fallback_edges_remaining': remaining_edges,
        'clearance': best_clr,
        'telemetry': build_knee_telemetry(
            best_clr, goal=best_goal, fallback_edges_remaining=remaining_edges
        ),
    }


def table_alignment_pose(goal):
    return (goal['x'] - TABLE_ENTRY_LENGTH_M * math.cos(goal['yaw']),
            goal['y'] - TABLE_ENTRY_LENGTH_M * math.sin(goal['yaw']), goal['yaw'])


def approach_is_free(goal, grid, meta):
    """Recheck destination and its last 0.6 m against the current grid."""
    x,y,yaw=goal['x'],goal['y'],goal['yaw']
    normal=(-math.cos(yaw),-math.sin(yaw))
    return all(footprint_is_free(grid,meta['origin'],meta['resolution'],
               x+normal[0]*d,y+normal[1]*d,yaw,padding=SAFETY_MARGIN)
               for d in np.linspace(0., TABLE_ENTRY_LENGTH_M, 7))


def _spatial_bin_xy(points_xy, cell_size=.03):
    """Spatially uniform 2D XY cell centroids to eliminate camera density bias."""
    pts = np.asarray(points_xy, dtype=float)
    if len(pts) <= 1:
        return pts
    origin = pts.min(axis=0)
    keys = np.floor((pts - origin) / cell_size).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 2), dtype=float)
    np.add.at(sums, inverse, pts)
    return sums / counts[:, None]


def _filter_detached_surface_outliers(binned_xy, cell_size=.03):
    """Discard tiny spatially detached drift strips while preserving valid partial views."""
    if len(binned_xy) < 20:
        return binned_xy
    sample = binned_xy[::max(1, len(binned_xy) // 400)]
    d2 = np.sum((sample[:, None, :] - binned_xy[None, :, :]) ** 2, axis=2)
    d2[d2 <= 1e-12] = np.inf
    med_nn = float(np.median(np.sqrt(d2.min(axis=1))))
    if not math.isfinite(med_nn):
        return binned_xy
    bridge_m = min(.22, max(.12, 2.5 * med_nn))
    keys = np.floor((binned_xy - binned_xy.min(axis=0)) / cell_size).astype(int)
    h, w = int(keys[:, 1].max()) + 1, int(keys[:, 0].max()) + 1
    if h > 500 or w > 500:
        return binned_xy
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[keys[:, 1], keys[:, 0]] = 1
    radius = max(1, int(math.ceil(bridge_m / (2.0 * cell_size))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    _, labels = cv2.connectedComponents(cv2.dilate(mask, kernel), 8)
    comp_ids = labels[keys[:, 1], keys[:, 0]]
    ids, counts = np.unique(comp_ids[comp_ids > 0], return_counts=True)
    if len(ids) <= 1:
        return binned_xy
    keep = ids[counts >= max(10, .10 * len(binned_xy))]
    if not len(keep):
        keep = ids[[int(np.argmax(counts))]]
    kept = binned_xy[np.isin(comp_ids, keep)]
    return kept if len(kept) >= 20 else binned_xy


def _robust_outer_bounds(projected):
    """Support-preserving outer bounds that resist isolated noise without shrinking long edges."""
    q = min(1.0, 200.0 / max(1, len(projected)))
    return np.percentile(projected, [q, 100.0 - q], axis=0)


def _table_axes(points):
    """Use observed footprint edges when irregular surface sampling skews PCA."""
    _, axes = np.linalg.eigh(np.cov(points.T))
    principal = axes[:, ::-1]
    hull = cv2.convexHull(np.ascontiguousarray(points, dtype=np.float32))[:, 0]
    vectors = np.roll(hull, -1, axis=0) - hull
    candidates = []
    for axis in (principal[:, 0], *vectors):
        distance = np.linalg.norm(axis)
        if distance < .10:
            continue
        x, y = axis / distance
        orientation = np.array([[x, -y], [y, x]])
        projected = points @ orientation
        bounds = _robust_outer_bounds(projected)
        area = float(np.prod(bounds[1] - bounds[0]))
        support = np.count_nonzero(np.abs(projected[:, None, :] - bounds) <= .05, axis=0)
        candidates.append((area, int(support.max()), orientation))
    smallest = min(item[0] for item in candidates)
    # A diagonal through a dense patch can produce a strong line while
    # enclosing a much larger outline. Compare only similarly compact fits.
    return max((item for item in candidates if item[0] <= smallest * 1.05),
               key=lambda item: (item[1], -item[0]))[2]


def _dyadic_slot_order(length):
    """Order 0..length-1 starting at bay center, then stratified halves/quarters/eighths."""
    if length <= 0:
        return []
    order = []
    seen = set()
    queue = [(0, length - 1)]
    while queue:
        next_queue = []
        for lo, hi in queue:
            mid = (lo + hi + 1) // 2
            if mid not in seen:
                seen.add(mid)
                order.append(mid)
            if lo <= mid - 1:
                next_queue.append((lo, mid - 1))
            if mid + 1 <= hi:
                next_queue.append((mid + 1, hi))
        queue = next_queue
    return order


def candidates(
    surface_points,
    grid,
    meta,
    robot_pose,
    standoff=TABLE_STANDOFF_M,
    *,
    costmap=None,
    max_candidates=None,
):
    points=np.asarray(surface_points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<20 or not np.isfinite(points).all():return []
    # Plausible tabletop plane in the gravity-aligned SLAM frame, measured in m.
    height=float(np.median(points[:,2]));top=points[np.abs(points[:,2]-height)<.035]
    if not .60<=height<=1.05 or len(top)<20:return []

    uniform_xy = _filter_detached_surface_outliers(_spatial_bin_xy(top[:, :2], cell_size=.03), cell_size=.03)
    if len(uniform_xy) < 12:
        uniform_xy = top[:, :2]
    axes = _table_axes(uniform_xy)
    centre = np.mean(uniform_xy, axis=0)
    local = (uniform_xy - centre) @ axes
    low, high = _robust_outer_bounds(local)
    size = high - low
    if np.any(size<.45) or np.any(size>4.):return []

    lateral_step = float(np.clip(meta['resolution'], .025, .05))
    robot_xy = np.asarray(robot_pose[:2], dtype=float)

    # Enumerate all 4 tabletop edges in deterministic outward-normal angle order.
    edge_specs = []
    for normal_axis in (0, 1):
        tangent = 1 - normal_axis
        for sign in (-1, 1):
            normal = sign * axes[:, normal_axis]
            normal_angle = math.atan2(float(normal[1]), float(normal[0]))
            edge_specs.append((normal_angle, normal_axis, tangent, sign, normal))
    edge_specs.sort(key=lambda item: item[0])

    result = []
    for edge_index, (_, normal_axis, tangent, sign, normal) in enumerate(edge_specs):
        heading = math.atan2(-float(normal[1]), -float(normal[0]))
        front = np.array([math.cos(heading), math.sin(heading)])
        side = np.array([-front[1], front[0]])
        edge_id = _canonical_edge_id(normal)

        # Keep the full front extent away from the measured edge. Never use
        # an assumed ability to slide knees/armrests below the tabletop.
        # Use an even interval count so the exact geometric midpoint of an open
        # edge is always sampled without half-step lateral bias.
        steps = max(2, math.ceil(size[tangent] / lateral_step))
        if steps % 2:
            steps += 1
        samples = np.linspace(low[tangent], high[tangent], steps + 1)
        sample_spacing = float(samples[1] - samples[0]) if len(samples) > 1 else 0.0
        slots = []
        for index, coordinate in enumerate(samples):
            p = np.zeros(2)
            p[normal_axis] = low[normal_axis] if sign < 0 else high[normal_axis]
            p[tangent] = coordinate
            edge_pt = centre + axes @ p
            # Center the wheelchair's asymmetric physical body/knee volume on edge_pt
            # by shifting robot_footprint by -FOOTPRINT_LATERAL_OFFSET_M along robot left.
            target = edge_pt + normal * (FOOTPRINT[1] + standoff) - FOOTPRINT_LATERAL_OFFSET_M * side
            # Check a final straight approach segment; route to its start is
            # still Nav2's responsibility, never a direct motor command.
            goal = {'x': float(target[0]), 'y': float(target[1]), 'yaw': heading}
            if not approach_is_free(goal, grid, meta):
                continue
            if costmap is not None and not approach_is_free(goal, *costmap):
                continue
            if not slots or slots[-1][-1][0] != index - 1:
                slots.append([])
            goal.update(
                table_height_m=height,
                standoff_m=standoff,
                knee_clearance='unverified',
                distance_m=float(np.hypot(*(target - robot_xy))),
            )
            slots[-1].append((index, goal, edge_pt))

        # Rank bays on this edge widest-first so every free edge contributes its
        # primary bay at bay_index=0 before any secondary corner bay competes.
        decorated_slots = []
        for slot in slots:
            span = (slot[-1][0] - slot[0][0]) * sample_spacing
            order = _dyadic_slot_order(len(slot))
            center_dist = slot[order[0]][1]['distance_m']
            decorated_slots.append((-span, center_dist, span, order, slot))
        decorated_slots.sort(key=lambda item: (item[0], item[1]))

        for bay_index, (_, _, span, order, slot) in enumerate(decorated_slots):
            center_edge_pt = slot[order[0]][2]
            for slot_rank, pos in enumerate(order):
                _, goal, edge_pt = slot[pos]
                lateral_offset = float(np.dot(edge_pt - center_edge_pt, side))
                goal.update(
                    edge_index=edge_index,
                    edge_id=edge_id,
                    bay_index=bay_index,
                    bay_span_m=round(float(span), 4),
                    edge_point=[round(float(edge_pt[0]), 4), round(float(edge_pt[1]), 4)],
                    edge_normal=[round(float(normal[0]), 6), round(float(normal[1]), 6)],
                    lateral_offset_m=round(lateral_offset, 4),
                    slot_rank=slot_rank,
                )
                result.append((slot_rank, bay_index, -span, goal['distance_m'], edge_index, goal))

    ordered = [
        goal
        for _, _, _, _, _, goal in sorted(
            result, key=lambda item: (item[0], item[1], item[2], item[3], item[4])
        )
    ]
    if max_candidates is not None:
        return stratify_candidates(ordered, max_candidates=max_candidates)
    return ordered
