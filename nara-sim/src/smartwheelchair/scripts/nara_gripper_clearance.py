"""Finite observed-space checks for the calibrated study gripper and arm.

The RGB-D packet and sampled joint trajectory must share a calibrated frame.
No simulator pose, color, object name, actuation or consent enters this module.
Safety classification fails closed: missing depth, calibration mismatch,
external surfaces, and unverified self-occluded shadows never certify free
space.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import numpy as np

from nara_arm_geometry import (
    JOINTS,
    LENGTHS,
    LIMITS,
    SHOULDER,
    forward,
    lift_before_open_preparation,
)
from nara_self_geometry import (
    SelfDepthBuffer,
    arm_envelope_samples,
    arm_self_collision_clearance,
    box_ray_depth,
    cylinder_ray_depth,
    distal_all_hit_depths,
    evaluate_self_mask,
    pad_volume_contains,
    sphere_ray_depth,
    trajectory_self_collision_clearance,
)

# Priority order among non-free, non-external-surface diagnostic states in
# multi-view fusion (higher rank = sharper physical diagnostic attribution).
_NON_FREE_RANK = {
    'fov_uncovered': 0,
    'unknown_unobserved': 1,
    'external_occluded_shadow': 2,
    'self_occluded_shadow': 3,
    'self_distal_surface': 4,
}
_DETAILED_STATES = (
    'observed_free',
    'self_occupied_at_rest',
    'self_distal_surface',
    'self_occluded_shadow',
    'external_occluded_shadow',
    'external_surface',
    'unknown_unobserved',
    'fov_uncovered',
)
_RESTING_GATE_MAX_AGE_S = .15
_RESTING_GATE_MAX_ENCODER_DRIFT_RAD = .002


def _rotation(yaw, pitch):
    c, s = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ np.array(
        [[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]]
    )


def pad_geometry(joints):
    """Actual URDF pad centres/orientations in base_link, not a grip centre."""
    names = (*JOINTS, 'occupant_wrist_pitch', 'occupant_front_clamp', 'occupant_back_clamp')
    values = [float(joints[name]) for name in names]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Non-finite joint measurement')
    limits = (*LIMITS, (-1.8, 1.8), (-.02, .04), (-.04, .02))
    if any(v < low - .002 or v > high + .002 for v, (low, high) in zip(values, limits)):
        raise ValueError('Joint outside study calibration')
    yaw, pitch, elbow, wrist, front, back = values
    rotation = _rotation(yaw, pitch + elbow + wrist)
    position = forward(joints)
    return [
        {
            'pad': name,
            'center': position + rotation @ np.array([0., .08, offset + slide]),
            'rotation': rotation,
            'half_size': np.array([.06, .035, .004]),
        }
        for name, offset, slide in [('front', -.055, front), ('back', .043, back)]
    ]


def classify_space(
    points,
    depth,
    k,
    optical_to_base,
    *,
    margin_m=.015,
    include_surface_returns=False,
    pixel_center_offset=.5,
    z_min_m=.25,
    z_max_m=8.,
    self_model=None,
    return_detailed_states=False,
):
    """Classify samples as free, near a surface, or unobserved/occluded.

    Missing pixels and space behind a return are unknown. A conservative 3x3
    neighbourhood rejects depth holes and uses the nearest finite return.
    Pixel indices ``(i, j)`` map to OpenGL/Ogre2 pixel bins ``[i, i+1) x [j, j+1)``
    whose ray centers sit at ``(i + pixel_center_offset, j + pixel_center_offset)``
    (default ``0.5``).

    When ``self_model`` is supplied (a ``SelfDepthBuffer`` or stationary joint
    dict), applies the safety-preserving 5-state classifier:
    - Case A (Front-Guard): external returns in front of self-links NEVER mask.
    - Case B (Distal-only bleed separation): verified distal self-returns do not
      bleed across 3x3 neighbors onto an unobstructed free center ray, while
      never certifying occluded space behind the arm as free.
    - Static links (thigh/torso/chair) NEVER waive surface vetoes, and rays
      terminating on them behind a sample still preserve ``observed_free``.
    - Case C (Self-Presence Guard): if ``calibration_ok`` is False, disables
      masking and fails closed to raw depth classification.
    """
    try:
        points = np.asarray(points, float).reshape(-1, 3)
    except (ValueError, TypeError):
        return {'states': [], 'reason': 'invalid_points'}
    states = np.full(len(points), 'unknown', dtype='<U7')
    detailed = np.full(len(points), 'fov_uncovered', dtype='<U28')
    try:
        depth = np.asarray(depth, float)
        k = np.asarray(k, float)
        matrix = np.asarray(optical_to_base, float)
        if depth.ndim != 2 or k.shape != (3, 3) or matrix.shape != (4, 4):
            raise ValueError('Invalid dimensions')
        if (
            not .005 <= margin_m <= .05
            or not 0. <= pixel_center_offset <= 1.
            or not .05 <= z_min_m < z_max_m <= 20.
            or not np.isfinite([margin_m, pixel_center_offset, z_min_m, z_max_m, *k.ravel(), *matrix.ravel()]).all()
        ):
            raise ValueError('Invalid calibration')
        if min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError('Invalid camera intrinsics')
        if not np.allclose(matrix[3], [0, 0, 0, 1]) or not np.allclose(
            matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5
        ):
            raise ValueError('Non-rigid camera transform')
        if not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-5):
            raise ValueError('Invalid orientation')

        self_buf: SelfDepthBuffer | None = None
        if self_model is not None:
            if isinstance(self_model, SelfDepthBuffer):
                if self_model.shape != depth.shape:
                    raise ValueError('Mismatched self-model image dimensions')
                self_buf = self_model
            elif isinstance(self_model, Mapping):
                self_buf = evaluate_self_mask(
                    depth,
                    k,
                    matrix,
                    self_model,
                    pixel_center_offset=pixel_center_offset,
                    z_min_m=z_min_m,
                    z_max_m=z_max_m,
                )
            else:
                raise ValueError('Invalid self_model specification')

        inverse = np.linalg.inv(matrix)
        camera = np.column_stack((points, np.ones(len(points)))) @ inverse.T
        valid = np.isfinite(camera).all(axis=1) & (camera[:, 2] >= z_min_m) & (camera[:, 2] <= z_max_m)
        uv = np.zeros((len(points), 2))
        pixels = camera[:, :3] @ k.T
        uv[valid] = pixels[valid, :2] / pixels[valid, 2, None]
        h, w = depth.shape
        valid &= (uv[:, 0] >= 1) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < h - 1)
        indices = np.flatnonzero(valid)
        if not len(indices):
            out = {'states': states.tolist(), 'reason': 'outside_observed_camera'}
            if self_buf is not None:
                out['self_mask_active'] = bool(self_buf.calibration_ok)
                out['case_a_foreign_front_pixels'] = int(np.count_nonzero(self_buf.is_foreign_front))
                if not self_buf.calibration_ok:
                    out['reason'] = 'self_model_calibration_mismatch'
            if return_detailed_states:
                out['detailed_states'] = detailed.tolist()
            return out

        ij = np.floor(uv[indices]).astype(int)
        offsets = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        samples = np.stack([depth[ij[:, 1] + dy, ij[:, 0] + dx] for dx, dy in offsets], axis=1)
        distance = camera[indices, 2]

        # Use safety-preserving 5-state classifier ONLY when self_buf exists AND Case C passed.
        if self_buf is not None and self_buf.calibration_ok:
            distal_q = np.stack(
                [self_buf.is_self_distal[ij[:, 1] + dy, ij[:, 0] + dx] for dx, dy in offsets],
                axis=1,
            )
            d_col = distance[:, None]
            with np.errstate(invalid='ignore'):
                valid_q = np.isfinite(samples) & (samples >= z_min_m) & (samples <= z_max_m)
                # Background-free-preserving rule: rays hitting static/distal body behind p certify free.
                px_free = valid_q & (d_col < samples - margin_m)
                px_fg_distal = valid_q & distal_q & (samples <= d_col + margin_m)
                px_ext_surface = valid_q & ~px_fg_distal & (np.abs(d_col - samples) <= margin_m)
                px_distal_surface = valid_q & distal_q & (np.abs(d_col - samples) <= margin_m)
                px_distal_occ = valid_q & distal_q & (samples < d_col - margin_m)
                px_ext_occ = valid_q & ~distal_q & (samples < d_col - margin_m)

            any_ext_surface = px_ext_surface.any(axis=1)
            obs_free = ~any_ext_surface & px_free[:, 4] & (px_free | px_fg_distal).all(axis=1)
            remaining = ~any_ext_surface & ~obs_free
            center_valid = valid_q[:, 4]
            distal_surf = remaining & center_valid & px_distal_surface.any(axis=1) & ~px_ext_occ[:, 4]
            distal_occ = (
                remaining
                & center_valid
                & ~distal_surf
                & (px_distal_occ[:, 4] | (px_distal_occ.any(axis=1) & ~px_ext_occ.any(axis=1)))
            )
            ext_occ = remaining & center_valid & ~distal_surf & ~distal_occ & px_ext_occ.any(axis=1)

            in_fov_detailed = np.full(len(indices), 'unknown_unobserved', dtype='<U28')
            in_fov_detailed[any_ext_surface] = 'external_surface'
            in_fov_detailed[obs_free] = 'observed_free'
            in_fov_detailed[distal_surf] = 'self_distal_surface'
            in_fov_detailed[distal_occ] = 'self_occluded_shadow'
            in_fov_detailed[ext_occ] = 'external_occluded_shadow'

            detailed[indices] = in_fov_detailed
            states[indices[obs_free]] = 'free'
            states[indices[any_ext_surface]] = 'surface'

            result = {
                'states': states.tolist(),
                'reason': 'registered_depth',
                'self_mask_active': True,
                'case_a_foreign_front_pixels': int(np.count_nonzero(self_buf.is_foreign_front)),
            }
            if return_detailed_states:
                result['detailed_states'] = detailed.tolist()
            if include_surface_returns:
                rows = np.flatnonzero(any_ext_surface)
                if len(rows):
                    ext_depths = np.where(px_ext_surface[rows], samples[rows], np.inf)
                    best_slot = ext_depths.argmin(axis=1)
                    nearest_ext = ext_depths[np.arange(len(rows)), best_slot]
                    nearest_pixels = ij[rows] + np.asarray(offsets)[best_slot]
                    rays = np.c_[nearest_pixels + pixel_center_offset, np.ones(len(rows))] @ np.linalg.inv(k).T
                    measured = (rays * nearest_ext[:, None]) @ matrix[:3, :3].T + matrix[:3, 3]
                    result['surface_returns'] = dict(zip(indices[rows].tolist(), measured.tolist()))
                else:
                    result['surface_returns'] = {}
            return result

        # Raw 3x3 depth classification (default when self_model is None, or fail-closed Case C fallback).
        with np.errstate(invalid='ignore'):
            observed = np.isfinite(samples).all(axis=1) & (samples >= z_min_m).all(axis=1) & (samples <= z_max_m).all(axis=1)
            nearest = samples.min(axis=1)
            is_free = observed & (distance < nearest - margin_m)
            near = observed & (np.abs(distance - nearest) <= margin_m)
            is_shadow = observed & (nearest < distance - margin_m)

        states[indices[is_free]] = 'free'
        states[indices[near]] = 'surface'
        in_fov_detailed = np.full(len(indices), 'unknown_unobserved', dtype='<U28')
        in_fov_detailed[is_free] = 'observed_free'
        in_fov_detailed[near] = 'external_surface'
        in_fov_detailed[is_shadow] = 'external_occluded_shadow'
        detailed[indices] = in_fov_detailed

        reason = 'registered_depth'
        result = {'states': states.tolist(), 'reason': reason}
        if self_buf is not None:
            result['reason'] = 'self_model_calibration_mismatch'
            result['self_mask_active'] = False
            result['case_a_foreign_front_pixels'] = int(np.count_nonzero(self_buf.is_foreign_front))
        if return_detailed_states:
            result['detailed_states'] = detailed.tolist()
        if include_surface_returns:
            rows = np.flatnonzero(near)
            if len(rows):
                nearest_pixels = ij[rows] + np.asarray(offsets)[samples[rows].argmin(axis=1)]
                rays = np.c_[nearest_pixels + pixel_center_offset, np.ones(len(rows))] @ np.linalg.inv(k).T
                measured = (rays * nearest[rows, None]) @ matrix[:3, :3].T + matrix[:3, 3]
                result['surface_returns'] = dict(zip(indices[rows].tolist(), measured.tolist()))
            else:
                result['surface_returns'] = {}
        return result
    except (ValueError, TypeError, IndexError, np.linalg.LinAlgError):
        out = {'states': states.tolist(), 'reason': 'invalid_calibration'}
        if return_detailed_states:
            out['detailed_states'] = detailed.tolist()
        return out


def inspect_grip_target(target, views):
    """Check for measured surface near the estimated grip before deploying the arm.

    This is a consistency check on fresh registered depth. It does not identify
    the surface as the handle or confirm contact.
    """
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError('Invalid grip target')
    axis = np.linspace(-.04, .04, 9)
    offsets = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    samples = target + offsets[np.linalg.norm(offsets, axis=1) <= .04]
    counts = [classify_space(samples, *view, margin_m=.008)['states'].count('surface') for view in views]
    supported = any(count >= 3 for count in counts)
    return {
        'status': 'nearby_surface' if supported else 'no_surface_support',
        'surface_samples_by_view': counts,
    }


def grip_trajectory(rest, open_jaws, preparation, approach, *, open_after_lift=False):
    """Merge partial references into the full sequence inspected before deployment."""
    if open_after_lift:
        prepared = lift_before_open_preparation(rest, open_jaws, preparation)
    else:
        prepared = [dict(rest), {**rest, **open_jaws}]
        for change in preparation:
            prepared.append({**prepared[-1], **change})
    return prepared + [{**joints, **open_jaws} for joints in approach]


def grip_reference_steps(trajectory):
    """Emit the changed joints on each segment of an inspected trajectory."""
    for index, (start, end) in enumerate(zip(trajectory, trajectory[1:]), start=1):
        targets = {name: value for name, value in end.items() if value != start[name]}
        if targets:
            yield index, targets


def _near_pad_volume(points, pads, tolerance):
    near = np.zeros(len(points), dtype=bool)
    for pad in pads:
        local = (points - pad['center']) @ pad['rotation']
        outside = np.maximum(np.abs(local) - pad['half_size'], 0.)
        near |= np.linalg.norm(outside, axis=1) <= tolerance
    return near


def _sphere_depth(origin, rays, radius):
    return sphere_ray_depth(origin, rays, radius)


def _cylinder_depth(origin, rays, radius, half_length):
    return cylinder_ray_depth(origin, rays, radius, half_length)


def _box_depth(origin, rays, half_size):
    return box_ray_depth(origin, rays, half_size)


def stationary_arm_depth(origin, rays, joints):
    """Project the distal arm from measured joints. Ray scale is optical depth.

    The model covers the gripper variant's visual cylinder, sphere and pads.
    A geometrically matching return is ambiguous and never certifies free space.
    """
    depths, _ = distal_all_hit_depths(np.asarray(origin, dtype=float), np.asarray(rays, dtype=float), joints)
    return np.min(depths, axis=0)


def _diagnose_rest_pads(
    volume,
    states,
    views,
    surface_by_view,
    rest,
    sample_record,
    *,
    pixel_center_offset=.5,
    z_min_m=.25,
    z_max_m=8.,
):
    # A spatial match is diagnostic only. Occlusion and coincident external
    # objects cannot be ruled out from a return near the starting pad.
    tolerance_m = .005
    arm_tolerance_m = .004
    rest_pads = pad_geometry(rest)
    unmatched = {}
    unmatched_arm = set()
    for view_index, (view, hits) in enumerate(zip(views, surface_by_view)):
        indices = np.flatnonzero(hits)
        measured = classify_space(
            volume[indices],
            *view,
            include_surface_returns=True,
            pixel_center_offset=pixel_center_offset,
            z_min_m=z_min_m,
            z_max_m=z_max_m,
        )
        returns = measured.get('surface_returns', {})
        matched = set()
        match_arm = set()
        if returns:
            points = np.asarray(list(returns.values()))
            near = _near_pad_volume(points, rest_pads, tolerance_m)
            matched = {row for row, is_near in zip(returns, near) if is_near}
            depth_img, k_mat, cam_to_base = view
            depth_arr = np.asarray(depth_img, dtype=float)
            k_arr = np.asarray(k_mat, dtype=float)
            camera_to_base = np.asarray(cam_to_base, dtype=float)
            # Match against calibrated all-hit distal mask (includes +0.5 px centers,
            # Front-Guard, and Silhouette-Edge Guard).
            buf = evaluate_self_mask(
                depth_arr,
                k_arr,
                camera_to_base,
                rest,
                pixel_center_offset=pixel_center_offset,
                tol_arm_m=arm_tolerance_m,
                z_min_m=z_min_m,
                z_max_m=z_max_m,
            )
            cam_pts = (points - camera_to_base[:3, 3]) @ camera_to_base[:3, :3]
            proj = cam_pts @ k_arr.T
            uv = proj[:, :2] / proj[:, 2, None]
            pix_u = np.floor(uv[:, 0]).astype(int)
            pix_v = np.floor(uv[:, 1]).astype(int)
            h, w = depth_arr.shape
            in_bounds = (pix_u >= 0) & (pix_u < w) & (pix_v >= 0) & (pix_v < h)
            matched_flags = np.zeros(len(points), dtype=bool)
            if np.any(in_bounds):
                matched_flags[in_bounds] = buf.is_self_distal[pix_v[in_bounds], pix_u[in_bounds]]
            match_arm = {row for row, ok in zip(returns, matched_flags) if ok}
        for row, index in enumerate(indices):
            if row not in matched:
                unmatched.setdefault(int(index), []).append(
                    {'view_index': view_index, 'point_base_m': returns.get(row)}
                )
            if row not in match_arm:
                unmatched_arm.add(int(index))

    unseen = np.flatnonzero(states == 'unknown')
    outside = unseen[~_near_pad_volume(volume[unseen], rest_pads, 1e-8)]
    report = {
        'return_match_tolerance_m': tolerance_m,
        'surface_samples_with_unmatched_return': len(unmatched),
        'surface_samples_exclusively_near_rest_pads': int(np.sum(states == 'surface')) - len(unmatched),
        'arm_depth_match_tolerance_m': arm_tolerance_m,
        'surface_samples_with_unmodeled_arm_return': len(unmatched_arm),
        'surface_samples_exclusively_matching_arm': int(np.sum(states == 'surface')) - len(unmatched_arm),
        'unknown_samples_outside_rest_pads': len(outside),
    }
    if unmatched:
        first = min(unmatched)
        report['first_unmatched_surface'] = {**sample_record(first), 'returns': unmatched[first]}
    if len(outside):
        report['first_unknown_outside_rest_pads'] = sample_record(int(outside[0]))
    return report


def _fuse_detailed_states(fused: np.ndarray, evidence: np.ndarray) -> None:
    """Apply the monotonic multi-view lattice in-place on ``fused``.

    Lattice rules:
    1. ``external_surface`` in ANY view vetoes unconditionally.
    2. Else ``observed_free`` in ANY view clears that sample.
    3. Else retain the sharpest non-free diagnostic label.
    """
    fused[evidence == 'external_surface'] = 'external_surface'
    can_clear = (fused != 'external_surface') & (evidence == 'observed_free')
    fused[can_clear] = 'observed_free'
    non_free = (
        (fused != 'external_surface')
        & (fused != 'observed_free')
        & (evidence != 'external_surface')
        & (evidence != 'observed_free')
    )
    if np.any(non_free):
        nf_idx = np.flatnonzero(non_free)
        cur_labels = fused[nf_idx]
        ev_labels = evidence[nf_idx]
        for label, rank in _NON_FREE_RANK.items():
            cand = ev_labels == label
            if not np.any(cand):
                continue
            cand_pos = np.flatnonzero(cand)
            cur_ranks = np.array([_NON_FREE_RANK.get(str(lbl), 0) for lbl in cur_labels[cand_pos]])
            upgrade = rank > cur_ranks
            if np.any(upgrade):
                fused[nf_idx[cand_pos[upgrade]]] = label


def _validate_resting_interior_gate(
    gate,
    *,
    self_collision_report,
    any_external_surface: bool,
    all_outside_observed_free: bool,
    active_self_mask_views: int,
):
    """Fail-closed Physical Impenetrability Gate for ``V_pads(q0)`` accounting.

    ALL 9 physical and freshness preconditions must hold simultaneously.
    """
    if not isinstance(gate, Mapping):
        return False, 'invalid_gate_config', 0.0
    try:
        contract_m = float(gate.get('contract_m', 0.0))
    except (TypeError, ValueError):
        return False, 'invalid_contract_m', 0.0
    if not math.isfinite(contract_m) or contract_m < 0.0 or contract_m > .003:
        return False, 'invalid_contract_m', 0.0
    if active_self_mask_views < 1:
        return False, 'no_calibrated_self_mask_view', contract_m
    if any_external_surface:
        return False, 'external_surface_present', contract_m
    if gate.get('contacts_clear') is not True:
        return False, 'finger_contact_active_or_unconfirmed', contract_m
    try:
        contact_age = float(gate['contact_age_s'])
    except (KeyError, TypeError, ValueError):
        return False, 'contact_telemetry_missing', contract_m
    if not (math.isfinite(contact_age) and 0.0 <= contact_age <= _RESTING_GATE_MAX_AGE_S):
        return False, 'contact_telemetry_stale', contract_m
    if gate.get('wrench_within_rest_band') is not True:
        return False, 'wrist_wrench_outside_rest_band', contract_m
    try:
        wrench_age = float(gate['wrench_age_s'])
    except (KeyError, TypeError, ValueError):
        return False, 'wrench_telemetry_missing', contract_m
    if not (math.isfinite(wrench_age) and 0.0 <= wrench_age <= _RESTING_GATE_MAX_AGE_S):
        return False, 'wrench_telemetry_stale', contract_m
    try:
        drift = float(gate['max_encoder_drift_rad'])
        encoder_age = float(gate['encoder_age_s'])
    except (KeyError, TypeError, ValueError):
        return False, 'encoder_telemetry_missing', contract_m
    if not (math.isfinite(encoder_age) and 0.0 <= encoder_age <= _RESTING_GATE_MAX_AGE_S):
        return False, 'encoder_telemetry_stale', contract_m
    if not (math.isfinite(drift) and 0.0 <= drift <= _RESTING_GATE_MAX_ENCODER_DRIFT_RAD):
        return False, 'encoder_drift_exceeded', contract_m
    if not (self_collision_report and self_collision_report.get('ok') is True):
        return False, 'analytical_self_collision_failed', contract_m
    if not all_outside_observed_free:
        return False, 'unobserved_samples_outside_rest_pads', contract_m
    return True, 'verified_resting_impenetrability', contract_m


def _classification_summary(
    detailed: np.ndarray,
    *,
    case_a_pixels: int,
    calibration_mismatch_views: list[int],
    self_mask_active_views: int,
) -> dict[str, object]:
    summary: dict[str, object] = {
        label: int(np.count_nonzero(detailed == label)) for label in _DETAILED_STATES
    }
    summary['case_a_foreign_front_pixels'] = int(case_a_pixels)
    summary['calibration_mismatch_views'] = list(calibration_mismatch_views)
    summary['self_mask_active_views'] = int(self_mask_active_views)
    return summary


def inspect_pad_path(
    path,
    depth,
    k,
    optical_to_base,
    *,
    clamps=None,
    additional_views=(),
    diagnose_rest_pads=False,
    self_occlusion_joints=None,
    resting_interior_gate=None,
    check_arm_links=False,
    z_min_m=.25,
    z_max_m=8.,
    pixel_center_offset=.5,
):
    """Inspect sampled pad (and optionally arm) volumes and joint interpolation.

    Interpolation <= 0.01 rad and volume grid <= 8 mm are finite study samples.
    A result of ``observed_free`` covers only these samples in the provided
    views and never authorizes actuation by itself.
    When ``self_occlusion_joints`` is supplied (a stationary rest joint dict or
    ``True`` to use ``path[0]``), activates the safety-preserving 5-state
    kinematic self-occlusion classifier with Front-Guard, Silhouette-Edge Guard,
    and Case C self-presence calibration guard.
    """
    scope = 'sampled_study_arm_and_finger_volumes' if check_arm_links else 'sampled_study_finger_volumes_only'
    result = {
        'status': 'unknown',
        'free_samples': 0,
        'surface_samples': 0,
        'unknown_samples': 0,
        'sampled_poses': 0,
        'scope': scope,
    }
    if not isinstance(path, (list, tuple)) or not 1 <= len(path) <= 200:
        return result
    try:
        previous = None
        points = []
        pose_indices = []
        pad_blocks = []
        sampled_joint_poses = []
        names = (*JOINTS, 'occupant_wrist_pitch', 'occupant_front_clamp', 'occupant_back_clamp')
        for index, joints in enumerate(path):
            joints = {**joints, **(clamps or {})}
            pad_geometry(joints)
            count = 1 if previous is None else max(1, math.ceil(max(abs(joints[n] - previous[n]) for n in names) / .01))
            if count > 400 or result['sampled_poses'] + count > 512:
                result['reason'] = 'sampling_budget_exceeded'
                return result
            for step in range(1, count + 1):
                at = joints if previous is None else {
                    n: previous[n] + (joints[n] - previous[n]) * step / count for n in names
                }
                sampled_joint_poses.append(at)
                for box in pad_geometry(at):
                    half = box['half_size']
                    axes = [np.linspace(-v, v, max(2, math.ceil(2 * v / .008) + 1)) for v in half]
                    local = np.array(np.meshgrid(*axes, indexing='ij')).reshape(3, -1).T
                    points.append(local @ box['rotation'].T + box['center'])
                    pose_indices.extend([index] * len(local))
                    pad_blocks.append(box['pad'])
                if check_arm_links:
                    arm_pts, arm_labels = arm_envelope_samples(at, include_pads=False, step_m=.025)
                    if len(arm_pts):
                        # Group by link label so sample_record reports exact link name
                        for link_name in ('occupant_forearm', 'occupant_hand'):
                            sel = [i for i, lbl in enumerate(arm_labels) if lbl == link_name]
                            if sel:
                                pts_link = arm_pts[sel]
                                points.append(pts_link)
                                pose_indices.extend([index] * len(pts_link))
                                pad_blocks.append(link_name)
                result['sampled_poses'] += 1
            previous = joints

        volume = np.concatenate(points)
        views = [(depth, k, optical_to_base), *additional_views]
        use_self_mask = self_occlusion_joints is not None and self_occlusion_joints is not False
        rest_joints = sampled_joint_poses[0] if self_occlusion_joints is True else self_occlusion_joints

        # Full-arm analytical self-collision check when check_arm_links=True
        self_collision_report = None
        if check_arm_links:
            self_collision_report = trajectory_self_collision_clearance(sampled_joint_poses)
            result['self_collision'] = self_collision_report

        if not use_self_mask:
            # Legacy 3-state path (exact backwards compatibility with all existing callers/tests).
            classify_kwargs = {}
            if z_min_m != .25:
                classify_kwargs['z_min_m'] = z_min_m
            if z_max_m != 8.:
                classify_kwargs['z_max_m'] = z_max_m
            if pixel_center_offset != .5:
                classify_kwargs['pixel_center_offset'] = pixel_center_offset
            states = np.asarray(classify_space(volume, *views[0], **classify_kwargs)['states'])
            surface_by_view = [states == 'surface']
            for view in views[1:]:
                evidence = np.asarray(classify_space(volume, *view, **classify_kwargs)['states'])
                states[(states == 'unknown') & (evidence == 'free')] = 'free'
                states[evidence == 'surface'] = 'surface'
                surface_by_view.append(evidence == 'surface')
            if not len(states):
                return result
            result.update(
                free_samples=int(np.sum(states == 'free')),
                surface_samples=int(np.sum(states == 'surface')),
                unknown_samples=int(np.sum(states == 'unknown')),
            )
            if self_collision_report is not None and not self_collision_report['ok']:
                result['status'] = 'self_collision'
                result['reason'] = 'analytical_self_collision'
            else:
                result['status'] = (
                    'near_observed_surface'
                    if result['surface_samples']
                    else 'unknown'
                    if result['unknown_samples']
                    else 'observed_free'
                )
            bad = np.flatnonzero(states != 'free')
            if len(bad):
                result['first_uncleared_waypoint'] = pose_indices[int(bad[0])]
            ends = np.cumsum([len(points_in_pad) for points_in_pad in points])

            def sample_record(idx):
                block = int(np.searchsorted(ends, idx, side='right'))
                return {
                    'waypoint': pose_indices[idx],
                    'pad': pad_blocks[block],
                    'sample_base_m': volume[idx].tolist(),
                }

            if result['unknown_samples']:
                result['first_unknown'] = sample_record(int(np.flatnonzero(states == 'unknown')[0]))
            if result['surface_samples']:
                idx = int(np.flatnonzero(states == 'surface')[0])
                corroborating = [view for view, hits in enumerate(surface_by_view) if hits[idx]]
                returns = []
                for view in corroborating:
                    measured = classify_space(
                        volume[idx:idx + 1],
                        *views[view],
                        include_surface_returns=True,
                        **classify_kwargs,
                    )
                    point = measured.get('surface_returns', {}).get(0)
                    if point is not None:
                        returns.append({'view_index': view, 'point_base_m': point})
                result['first_surface'] = {**sample_record(idx), 'view_indices': corroborating, 'returns': returns}
            if diagnose_rest_pads and len(bad):
                result['rest_pad_diagnostic'] = _diagnose_rest_pads(
                    volume,
                    states,
                    views,
                    surface_by_view,
                    sampled_joint_poses[0],
                    sample_record,
                    pixel_center_offset=pixel_center_offset,
                    z_min_m=z_min_m,
                    z_max_m=z_max_m,
                )
            return result

        # Safety-preserving 5-state kinematic self-occlusion classification path
        buffers: list[SelfDepthBuffer] = []
        calibration_mismatch_views: list[int] = []
        self_mask_active_views = 0
        case_a_pixels = 0
        fused = np.full(len(volume), 'fov_uncovered', dtype='<U28')
        surface_by_view = []

        for view_idx, view in enumerate(views):
            v_depth, v_k, v_mat = view
            v_depth_arr = np.asarray(v_depth, dtype=float)
            v_k_arr = np.asarray(v_k, dtype=float)
            v_mat_arr = np.asarray(v_mat, dtype=float)
            if (v_depth_arr.ndim != 2 or v_k_arr.shape != (3, 3) or v_mat_arr.shape != (4, 4)
                    or not np.isfinite(v_k_arr).all() or not np.isfinite(v_mat_arr).all()):
                return result
            buf = evaluate_self_mask(
                v_depth_arr,
                v_k_arr,
                v_mat_arr,
                rest_joints,
                pixel_center_offset=pixel_center_offset,
                z_min_m=z_min_m,
                z_max_m=z_max_m,
            )
            buffers.append(buf)
            case_a_pixels += int(np.count_nonzero(buf.is_foreign_front))
            if buf.calibration_ok:
                self_mask_active_views += 1
            else:
                calibration_mismatch_views.append(view_idx)
            classified = classify_space(
                volume,
                v_depth,
                v_k,
                v_mat,
                self_model=buf,
                return_detailed_states=True,
                pixel_center_offset=pixel_center_offset,
                z_min_m=z_min_m,
                z_max_m=z_max_m,
            )
            ev_detailed = np.asarray(classified['detailed_states'], dtype='<U28')
            if not len(ev_detailed):
                return result
            _fuse_detailed_states(fused, ev_detailed)
            surface_by_view.append(ev_detailed == 'external_surface')

        # Strictly bounded Resting-Interior Exception (Physical Impenetrability Gate)
        resting_gate_info = None
        if resting_interior_gate is not None:
            if self_collision_report is None:
                min_distal_req = float(resting_interior_gate.get('min_self_collision_clearance_m', .020))
                self_collision_report = trajectory_self_collision_clearance(
                    sampled_joint_poses,
                    min_distal_clearance_m=min_distal_req,
                )
                result['self_collision'] = self_collision_report
            contract_req = float(resting_interior_gate.get('contract_m', 0.0)) if isinstance(resting_interior_gate, Mapping) else 0.0
            valid_contract = math.isfinite(contract_req) and 0.0 <= contract_req <= .003
            in_rest_pads = (
                pad_volume_contains(volume, rest_joints, contract_m=contract_req)
                if valid_contract
                else np.zeros(len(volume), dtype=bool)
            )
            outside_rest = ~in_rest_pads
            all_outside_free = bool(np.all(fused[outside_rest] == 'observed_free')) if np.any(outside_rest) else True
            any_ext_surface = bool(np.any(fused == 'external_surface'))
            granted, gate_reason, _ = _validate_resting_interior_gate(
                resting_interior_gate,
                self_collision_report=self_collision_report,
                any_external_surface=any_ext_surface,
                all_outside_observed_free=all_outside_free,
                active_self_mask_views=self_mask_active_views,
            )
            resting_gate_info = {
                'granted': granted,
                'reason': gate_reason,
                'contract_m': contract_req if valid_contract else None,
            }
            if granted:
                eligible = in_rest_pads & np.isin(fused, ('self_distal_surface', 'self_occluded_shadow'))
                fused[eligible] = 'self_occupied_at_rest'
            result['resting_interior_gate'] = resting_gate_info

        # Map 5-state lattice to summary counts and fail-closed status
        cleared_mask = (fused == 'observed_free') | (fused == 'self_occupied_at_rest')
        ext_surface_mask = fused == 'external_surface'
        non_cleared_unknown_mask = ~cleared_mask & ~ext_surface_mask

        states = np.full(len(volume), 'unknown', dtype='<U7')
        states[cleared_mask] = 'free'
        states[ext_surface_mask] = 'surface'

        result.update(
            free_samples=int(np.count_nonzero(cleared_mask)),
            surface_samples=int(np.count_nonzero(ext_surface_mask)),
            unknown_samples=int(np.count_nonzero(non_cleared_unknown_mask)),
            classification=_classification_summary(
                fused,
                case_a_pixels=case_a_pixels,
                calibration_mismatch_views=calibration_mismatch_views,
                self_mask_active_views=self_mask_active_views,
            ),
        )
        if self_collision_report is not None and not self_collision_report['ok']:
            result['status'] = 'self_collision'
            result['reason'] = 'analytical_self_collision'
        elif result['surface_samples']:
            result['status'] = 'near_observed_surface'
            if calibration_mismatch_views and self_mask_active_views == 0:
                result['reason'] = 'self_model_calibration_mismatch'
        elif result['unknown_samples']:
            result['status'] = 'unknown'
            if calibration_mismatch_views and self_mask_active_views == 0:
                result['reason'] = 'self_model_calibration_mismatch'
        else:
            result['status'] = 'observed_free'

        bad = np.flatnonzero(~cleared_mask)
        if len(bad):
            result['first_uncleared_waypoint'] = pose_indices[int(bad[0])]
        ends = np.cumsum([len(points_in_pad) for points_in_pad in points])

        def sample_record(idx):
            block = int(np.searchsorted(ends, idx, side='right'))
            return {
                'waypoint': pose_indices[idx],
                'pad': pad_blocks[block],
                'sample_base_m': volume[idx].tolist(),
                'detailed_state': str(fused[idx]),
            }

        if result['unknown_samples']:
            result['first_unknown'] = sample_record(int(np.flatnonzero(non_cleared_unknown_mask)[0]))
        if result['surface_samples']:
            idx = int(np.flatnonzero(ext_surface_mask)[0])
            corroborating = [view for view, hits in enumerate(surface_by_view) if hits[idx]]
            returns = []
            for view_idx in corroborating:
                measured = classify_space(
                    volume[idx:idx + 1],
                    *views[view_idx],
                    self_model=buffers[view_idx],
                    include_surface_returns=True,
                    pixel_center_offset=pixel_center_offset,
                    z_min_m=z_min_m,
                    z_max_m=z_max_m,
                )
                point = measured.get('surface_returns', {}).get(0)
                if point is not None:
                    returns.append({'view_index': view_idx, 'point_base_m': point})
            result['first_surface'] = {**sample_record(idx), 'view_indices': corroborating, 'returns': returns}
        if diagnose_rest_pads and len(bad):
            result['rest_pad_diagnostic'] = _diagnose_rest_pads(
                volume,
                states,
                views,
                surface_by_view,
                sampled_joint_poses[0],
                sample_record,
                pixel_center_offset=pixel_center_offset,
                z_min_m=z_min_m,
                z_max_m=z_max_m,
            )
        return result
    except (ValueError, KeyError, TypeError, IndexError, OverflowError, np.linalg.LinAlgError):
        return result


def inspect_arm_path(
    path,
    depth,
    k,
    optical_to_base,
    *,
    clamps=None,
    additional_views=(),
    diagnose_rest_pads=False,
    self_occlusion_joints=None,
    resting_interior_gate=None,
    z_min_m=.25,
    z_max_m=8.,
    pixel_center_offset=.5,
):
    """Inspect full arm chain (analytical self-collision + forearm/hand/finger RGB-D clearance)."""
    return inspect_pad_path(
        path,
        depth,
        k,
        optical_to_base,
        clamps=clamps,
        additional_views=additional_views,
        diagnose_rest_pads=diagnose_rest_pads,
        self_occlusion_joints=self_occlusion_joints,
        resting_interior_gate=resting_interior_gate,
        check_arm_links=True,
        z_min_m=z_min_m,
        z_max_m=z_max_m,
        pixel_center_offset=pixel_center_offset,
    )


def _stage_summary(inspection: Mapping[str, object], *, preparation_order: str | None = None) -> dict[str, object]:
    summary: dict[str, object] = {
        'status': inspection.get('status'),
        'free_samples': int(inspection.get('free_samples', 0)),
        'surface_samples': int(inspection.get('surface_samples', 0)),
        'unknown_samples': int(inspection.get('unknown_samples', 0)),
        'sampled_poses': int(inspection.get('sampled_poses', 0)),
    }
    if preparation_order is not None:
        summary['preparation_order'] = preparation_order
    for key in ('reason', 'first_uncleared_waypoint', 'classification', 'self_collision', 'resting_interior_gate'):
        if key in inspection:
            summary[key] = inspection[key]
    return summary


def plan_observed_grip(
    rest,
    centre,
    surface_points,
    views,
    *,
    diagnose=False,
    self_occlusion_mask=False,
    resting_interior_gate=None,
    try_lift_before_open=False,
    check_arm_links=False,
    z_min_m=.25,
    z_max_m=8.,
    pixel_center_offset=.5,
):
    """Find a measured contact site and observed finger trajectory for the study arm."""
    from nara_arm_geometry import grip_position, observed_grip_paths, staged_grip_approach, vertical_approach

    centre = np.asarray(centre, dtype=float)
    nominal_jaws = {'occupant_front_clamp': -.01, 'occupant_back_clamp': .02}
    staged_jaws = {**nominal_jaws, 'occupant_front_clamp': -.018}
    candidates = []
    first_blocked_preparation = None

    extra_inspect_kwargs: dict[str, object] = {}
    if self_occlusion_mask:
        extra_inspect_kwargs['self_occlusion_joints'] = rest
    if resting_interior_gate is not None:
        extra_inspect_kwargs['resting_interior_gate'] = resting_interior_gate
    if check_arm_links:
        extra_inspect_kwargs['check_arm_links'] = True
    if z_min_m != .25:
        extra_inspect_kwargs['z_min_m'] = z_min_m
    if z_max_m != 8.:
        extra_inspect_kwargs['z_max_m'] = z_max_m
    if pixel_center_offset != .5:
        extra_inspect_kwargs['pixel_center_offset'] = pixel_center_offset

    prep_orders = (('lift_before_open', True), ('open_before_lift', False)) if try_lift_before_open else (('open_before_lift', False),)

    for site, _, preparation in observed_grip_paths(centre, surface_points):
        target_inspection = inspect_grip_target(site, views)
        record = {'point': site.tolist(), 'surface': target_inspection['status']}
        candidates.append(record)
        if target_inspection['status'] != 'nearby_surface':
            continue
        if not np.array_equal(site, centre) and not any(
            classify_space([site], *view, margin_m=.008)['states'] == ['surface'] for view in views
        ):
            record['surface'] = 'site_not_confirmed'
            continue
        nominal = grip_trajectory(rest, nominal_jaws, preparation, [])
        start = grip_position(nominal[-1])
        approaches = [(vertical_approach(site, start_grip=start), nominal_jaws)]
        approaches.extend(
            (
                staged_grip_approach(site, start_grip=start, setback_m=.04, sidestep_m=side, rise_m=.10),
                staged_jaws,
            )
            for side in (.08, -.08)
        )
        record['clearance'] = 'no_joined_path'
        prepared_checks = {}
        for approach, open_jaws in approaches:
            if approach is None:
                continue
            jaw_key = open_jaws['occupant_front_clamp']
            chosen_prepared = None
            chosen_checked_prep = None
            chosen_order = 'open_before_lift'
            for order_name, open_after_lift in prep_orders:
                cache_key = (jaw_key, order_name)
                if cache_key not in prepared_checks:
                    if not open_after_lift and open_jaws is nominal_jaws:
                        prepared_seq = nominal
                    else:
                        prepared_seq = grip_trajectory(
                            rest, open_jaws, preparation, [], open_after_lift=open_after_lift
                        )
                    prepared_checks[cache_key] = (
                        prepared_seq,
                        inspect_pad_path(prepared_seq, *views[0], additional_views=views[1:], **extra_inspect_kwargs),
                    )
                cand_seq, cand_check = prepared_checks[cache_key]
                chosen_prepared, chosen_checked_prep, chosen_order = cand_seq, cand_check, order_name
                if cand_check['status'] == 'observed_free':
                    break

            prepared = chosen_prepared
            checked_preparation = chosen_checked_prep
            assert prepared is not None and checked_preparation is not None

            if checked_preparation['status'] != 'observed_free':
                inspection = checked_preparation
                stage = 'preparation'
                if first_blocked_preparation is None:
                    first_blocked_preparation = prepared, record
            else:
                # Both checks include the measured joint reference at the
                # join. This covers the interpolated segment to the first
                # approach point without repeating the lift in each budget.
                final = [prepared[-1], *({**joints, **open_jaws} for joints in approach)]
                inspection = inspect_pad_path(final, *views[0], additional_views=views[1:], **extra_inspect_kwargs)
                stage = 'approach'
                if inspection['status'] == 'observed_free':
                    record.update(
                        clearance='observed_free',
                        stage=stage,
                        preparation_order=chosen_order,
                        stage_metrics={
                            'preparation': _stage_summary(checked_preparation, preparation_order=chosen_order),
                            'approach': _stage_summary(inspection),
                        },
                    )
                    result = {
                        **inspection,
                        'checked_segments': {
                            'preparation': checked_preparation,
                            'approach': inspection,
                        },
                    }
                    return {
                        'trajectory': [*prepared, *final[1:]],
                        'preparation': preparation,
                        'preparation_order': chosen_order,
                        'approach': approach,
                        'target': site,
                        'open_jaws': open_jaws,
                        'inspection': result,
                        'target_inspection': target_inspection,
                    }, candidates

            attempt = {
                'front_clamp_m': jaw_key,
                'stage': stage,
                'status': inspection['status'],
                'preparation_order': chosen_order,
                'stage_metrics': {
                    'preparation': _stage_summary(checked_preparation, preparation_order=chosen_order),
                    'approach': _stage_summary(inspection) if stage == 'approach' else None,
                },
            }
            for key in ('reason', 'first_uncleared_waypoint', 'first_surface', 'first_unknown', 'classification', 'self_collision'):
                if key in inspection:
                    attempt[key] = inspection[key]
            record.setdefault('attempts', []).append(attempt)
            if record['clearance'] != 'near_observed_surface':
                record.update(clearance=attempt['status'], stage=stage)
                record['stage_metrics'] = attempt['stage_metrics']
    if diagnose and first_blocked_preparation is not None:
        path, record = first_blocked_preparation
        diagnostic = inspect_pad_path(
            path,
            *views[0],
            additional_views=views[1:],
            diagnose_rest_pads=True,
            **extra_inspect_kwargs,
        )
        if 'rest_pad_diagnostic' in diagnostic:
            record['rest_pad_diagnostic'] = diagnostic['rest_pad_diagnostic']
    return None, candidates
