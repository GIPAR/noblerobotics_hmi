"""Measure contiguous support for a doorway volume using registered depth.

This is geometric evidence about the sampled rays. Transparent surfaces may
remain invisible to the camera. Door state and permission to drive require a
separate source. Occupancy of the full planned footprint is checked by Nav2.
"""
import math

import numpy as np

MIN_APERTURE_DETECTION_WIDTH_M = .55
MIN_WHEELCHAIR_CROSSING_WIDTH_M = .80


def portal_view_geometry(
    portal,
    optical_to_map,
    k=None,
    *,
    slab_depth_m=.60,
    jamb_depth_m=.25,
    max_frontal_incidence_deg=35.,
    max_frontal_range_m=3.5,
):
    """Compute camera-to-doorway viewing geometry from calibrated TF and intrinsics.

    Pure physical geometry (zero simulator assumptions): quantifies incidence
    angle, distance, projective slab self-occlusion bound, and whether the
    current viewpoint is frontal and close enough for reliable aperture /
    transparent-glass inspection.
    """
    try:
        x, y, yaw = (float(portal[key]) for key in ('x', 'y', 'yaw'))
        raw_width = portal.get('width_m', portal.get('frame_span_m'))
        if raw_width is None:
            return None
        width = float(raw_width)
        transform = np.asarray(optical_to_map, dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not all(math.isfinite(v) for v in (x, y, yaw, width, slab_depth_m, jamb_depth_m))
                or width <= 0. or slab_depth_m < 0. or jamb_depth_m < 0.):
            return None
        centre = np.array([x, y], dtype=float)
        normal = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
        tangent = np.array([-normal[1], normal[0]], dtype=float)
        delta = centre - transform[:2, 3]
        standoff_m = abs(float(delta @ normal))
        lateral_offset_m = abs(float(delta @ tangent))
        range_m = float(math.hypot(standoff_m, lateral_offset_m))
        incidence_deg = float(math.degrees(math.atan2(lateral_offset_m, max(1e-6, standoff_m))))
        clamped_inc = math.radians(min(incidence_deg, 85.))
        max_observable_width_m = max(
            0.,
            width
            - jamb_depth_m * math.tan(clamped_inc)
            - (slab_depth_m / max(1e-6, standoff_m)) * max(0., lateral_offset_m - width * .5),
        )
        projected_width_px = None
        if k is not None:
            k_arr = np.asarray(k, dtype=float)
            if k_arr.shape == (3, 3) and np.isfinite(k_arr).all() and k_arr[0, 0] > 0.:
                projected_width_px = float(
                    k_arr[0, 0] * (width * math.cos(math.radians(incidence_deg)) / max(.25, range_m))
                )
        frontal_suitable = bool(
            incidence_deg <= max_frontal_incidence_deg
            and range_m <= max_frontal_range_m
            and standoff_m >= .40
            and max_observable_width_m >= min(width * .60, .80)
        )
        return {
            'standoff_m': standoff_m,
            'lateral_offset_m': lateral_offset_m,
            'range_m': range_m,
            'incidence_deg': incidence_deg,
            'max_observable_width_m': max_observable_width_m,
            'projected_width_px': projected_width_px,
            'frontal_suitable': frontal_suitable,
            'view_regime': 'frontal_close' if frontal_suitable else 'oblique_or_far',
            'needs_frontal_inspection': not frontal_suitable,
        }
    except (KeyError, OverflowError, TypeError, ValueError):
        return None


def _classify_aperture_samples(
    points,
    depth,
    k,
    optical_to_map,
    *,
    margin_m=.025,
    max_sample_range_m=8.,
    max_return_m=30.,
    min_finite_neighbors=9,
):
    """Classify doorway volume samples separating sample range from background return range.

    Finite background returns beyond 8 m (deep rooms/corridors) legitimately prove
    a doorway slab is clear in front of them, while NaN, inf, out-of-FOV, and
    occluded samples remain conservatively classified as 'unknown'.
    """
    try:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
    except (ValueError, TypeError):
        return None
    n = len(pts)
    states = np.full(n, 'unknown', dtype='<U7')
    reasons = np.full(n, 'depth_missing', dtype='<U14')
    nearest_out = np.full(n, np.nan, dtype=float)
    distance_out = np.full(n, np.nan, dtype=float)
    try:
        depth_arr = np.asarray(depth, dtype=float)
        k_arr = np.asarray(k, dtype=float)
        matrix = np.asarray(optical_to_map, dtype=float)
        if depth_arr.ndim != 2 or k_arr.shape != (3, 3) or matrix.shape != (4, 4):
            return None
        if (not .005 <= margin_m <= .10
                or not np.isfinite([margin_m, max_sample_range_m, max_return_m, *k_arr.ravel(), *matrix.ravel()]).all()):
            return None
        if max_sample_range_m <= .25 or max_return_m < max_sample_range_m:
            return None
        if not (isinstance(min_finite_neighbors, int) and 1 <= min_finite_neighbors <= 9):
            return None
        if min(k_arr[0, 0], k_arr[1, 1]) <= 0. or not np.allclose(k_arr[2], [0., 0., 1.]):
            return None
        if (not np.allclose(matrix[3], [0., 0., 0., 1.])
                or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-5)):
            return None
        inverse = np.linalg.inv(matrix)
        camera = np.column_stack((pts, np.ones(n))) @ inverse.T
        finite_cam = np.isfinite(camera).all(axis=1)
        in_sample_range = finite_cam & (camera[:, 2] >= .25) & (camera[:, 2] <= max_sample_range_m)
        distance_out[in_sample_range] = camera[in_sample_range, 2]
        reasons[~in_sample_range] = 'range_exceeded'

        uv = np.zeros((n, 2), dtype=float)
        pixels = camera[:, :3] @ k_arr.T
        uv[in_sample_range] = pixels[in_sample_range, :2] / pixels[in_sample_range, 2, None]
        h, w = depth_arr.shape
        in_fov = in_sample_range & (uv[:, 0] >= 1.) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 1.) & (uv[:, 1] < h - 1)
        reasons[in_sample_range & ~in_fov] = 'fov_clipped'

        indices = np.flatnonzero(in_fov)
        if not len(indices):
            return {'states': states, 'reasons': reasons, 'nearest': nearest_out, 'distance': distance_out}
        ij = np.floor(uv[indices]).astype(int)
        offsets = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        samples = np.stack([depth_arr[ij[:, 1] + dy, ij[:, 0] + dx] for dx, dy in offsets], axis=1)

        finite_pos = np.isfinite(samples) & (samples >= .25)
        within_return = finite_pos & (samples <= max_return_m)
        has_exceeded = finite_pos & (samples > max_return_m)

        observed = np.sum(within_return, axis=1) >= min_finite_neighbors
        # If any finite neighbor is beyond max_return_m and caused failure, tag range_exceeded.
        exceeded_only = (~observed) & np.any(has_exceeded, axis=1) & (np.sum(finite_pos, axis=1) >= min_finite_neighbors)
        reasons[indices[exceeded_only]] = 'range_exceeded'

        nearest = np.where(within_return, samples, np.inf).min(axis=1)
        distance = camera[indices, 2]
        nearest_out[indices[observed]] = nearest[observed]
        is_free = observed & (distance < nearest - margin_m)
        is_surface = observed & (np.abs(distance - nearest) <= margin_m)
        is_occluded = observed & (distance > nearest + margin_m)

        states[indices[is_free]] = 'free'
        reasons[indices[is_free]] = 'free'
        states[indices[is_surface]] = 'surface'
        reasons[indices[is_surface]] = 'surface'
        reasons[indices[is_occluded]] = 'occluded'
        return {'states': states, 'reasons': reasons, 'nearest': nearest_out, 'distance': distance_out}
    except (ValueError, TypeError, IndexError, np.linalg.LinAlgError):
        return None


def _resolve_floor_z(portal, transform, floor_z=None):
    """Anchor aperture heights to observed jamb base on ramps/varied camera heights.

    Refuses to raise floor_z from an FOV-clipped jamb bottom that does not span
    a plausible doorway height below the camera optical centre.
    """
    if floor_z is not None:
        value = float(floor_z)
        if not math.isfinite(value):
            raise ValueError('Non-finite floor_z')
        return value
    if portal.get('floor_z') is not None:
        value = float(portal['floor_z'])
        if math.isfinite(value):
            return value
    outline = portal.get('frame_outline_3d')
    if outline is not None:
        arr = np.asarray(outline, dtype=float)
        if arr.shape == (4, 3) and np.isfinite(arr).all():
            min_z = float(arr[:, 2].min())
            max_z = float(arr[:, 2].max())
            cam_z = float(transform[2, 3])
            if max_z - min_z >= 1.40 and min_z <= cam_z - .55:
                return min_z
    return 0.


def _resolve_heights(portal, base_z, heights=None):
    if heights is not None:
        arr = np.asarray(heights, dtype=float).ravel()
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError('Invalid heights array')
        return arr
    low_z = base_z + .24
    high_z = base_z + 1.60
    outline = portal.get('frame_outline_3d')
    if outline is not None:
        arr = np.asarray(outline, dtype=float)
        if arr.shape == (4, 3) and np.isfinite(arr).all():
            max_z = float(arr[:, 2].max())
            if max_z - base_z >= 1.40:
                high_z = min(high_z, max_z - .12)
    high_z = max(high_z, low_z + .60)
    return np.arange(low_z, high_z + .01, .08)


def inspect_aperture(
    portal,
    depth,
    k,
    optical_to_map,
    *,
    layers=(0., .20, .40, .60),
    heights=None,
    margin_m=.025,
    width_range=(MIN_APERTURE_DETECTION_WIDTH_M, 3.2),
    max_sample_range_m=8.,
    max_return_m=30.,
    min_finite_neighbors=9,
    floor_z=None,
):
    """Return intervals along the frame tangent with depth beyond the slab."""
    try:
        x, y, yaw, width = (float(portal[key]) for key in ('x', 'y', 'yaw', 'width_m'))
        transform = np.asarray(optical_to_map, dtype=float)
        min_w, max_w = map(float, width_range)
        layer_arr = np.asarray(layers, dtype=float).ravel()
        if (transform.shape != (4, 4) or not min_w <= width <= max_w
                or not np.isfinite([x, y, yaw, min_w, max_w]).all()
                or layer_arr.size == 0 or not np.isfinite(layer_arr).all()):
            return None
        centre = np.array([x, y])
        normal = np.array([math.cos(yaw), math.sin(yaw)])
        tangent = np.array([-normal[1], normal[0]])
        side = (centre - transform[:2, 3]) @ normal
        if not np.isfinite(side) or abs(side) < .15:
            return None
        through = math.copysign(1., side) * normal
        base_z = _resolve_floor_z(portal, transform, floor_z=floor_z)
        height_arr = _resolve_heights(portal, base_z, heights=heights)
        # Sample beyond the depth of a recessed leaf, plus a margin. Starting
        # from the frame does not clear material behind its front surface.
        offsets = np.linspace(-width / 2, width / 2, math.ceil(width / .025) + 1)
        lateral, longitudinal, z = np.meshgrid(offsets, layer_arr, height_arr, indexing='ij')
        xy = centre + lateral[..., None] * tangent + longitudinal[..., None] * through
        samples = np.concatenate([xy, z[..., None]], axis=-1).reshape(-1, 3)
        classified = _classify_aperture_samples(
            samples,
            depth,
            k,
            transform,
            margin_m=margin_m,
            max_sample_range_m=max_sample_range_m,
            max_return_m=max_return_m,
            min_finite_neighbors=min_finite_neighbors,
        )
        if classified is None:
            return None
        states = classified['states'].reshape(lateral.shape)
        reasons = classified['reasons'].reshape(lateral.shape)
        nearest = classified['nearest'].reshape(lateral.shape)
        distance = classified['distance'].reshape(lateral.shape)
        view = portal_view_geometry(
            portal, transform, k, slab_depth_m=float(np.max(np.abs(layer_arr)))
        )
        if view is None:
            return None
    except (KeyError, OverflowError, TypeError, ValueError):
        return None

    supported = np.all(states == 'free', axis=(1, 2))
    edges = np.flatnonzero(np.diff(np.r_[False, supported, False])).reshape(-1, 2)
    # The interval is delimited by the *observed* endpoints. Never expand it
    # to the half-cell before or after the last observed ray.
    spans = [(float(offsets[start]), float(offsets[end - 1])) for start, end in edges if end - start >= 2]
    widest = max((end - start for start, end in spans), default=0.)

    # Summarize primary veto reason per column for diagnostics.
    col_reasons = {'free': 0, 'surface': 0, 'occluded': 0, 'fov_clipped': 0, 'depth_missing': 0, 'range_exceeded': 0}
    priority = ('surface', 'occluded', 'fov_clipped', 'depth_missing', 'range_exceeded')
    for idx in range(len(offsets)):
        if supported[idx]:
            col_reasons['free'] += 1
        else:
            col_r = reasons[idx]
            chosen = next((name for name in priority if np.any(col_r == name)), 'depth_missing')
            col_reasons[chosen] += 1

    # Distinguish physical blocking surfaces inside the doorway slab (including
    # recessed leaves between sampled depth layers) from oblique near-wall
    # self-occlusion and outer jamb-grazing columns.
    dist_finite = np.isfinite(distance)
    d_front = np.where(dist_finite, distance, np.inf).min(axis=1, keepdims=True)
    d_back = np.where(dist_finite, distance, -np.inf).max(axis=1, keepdims=True)
    slab_bounds_ok = np.isfinite(d_front) & np.isfinite(d_back) & (d_back >= d_front)
    in_slab_surface = (
        (states == 'surface')
        | (
            (reasons == 'occluded')
            & np.isfinite(nearest)
            & slab_bounds_ok
            & (nearest >= d_front - max(.08, margin_m))
            & (nearest <= d_back + margin_m)
        )
    )
    interior_col = np.abs(offsets) <= max(0., width * .5 - .06)
    if not np.any(interior_col):
        interior_col = np.ones(len(offsets), dtype=bool)
    frontal_suitable = bool(view['frontal_suitable'])
    col_in_slab = np.any(in_slab_surface, axis=(1, 2))
    col_occluded = np.any(reasons == 'occluded', axis=(1, 2))
    col_blocked = interior_col & (col_in_slab | (frontal_suitable & col_occluded))

    interior_count = max(1, int(np.count_nonzero(interior_col)))
    clear_ratio = round(float(np.count_nonzero(supported & interior_col)) / interior_count, 4)
    blocking_ratio = round(float(np.count_nonzero(col_blocked)) / interior_count, 4)

    required_clear_span = min(width * .75, 1.03)
    if frontal_suitable:
        if blocking_ratio >= .12 or (blocking_ratio > 0. and widest < required_clear_span):
            aperture_status = 'blocked_surface'
        elif clear_ratio >= .75 and widest >= required_clear_span and blocking_ratio == 0.:
            aperture_status = 'open_rgbd_clear'
        else:
            aperture_status = 'insufficient_depth'
    else:
        aperture_status = 'blocked_surface' if blocking_ratio >= .20 else 'oblique_or_far'

    return {
        'width_m': widest,
        'intervals_m': spans,
        'surface_columns': int(np.count_nonzero(np.any(states == 'surface', axis=(1, 2)))),
        'unknown_columns': int(np.count_nonzero(np.any(states == 'unknown', axis=(1, 2)))),
        'sampled_columns': len(offsets),
        'floor_z_m': round(float(base_z), 4),
        'column_reasons': col_reasons,
        'clear_ratio': clear_ratio,
        'blocking_ratio': blocking_ratio,
        'incidence_deg': round(view['incidence_deg'], 2),
        'range_m': round(view['range_m'], 3),
        'standoff_m': round(view['standoff_m'], 3),
        'lateral_offset_m': round(view['lateral_offset_m'], 3),
        'max_observable_width_m': round(view['max_observable_width_m'], 3),
        'frontal_suitable': frontal_suitable,
        'aperture_status': aperture_status,
        'narrow_for_wheelchair': widest < MIN_WHEELCHAIR_CROSSING_WIDTH_M - 1e-6,
        'wheelchair_passable_width': widest >= MIN_WHEELCHAIR_CROSSING_WIDTH_M - 1e-6,
    }
