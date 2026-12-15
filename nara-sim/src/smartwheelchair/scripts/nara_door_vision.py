"""Camera door proposals with metric RGB-D validation.

Uses RGB/registered depth, never world coordinates or object names from Gazebo.
The optional calibrated_sim HSV profile is a scenario test adapter. The default
edge profile is colour-independent and pairs with depth-discontinuity jamb checks.
"""
import cv2
import math
import os
from pathlib import Path
import numpy as np
from nara_place_geometry import (
    MIN_VISUAL_DOOR_WIDTH_M,
    MIN_WHEELCHAIR_DOOR_WIDTH_M,
    _floor_referenced_camera,
    partial_outer_frame,
    portal_frame_outline,
    visual_door_geometry,
)
from nara_aperture import portal_view_geometry
from nara_closed_doors import surface_support
from nara_mapping import project_pixels

MAX_JAMB_DEPTH_M = 8.5
MAX_DOOR_HEADER_Z_M = 2.45
MAX_EDGE_DOOR_WIDTH_M = 2.60


def _attach_view_geometry(entry, transform, k=None, *, geometry=None):
    """Attach calibrated camera-to-doorway viewing geometry without altering state."""
    view = portal_view_geometry(geometry if geometry is not None else entry, transform, k)
    if view is not None:
        entry.update(
            incidence_deg=round(view['incidence_deg'], 2),
            range_m=round(view['range_m'], 3),
            view_regime=view['view_regime'],
            needs_frontal_inspection=view['needs_frontal_inspection'],
        )
    return entry


def _header_lines(mask, thin_edges=None):
    # Filled colour masks and thin edge strokes have different Hough maxima.
    # Search dilated interiors, boundaries, AND pre-dilation thin edges
    # (including a vertical-suppressed copy so dense jambs/glass rails cannot
    # greedily erase an oblique lintel before Hough extracts it).
    h, w = mask.shape
    min_len = max(10, int(w * .018))
    max_gap = max(3, w // 64)
    found = []
    sources = [(mask, 20), (cv2.Canny(mask, 40, 120), 20)]
    if thin_edges is not None:
        sources.append((thin_edges, 14))
        v_len = max(15, h // 24) | 1
        v_strokes = cv2.morphologyEx(thin_edges, cv2.MORPH_OPEN, np.ones((v_len, 1), np.uint8))
        non_vertical = cv2.bitwise_and(thin_edges, cv2.bitwise_not(v_strokes))
        if np.any(non_vertical):
            sources.append((non_vertical, 14))
    for image, thresh in sources:
        lines = cv2.HoughLinesP(
            image, 1, np.pi / 360, threshold=thresh,
            minLineLength=min_len, maxLineGap=max_gap,
        )
        if lines is not None:
            found.extend(lines)
    return found


def _sheared_line_kernel(length, slope):
    """Build a 1-pixel-thick line kernel tilted by du/dv = slope."""
    if abs(slope) < 1e-6:
        return np.ones((length, 1), np.uint8)
    half = length // 2
    ys = np.arange(length) - half
    xs = np.rint(ys * slope).astype(int)
    xs -= xs.min()
    kernel = np.zeros((length, int(xs.max()) + 1), np.uint8)
    kernel[np.arange(length), xs] = 1
    return kernel


def _is_flat_solid_panel(rgb, mask, left, right):
    """Reject a uniformly coloured 4-sided solid rectangle with no interior structure."""
    h, w = mask.shape
    x, y, bw, bh = left
    rx, ry, rw, rh = right
    x0, x1 = max(0, x + bw), min(w, rx)
    y0, y1 = max(0, max(y, ry)), min(h, min(y + bh, ry + rh))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    y_bot = min(h - 1, y1)
    bot_band = mask[max(0, y_bot - 2):min(h, y_bot + 3), x0:x1]
    if bot_band.size == 0 or float(np.mean(np.any(bot_band > 0, axis=0))) < 0.85:
        return False
    pad_x = max(2, min(4, (x1 - x0) // 8))
    pad_y = max(2, min(4, (y1 - y0) // 8))
    inner_rgb = rgb[y0 + pad_y:max(y0 + pad_y + 1, y1 - pad_y),
                    x0 + pad_x:max(x0 + pad_x + 1, x1 - pad_x)]
    if inner_rgb.size == 0:
        return False
    channel_std = float(np.max(np.std(inner_rgb.astype(np.float32), axis=(0, 1))))
    if channel_std >= 3.0:
        return False
    inner_edges = mask[y0 + pad_y + 2:max(y0 + pad_y + 3, y1 - pad_y - 2),
                       x0 + pad_x + 2:max(x0 + pad_x + 3, x1 - pad_x - 2)]
    edge_frac = float(np.mean(inner_edges > 0)) if inner_edges.size else 0.0
    return edge_frac < 0.01


def _fit_jamb_line(rows, cols, max_slope=.35):
    """Robust Theil-Sen 2D line fit u(v) = slope * v + intercept for tilted jambs."""
    v = np.asarray(rows, dtype=float)
    u = np.asarray(cols, dtype=float)
    slopes = []
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            dv = v[j] - v[i]
            if abs(dv) >= 1.:
                slopes.append((u[j] - u[i]) / dv)
    slope = float(np.clip(np.median(slopes), -max_slope, max_slope)) if slopes else 0.
    intercept = float(np.median(u - slope * v))
    return slope, intercept


def _find_row_depth_steps(row, valid, sign, *, lo=1, hi=None, max_gap=4, max_ramp=4, max_depth=MAX_JAMB_DEPTH_M):
    """Find foreground-to-background depth jumps along one scanline, bridging NaN gaps.

    Uses projective inverse-depth (1/Z) linearity so smooth planar walls at any
    oblique angle (0-85 deg) and range up to ``max_depth`` produce zero false
    steps, while genuine doorway jamb discontinuities, stereo NaN occlusion
    shadows, and bounded disparity ramps are cleanly detected.

    sign == +1: left jamb (foreground on left, background on right).
    sign == -1: right jamb (background on left, foreground on right).
    Returns list of (near_idx, boundary_u, gap_steps) tuples.
    """
    w = len(row)
    if hi is None:
        hi = w - 1
    results = []
    if sign == 1:
        start = max(0, lo - 1)
        end = min(w - 1, hi)
        if start >= end:
            return results
        with np.errstate(invalid='ignore', divide='ignore'):
            inv = np.where(valid, 1.0 / row, np.nan)
            sl = slice(start, end)
            nxt = slice(start + 1, end + 1)
            cand_mask = valid[sl] & (row[sl] < max_depth) & (~valid[nxt] | ((row[nxt] - row[sl]) > .05))
        candidates = np.flatnonzero(cand_mask) + start
    else:
        start = max(1, lo)
        end = min(w, hi + 1)
        if start >= end:
            return results
        with np.errstate(invalid='ignore', divide='ignore'):
            inv = np.where(valid, 1.0 / row, np.nan)
            sl = slice(start, end)
            prv = slice(start - 1, end - 1)
            cand_mask = valid[sl] & (row[sl] < max_depth) & (~valid[prv] | ((row[prv] - row[sl]) > .05))
        candidates = np.flatnonzero(cand_mask) + start

    row_vals = row.tolist()
    valid_vals = valid.tolist()
    inv_vals = inv.tolist()
    for near in candidates.tolist():
        fg_d = float(row_vals[near])
        fg_inv = float(inv_vals[near])
        # Reject flying pixels already falling away from a nearer foreground jamb.
        prev_u = near - sign
        if 0 <= prev_u < w and valid_vals[prev_u] and fg_d - float(row_vals[prev_u]) > max(.15, .03 * fg_d):
            continue
        # Estimate local receding foreground 1/Z slope over up to 3 continuous
        # pixels behind `near`. On any planar oblique wall, 1/Z(u) is strictly
        # affine with constant slope.
        diffs = []
        for back in range(3):
            u_cur = near - sign * back
            u_prv = near - sign * (back + 1)
            if not (0 <= u_prv < w and valid_vals[u_cur] and valid_vals[u_prv]):
                break
            d_cur, d_prv = float(row_vals[u_cur]), float(row_vals[u_prv])
            if abs(d_cur - d_prv) > max(.20, .035 * min(d_cur, d_prv)):
                break
            diffs.append(float(inv_vals[u_cur]) - float(inv_vals[u_prv]))
        n_diffs = len(diffs)
        if n_diffs == 0:
            slope_inv = 0.0
        elif n_diffs == 1:
            slope_inv = min(0.0, diffs[0])
        elif n_diffs == 2:
            slope_inv = min(0.0, 0.5 * (diffs[0] + diffs[1]))
        else:
            a, b, c = diffs[0], diffs[1], diffs[2]
            if a > b:
                a, b = b, a
            if b > c:
                b = c
            if a > b:
                b = a
            slope_inv = min(0.0, b)

        min_jump = max(.25, .04 * fg_d)
        min_inv_drop = min_jump / (fg_d * (fg_d + min_jump))
        flat_inv_tol = .05 / (fg_d * (fg_d + .05))
        finite_ramp = 0
        prev_d = fg_d
        for step in range(1, max_gap + 2):
            u_far = near + sign * step
            if not (0 <= u_far < w):
                break
            if not valid_vals[u_far]:
                # Stereo occlusion shadow pixel: bridge up to max_gap NaNs.
                if step > max_gap:
                    break
                continue
            d_far = float(row_vals[u_far])
            jump = d_far - fg_d
            inv_drop = fg_inv - float(inv_vals[u_far])
            expected_drop = step * (-slope_inv)
            if inv_drop <= max(expected_drop * 1.45, flat_inv_tol):
                # Still on the smooth planar foreground surface; defer to later pixel.
                break
            if jump >= min_jump and inv_drop >= max(expected_drop * 2.2, expected_drop + .75 * min_inv_drop):
                if finite_ramp > max_ramp:
                    break
                results.append((near, near + 1 if sign == 1 else near, step))
                break
            if d_far < prev_d - .05:
                break
            finite_ramp += 1
            if finite_ramp > max_ramp:
                break
            prev_d = d_far
    return results


def _gravity_jamb_slope(u, v, k, transform):
    """Exact projected image slope du/dv of a vertical 3D jamb from calibrated TF."""
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    d_cam = -np.asarray(transform[2, :3], dtype=float)
    x_n = (float(u) - cx) / fx
    y_n = (float(v) - cy) / fy
    denom = float(d_cam[1] - y_n * d_cam[2])
    if not math.isfinite(denom) or abs(denom) < .2:
        return None
    slope = (fx / fy) * float(d_cam[0] - x_n * d_cam[2]) / denom
    return float(slope) if math.isfinite(slope) else None


def _largest_contiguous_run(pts, max_row_gap):
    """Keep the largest vertically contiguous chain of depth-step detections."""
    if len(pts) <= 1:
        return pts
    order = np.argsort(pts[:, 1])
    ordered = pts[order]
    best_start, best_end = 0, 1
    run_start = 0
    for idx in range(1, len(ordered)):
        if ordered[idx, 1] - ordered[idx - 1, 1] > max_row_gap:
            if idx - run_start > best_end - best_start:
                best_start, best_end = run_start, idx
            run_start = idx
    if len(ordered) - run_start > best_end - best_start:
        best_start, best_end = run_start, len(ordered)
    return ordered[best_start:best_end]


def _verify_depth_header_or_flank_walls(depth, k, transform, lc, rc, width_m):
    """Require 3D lintel/header continuity or coplanar flanking walls.

    Eliminates cross-corridor bogus pairs (left wall paired with right wall)
    and pairs of freestanding boxes/pillars without an architectural header.
    """
    h, w = depth.shape
    p_l = lc['p3d_mid'][:2]
    p_r = rc['p3d_mid'][:2]
    tangent = (p_r - p_l) / width_m
    normal = np.array([tangent[1], -tangent[0]], dtype=float)

    v_lt, v_rt = lc['v_min'], rc['v_min']
    u_lt = float(np.clip(lc['slope'] * v_lt + lc['intercept'], 0., w - 1.))
    u_rt = float(np.clip(rc['slope'] * v_rt + rc['intercept'], 0., w - 1.))

    # Unclipped doorway top: verify a vertical physical header/lintel band in
    # the doorway plane (rejecting horizontal ceilings and empty corridor air).
    if min(v_lt, v_rt) > .05 * h:
        u_lo = u_lt + .12 * (u_rt - u_lt)
        u_hi = u_rt - .12 * (u_rt - u_lt)
        if u_hi <= u_lo:
            u_lo, u_hi = u_lt, u_rt
        sample_us = np.unique(np.rint(np.linspace(u_lo, u_hi, 9)).astype(int))
        sample_us = sample_us[(sample_us >= 0) & (sample_us < w)]
        band_h = max(8, min(20, int(h * .05)))
        z_lo = min(lc['z_max'], rc['z_max']) - .25
        z_hi = max(lc['z_max'], rc['z_max']) + .65
        if _floor_referenced_camera(transform):
            z_hi = min(z_hi, MAX_DOOR_HEADER_Z_M)
        du_span = max(1., u_rt - u_lt)
        supported = 0
        header_zs = []
        for u_col in sample_us:
            frac = float(np.clip((u_col - u_lt) / du_span, 0., 1.))
            v_line = v_lt + frac * (v_rt - v_lt)
            v0 = max(0, int(round(v_line)) - band_h)
            v1 = max(v0, int(round(v_line)) - 1)
            if v1 <= v0:
                continue
            col_d = depth[v0:v1, u_col]
            ok = np.isfinite(col_d) & (col_d > .25) & (col_d < MAX_JAMB_DEPTH_M)
            if int(np.count_nonzero(ok)) < 3:
                continue
            vs = np.arange(v0, v1, dtype=float)[ok]
            us = np.full_like(vs, float(u_col))
            pts = project_pixels(us, vs, col_d[ok].astype(float), k, transform)
            plane_d = np.abs((pts[:, :2] - p_l) @ normal)
            on_header = (plane_d <= .25) & (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
            if int(np.count_nonzero(on_header)) >= max(3, math.ceil(.50 * len(pts))):
                supported += 1
                header_zs.extend(pts[on_header, 2].tolist())
        if (len(sample_us) >= 3
                and supported >= max(3, math.ceil(.55 * len(sample_us)))
                and len(header_zs) >= 6
                and float(np.ptp(header_zs)) >= .05):
            return True

    # Top-clipped close doorway: require coplanar flanking walls outside BOTH jambs.
    if min(v_lt, v_rt) <= .10 * h:
        flank_px = max(6, int(w * .025))
        for col, outward in ((lc, -1), (rc, 1)):
            v_span = col['v_max'] - col['v_min']
            sample_vs = np.unique(np.rint(np.linspace(
                col['v_min'] + .20 * v_span, col['v_max'] - .20 * v_span, 8
            )).astype(int))
            us_list, vs_list, ds_list = [], [], []
            for v_row in sample_vs:
                if not (0 <= v_row < h):
                    continue
                u_edge = int(round(col['slope'] * v_row + col['intercept']))
                for off in range(2, flank_px + 1):
                    u_px = u_edge + outward * off
                    if not (0 <= u_px < w):
                        break
                    d_px = float(depth[v_row, u_px])
                    if math.isfinite(d_px) and .25 < d_px < MAX_JAMB_DEPTH_M:
                        us_list.append(float(u_px))
                        vs_list.append(float(v_row))
                        ds_list.append(d_px)
            if len(ds_list) < 8:
                return False
            pts = project_pixels(np.asarray(us_list), np.asarray(vs_list), np.asarray(ds_list), k, transform)
            dists = np.abs((pts[:, :2] - p_l) @ normal)
            if float(np.median(dists)) > .20 or float(np.mean(dists <= .25)) < .70:
                return False
        return True

    return False


def depth_jamb_proposals(depth, *, k=None, transform=None, min_width_m=MIN_VISUAL_DOOR_WIDTH_M, max_width_m=3.2):
    """Propose doorway apertures directly from vertical depth discontinuities.

    Colour- and lintel-independent fallback for white-on-white, oblique corridor,
    or close-range lintel-clipped doorways. Uses dense scanlines, projective 1/Z
    wall rejection, and (when calibrated intrinsics + TF are supplied) gravity-
    aligned 3D verticality and 3D header/flank-wall continuity.
    """
    try:
        if depth is None or depth.ndim != 2:
            return []
        h, w = depth.shape
        if h < 40 or w < 40:
            return []
        calibrated = (
            k is not None and transform is not None
            and np.asarray(k, dtype=float).shape == (3, 3)
            and np.asarray(transform, dtype=float).shape == (4, 4)
            and np.isfinite(k).all() and np.isfinite(transform).all()
        )
        rows = np.unique(np.rint(np.linspace(h * .08, h * .88, 40)).astype(int))
        row_step = float(np.median(np.diff(rows))) if len(rows) > 1 else max(4., h * .02)
        max_row_gap = max(12., row_step * 3.5)
        max_gap = max(5, round(w * .012))
        col_tol = max(4., w * .012)
        band_tol = max(14., w * .035)
        min_v_span = max(24., h * .08) if calibrated else h * .20
        min_gap_px = max(4., w * .008) if calibrated else w * .04

        def collect_columns(sign):
            points = []
            for v in rows:
                if not 0 <= v < h:
                    continue
                row = np.asarray(depth[v], dtype=float)
                valid = np.isfinite(row) & (row > .25)
                for near, boundary, _ in _find_row_depth_steps(
                    row, valid, sign, max_gap=max_gap, max_depth=MAX_JAMB_DEPTH_M
                ):
                    points.append((float(boundary), float(v), float(row[near])))
            if len(points) < 4:
                return []
            # Cluster into vertical/gravity-aligned jamb chains.
            arr = np.asarray(points, dtype=float)
            order = np.argsort(arr[:, 0])
            arr = arr[order]
            used = np.zeros(len(arr), dtype=bool)
            columns = []
            for idx in range(len(arr)):
                if used[idx]:
                    continue
                seed_u, seed_v, seed_d = arr[idx]
                depth_tol = max(.45, .08 * seed_d)
                near_band = (~used) & (np.abs(arr[:, 0] - seed_u) <= band_tol) & (np.abs(arr[:, 2] - seed_d) <= depth_tol)
                cand = arr[near_band]
                if len(cand) < 4:
                    continue
                # Keep at most one point per scanline (closest to seed_u) before line fit.
                unique_rows = {}
                for pt in cand:
                    rk = int(pt[1])
                    if rk not in unique_rows or abs(pt[0] - seed_u) < abs(unique_rows[rk][0] - seed_u):
                        unique_rows[rk] = pt
                if len(unique_rows) < 4:
                    continue
                pts = np.asarray(list(unique_rows.values()), dtype=float)
                slope, intercept = _fit_jamb_line(pts[:, 1], pts[:, 0])
                inliers = np.abs(pts[:, 0] - (slope * pts[:, 1] + intercept)) <= col_tol
                pts = pts[inliers]
                if len(pts) < 4:
                    continue
                # Expand the fitted line across all unused points near the inlier
                # depth median so an off-line seed cannot bisect a tilted jamb.
                slope, intercept = _fit_jamb_line(pts[:, 1], pts[:, 0])
                med_d = float(np.median(pts[:, 2]))
                exp_mask = (
                    (~used)
                    & (np.abs(arr[:, 0] - (slope * arr[:, 1] + intercept)) <= col_tol)
                    & (np.abs(arr[:, 2] - med_d) <= max(.45, .08 * med_d))
                )
                exp_rows = {}
                for pt in arr[exp_mask]:
                    rk = int(pt[1])
                    pred_u = slope * pt[1] + intercept
                    if rk not in exp_rows or abs(pt[0] - pred_u) < abs(exp_rows[rk][0] - pred_u):
                        exp_rows[rk] = pt
                pts = _largest_contiguous_run(np.asarray(list(exp_rows.values()), dtype=float), max_row_gap)
                if len(pts) < 4 or float(np.ptp(pts[:, 1])) < min_v_span:
                    continue
                slope, intercept = _fit_jamb_line(pts[:, 1], pts[:, 0])
                v_min, v_max = float(pts[:, 1].min()), float(pts[:, 1].max())
                v_mid = .5 * (v_min + v_max)
                u_mid = slope * v_mid + intercept
                depth_m = float(np.median(pts[:, 2]))

                col_info = {
                    'slope': slope, 'intercept': intercept,
                    'v_min': v_min, 'v_max': v_max,
                    'u_mid': u_mid, 'depth_m': depth_m,
                }
                if calibrated:
                    exp_slope = _gravity_jamb_slope(u_mid, v_mid, k, transform)
                    if exp_slope is not None and abs(slope - exp_slope) > .12:
                        continue
                    pts_3d = project_pixels(pts[:, 0], pts[:, 1], pts[:, 2], k, transform)
                    if not np.isfinite(pts_3d).all():
                        continue
                    xy_med = np.median(pts_3d[:, :2], axis=0)
                    xy_spread = float(np.percentile(np.linalg.norm(pts_3d[:, :2] - xy_med, axis=1), 90))
                    if xy_spread > max(.12, .03 * depth_m):
                        continue
                    height_3d = float(np.ptp(pts_3d[:, 2]))
                    if height_3d < .65:
                        continue
                    col_info.update(
                        p3d_mid=np.median(pts_3d, axis=0),
                        z_min=float(pts_3d[:, 2].min()),
                        z_max=float(pts_3d[:, 2].max()),
                        height_3d=height_3d,
                    )

                # Mark matched source points as consumed.
                for pt in pts:
                    matched = np.where((np.abs(arr[:, 0] - pt[0]) < 1e-6) & (np.abs(arr[:, 1] - pt[1]) < 1e-6))[0]
                    used[matched] = True
                columns.append(col_info)
            return columns

        left_cols = collect_columns(1)
        right_cols = collect_columns(-1)
        if not left_cols or not right_cols:
            return []
        proposals = []
        min_v_overlap = max(20., h * .07) if calibrated else h * .20
        for lc in left_cols:
            for rc in right_cols:
                gap = rc['u_mid'] - lc['u_mid']
                if not min_gap_px < gap < w * .85:
                    continue
                top = max(lc['v_min'], rc['v_min'])
                bottom = min(lc['v_max'], rc['v_max'])
                if bottom - top < min_v_overlap:
                    continue
                if calibrated:
                    w_3d = float(np.linalg.norm(rc['p3d_mid'][:2] - lc['p3d_mid'][:2]))
                    if not (max(.42, min_width_m - .12) <= w_3d <= max_width_m + .15):
                        continue
                    z_overlap = min(lc['z_max'], rc['z_max']) - max(lc['z_min'], rc['z_min'])
                    if z_overlap < .50 or max(lc['height_3d'], rc['height_3d']) < .85:
                        continue
                    if abs(float(lc['p3d_mid'][2]) - float(rc['p3d_mid'][2])) > .65:
                        continue
                    if not _verify_depth_header_or_flank_walls(depth, k, transform, lc, rc, w_3d):
                        continue
                # True per-jamb perspective trapezoid (avoids shared horizontal top/bottom
                # skewing reprojection on oblique corridor doorways).
                v_lt, v_lb = lc['v_min'], lc['v_max']
                v_rt, v_rb = rc['v_min'], rc['v_max']
                u_lb = float(np.clip(lc['slope'] * v_lb + lc['intercept'], 0., w - 1.))
                u_lt = float(np.clip(lc['slope'] * v_lt + lc['intercept'], 0., w - 1.))
                u_rt = float(np.clip(rc['slope'] * v_rt + rc['intercept'], 0., w - 1.))
                u_rb = float(np.clip(rc['slope'] * v_rb + rc['intercept'], 0., w - 1.))
                l_norm = float(np.clip(lc['u_mid'] / w, 0., 1.))
                r_norm = float(np.clip(rc['u_mid'] / w, 0., 1.))
                if (r_norm - l_norm) * w < min_gap_px:
                    continue
                pad_u = max(2., w * .01)
                y0_frame = min(v_lt, v_rt)
                y1_frame = max(v_lb, v_rb)
                proposals.append({
                    'bbox': [l_norm, top / h, r_norm, bottom / h],
                    'frame_bbox': [float(np.clip((min(u_lb, u_lt) - pad_u) / w, 0., 1.)), y0_frame / h,
                                   float(np.clip((max(u_rb, u_rt) + pad_u) / w, 0., 1.)), y1_frame / h],
                    'frame_outline': [[u_lb / w, v_lb / h], [u_lt / w, v_lt / h],
                                      [u_rt / w, v_rt / h], [u_rb / w, v_rb / h]],
                    'component': 'door_frame',
                    'leaf_state': 'unknown',
                    'width_basis': 'clear_aperture',
                    'state': 'unknown',
                    'source': 'opencv_rgbd_edges',
                    'proposal_origin': 'depth_discontinuity',
                    'lintel_support': 0.0,
                })
        return proposals[:24]
    except (ValueError, TypeError, IndexError):
        return []


def _prepare_header_lines(lines):
    """Normalize HoughLinesP output once into a contiguous (N, 5) array [x1, y1, x2, y2, slope]."""
    if lines is None:
        return np.empty((0, 5), dtype=float)
    if isinstance(lines, np.ndarray) and lines.ndim == 2 and lines.shape[1] == 5 and lines.dtype == np.float64:
        return lines
    if len(lines) == 0:
        return np.empty((0, 5), dtype=float)
    arr = np.asarray(lines, dtype=float).reshape(-1, 4)
    if len(arr) == 0:
        return np.empty((0, 5), dtype=float)
    valid = arr[:, 0] != arr[:, 2]
    if not np.any(valid):
        return np.empty((0, 5), dtype=float)
    arr = arr[valid].copy()
    swap = arr[:, 0] > arr[:, 2]
    if np.any(swap):
        arr[swap] = arr[swap][:, [2, 3, 0, 1]]
    slopes = (arr[:, 3] - arr[:, 1]) / (arr[:, 2] - arr[:, 0])
    return np.column_stack((arr, slopes))


def lintel_support(mask,left,right,lines=None,thin_edges=None):
    """Validate an actual straight header segment near both jamb tops.

    A near jamb may start at the bottom of a thick lintel or merge upward into
    an upper corridor wall corner while the far jamb starts cleanly at the
    lintel. Allow downward top relaxation on the taller near jamb ONLY when the
    shorter far jamb matches strictly AND the header slopes upward toward the
    taller jamb.
    """
    x,y,bw,bh=left;rx,ry,rw,rh=right
    span = rx - (x + bw)
    if span < 3:
        return 0., None
    if lines is None:
        lines = _header_lines(mask, thin_edges=thin_edges)
    prepared = _prepare_header_lines(lines)
    if len(prepared) == 0:
        return 0., None
    h = mask.shape[0]
    margin = max(4, min(h * .04, bh * .12))
    other_margin = max(4, min(h * .04, rh * .12))
    relaxed_left = max(margin, min(h * .08, bh * .22))
    relaxed_right = max(other_margin, min(h * .08, rh * .22))
    x1 = prepared[:, 0]
    y1 = prepared[:, 1]
    x2 = prepared[:, 2]
    slope = prepared[:, 4]
    overlap = np.minimum(x2, rx) - np.maximum(x1, x + bw)
    keep = overlap >= (.72 * span)
    if not np.any(keep):
        return 0., None
    x1 = x1[keep]; y1 = y1[keep]; slope = slope[keep]
    first = x + bw / 2.0
    last = rx + rw / 2.0
    ly = y1 + slope * (first - x1)
    ryy = y1 + slope * (last - x1)
    left_strict = (ly >= y - margin) & (ly <= y + margin)
    right_strict = (ryy >= ry - other_margin) & (ryy <= ry + other_margin)
    ok = left_strict & right_strict
    if bh > rh + 12:
        ok |= right_strict & (ly >= y - margin) & (ly <= y + relaxed_left) & (ly < ryy - 2.0)
    elif rh > bh + 12:
        ok |= left_strict & (ryy >= ry - other_margin) & (ryy <= ry + relaxed_right) & (ryy < ly - 2.0)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return 0., None
    xs = np.arange(x + bw, rx, dtype=int)
    best = 0.0
    endpoints = None
    for i in idx:
        ys = np.rint(y1[i] + slope[i] * (xs - x1[i])).astype(int)
        sample = np.zeros(len(xs), bool)
        for offset in (-2, -1, 0, 1, 2):
            yy = ys + offset
            valid = (yy >= 0) & (yy < h)
            sample[valid] |= mask[yy[valid], xs[valid]] > 0
        score = float(np.mean(sample))
        if score > best:
            best = score
            endpoints = ((first, float(ly[i])), (last, float(ryy[i])))
    return best, endpoints


def frame_proposals(rgb,profile='edges'):
    edges=None
    if profile=='calibrated_sim':
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        mask=cv2.inRange(hsv,np.array([85,40,25]),np.array([115,180,190]))
        source='opencv_rgbd_frame'
    elif profile=='edges':
        # Channel-invariant colour + grayscale Canny preserves thin distant
        # jambs and equal-luminance colour boundaries without hue assumptions.
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        edges=cv2.Canny(gray,40,120)|cv2.Canny(rgb,40,120)
        mask=cv2.dilate(edges,np.ones((3,3),np.uint8))
        source='opencv_rgbd_edges'
    else:raise ValueError('Unknown door proposal profile')
    h,w=mask.shape
    x_tol=max(5,round(w*.008))
    min_bh=h*.12 if profile=='edges' else h*.16
    min_gap=max(10.,w*.018) if profile=='edges' else w*.04
    # Vertical and slightly tilted components survive morphological opening;
    # solid uniform panels are rejected below without any colour assumptions.
    jambs=[]
    vertical_covered=np.zeros_like(mask)
    # In perspective a sloping lintel remains attached to the nearer jamb.
    # Longer openings remove that lintel; multiple scales retain distant doors.
    for fraction in (.1,.25,.45):
        length=max(21,int(h*fraction))|1
        vertical=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((length,1),np.uint8))
        _,_,stats,_=cv2.connectedComponentsWithStats(vertical,8)
        for x,y,bw,bh,area in stats[1:]:
            if bh>=min_bh and 2<=bw<=w*.08 and bh/bw>4:
                candidate=tuple(map(int,(x,y,bw,bh)))
                vertical_covered[y:y+bh,max(0,x-x_tol):min(w,x+bw+x_tol)]=255
                # Different scales can rediscover the same edge. Keep adjacent
                # inner/outer edges separate when their pixel spans do not overlap.
                match=next((i for i,a in enumerate(jambs) if abs(x-a[0])<x_tol and abs(bw-a[2])<x_tol
                    and max(x,a[0])<min(x+bw,a[0]+a[2])
                    and max(0,max(y,a[1])-min(y+bh,a[1]+a[3]))<=h*.10),None)
                if match is None:jambs.append(candidate)
                else:
                    a=jambs[match];low=min(y,a[1]);high=max(y+bh,a[1]+a[3])
                    jambs[match]=(min(x,a[0]),low,max(x+bw,a[0]+a[2])-min(x,a[0]),high-low)
    if profile=='edges':
        # Search tilted jambs (e.g. camera roll/pitch) only outside already-
        # detected vertical jambs so upright jambs never spawn truncated fragments.
        residual_mask=cv2.bitwise_and(mask,cv2.bitwise_not(vertical_covered))
        if np.any(residual_mask):
            for slope in (-.12,-.06,.06,.12):
                for fraction in (.14,.28):
                    length=max(21,int(h*fraction))|1
                    tilted=cv2.morphologyEx(residual_mask,cv2.MORPH_OPEN,_sheared_line_kernel(length,slope))
                    _,_,stats,_=cv2.connectedComponentsWithStats(tilted,8)
                    for x,y,bw,bh,area in stats[1:]:
                        mean_width=area/max(1.,float(bh))
                        max_bw=max(w*.08,bh*abs(slope)+max(8.,w*.025))
                        if bh>=min_bh and 2<=bw<=max_bw and mean_width<=w*.08 and bh/max(1.,mean_width)>4:
                            candidate=tuple(map(int,(x,y,bw,bh)))
                            match=next((i for i,a in enumerate(jambs) if abs(x-a[0])<x_tol and abs(bw-a[2])<max(x_tol,round(bw*.5))
                                and max(x,a[0])<min(x+bw,a[0]+a[2])
                                and max(0,max(y,a[1])-min(y+bh,a[1]+a[3]))<=h*.10),None)
                            if match is None:jambs.append(candidate)
                            else:
                                a=jambs[match];low=min(y,a[1]);high=max(y+bh,a[1]+a[3])
                                jambs[match]=(min(x,a[0]),low,max(x+bw,a[0]+a[2])-min(x,a[0]),high-low)
    lines=_prepare_header_lines(_header_lines(mask,thin_edges=edges))
    results=[]
    for left in jambs:
        for right in jambs:
            x,y,bw,bh=left;rx,ry,rw,rh=right
            gap=rx-x-bw
            if not min_gap<gap<w*.65:continue
            top=max(y,ry);bottom=min(y+bh,ry+rh)
            # Oblique views naturally make the near jamb much taller. Require
            # overlapping vertical support and a connected lintel instead of
            # assuming a nearly front-facing door. Depth still vets traversal.
            if bottom-top<min_bh or min(bh,rh)/max(bh,rh)<.25:continue
            support,endpoints=lintel_support(mask,left,right,lines,thin_edges=edges)
            if support<.75:continue
            if profile=='edges' and _is_flat_solid_panel(rgb,mask,left,right):continue
            (lx,ly),(tx,ty)=endpoints
            # Clamp upward wall-corner extensions above a recovered oblique lintel.
            l_margin=max(4,min(h*.04,bh*.12))
            r_margin=max(4,min(h*.04,rh*.12))
            y_eff=ly if (bh>rh+12 and ly>y+l_margin) else float(y)
            ry_eff=ty if (rh>bh+12 and ty>ry+r_margin) else float(ry)
            top_eff=max(y_eff,ry_eff)
            frame_top=min(y_eff,ry_eff)
            proposal={'bbox':[(x+bw)/w,top_eff/h,rx/w,bottom/h],
                      'frame_bbox':[x/w,frame_top/h,(rx+rw)/w,max(y+bh,ry+rh)/h],
                      'frame_outline':[[lx/w,(y+bh)/h],[lx/w,ly/h],
                                       [tx/w,ty/h],[tx/w,(ry+rh)/h]],
                      'component':'door_frame','leaf_state':'unknown',
                      'width_basis':'clear_aperture',
                      'state':'unknown','source':source,'lintel_support':round(support,3)}
            if profile=='calibrated_sim':
                proposal['adapter_mode']='scenario_test_adapter'
            results.append(proposal)
    # Do not suppress nested frame edges before depth checks: the inside and
    # outside of a jamb can have nearly identical image boxes but different
    # metric support. Measurement performs the later spatial deduplication.
    return sorted(results,key=lambda p:p['lintel_support'],reverse=True)[:48]


def _expected_jamb_u(proposal, v, w, h, side):
    outline = proposal.get('frame_outline')
    if outline is not None and len(outline) == 4:
        pts = np.asarray(outline, dtype=float)
        if pts.shape == (4, 2) and np.isfinite(pts).all():
            bot, top = (pts[0], pts[1]) if side == 0 else (pts[3], pts[2])
            vb, vt = bot[1] * h, top[1] * h
            ub, ut = bot[0] * w, top[0] * w
            if abs(vb - vt) >= 4.:
                frac = float(np.clip((v - vt) / (vb - vt), 0., 1.))
                return float(ut + frac * (ub - ut))
    return float(proposal['bbox'][0 if side == 0 else 2]) * w


def inner_jamb_samples(depth,proposal):
    """Locate measured foreground/background transitions near proposed jambs.

    A frame proposal may describe outer edges. Only consistent inner depth
    discontinuities can upgrade it to a measured opening. Bridges bounded stereo
    NaN occlusion shadows and short disparity ramps while preserving tilted and
    foreshortened oblique corridor jambs. Missing depth and flat panels remain
    unconfirmed.
    """
    try:
        l,t,r,b=map(float,proposal['bbox']);h,w=depth.shape
        if not (0<=l<r<=1 and 0<=t<b<=1):return None
        rows=np.unique(np.rint(np.linspace((t+.18*(b-t))*h,(t+.78*(b-t))*h,11)).astype(int))
        radius=max(6,int(w*.08))
        max_gap=max(5,round(w*.012))
        min_gap_px=max(4.,w*.008)
        pairs=[]
        for v in rows:
            if not 0<=v<h:continue
            row=np.asarray(depth[v],float)
            valid=np.isfinite(row)&(row>.25)
            left_target=_expected_jamb_u(proposal,v,w,h,0)
            right_target=_expected_jamb_u(proposal,v,w,h,1)
            def edge(target,sign,lo_bound,hi_bound):
                lo=max(1,lo_bound,int(round(target))-radius)
                hi=min(w-1,hi_bound,int(round(target))+radius)
                if hi<=lo:return None
                steps=_find_row_depth_steps(row,valid,sign,lo=lo,hi=hi,max_gap=max_gap,max_depth=MAX_JAMB_DEPTH_M)
                if not steps:return None
                # Prefer the edge closest to the proposal target, breaking ties by sharper step.
                best=min(steps,key=lambda item:(abs(item[1]-target),item[2]))
                return (abs(best[1]-target),best[0],best[1])
            left=edge(left_target,1,1,int(round(right_target))-3)
            right=edge(right_target,-1,int(round(left_target))+3,w-1)
            if left and right and right[2]-left[2]>=min_gap_px:
                # Express both boundaries in image-box coordinates: first
                # background pixel at left and first jamb pixel at right.
                # Retain the foreground depth measured beside each boundary.
                pairs.append((float(left[2]),float(right[2]),int(v),float(row[left[1]]),float(row[right[1]])))
        if len(pairs)<3:return None
        arr=np.asarray(pairs,float)
        tol=max(4.,w*.015)
        l_slope,l_int=_fit_jamb_line(arr[:,2],arr[:,0])
        r_slope,r_int=_fit_jamb_line(arr[:,2],arr[:,1])
        inliers=((np.abs(arr[:,0]-(l_slope*arr[:,2]+l_int))<=tol)
                 &(np.abs(arr[:,1]-(r_slope*arr[:,2]+r_int))<=tol))
        arr=arr[inliers]
        if len(arr)<3:return None
        return {'left':arr[:,[0,2,3]],'right':arr[:,[1,2,4]]}
    except (ValueError,TypeError,KeyError,IndexError):
        return None


def _refine_oblique_far_jamb_samples(depth, samples, k, transform):
    """Recover corridor-side corner of a thick far jamb on oblique views.

    In an oblique view of a thick wall, the near jamb depth discontinuity occurs
    on the corridor face while the far jamb discontinuity occurs on the room
    face after its exposed perpendicular inner return (~15-35 cm). Connecting
    them directly skews doorway yaw by ~10 deg and degrades coplanar blocking
    checks. Walking outward along the constant-depth return removes this skew.
    """
    try:
        z_l = float(np.median(samples['left'][:, 2]))
        z_r = float(np.median(samples['right'][:, 2]))
        if not (math.isfinite(z_l) and math.isfinite(z_r)) or abs(z_r - z_l) < .35:
            return samples
        h, w = depth.shape
        far_key = 'left' if z_l > z_r else 'right'
        step_dir = -1 if far_key == 'left' else 1
        far_arr = np.asarray(samples[far_key], dtype=float)
        refined = far_arr.copy()
        max_walk_px = min(32, max(8, int(w * .06)))
        refined_count = 0
        for idx, (u_b, v_f, d_fg) in enumerate(far_arr):
            v = int(round(v_f))
            u_fg = int(round(u_b)) - 1 if far_key == 'left' else int(round(u_b))
            if not (0 <= v < h and 0 <= u_fg < w):
                continue
            d_tol = max(.05, .012 * d_fg)
            p_start = project_pixels(
                np.array([float(u_fg)]), np.array([float(v)]), np.array([float(d_fg)]), k, transform
            )[0]
            last_u, last_d, last_travel, walked = u_fg, d_fg, 0., 0
            for step in range(1, max_walk_px + 1):
                u_cur = u_fg + step_dir * step
                if not (0 <= u_cur < w):
                    break
                d_cur = float(depth[v, u_cur])
                if not math.isfinite(d_cur) or abs(d_cur - d_fg) > d_tol:
                    break
                p_cur = project_pixels(
                    np.array([float(u_cur)]), np.array([float(v)]), np.array([d_cur]), k, transform
                )[0]
                travel = float(np.linalg.norm(p_cur[:2] - p_start[:2]))
                if travel > .40:
                    break
                last_u, last_d, last_travel, walked = u_cur, d_cur, travel, step
            if walked >= 2 and last_travel >= .05:
                refined[idx, 0] = float(last_u)
                refined[idx, 2] = float(last_d)
                refined_count += 1
        if refined_count >= 3:
            return {**samples, far_key: refined}
        return samples
    except (ValueError, TypeError, KeyError, IndexError):
        return samples


def _synthesize_frame_outline(proposal, samples, w, h, k, transform):
    """Synthesize a 2D/3D jamb outline from measured inner jamb clouds."""
    _, t, _, b = map(float, proposal['bbox'])
    v_top, v_bot = float(np.clip(t * h, 0., h - 1.)), float(np.clip(b * h, 0., h - 1.))
    left_s, right_s = samples['left'], samples['right']
    l_slope, l_int = _fit_jamb_line(left_s[:, 1], left_s[:, 0])
    r_slope, r_int = _fit_jamb_line(right_s[:, 1], right_s[:, 0])
    u_lb = float(np.clip(l_slope * v_bot + l_int, 0., w - 1.))
    u_lt = float(np.clip(l_slope * v_top + l_int, 0., w - 1.))
    u_rt = float(np.clip(r_slope * v_top + r_int, 0., w - 1.))
    u_rb = float(np.clip(r_slope * v_bot + r_int, 0., w - 1.))
    z_l = float(np.median(left_s[:, 2]))
    z_r = float(np.median(right_s[:, 2]))
    outline_uv = [[u_lb / w, v_bot / h], [u_lt / w, v_top / h],
                  [u_rt / w, v_top / h], [u_rb / w, v_bot / h]]
    pixels = np.asarray(outline_uv, dtype=float) * [w, h]
    outline_3d = project_pixels(
        pixels[:, 0], pixels[:, 1], np.array([z_l, z_l, z_r, z_r], dtype=float), k, transform
    )
    if outline_3d.shape != (4, 3) or not np.isfinite(outline_3d).all():
        return None, None
    return outline_uv, outline_3d.tolist()


def _valid_outline_3d(door):
    outline = door.get('frame_outline_3d')
    if outline is None:
        return False
    arr = np.asarray(outline, dtype=float)
    return arr.shape == (4, 3) and bool(np.isfinite(arr).all())


def _is_nested_subaperture(outer, sub):
    """Return True when `sub` is a single-shared-jamb sub-opening inside `outer`'s slab."""
    try:
        w_out, w_sub = float(outer['width_m']), float(sub['width_m'])
        if w_out <= w_sub * 1.15:
            return False
        if partial_outer_frame(outer, sub):
            return True
        la, ta, ra, ba = map(float, outer['bbox'])
        lb, tb, rb, bb = map(float, sub['bbox'])
        if not (lb >= la - .025 and rb <= ra + .025):
            return False
        v_overlap = min(ba, bb) - max(ta, tb)
        if v_overlap < .5 * min(max(1e-6, ba - ta), max(1e-6, bb - tb)):
            return False
        # Require a single shared outer jamb (one side anchored to `outer`'s jamb,
        # the other ending inside the doorway on a recessed/ajar leaf edge).
        out_outline = portal_frame_outline(outer)
        sub_outline = portal_frame_outline(sub)
        if out_outline is None or sub_outline is None:
            return False
        out_cols = out_outline[:, :2].reshape(2, 2, 2).mean(axis=1)
        sub_cols = sub_outline[:, :2].reshape(2, 2, 2).mean(axis=1)
        span = math.dist(out_cols[0], out_cols[1])
        if span < .5:
            return False
        tangent = (out_cols[1] - out_cols[0]) / span
        normal = np.array([-tangent[1], tangent[0]], dtype=float)
        offsets = sub_cols - out_cols[0]
        t_vals = offsets @ tangent
        n_vals = np.abs(offsets @ normal)
        if float(np.max(n_vals)) > .60:
            return False
        order = np.argsort(t_vals)
        t_lo, t_hi = float(t_vals[order[0]]), float(t_vals[order[1]])
        n_lo, n_hi = float(n_vals[order[0]]), float(n_vals[order[1]])
        shared_left = abs(t_lo) <= .16 and n_lo <= .18 and (.12 < t_hi < span - .12)
        shared_right = abs(t_hi - span) <= .16 and n_hi <= .18 and (.12 < t_lo < span - .12)
        return bool(shared_left ^ shared_right)
    except (KeyError, TypeError, ValueError):
        return False


def _has_interior_dividing_pier(pts_3d, along, centre, normal, width_m):
    """Reject bridged jamb pairs whose slit has an upright coplanar wall pier between two openings."""
    if width_m < 1.10 or len(pts_3d) < 24:
        return False
    tangent = np.array([-normal[1], normal[0]], dtype=float)
    lat = (pts_3d[:, :2] - centre) @ tangent
    lat_min, lat_max = float(lat.min()), float(lat.max())
    lat_span = lat_max - lat_min
    if lat_span < .45:
        return False
    n_bins = max(7, min(32, int(round(lat_span / .08))))
    edges = np.linspace(lat_min, lat_max, n_bins + 1)
    bin_w = lat_span / n_bins
    pier_bins = np.zeros(n_bins, dtype=bool)
    open_bins = np.zeros(n_bins, dtype=bool)
    z_vals = pts_3d[:, 2]
    for idx in range(n_bins):
        lo_e, hi_e = float(edges[idx]), float(edges[idx + 1])
        mask = (lat >= lo_e) & (lat <= hi_e if idx == n_bins - 1 else lat < hi_e)
        cnt = int(np.count_nonzero(mask))
        if cnt < 4:
            continue
        b_along = along[mask]
        if float(np.percentile(b_along, 60)) >= .20 and float(np.mean(b_along <= .12)) < .35:
            open_bins[idx] = True
            continue
        fg_mask = b_along <= .12
        if int(np.count_nonzero(fg_mask)) >= max(4, int(math.ceil(.65 * cnt))):
            if float(np.ptp(z_vals[mask][fg_mask])) >= .50:
                pier_bins[idx] = True
    run_start = -1
    for idx in range(n_bins + 1):
        if idx < n_bins and pier_bins[idx]:
            if run_start < 0:
                run_start = idx
        elif run_start >= 0:
            run_end = idx - 1
            if (run_end - run_start + 1) * bin_w >= .14:
                if bool(np.any(open_bins[:run_start])) and bool(np.any(open_bins[run_end + 1:])):
                    return True
            run_start = -1
    return False


def _mutually_disjoint_openings(subs):
    """Return True if `subs` contains >= 2 horizontally non-overlapping measured openings."""
    for i in range(len(subs)):
        la, _, ra, _ = map(float, subs[i]['bbox'])
        for j in range(i + 1, len(subs)):
            lb, _, rb, _ = map(float, subs[j]['bbox'])
            overlap = min(ra, rb) - max(la, lb)
            min_span = max(1e-6, min(ra - la, rb - lb))
            if overlap <= .10 * min_span:
                return True
    return False


def detect_doors(rgb,depth,k,transform,*,proposals=None,profile='edges',min_width_m=MIN_VISUAL_DOOR_WIDTH_M,max_width_m=3.2):
    """Registered depth + optical->map TF; no LaserScan or language inference.

    Optional trained detector proposals use normalized *inner aperture* boxes.
    Wider doors remain useful in the museum; 80–100 cm openings are tagged.
    """
    measured=[]
    ranks=[]
    if proposals is None:
        proposal_list=frame_proposals(rgb,profile)
        if profile=='edges':
            proposal_list=proposal_list+depth_jamb_proposals(
                depth,k=k,transform=transform,min_width_m=min_width_m,max_width_m=max_width_m
            )
    else:
        proposal_list=proposals
    h,w=depth.shape
    min_inner_px=max(4.,w*.008)
    for proposal in proposal_list:
        if proposal.get('source') not in {'opencv_rgbd_frame','opencv_rgbd_edges','yolo_rgbd_frame'}:continue
        # A leaf or an outer frame box is never an inner opening measurement.
        if proposal.get('component')=='door_leaf' or proposal.get('width_basis')=='outer_frame':continue
        samples=inner_jamb_samples(depth,proposal)
        if samples is None:continue
        geom_samples=_refine_oblique_far_jamb_samples(depth,samples,k,transform)
        has_observed_outline=(proposal.get('frame_outline') is not None
                              and proposal.get('proposal_origin')!='depth_discontinuity')
        # Refine geometry lookup for proposals lacking observed frame contours (e.g., YOLO)
        # so visual_door_geometry samples the depth-verified jamb strips and builds 3D outlines.
        geom_proposal=proposal
        synth_outline_uv,synth_outline_3d=None,None
        if proposal.get('frame_outline') is None:
            synth_outline_uv,synth_outline_3d=_synthesize_frame_outline(proposal,geom_samples,w,h,k,transform)
            geom_l=float(np.clip(np.median(geom_samples['left'][:,0])/w,0.,1.))
            geom_r=float(np.clip(np.median(geom_samples['right'][:,0])/w,0.,1.))
            _,t,_,b=map(float,proposal['bbox'])
            if (geom_r-geom_l)*w>=min_inner_px:
                geom_proposal={**proposal,'bbox':[geom_l,t,geom_r,b]}
                if synth_outline_uv is not None:
                    geom_proposal['frame_outline']=synth_outline_uv
        door=visual_door_geometry(
            geom_proposal,depth,k,transform,inner_samples=geom_samples,
            max_depth_m=MAX_JAMB_DEPTH_M,min_width_m=min_width_m,max_width_m=max_width_m,
        )
        if door is None:continue
        if not _valid_outline_3d(door):
            if synth_outline_uv is None or synth_outline_3d is None:
                synth_outline_uv,synth_outline_3d=_synthesize_frame_outline(proposal,geom_samples,w,h,k,transform)
            if synth_outline_3d is not None:
                door['frame_outline_3d']=synth_outline_3d
        if not min_width_m-1e-6<=door['width_m']<=max_width_m+1e-6:continue
        if (proposal.get('proposal_origin') != 'depth_discontinuity'
                and proposal.get('source') in {'opencv_rgbd_edges', 'opencv_rgbd_frame'}
                and not _frame_has_3d_header_or_flanks(
                    depth, k, transform, door, geom_proposal['bbox'],
                    outline_2d=geom_proposal.get('frame_outline'),
                )):
            continue
        # Validate interior penetration along the 3D doorway plane normal using
        # the raw unobstructed inner-jamb samples (never the outward-refined
        # far-jamb return pixels).
        _,t,_,b=map(float,proposal['bbox'])
        l_slope,l_int=_fit_jamb_line(samples['left'][:,1],samples['left'][:,0])
        r_slope,r_int=_fit_jamb_line(samples['right'][:,1],samples['right'][:,0])
        span_px=float(np.median(samples['right'][:,0])-np.median(samples['left'][:,0]))
        if span_px<min_inner_px:continue
        pad_x=max(1.,round(.18*span_px)) if span_px>=6. else 1.
        y0=max(0,int((t+.22*(b-t))*h))
        y1=min(h,int((b-.15*(b-t))*h))
        if y1<=y0:continue
        vs_grid=np.arange(y0,y1,dtype=float)
        u_lo_rows=l_slope*vs_grid+l_int+pad_x
        u_hi_rows=r_slope*vs_grid+r_int-pad_x
        x0_box=max(0,int(math.floor(float(np.min(u_lo_rows)))))
        x1_box=min(w,int(math.ceil(float(np.max(u_hi_rows))))+1)
        if x1_box<=x0_box:continue
        vv_crop,uu_crop=np.mgrid[y0:y1,x0_box:x1_box]
        in_slit=(uu_crop>=u_lo_rows[:,None])&(uu_crop<=u_hi_rows[:,None])
        crop_d=depth[y0:y1,x0_box:x1_box]
        valid_mask=in_slit&np.isfinite(crop_d)&(crop_d>.25)
        if int(np.count_nonzero(valid_mask))<12:continue
        centre=np.array([door['x'],door['y']],dtype=float)
        normal=np.array([math.cos(door['yaw']),math.sin(door['yaw'])],dtype=float)
        side=float((centre-transform[:2,3])@normal)
        if not math.isfinite(side) or abs(side)<.05:continue
        through=math.copysign(1.,side)*normal
        # Anchor interior penetration to the corridor-facing jamb plane when the
        # measured 3D frame outline sits on the front face of a thick jamb reveal.
        plane_origin=centre
        if _valid_outline_3d(door):
            outline_xy=np.asarray(door['frame_outline_3d'],dtype=float)[:,:2].mean(axis=0)
            outline_shift=float((outline_xy-centre)@through)
            if -.35<=outline_shift<0.:
                plane_origin=centre+outline_shift*through
        pts_3d=project_pixels(
            uu_crop[valid_mask].astype(float),
            vv_crop[valid_mask].astype(float),
            crop_d[valid_mask].astype(float),
            k,transform,
        )
        along=(pts_3d[:,:2]-plane_origin)@through
        if float(np.percentile(along,60))<.20:continue
        if _has_interior_dividing_pier(pts_3d,along,centre,normal,door['width_m']):continue
        source=proposal['source']
        outline_2d=proposal.get('frame_outline') if proposal.get('frame_outline') is not None else synth_outline_uv
        frame_bbox=proposal.get('frame_bbox')
        if frame_bbox is None and outline_2d is not None:
            pts=np.asarray(outline_2d,dtype=float)
            frame_bbox=np.clip([pts[:,0].min(),pts[:,1].min(),pts[:,0].max(),pts[:,1].max()],0.,1.).tolist()
        # Two measured jambs and a distant return establish geometry, not the
        # state of a recessed or transparent leaf. A separate current source
        # must establish that state before this can authorize a crossing.
        narrow_for_wheelchair = door['width_m'] < MIN_WHEELCHAIR_DOOR_WIDTH_M - 1e-6
        door.update(source=source,state='unknown',bbox=proposal['bbox'],
                    component='clear_aperture',leaf_state='unknown',
                    frame_bbox=frame_bbox,frame_outline=outline_2d,
                    width_basis=proposal.get('width_basis','jamb_centers'),
                    target_width_80_100_cm=.8-1e-6<=door['width_m']<=1.+1e-6,
                    narrow_for_wheelchair=narrow_for_wheelchair,
                    wheelchair_passable_width=not narrow_for_wheelchair,
                    detector_profile={'opencv_rgbd_frame':'museum_bluegrey_frames_v1','opencv_rgbd_edges':'camera_edges_v1','yolo_rgbd_frame':'trained_yolo_aperture'}[source])
        _attach_view_geometry(door,transform,k)
        if source=='opencv_rgbd_frame' or proposal.get('adapter_mode'):
            door['adapter_mode']=proposal.get('adapter_mode','scenario_test_adapter')
        if not has_observed_outline and outline_2d is not None:
            door['frame_outline_synthesized']=True
        inlier_count=len(samples['left'])
        rank=(int(_valid_outline_3d(door)),int(has_observed_outline),inlier_count,float(proposal.get('lintel_support',0.)))
        dup_index=next((i for i,p in enumerate(measured)
                        if np.hypot(door['x']-p['x'],door['y']-p['y'])<.5
                        and abs(math.sin(door['yaw']-p['yaw']))<.35),None)
        if dup_index is None:
            measured.append(door);ranks.append(rank)
        elif rank>ranks[dup_index]:
            measured[dup_index]=door;ranks[dup_index]=rank
    if len(measured) > 1:
        # First drop any bridged outer candidate enclosing >= 2 disjoint narrower doors.
        bridged = {
            i for i, outer in enumerate(measured)
            if _mutually_disjoint_openings([
                sub for j, sub in enumerate(measured) if j != i and _is_nested_subaperture(outer, sub)
            ])
        }
        survivors = [d for i, d in enumerate(measured) if i not in bridged]
        # Then suppress single-shared-jamb partial leaf sub-openings inside a surviving outer frame.
        measured = [
            d for i, d in enumerate(survivors)
            if not any(j != i and _is_nested_subaperture(other, d) for j, other in enumerate(survivors))
        ]
    return measured


def _frame_has_3d_header_or_flanks(depth, k, transform, geometry, bbox, *, outline_2d=None):
    """Require a coplanar 3D lintel/header or coplanar flanking walls on a doorway frame.

    Pure calibrated RGB-D geometry gated on an upright floor-referenced camera.
    Rejects cross-corridor bogus jamb pairs (left corridor wall paired with
    right corridor wall under an unrelated ceiling beam) and freestanding
    railing/balustrade posts lacking a solid architectural header or flanking
    walls, while preserving frontal, oblique, and top-clipped real doorways.
    """
    if not _floor_referenced_camera(transform):
        return True
    try:
        jambs = np.asarray(geometry.get('jambs'), dtype=float)
        if jambs.shape != (2, 3) or not np.isfinite(jambs).all():
            return True
        p_l = jambs[0, :2]
        p_r = jambs[1, :2]
        width_m = float(np.linalg.norm(p_r - p_l))
        if width_m < .35:
            return False
        tangent = (p_r - p_l) / width_m
        normal = np.array([tangent[1], -tangent[0]], dtype=float)
        cam_xy = np.asarray(transform, dtype=float)[:2, 3]
        avg_depth = .5 * (float(np.linalg.norm(p_l - cam_xy)) + float(np.linalg.norm(p_r - cam_xy)))
        plane_tol = max(.32, .06 * avg_depth)

        h, w = depth.shape
        l, t, r, b = (float(v) for v in bbox)
        if outline_2d is not None and len(outline_2d) == 4:
            o2 = np.asarray(outline_2d, dtype=float)
            if o2.shape == (4, 2) and np.isfinite(o2).all():
                u_lb, v_lb = o2[0, 0] * w, o2[0, 1] * h
                u_lt, v_lt = o2[1, 0] * w, o2[1, 1] * h
                u_rt, v_rt = o2[2, 0] * w, o2[2, 1] * h
                u_rb, v_rb = o2[3, 0] * w, o2[3, 1] * h
            else:
                u_lb = u_lt = l * w; u_rt = u_rb = r * w
                v_lt = v_rt = t * h; v_lb = v_rb = b * h
        else:
            u_lb = u_lt = l * w; u_rt = u_rb = r * w
            v_lt = v_rt = t * h; v_lb = v_rb = b * h
        if u_rt < u_lt:
            u_lt, u_rt = u_rt, u_lt
            v_lt, v_rt = v_rt, v_lt
            u_lb, u_rb = u_rb, u_lb
            v_lb, v_rb = v_rb, v_lb

        outline_3d = geometry.get('frame_outline_3d')
        if outline_3d is not None:
            o3 = np.asarray(outline_3d, dtype=float)
            if o3.shape == (4, 3) and np.isfinite(o3).all():
                z_top = float(max(o3[1, 2], o3[2, 2]))
            else:
                z_top = float(max(jambs[0, 2], jambs[1, 2])) + .7
        else:
            z_top = float(max(jambs[0, 2], jambs[1, 2])) + .7

        # 1. Unclipped top: verify coplanar 3D lintel/header material along the top span.
        if min(v_lt, v_rt) > .04 * h and (u_rt - u_lt) >= 4.:
            u_lo = u_lt + .14 * (u_rt - u_lt)
            u_hi = u_rt - .14 * (u_rt - u_lt)
            if u_hi <= u_lo:
                u_lo, u_hi = u_lt, u_rt
            sample_us = np.unique(np.rint(np.linspace(u_lo, u_hi, 9)).astype(int))
            sample_us = sample_us[(sample_us >= 0) & (sample_us < w)]
            band_up = max(8, min(22, int(h * .055)))
            band_down = max(5, min(12, int(h * .03)))
            du_span = max(1., u_rt - u_lt)
            supported = 0
            header_zs = []
            for u_col in sample_us:
                frac = float(np.clip((u_col - u_lt) / du_span, 0., 1.))
                v_line = v_lt + frac * (v_rt - v_lt)
                v0 = max(0, int(round(v_line)) - band_up)
                v1 = min(h, int(round(v_line)) + band_down)
                if v1 <= v0:
                    continue
                col_d = depth[v0:v1, u_col]
                ok = np.isfinite(col_d) & (col_d > .25) & (col_d < MAX_JAMB_DEPTH_M + 1.5)
                if int(np.count_nonzero(ok)) < 2:
                    continue
                vs = np.arange(v0, v1, dtype=float)[ok]
                us = np.full_like(vs, float(u_col))
                pts = project_pixels(us, vs, col_d[ok].astype(float), k, transform)
                plane_d = np.abs((pts[:, :2] - p_l) @ normal)
                z_header_hi = min(z_top + .75, MAX_DOOR_HEADER_Z_M)
                on_header = (plane_d <= plane_tol) & (pts[:, 2] >= z_top - .35) & (pts[:, 2] <= z_header_hi)
                if int(np.count_nonzero(on_header)) >= 2:
                    supported += 1
                    header_zs.extend(pts[on_header, 2].tolist())
            if (len(sample_us) >= 3
                    and supported >= max(3, math.ceil(.45 * len(sample_us)))
                    and len(header_zs) >= 6
                    and float(np.ptp(header_zs)) >= .025):
                return True

        # 2. Top-clipped close doorway: require coplanar flanking walls outside BOTH jambs.
        #    When the doorway top IS visible (unclipped), an architectural doorway must have
        #    a coplanar 3D lintel/header above; never fall back to flanks on cross-corridor walls.
        if min(v_lt, v_rt) > .10 * h:
            return False
        flank_px = max(8, int(w * .03))
        flank_tol = max(.22, .04 * avg_depth)
        both_flanks_ok = True
        for (u_t, v_t, u_b, v_b), outward in (
            ((u_lt, v_lt, u_lb, v_lb), -1),
            ((u_rt, v_rt, u_rb, v_rb), 1),
        ):
            v_lo = max(0., min(v_t, v_b))
            v_hi = min(float(h - 1), max(v_t, v_b))
            v_span = v_hi - v_lo
            if v_span < 8.:
                both_flanks_ok = False
                break
            sample_vs = np.unique(np.rint(np.linspace(v_lo + .20 * v_span, v_hi - .20 * v_span, 8)).astype(int))
            us_list, vs_list, ds_list = [], [], []
            for v_row in sample_vs:
                if not (0 <= v_row < h):
                    continue
                frac = float(np.clip((v_row - v_t) / max(1., v_b - v_t), 0., 1.))
                u_edge = int(round(u_t + frac * (u_b - u_t)))
                for off in range(2, flank_px + 1):
                    u_px = u_edge + outward * off
                    if not (0 <= u_px < w):
                        break
                    d_px = float(depth[v_row, u_px])
                    if math.isfinite(d_px) and .25 < d_px < MAX_JAMB_DEPTH_M + 1.5:
                        us_list.append(float(u_px))
                        vs_list.append(float(v_row))
                        ds_list.append(d_px)
            if len(ds_list) < 8:
                both_flanks_ok = False
                break
            pts = project_pixels(np.asarray(us_list), np.asarray(vs_list), np.asarray(ds_list), k, transform)
            dists = np.abs((pts[:, :2] - p_l) @ normal)
            if float(np.median(dists)) > flank_tol or float(np.mean(dists <= plane_tol)) < .65:
                both_flanks_ok = False
                break
        return both_flanks_ok
    except (KeyError, TypeError, ValueError, IndexError):
        return True


def _frame_has_interior_recess(depth, k, transform, geometry, bbox, *, min_recess_m=.18):
    """Return False when valid interior depth directly behind jambs shows solid clutter with no recess.

    Used for unconfirmed edge-only frame candidates that already failed open-aperture
    detection and also lack a flat planar closed door leaf (e.g. solid-backed
    bookshelves or shelving units). Returns True if interior depth is missing/sparse
    or shows >= min_recess_m penetration beyond the doorway plane.
    """
    try:
        l, t, r, b = (float(v) for v in bbox)
        if not (0. <= l < r <= 1. and 0. <= t < b <= 1.):
            return True
        h, w = depth.shape
        span_x = r - l
        span_y = b - t
        x0 = max(0, int((l + .18 * span_x) * w))
        x1 = min(w, int((r - .18 * span_x) * w))
        y0 = max(0, int((t + .22 * span_y) * h))
        y1 = min(h, int((b - .15 * span_y) * h))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return True
        step_x = max(1, (x1 - x0) // 24)
        step_y = max(1, (y1 - y0) // 24)
        vv, uu = np.mgrid[y0:y1:step_y, x0:x1:step_x]
        crop_d = depth[vv, uu]
        valid = np.isfinite(crop_d) & (crop_d > .25) & (crop_d <= 25.)
        if int(np.count_nonzero(valid)) < 12:
            return True
        centre = np.array([float(geometry['x']), float(geometry['y'])], dtype=float)
        normal = np.array([math.cos(float(geometry['yaw'])), math.sin(float(geometry['yaw']))], dtype=float)
        cam_xy = np.asarray(transform, dtype=float)[:2, 3]
        side = float((centre - cam_xy) @ normal)
        if not math.isfinite(side) or abs(side) < .05:
            return True
        through = math.copysign(1., side) * normal
        pts = project_pixels(
            uu[valid].astype(float), vv[valid].astype(float), crop_d[valid].astype(float), k, transform
        )
        if not np.isfinite(pts).all():
            return True
        along = (pts[:, :2] - centre) @ through
        return float(np.percentile(along, 60)) >= float(min_recess_m)
    except (KeyError, TypeError, ValueError, IndexError):
        return True


def _proposal_disproved_by_far_depth(proposal, depth, k, transform, *, min_width_m=MIN_VISUAL_DOOR_WIDTH_M, max_width_m=MAX_EDGE_DOOR_WIDTH_M):
    """Return True if long-range finite depth (>8.5 m) disproves doorway width (e.g., cross-corridor wall pair)."""
    try:
        l, t, r, b = map(float, proposal['bbox'])
        if not (0. <= l < r <= 1. and 0. <= t < b <= 1.):
            return False
        h, w = depth.shape
        span_px = max(1., (r - l) * w)
        strip_half = max(3, min(int(.025 * w), int(.35 * span_px)))
        v_lo, v_hi = int((t + .12 * (b - t)) * h), int((b - .08 * (b - t)) * h)
        if v_hi <= v_lo:
            return False
        v_step = 1 if (v_hi - v_lo) < 28 else 2
        jamb_pts = []
        for edge in (l, r):
            u_center = int(round(edge * w))
            lo = max(0, u_center - strip_half)
            hi = min(w, u_center + strip_half + 1)
            if hi <= lo:
                return False
            u_step = 1 if (hi - lo) < 10 else 2
            v, u = np.mgrid[v_lo:v_hi:v_step, lo:hi:u_step]
            z = depth[v, u]
            valid = np.isfinite(z) & (z > .25) & (z <= 25.)
            if int(np.count_nonzero(valid)) < 10:
                return False
            near = float(np.percentile(z[valid], 30))
            fg = valid & (np.abs(z - near) <= max(.30, .06 * near))
            if int(np.count_nonzero(fg)) < 8:
                fg = valid
            pts = project_pixels(u[fg], v[fg], z[fg], k, transform)
            if not np.isfinite(pts).all():
                return False
            jamb_pts.append(np.median(pts, axis=0))
        width_3d = float(np.linalg.norm(jamb_pts[1][:2] - jamb_pts[0][:2]))
        return not (min_width_m - 1e-6 <= width_3d <= max_width_m + 1e-6)
    except (KeyError, ValueError, TypeError, IndexError):
        return False


def _proposal_has_valid_jamb_depth(proposal, depth, *, max_depth_m=MAX_JAMB_DEPTH_M):
    """Return True when both proposed jamb strips have enough finite in-range depth samples."""
    try:
        l, t, r, b = map(float, proposal['bbox'])
        if not (0. <= l < r <= 1. and 0. <= t < b <= 1.):
            return False
        h, w = depth.shape
        span_px = max(1., (r - l) * w)
        strip_half = max(3, min(int(.025 * w), int(.35 * span_px)))
        v_lo, v_hi = int((t + .12 * (b - t)) * h), int((b - .08 * (b - t)) * h)
        if v_hi <= v_lo:
            return False
        v_step = 1 if (v_hi - v_lo) < 28 else 2
        for edge in (l, r):
            u_center = int(round(edge * w))
            lo = max(0, u_center - strip_half)
            hi = min(w, u_center + strip_half + 1)
            if hi <= lo:
                return False
            u_step = 1 if (hi - lo) < 10 else 2
            v, u = np.mgrid[v_lo:v_hi:v_step, lo:hi:u_step]
            z = depth[v, u]
            valid = np.isfinite(z) & (z > .25) & (z < max_depth_m)
            if int(np.count_nonzero(valid)) < 12:
                return False
        return True
    except (KeyError, ValueError, TypeError, IndexError):
        return False


class DoorVisionDetector:
    """Optional local YOLO weights; COCO weights are not a door detector.

    Legacy door/doorway/porta classes label *inner apertures*. New datasets can
    distinguish door_frame, door_aperture and door_leaf. An outer frame/leaf
    proposal is visual evidence only; it cannot authorize a crossing. Loading
    happens once, outside ROS callbacks. No implicit weight downloads.
    """
    def __init__(self):
        self.model=None;self.error=None
        self.profile=os.getenv('NARA_DOOR_PROFILE','edges')
        if self.profile not in {'edges','calibrated_sim','disabled'}:raise ValueError('Invalid NARA_DOOR_PROFILE')
        self.visual_candidates=[]
        self.blocked_frames=[]
        weights=os.getenv('NARA_DOOR_YOLO_WEIGHTS','')
        if weights:
            try:
                if not Path(weights).is_file():raise ValueError('Arquivo de pesos de portas não encontrado')
                from ultralytics import YOLO
                from nara_inference_budget import configure_detector
                self.model=configure_detector(YOLO(weights,task='detect'))
                if not any(str(name).casefold() in DOOR_CLASSES for name in self.model.names.values()):
                    raise ValueError('Pesos não contêm classe de porta; COCO não é suficiente')
            except (ImportError,OSError,ValueError,RuntimeError) as exc:
                self.model=None;self.error=str(exc)

    def detect(self,rgb,depth,k,transform):
        proposals=None
        if self.model is not None:
            h,w=rgb.shape[:2];proposals=[]
            # Ultralytics numpy input is BGR; ZED packet is RGB.
            for result in self.model.predict(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),conf=.65,verbose=False):
                for box in result.boxes:
                    label=str(self.model.names[int(box.cls.item())]).casefold()
                    if label not in DOOR_CLASSES:continue
                    l,t,r,b=box.xyxy[0].cpu().tolist()
                    component=DOOR_CLASSES[label]
                    item={'bbox':[l/w,t/h,r/w,b/h],'source':'yolo_rgbd_frame',
                          'confidence':float(box.conf.item()),'state':'unknown',
                          'component':component,
                          'leaf_state':'visible_hypothesis' if component=='door_leaf' else 'unknown',
                          'width_basis':'clear_aperture' if component=='clear_aperture' else 'outer_frame'}
                    if component=='door_frame':
                        item['frame_outline']=[[l/w,b/h],[l/w,t/h],[r/w,t/h],[r/w,b/h]]
                    proposals.append(item)
        # Keep the calibrated geometric fallback explicit: the pilot YOLO model
        # misses several simulated doors. It must not disable stronger evidence.
        rgb_proposals=(proposals or [])+(frame_proposals(rgb,self.profile) if self.profile!='disabled' else [])
        depth_proposals=depth_jamb_proposals(depth,k=k,transform=transform,min_width_m=MIN_VISUAL_DOOR_WIDTH_M,max_width_m=MAX_EDGE_DOOR_WIDTH_M) if self.profile=='edges' else []
        measured=detect_doors(rgb,depth,k,transform,proposals=rgb_proposals+depth_proposals,min_width_m=MIN_VISUAL_DOOR_WIDTH_M,max_width_m=MAX_EDGE_DOOR_WIDTH_M)
        # Detection and metric validation are different outputs. A distant,
        # occluded or closed door can be visible without a traversable aperture.
        def overlaps(a,b):
            l,t,r,bottom=a;ll,tt,rr,bb=b
            intersection=max(0,min(r,rr)-max(l,ll))*max(0,min(bottom,bb)-max(t,tt))
            area=(r-l)*(bottom-t);other=(rr-ll)*(bb-tt)
            return intersection/max(1e-9,area+other-intersection)>.35 or intersection/max(1e-9,min(area,other))>.65
        self.visual_candidates=[]
        self.blocked_frames=[]
        for proposal in rgb_proposals:
            # Frame and leaf are different components, even if their boxes overlap.
            if any(overlaps(proposal['bbox'],p['bbox']) and
                   (proposal.get('component')!='door_leaf')==(p.get('component')!='door_leaf')
                   for p in measured+self.visual_candidates):continue
            candidate={**proposal,'label':'folha da porta' if proposal.get('component')=='door_leaf' else 'batente',
                'measurement_state':'unconfirmed',
                'reason':'Vão não medido: profundidade, dois batentes ou abertura ainda não confirmados.'}
            if proposal.get('component')=='door_frame':
                geometry=visual_door_geometry(proposal,depth,k,transform,max_depth_m=MAX_JAMB_DEPTH_M,min_width_m=MIN_VISUAL_DOOR_WIDTH_M,max_width_m=MAX_EDGE_DOOR_WIDTH_M)
                if geometry and geometry.get('frame_outline_3d') is not None:
                    if (proposal.get('source') == 'opencv_rgbd_edges'
                            and not _frame_has_3d_header_or_flanks(
                                depth, k, transform, geometry, proposal['bbox'],
                                outline_2d=proposal.get('frame_outline'),
                            )):
                        continue
                    # A frame can be located while glass/leaf/occlusion prevents
                    # confirming its opening. These fields serve ONLY display;
                    # this candidate is never registered as a navigable portal.
                    candidate.update({key:geometry[key] for key in ('x','y','z','yaw','frame_outline_3d')})
                    candidate.update(frame_geometry_status='jamb_depth_measured',
                                     frame_span_m=geometry['width_m'])
                    _attach_view_geometry(candidate,transform,k,geometry=geometry)
                    blocked = surface_in_measured_passage(depth, k, transform, {**geometry, 'bbox': candidate['bbox']})
                    leaf_detected = blocked is not None
                    if blocked is not None:
                        self.blocked_frames.append(blocked)
                    else:
                        plane = surface_support(depth, k, transform, candidate['bbox'])
                        if plane is not None and surface_spans_frame(plane, geometry):
                            leaf_detected = True
                            self.blocked_frames.append({'bbox':candidate['bbox'], 'state':'unknown'})
                    if (proposal.get('source') == 'opencv_rgbd_edges'
                            and not leaf_detected
                            and not _frame_has_interior_recess(depth, k, transform, geometry, candidate['bbox'])):
                        # Solid non-planar furniture/bookshelf directly behind the
                        # jambs with neither a flat closed door leaf nor doorway recess.
                        continue
                elif proposal.get('source') == 'opencv_rgbd_edges' and (
                    _proposal_has_valid_jamb_depth(proposal, depth)
                    or _proposal_disproved_by_far_depth(proposal, depth, k, transform, max_width_m=MAX_EDGE_DOOR_WIDTH_M)
                ):
                    # Calibrated depth was present on both strips and disproved
                    # door-frame geometry (e.g. floating poster/sign/board,
                    # cross-corridor wall pair, or non-doorway width/height).
                    # Do not emit a bogus door box.
                    continue
            self.visual_candidates.append(candidate)
        for frame in measured:
            blocked = surface_in_measured_passage(depth, k, transform, frame)
            if blocked is not None:
                frame['blocking_surface_measured'] = True
                self.blocked_frames.append(blocked)
        return measured


def _fit_passage_plane(pts, ranges, transform):
    """Fit a vertical plane directly on dense interior doorway points when narrow."""
    pts = np.asarray(pts, dtype=float)
    ranges = np.asarray(ranges, dtype=float)
    transform = np.asarray(transform, dtype=float)
    if (pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 40
            or ranges.ndim != 1 or len(ranges) != len(pts)
            or transform.shape != (4, 4)
            or not np.isfinite(pts).all()
            or not np.isfinite(ranges).all()
            or not np.isfinite(transform).all()):
        return None
    centre = np.median(pts, axis=0)
    try:
        _, axes = np.linalg.eigh(np.cov((pts - centre).T))
    except np.linalg.LinAlgError:
        return None
    normal = axes[:, 0]
    if not np.isfinite(normal).all() or abs(float(normal[2])) > .25:
        return None
    threshold = .03 + .005 * float(np.median(ranges))
    residual = np.abs((pts - centre) @ normal)
    inlier_mask = residual < threshold
    inlier_fraction = float(np.mean(inlier_mask))
    if inlier_fraction < .85 or int(np.count_nonzero(inlier_mask)) < 40:
        return None
    inliers = pts[inlier_mask]
    centre = np.median(inliers, axis=0)
    tangent = np.array([-normal[1], normal[0], 0.], dtype=float)
    t_norm = float(np.linalg.norm(tangent))
    if t_norm < 1e-6:
        return None
    tangent /= t_norm
    u = inliers @ tangent
    u_min, u_max = float(u.min()), float(u.max())
    span_total = u_max - u_min
    if span_total < .45:
        return None
    # Require contiguous horizontal support across dense 15 cm bins so opposite
    # jamb edges with empty air between them never bridge into a fake leaf.
    bin_size = .15
    n_bins = max(3, int(math.ceil(span_total / bin_size)))
    counts, edges = np.histogram(u, bins=n_bins, range=(u_min, u_max))
    min_bin_pts = max(10, int(.06 * len(inliers)))
    dense = counts >= min_bin_pts
    best_lo, best_hi = -1, -1
    run_lo = -1
    for idx, ok in enumerate(dense):
        if ok:
            if run_lo < 0:
                run_lo = idx
            if idx - run_lo > best_hi - best_lo:
                best_lo, best_hi = run_lo, idx
        else:
            run_lo = -1
    if best_lo < 0:
        return None
    bin_w = span_total / n_bins
    best_run_w = float((best_hi - best_lo + 1) * bin_w)
    # A real solid/glass panel must have at least 0.25 m of contiguous horizontal
    # support (>= 2 adjacent dense bins); a single ~14 cm jamb edge never counts.
    if best_run_w < .25 or (best_hi - best_lo + 1) < 2:
        return None
    dense_mask = np.zeros(len(inliers), dtype=bool)
    for idx, ok in enumerate(dense):
        if ok:
            lo_b, hi_b = float(edges[idx]), float(edges[idx + 1])
            dense_mask |= (u >= lo_b - 1e-6) & (u <= hi_b + 1e-6)
    if int(np.count_nonzero(dense_mask)) < 40:
        return None
    dense_pts = inliers[dense_mask]
    dense_u = u[dense_mask]
    centre = np.median(dense_pts, axis=0)
    width = float(dense_u.max() - dense_u.min())
    height = float(np.ptp(dense_pts[:, 2]))
    if not .45 <= width <= 3. or height < .7:
        return None
    camera = np.asarray(transform, dtype=float)[:3, 3]
    if float(np.dot(camera - centre, normal)) < 0.:
        normal = -normal
    return {
        'position': np.round(centre, 4).tolist(),
        'normal': np.round(normal, 5).tolist(),
        'surface_width_m': round(width, 3),
        'surface_height_m': round(height, 3),
        'plane_fit': 'dense_passage_pca',
        'plane_inlier_fraction': round(inlier_fraction, 3),
        'depth_is_door_surface': False,
    }


def surface_in_measured_passage(depth, k, transform, frame, *, max_recess_m=.60):
    """Find a current vertical surface blocking a measured doorway slab."""
    if not isinstance(frame, dict):
        return None
    bbox = frame.get('bbox')
    if not isinstance(bbox, (list, tuple, np.ndarray)) or len(bbox) != 4:
        return None
    try:
        bbox_vals = [float(v) for v in bbox]
        fx = float(frame['x'])
        fy = float(frame['y'])
        fyaw = float(frame['yaw'])
        fwidth = float(frame['width_m'])
    except (KeyError, TypeError, ValueError):
        return None
    if (not all(math.isfinite(v) for v in (*bbox_vals, fx, fy, fyaw, fwidth))
            or fwidth <= 0.0
            or isinstance(max_recess_m, bool)
            or not isinstance(max_recess_m, (int, float))
            or not math.isfinite(float(max_recess_m))
            or float(max_recess_m) <= 0.0):
        return None
    k_arr = np.asarray(k, dtype=float)
    tf_arr = np.asarray(transform, dtype=float)
    if (k_arr.shape != (3, 3) or tf_arr.shape != (4, 4)
            or not np.isfinite(k_arr).all() or not np.isfinite(tf_arr).all()
            or k_arr[0, 0] <= 0.0 or k_arr[1, 1] <= 0.0):
        return None
    outline = np.asarray(frame.get('frame_outline_3d'), dtype=float)
    if outline.shape != (4, 3) or not np.isfinite(outline).all():
        return None
    height, width = depth.shape
    if height <= 0 or width <= 0:
        return None
    left, top, right, bottom = np.clip(bbox_vals, 0., 1.)
    if right <= left or bottom <= top:
        return None
    stride = 1 if (right - left) * width < 40 else 2
    rows, cols = np.mgrid[int(top*height):int(bottom*height):stride, int(left*width):int(right*width):stride]
    ranges = depth[rows, cols]
    valid = np.isfinite(ranges) & (ranges >= .25) & (ranges <= MAX_JAMB_DEPTH_M)
    if np.count_nonzero(valid) < 40:
        return None
    rows, cols, ranges = rows[valid], cols[valid], ranges[valid]
    points = project_pixels(cols, rows, ranges, k_arr, tf_arr)
    if not np.isfinite(points).all():
        return None

    normal = np.array([np.cos(fyaw), np.sin(fyaw)])
    tangent = np.array([-normal[1], normal[0]])
    relative = points[:, :2] - [fx, fy]
    along = relative @ normal
    # Exclude the lintel, ground and uprights before deciding which depth
    # belongs to a possible leaf. A wall beyond the doorway is outside this slab.
    interior = ((np.abs(along) <= max_recess_m) & (np.abs(relative @ tangent) < fwidth/2 - .05)
                & (points[:, 2] > outline[:, 2].min() + .25)
                & (points[:, 2] < outline[:, 2].max() - .25))
    if np.count_nonzero(interior) < 40:
        return None
    # Try the coplanar slice first for recessed/flush leaves; fall back to the
    # full doorway slab so an oblique ajar hinged leaf is not sliced too thin.
    tight = interior & (np.abs(along - np.median(along[interior])) <= .05)
    candidates = [tight] if np.count_nonzero(tight) >= 40 else []
    if np.count_nonzero(interior) > np.count_nonzero(tight):
        candidates.append(interior)
    for selected in candidates:
        hull = cv2.convexHull(np.column_stack((cols[selected], rows[selected])).astype(np.int32))
        hull = cv2.approxPolyDP(hull, 2., True).reshape(-1, 2) / [width, height]
        box = np.r_[hull.min(axis=0), hull.max(axis=0)].tolist()
        polygon = hull.tolist()
        plane = surface_support(depth, k, transform, box, support_polygon=polygon)
        if plane is None and stride == 1:
            plane = _fit_passage_plane(points[selected], ranges[selected], transform)
        if plane is None:
            continue
        if surface_spans_frame(plane, frame, max_recess_m=max_recess_m):
            return {'bbox':box, 'support_polygon':polygon, 'state':'unknown'}
        if surface_blocks_passage(plane, frame, max_recess_m=max_recess_m):
            return {'bbox':box, 'support_polygon':polygon, 'state':'unknown',
                    'obstruction_kind':'partial_or_ajar_surface'}
    return None


def surface_spans_frame(plane, frame, *, max_recess_m=.60):
    """A near vertical surface within the jambs is grounds to ask for help."""
    normal = np.array([np.cos(frame['yaw']), np.sin(frame['yaw'])])
    offset = np.asarray(plane['position'][:2]) - [frame['x'], frame['y']]
    tangent = np.array([-normal[1], normal[0]])
    span = frame['width_m']
    return (abs(np.dot(plane['normal'][:2], normal)) >= .95
            and abs(offset @ normal) <= max_recess_m
            and abs(offset @ tangent) <= .15 * span
            and plane['surface_width_m'] >= .75 * span
            and plane['plane_inlier_fraction'] >= .85)


def surface_blocks_passage(plane, frame, *, max_recess_m=.60):
    """Detect a full, partially closed, or ajar oblique leaf inside the doorway slab."""
    if surface_spans_frame(plane, frame, max_recess_m=max_recess_m):
        return True
    normal = np.array([np.cos(frame['yaw']), np.sin(frame['yaw'])])
    offset = np.asarray(plane['position'][:2]) - [frame['x'], frame['y']]
    tangent = np.array([-normal[1], normal[0]])
    span = frame['width_m']
    alignment = abs(float(np.dot(plane['normal'][:2], normal)))
    return (alignment >= .25
            and abs(offset @ normal) <= max_recess_m
            and abs(offset @ tangent) <= .5 * span
            and plane['surface_width_m'] >= .25 * span
            and plane['plane_inlier_fraction'] >= .80)


DOOR_CLASSES={'door':'clear_aperture','doorway':'clear_aperture','porta':'clear_aperture',
              'door_aperture':'clear_aperture','door_frame':'door_frame','door_leaf':'door_leaf'}
