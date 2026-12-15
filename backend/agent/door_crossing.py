"""Metric doorway crossing within the observed free envelope, no ROS writes."""
import math
import time
import numpy as np
from nara_navigation import footprint_clearance, footprint_is_free
from nara_safety import FOOTPRINT,SAFETY_MARGIN


def crossing_frame(portal,robot_pose):
    nx,ny=math.cos(portal['yaw']),math.sin(portal['yaw'])
    side=1 if nx*(robot_pose[0]-portal['x'])+ny*(robot_pose[1]-portal['y'])>0 else -1
    heading=math.atan2(-side*ny,-side*nx)
    def point(distance):return (portal['x']+distance*nx,portal['y']+distance*ny,heading)
    return side,point


def crossing_entry_distance(portal, side, robot_pose, padding=SAFETY_MARGIN):
    """Keep lateral alignment outside the jambs using the measured standoff."""
    if robot_pose is None:
        return 1.4
    nx, ny = math.cos(portal['yaw']), math.sin(portal['yaw'])
    standoff = side * (nx * (robot_pose[0] - portal['x']) + ny * (robot_pose[1] - portal['y']))
    rotation_radius = math.hypot(max(abs(FOOTPRINT[0]), abs(FOOTPRINT[1])) + padding,
                                 max(abs(FOOTPRINT[2]), abs(FOOTPRINT[3])) + padding)
    return min(1.4, max(rotation_radius + .02, standoff))


def choose_observed_approach(portal,robot_pose,grid,meta,*,padding=SAFETY_MARGIN,diagnostics=None):
    """Choose a known-free observation pose before committing to the aperture.

    A more distant standoff can expose cells hidden in the initial scan. The
    planner still checks the route; no unknown cell is relabelled free.
    """
    side,point=crossing_frame(portal,robot_pose)
    # Prefer the centreline. A bounded side view can reveal scan shadows
    # before the chair commits to turning into the aperture.
    tangent=(-math.sin(portal['yaw']),math.cos(portal['yaw']))
    if diagnostics is not None:
        diagnostics.update(candidate_poses=0, unknown_poses=0, occupied_poses=0, outside_map_poses=0)
    # If the wheelchair is ALREADY at a free, well-aligned frontal observation
    # pose on the departure side (e.g. immediately after approach_door), keep it
    # so cross_door proceeds directly to alignment/crossing without wasting
    # 15-45 s on a redundant Nav2 micro-approach that ages out VLM evidence.
    geom = door_viewing_geometry(portal, robot_pose)
    if (
        geom is not None
        and 1.25 <= geom['normal_standoff_m'] <= 1.85
        and abs(geom['lateral_m']) <= .35
        and geom['incidence_deg'] <= 18.0
        and geom['heading_err_deg'] <= 22.0
        and footprint_clearance(grid, meta['origin'], meta['resolution'], *robot_pose, padding=padding) == 'free'
    ):
        if diagnostics is not None:
            diagnostics['candidate_poses'] += 1
        return (float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2]))
    offsets = (0.,.2,-.2,.4,-.4,.6,-.6,.8,-.8,1.,-1.)
    for offset in offsets:
        for distance in np.arange(1.4,2.41,.2):
            x,y,yaw=point(side*float(distance))
            goal=(x+tangent[0]*offset,y+tangent[1]*offset,yaw)
            status = footprint_clearance(grid,meta['origin'],meta['resolution'],*goal,padding=padding)
            if diagnostics is not None:
                diagnostics['candidate_poses'] += 1
            if status == 'free':
                return goal
            if diagnostics is not None:
                diagnostics[f'{status}_poses'] += 1
    # Narrow-hallway / tight-room fallback when 1.4-2.4 m hits opposite wall
    # or furniture, while still keeping the full padded front bumper >= 12 cm
    # strictly before the doorway plane (never relaxing safety padding).
    bumper_min = max(abs(FOOTPRINT[0]), abs(FOOTPRINT[1])) + padding + .12
    for offset in offsets:
        for distance in (1.30, 1.22):
            if distance < bumper_min - 1e-6:
                continue
            x,y,yaw=point(side*float(distance))
            goal=(x+tangent[0]*offset,y+tangent[1]*offset,yaw)
            status = footprint_clearance(grid,meta['origin'],meta['resolution'],*goal,padding=padding)
            if diagnostics is not None:
                diagnostics['candidate_poses'] += 1
            if status == 'free':
                return goal
            if diagnostics is not None:
                diagnostics[f'{status}_poses'] += 1
    return None


def _free_join(start,end,grid,meta,padding):
    """Conservative sampled swept footprint, including the change in heading."""
    delta=math.atan2(math.sin(end[2]-start[2]),math.cos(end[2]-start[2]))
    radius=math.hypot(max(abs(FOOTPRINT[0]),abs(FOOTPRINT[1]))+padding,
                      max(abs(FOOTPRINT[2]),abs(FOOTPRINT[3]))+padding)
    travel=math.hypot(end[0]-start[0],end[1]-start[1])+radius*abs(delta)
    steps=max(1,math.ceil(travel/(float(meta['resolution'])/2)))
    return all(footprint_is_free(grid,meta['origin'],meta['resolution'],
        start[0]+t*(end[0]-start[0]),start[1]+t*(end[1]-start[1]),start[2]+t*delta,padding=padding)
        for t in np.linspace(0.,1.,steps+1))


def reobservation_angle(portal, pose, grid, meta, view_offset):
    """A short stationary turn that keeps the full chair on the departure side."""
    x, y, yaw = pose
    dx, dy = portal['x'] - x, portal['y'] - y
    facing = math.atan2(dy, dx)
    delta = math.remainder(facing + view_offset - yaw, math.tau)
    if not .12 <= abs(delta) <= .8:
        return None

    # Allow for tracking and stopping error in addition to the motion margin.
    padding = SAFETY_MARGIN + .05
    reach = math.hypot(max(abs(FOOTPRINT[0]), abs(FOOTPRINT[1])) + padding,
                       max(abs(FOOTPRINT[2]), abs(FOOTPRINT[3])) + padding)
    standoff = abs(dx * math.cos(portal['yaw']) + dy * math.sin(portal['yaw']))
    if standoff <= reach:
        return None
    if _free_join(pose, (x, y, yaw + delta), grid, meta, padding):
        return delta
    return None


def recover_observed_exit(node, observe, interrupted, find_exit, *, epoch, deadline):
    """Gather an independent view on the current side, then check the new map."""
    from backend.agent.motion import turn_by_angle

    nav = node.navigation
    for offset in (.35, -.35, 0.):
        if time.monotonic() >= deadline or interrupted():
            break
        observation = observe(require_open=False)
        if observation is None:
            break
        portal, side, point, pose, stamp = observation
        with nav.lock:
            if nav.grid is None or nav.meta is None or not isinstance(nav.version, int):
                break
            version = nav.version
            angle = reobservation_angle(portal, pose, nav.grid, nav.meta, offset)
        if stamp is None or angle is None:
            continue
        turned, _ = turn_by_angle(node, angle, epoch, deadline=deadline, abort=interrupted)
        if not turned:
            break
        until = min(time.monotonic() + 4., deadline)
        while time.monotonic() < until and not interrupted():
            updated = observe(require_open=True)
            if updated is not None and updated[4] is not None and updated[4] > stamp:
                portal, side, point, pose, _ = updated
                with nav.lock:
                    updated_map = nav.version > version and nav.grid is not None and nav.meta is not None
                if updated_map:
                    goal = find_exit(portal, side, pose)
                    if goal is not None:
                        return portal, side, point, pose, goal
            time.sleep(.1)
    return None


def choose_observed_exit(portal,side,grid,meta,*,robot_pose=None,padding=SAFETY_MARGIN,diagnostics=None,
                         aperture_intervals=None):
    """Cross the whole chair; do not require an arbitrary unseen room interior.

    The rear must clear the plane with padding and margin. The minimum also
    passes the visit tracker's 35cm hysteresis, including the 2cm precision goal
    tolerance. Every intermediate footprint remains known free; unknown never
    becomes free. The selected pose is the farthest contiguous supported pose.
    With a current pose, also search off-centre corridors INSIDE the measured
    jambs and check the join from that pose. Nav2 still owns the actual route.
    """
    _,point=crossing_frame(portal,(portal['x']+side*math.cos(portal['yaw']),
                                 portal['y']+side*math.sin(portal['yaw'])))
    step=min(float(meta['resolution']),.05)
    minimum=max(max(0.,-FOOTPRINT[0])+padding+.10,.35)+.02
    offsets=[0.]
    # Doorway tangent points opposite the robot's left axis on the positive side.
    extent=sorted((-side*(FOOTPRINT[2]-padding-.02),-side*(FOOTPRINT[3]+padding+.02)))
    width=portal.get('width_m')
    width_bounds = None
    if robot_pose is not None and isinstance(width,(float,int)) and math.isfinite(width):
        # The robot's left axis is -side times the doorway tangent. Account for
        # the asymmetric wheelchair envelope, padding and 2cm arrival tolerance.
        low,high=-width/2-extent[0],width/2-extent[1]
        width_bounds = (low, high)
        if low <= high + 1e-9:
            offsets = [0.] if low <= 0. <= high else []
            mid = .5 * (low + high)
            if all(abs(mid - existing) > 1e-4 for existing in offsets):
                offsets.append(float(mid))
            offsets.extend(
                offset
                for magnitude in np.arange(step, max(abs(low), abs(high)) + step / 2, step)
                for offset in (float(magnitude), -float(magnitude))
                if low <= offset <= high and all(abs(offset - existing) > 1e-4 for existing in offsets)
            )
        else:
            offsets = []
    if aperture_intervals is not None:
        offsets = [offset for offset in offsets if any(
            iv_lo <= offset + extent[0] and offset + extent[1] <= iv_hi
            for iv_lo, iv_hi in aperture_intervals)]
        for iv_lo, iv_hi in aperture_intervals:
            sub_lo = iv_lo - extent[0]
            sub_hi = iv_hi - extent[1]
            if width_bounds is not None:
                sub_lo = max(sub_lo, width_bounds[0])
                sub_hi = min(sub_hi, width_bounds[1])
            if sub_lo <= sub_hi + 1e-9:
                sub_mid = float(.5 * (sub_lo + sub_hi))
                if all(abs(sub_mid - existing) > 1e-4 for existing in offsets):
                    offsets.append(sub_mid)
    tangent=(-math.sin(portal['yaw']),math.cos(portal['yaw']))
    entry_distance = crossing_entry_distance(portal, side, robot_pose, padding)
    distances = np.linspace(entry_distance, -1.4, math.ceil((entry_distance + 1.4) / step) + 1)
    if diagnostics is not None:
        diagnostics.update(candidate_lanes=len(offsets), join_blocked_lanes=0,
                           unknown_lanes=0, occupied_lanes=0, outside_map_lanes=0)
    for offset in offsets:
        selected=None
        start=point(side*entry_distance)
        start=(start[0]+offset*tangent[0],start[1]+offset*tangent[1],start[2])
        if robot_pose is not None and not _free_join(robot_pose,start,grid,meta,padding):
            if diagnostics is not None:
                diagnostics['join_blocked_lanes'] += 1
            continue
        for distance in distances:
            x,y,yaw=point(side*float(distance))
            goal=(x+offset*tangent[0],y+offset*tangent[1],yaw)
            status=footprint_clearance(grid,meta['origin'],meta['resolution'],*goal,padding=padding)
            if status != 'free':
                if diagnostics is not None and selected is None:
                    diagnostics[f'{status}_lanes'] += 1
                break
            if distance<=-minimum:selected=goal
        if selected is not None:return selected
    return None


def door_viewing_geometry(door, robot_pose):
    """Compute calibrated viewing geometry from robot_pose to a 3D doorway frame.

    Works for both confirmed portals and depth-measured provisional jambs.
    Returns None if geometry is missing, non-finite, or the robot is on the
    doorway plane (ambiguous side).
    """
    if not isinstance(door, dict) or robot_pose is None or len(robot_pose) != 3:
        return None
    try:
        px, py, pyaw = float(door['x']), float(door['y']), float(door['yaw'])
        rx, ry, ryaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (px, py, pyaw, rx, ry, ryaw)):
        return None
    nx, ny = math.cos(pyaw), math.sin(pyaw)
    tx, ty = -ny, nx
    vx, vy = rx - px, ry - py
    signed_n = vx * nx + vy * ny
    if abs(signed_n) < .15:
        return None
    side = 1 if signed_n > 0. else -1
    normal_standoff_m = abs(signed_n)
    lateral_m = vx * tx + vy * ty
    distance_m = math.hypot(vx, vy)
    incidence_deg = math.degrees(math.atan2(abs(lateral_m), normal_standoff_m))
    facing_yaw = math.atan2(py - ry, px - rx)
    square_yaw = math.atan2(-side * ny, -side * nx)
    bearing_rad = math.atan2(math.sin(facing_yaw - ryaw), math.cos(facing_yaw - ryaw))
    bearing_deg = math.degrees(bearing_rad)
    heading_err_deg = abs(bearing_deg)
    is_frontal_standoff = (
        1.20 <= normal_standoff_m <= 1.85
        and abs(lateral_m) <= .35
        and incidence_deg <= 18.0
        and heading_err_deg <= 18.0
    )
    frontal_ready = (
        .90 <= normal_standoff_m <= 2.60
        and incidence_deg <= 35.0
        and heading_err_deg <= 25.0
    )
    return {
        'side': side,
        'signed_normal_m': round(signed_n, 4),
        'normal_standoff_m': round(normal_standoff_m, 4),
        'lateral_m': round(lateral_m, 4),
        'distance_m': round(distance_m, 4),
        'incidence_deg': round(incidence_deg, 2),
        'bearing_deg': round(bearing_deg, 2),
        'heading_err_deg': round(heading_err_deg, 2),
        'facing_yaw': facing_yaw,
        'square_yaw': square_yaw,
        'is_frontal_standoff': is_frontal_standoff,
        'frontal_ready': frontal_ready,
    }


def needs_frontal_inspection(
    door,
    robot_pose,
    *,
    portal_geometry_verified=False,
    max_distance_m=2.5,
    max_incidence_deg=35.0,
    max_heading_err_deg=25.0,
):
    """Return (should_approach, viewing_geometry) for an unconfirmed doorway."""
    geom = door_viewing_geometry(door, robot_pose)
    if geom is None:
        return False, None
    if geom['is_frontal_standoff']:
        return False, geom
    too_far = geom['distance_m'] > max_distance_m
    too_oblique = geom['incidence_deg'] > max_incidence_deg
    misaligned = geom['heading_err_deg'] > max_heading_err_deg
    unverified_vantage = (
        not portal_geometry_verified
        and (geom['distance_m'] > 2.2 or geom['incidence_deg'] > 22.0)
    )
    return bool(too_far or too_oblique or misaligned or unverified_vantage), geom


def _sightline_clear(start_xy, end_xy, grid, meta):
    """Reject standoff poses whose sightline to the doorway front hits occupied cells."""
    origin = meta['origin']
    resolution = float(meta['resolution'])
    dist = math.hypot(end_xy[0] - start_xy[0], end_xy[1] - start_xy[1])
    steps = max(2, math.ceil(dist / max(resolution * .5, .025)))
    h, w = grid.shape
    for t in np.linspace(0., 1., steps + 1):
        wx = start_xy[0] + t * (end_xy[0] - start_xy[0])
        wy = start_xy[1] + t * (end_xy[1] - start_xy[1])
        ix = int(math.floor((wx - origin[0]) / resolution))
        iy = int(math.floor((wy - origin[1]) / resolution))
        if not (0 <= ix < w and 0 <= iy < h):
            return False
        if int(grid[iy, ix]) >= 50:
            return False
    return True


def _footprint_hits_lidar(x, y, yaw, lidar_points_map, padding):
    if lidar_points_map is None or len(lidar_points_map) == 0:
        return False
    pts = np.asarray(lidar_points_map, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2:
        return False
    dx = pts[:, 0] - x
    dy = pts[:, 1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    xmin, xmax, ymin, ymax = FOOTPRINT
    inside = (
        (lx >= xmin - padding) & (lx <= xmax + padding)
        & (ly >= ymin - padding) & (ly <= ymax + padding)
    )
    return bool(np.any(inside))


def _turn_clearance_free(gx, gy, approach_yaw, goal_yaw, grid, meta, padding, *, costmap=None, local_costmap=None):
    """Check whether rotating from approach_yaw into goal_yaw stays collision-free."""
    delta = math.atan2(math.sin(goal_yaw - approach_yaw), math.cos(goal_yaw - approach_yaw))
    if abs(delta) <= .08:
        return True
    for frac in (0.0, .25, .50, .75):
        yaw = approach_yaw + frac * delta
        if footprint_clearance(grid, meta['origin'], meta['resolution'], gx, gy, yaw, padding=padding) != 'free':
            return False
        if costmap is not None:
            cm_grid, cm_meta = costmap
            if footprint_clearance(cm_grid, cm_meta['origin'], cm_meta['resolution'], gx, gy, yaw, padding=padding) != 'free':
                return False
        if local_costmap is not None:
            lcm_grid, lcm_meta = local_costmap
            if footprint_clearance(lcm_grid, lcm_meta['origin'], lcm_meta['resolution'], gx, gy, yaw, padding=padding) == 'occupied':
                return False
    return True


def _select_diverse_candidates(scored, *, limit, min_sep_m):
    """Preserve the #1 ranked pose first, then pick spatially distinct alternatives."""
    if not scored:
        return []
    selected = [scored[0]]
    used = {0}
    for idx in range(1, len(scored)):
        if len(selected) >= limit:
            break
        _, (kx, ky), _ = scored[idx]
        if all(math.hypot(kx - sx, ky - sy) >= min_sep_m for _, (sx, sy), _ in selected):
            selected.append(scored[idx])
            used.add(idx)
    if len(selected) < limit:
        for idx in range(1, len(scored)):
            if len(selected) >= limit:
                break
            if idx not in used:
                selected.append(scored[idx])
    return [pose for _, _, pose in selected]


def compute_frontal_inspection_pose(
    portal,
    robot_pose,
    grid,
    meta,
    *,
    padding=SAFETY_MARGIN,
    costmap=None,
    local_costmap=None,
    min_standoff_m=1.35,
    max_standoff_m=1.65,
    max_incidence_deg=10.0,
    lidar_points_map=None,
    return_candidates=False,
    diagnostics=None,
):
    """Compute a safe frontal standoff pose strictly on the robot's current side.

    Prefers the primary 1.35-1.65 m (+/-10 deg) frontal window with full
    rotational clearance. When narrow corridors, opposite walls, or obstacles
    block the primary window, falls back cleanly to farther corridor-centerline
    standoffs (up to 2.35 m, <=18 deg) or closer safe standoffs (>=1.22 m,
    keeping the full padded front bumper >=12 cm strictly before the doorway
    plane). Unknown cells (-1) are NEVER treated as free, and safety padding is
    NEVER relaxed.
    """
    empty = [] if return_candidates else None
    if grid is None or meta is None:
        return empty
    geom = door_viewing_geometry(portal, robot_pose)
    if geom is None:
        return empty
    side = geom['side']
    px, py, pyaw = float(portal['x']), float(portal['y']), float(portal['yaw'])
    rx, ry, ryaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    nx, ny = math.cos(pyaw), math.sin(pyaw)
    tx, ty = -ny, nx
    rotation_radius = math.hypot(
        max(abs(FOOTPRINT[0]), abs(FOOTPRINT[1])) + padding,
        max(abs(FOOTPRINT[2]), abs(FOOTPRINT[3])) + padding,
    )
    bumper_min_safe = max(abs(FOOTPRINT[0]), abs(FOOTPRINT[1])) + padding + .12
    min_safe = max(float(min_standoff_m), rotation_radius + .05)
    max_safe = float(max_standoff_m)
    if not (math.isfinite(min_safe) and math.isfinite(max_safe)) or min_safe > max_safe + 1e-6:
        return empty
    preferred = .5 * (min_safe + max_safe)
    primary_standoffs = sorted(
        {round(float(d), 3) for d in np.linspace(min_safe, max_safe, 7)},
        key=lambda d: abs(d - preferred),
    )
    max_inc = max(0., min(float(max_incidence_deg), 25.0))
    primary_laterals = (0.0, .06, -.06, .12, -.12, .18, -.18, .24, -.24)
    far_standoffs = tuple(
        d for d in (1.75, 1.90, 2.05, 2.20, 2.35)
        if d > max_safe + 1e-6 and d <= min(2.35, max_safe + .70) + 1e-6
    )
    far_laterals = (0.0, .12, -.12, .24, -.24, .36, -.36, .48, -.48)
    close_standoffs = tuple(
        d for d in (1.30, 1.25, 1.22)
        if bumper_min_safe - 1e-6 <= d < min_safe - 1e-6
    )
    close_laterals = (0.0, .08, -.08, .16, -.16, .24, -.24)

    if diagnostics is not None:
        diagnostics.update(
            candidate_poses=0, free_poses=0, unknown_poses=0, occupied_poses=0,
            outside_map_poses=0, costmap_rejected=0, sightline_rejected=0, lidar_rejected=0,
        )
    door_front = (px + side * .25 * nx, py + side * .25 * ny)
    seen_coords = set()

    def _eval_tier(tier_idx, standoffs, laterals, inc_limit, min_allowed_n):
        found = []
        for d_n in standoffs:
            for u in laterals:
                key = (round(d_n, 3), round(u, 3))
                if key in seen_coords:
                    continue
                inc = math.degrees(math.atan2(abs(u), d_n))
                if inc > inc_limit + 1e-6:
                    continue
                seen_coords.add(key)
                gx = px + side * d_n * nx + u * tx
                gy = py + side * d_n * ny + u * ty
                signed_n = side * ((gx - px) * nx + (gy - py) * ny)
                if signed_n < min_allowed_n - 1e-6:
                    continue
                gyaw = math.atan2(py - gy, px - gx)
                if diagnostics is not None:
                    diagnostics['candidate_poses'] += 1
                status = footprint_clearance(grid, meta['origin'], meta['resolution'], gx, gy, gyaw, padding=padding)
                if status != 'free':
                    if diagnostics is not None:
                        diagnostics[f'{status}_poses'] = diagnostics.get(f'{status}_poses', 0) + 1
                    continue
                if costmap is not None:
                    cm_grid, cm_meta = costmap
                    if footprint_clearance(cm_grid, cm_meta['origin'], cm_meta['resolution'], gx, gy, gyaw, padding=padding) != 'free':
                        if diagnostics is not None:
                            diagnostics['costmap_rejected'] += 1
                        continue
                if local_costmap is not None:
                    lcm_grid, lcm_meta = local_costmap
                    if footprint_clearance(lcm_grid, lcm_meta['origin'], lcm_meta['resolution'], gx, gy, gyaw, padding=padding) == 'occupied':
                        if diagnostics is not None:
                            diagnostics['costmap_rejected'] += 1
                        continue
                if not _sightline_clear((gx, gy), door_front, grid, meta):
                    if diagnostics is not None:
                        diagnostics['sightline_rejected'] += 1
                    continue
                if _footprint_hits_lidar(gx, gy, gyaw, lidar_points_map, padding):
                    if diagnostics is not None:
                        diagnostics['lidar_rejected'] += 1
                    continue
                if diagnostics is not None:
                    diagnostics['free_poses'] += 1
                travel = math.hypot(gx - rx, gy - ry)
                approach_yaw = math.atan2(gy - ry, gx - rx) if travel > .25 else ryaw
                turn_ok = _turn_clearance_free(
                    gx, gy, approach_yaw, gyaw, grid, meta, padding,
                    costmap=costmap, local_costmap=local_costmap,
                )
                center_dist = math.hypot(d_n - preferred, 1.5 * u)
                if tier_idx == 0 and turn_ok:
                    tier_priority = 0
                elif tier_idx == 1 and turn_ok:
                    tier_priority = 1
                elif tier_idx == 0:
                    tier_priority = 2
                elif tier_idx == 1:
                    tier_priority = 3
                else:
                    tier_priority = 4 if turn_ok else 5
                rank = (
                    tier_priority,
                    round(center_dist, 4),
                    round(abs(d_n - preferred), 4),
                    round(abs(u), 4),
                    round(travel, 4),
                )
                found.append((rank, (float(d_n), float(u)), (float(gx), float(gy), float(gyaw))))
        return found

    candidates = _eval_tier(0, primary_standoffs, primary_laterals, max_inc, min_safe)
    # When return_candidates=True (Nav2 multi-candidate path_cost search), when
    # the primary [1.35, 1.65] window is blocked, or when every primary pose lacks
    # turn-in clearance, also evaluate safe fallback tiers.
    if return_candidates or not any(item[0][0] == 0 for item in candidates):
        candidates.extend(_eval_tier(1, far_standoffs, far_laterals, max(max_inc, 18.0), max_safe))
        if return_candidates or not candidates:
            candidates.extend(_eval_tier(2, close_standoffs, close_laterals, max(max_inc, 15.0), bumper_min_safe))

    candidates.sort(key=lambda item: item[0])
    ordered = _select_diverse_candidates(candidates, limit=12, min_sep_m=.14)
    if return_candidates:
        return ordered
    return ordered[0] if ordered else None


def compute_corridor_advance_pose(
    portal,
    robot_pose,
    grid,
    meta,
    *,
    padding=SAFETY_MARGIN,
    costmap=None,
    standoff_m=1.50,
    min_progress_m=.80,
    min_side_clearance_m=1.25,
    lidar_points_map=None,
    return_candidates=False,
):
    """Compute a safe known-free intermediate pose advancing toward frontal standoff.

    Used when a doorway is observed down a corridor (e.g. 5-7 m away via ZED 2i)
    beyond the current 2D SLAM free-space horizon. Strictly stays inside known-free
    SLAM/costmap space on the robot's current side of the doorway (never enters
    unknown cells and never approaches the unconfirmed threshold).
    """
    empty = [] if return_candidates else None
    if grid is None or meta is None:
        return empty
    geom = door_viewing_geometry(portal, robot_pose)
    if geom is None:
        return empty
    side = geom['side']
    px, py, pyaw = float(portal['x']), float(portal['y']), float(portal['yaw'])
    rx, ry = float(robot_pose[0]), float(robot_pose[1])
    nx, ny = math.cos(pyaw), math.sin(pyaw)
    ideal_x = px + side * float(standoff_m) * nx
    ideal_y = py + side * float(standoff_m) * ny
    dx, dy = ideal_x - rx, ideal_y - ry
    total_dist = math.hypot(dx, dy)
    if total_dist < float(min_progress_m) + .25:
        return empty
    ux, uy = dx / total_dist, dy / total_dist
    vx, vy = -uy, ux
    candidates = []
    # Walk from furthest toward the robot so each hop maximizes observed progress.
    for frac in (.90, .82, .74, .66, .58, .50, .42, .34, .26):
        step_dist = total_dist * frac
        if step_dist < float(min_progress_m):
            continue
        for lat in (0.0, .15, -.15, .30, -.30, .50, -.50, .75, -.75):
            gx = rx + step_dist * ux + lat * vx
            gy = ry + step_dist * uy + lat * vy
            signed_n = side * ((gx - px) * nx + (gy - py) * ny)
            if signed_n < float(min_side_clearance_m):
                continue
            gyaw = math.atan2(ideal_y - gy, ideal_x - gx)
            if footprint_clearance(grid, meta['origin'], meta['resolution'], gx, gy, gyaw, padding=padding) != 'free':
                continue
            if costmap is not None:
                cm_grid, cm_meta = costmap
                if footprint_clearance(cm_grid, cm_meta['origin'], cm_meta['resolution'], gx, gy, gyaw, padding=padding) != 'free':
                    continue
            if _footprint_hits_lidar(gx, gy, gyaw, lidar_points_map, padding):
                continue
            rem = math.hypot(ideal_x - gx, ideal_y - gy)
            candidates.append(((round(rem, 3), round(abs(lat), 3)), (float(gx), float(gy)), (float(gx), float(gy), float(gyaw))))
    candidates.sort(key=lambda item: item[0])
    ordered = _select_diverse_candidates(candidates, limit=8, min_sep_m=.25)
    if return_candidates:
        return ordered
    return ordered[0] if ordered else None


def path_stays_on_side(points_xy, portal, side, *, half_span_m=1.2, min_clearance_m=.35):
    """Verify every waypoint stays strictly on the departure side of an unconfirmed door."""
    if not points_xy or side not in (-1, 1):
        return False
    try:
        px, py, pyaw = float(portal['x']), float(portal['y']), float(portal['yaw'])
    except (KeyError, TypeError, ValueError):
        return False
    if not all(math.isfinite(v) for v in (px, py, pyaw)):
        return False
    nx, ny = math.cos(pyaw), math.sin(pyaw)
    tx, ty = -ny, nx
    span = portal.get('width_m') or portal.get('frame_span_m')
    if isinstance(span, (int, float)) and math.isfinite(span) and span > .4:
        half_span = max(float(half_span_m), float(span) * .5)
    else:
        half_span = float(half_span_m)
    for point in points_xy:
        if len(point) < 2:
            return False
        x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        dx, dy = x - px, y - py
        signed_n = side * (dx * nx + dy * ny)
        lateral = abs(dx * tx + dy * ty)
        if lateral <= half_span + .60 and signed_n < min_clearance_m:
            return False
        if lateral <= half_span + 1.20 and signed_n <= 0.:
            return False
    return True


def match_door_by_geometry(reference_geom, candidates, *, frame_id=None, max_dist_m=.65, max_sin_dyaw=.40):
    """Re-associate a doorway across jamb-* -> portal-* upgrades by 3D plane geometry.

    Fails closed (returns None) when >1 distinct doorway matches ambiguously.
    """
    if not isinstance(reference_geom, dict):
        return None
    try:
        rx, ry = float(reference_geom['x']), float(reference_geom['y'])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(rx) and math.isfinite(ry)):
        return None
    ryaw = reference_geom.get('yaw')
    has_ryaw = isinstance(ryaw, (int, float)) and not isinstance(ryaw, bool) and math.isfinite(ryaw)
    matches = []
    for cand in candidates or ():
        if not isinstance(cand, dict):
            continue
        if frame_id is not None and cand.get('frame_id') not in {None, frame_id}:
            continue
        cx, cy = cand.get('x'), cand.get('y')
        if not (isinstance(cx, (int, float)) and isinstance(cy, (int, float))
                and not isinstance(cx, bool) and not isinstance(cy, bool)
                and math.isfinite(cx) and math.isfinite(cy)):
            continue
        dist = math.hypot(cx - rx, cy - ry)
        if dist > max_dist_m:
            continue
        cyaw = cand.get('yaw')
        if has_ryaw and isinstance(cyaw, (int, float)) and not isinstance(cyaw, bool) and math.isfinite(cyaw):
            if abs(math.sin(float(cyaw) - float(ryaw))) > max_sin_dyaw:
                continue
        matches.append((dist, cand))
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0][1]
    confirmed = [
        (d, c) for d, c in matches
        if c.get('portal_geometry_verified') or c.get('tracking_status') == 'confirmed'
    ]
    if len(confirmed) == 1:
        winner = confirmed[0][1]
        # Allow upgrading when all other matches are provisional overlays of the SAME frame.
        if all(
            c is winner or (
                not (c.get('portal_geometry_verified') or c.get('tracking_status') == 'confirmed')
                and math.hypot(c['x'] - winner['x'], c['y'] - winner['y']) <= .35
            )
            for _, c in matches
        ):
            return winner
    return None


def lidar_doorway_pass_through(
    portal,
    robot_pose,
    safety_rays,
    *,
    side=None,
    min_past_m=.45,
    slab_half_m=.45,
    min_clear_rays=4,
    rays_in_map_frame=False,
):
    """Evaluate live 2D LiDAR rays through a doorway slab in map coordinates.

    Vetoes immediately on ANY blocking hit inside |along| <= slab_half_m within
    the doorway inner span. Requires >= min_clear_rays and >= 70% crossing rays
    passing >= min_past_m beyond the doorway plane for 'clear_pass_through'.
    """
    fail = {'status': 'insufficient_rays', 'blocking_hits': 0, 'clear_rays': 0, 'total_crossing_rays': 0}
    if not isinstance(portal, dict) or not isinstance(safety_rays, dict) or robot_pose is None or len(robot_pose) != 3:
        return fail
    try:
        px, py, pyaw = float(portal['x']), float(portal['y']), float(portal['yaw'])
        width = float(portal.get('width_m') or portal.get('frame_span_m') or 0.)
        rx, ry, ryaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    except (KeyError, TypeError, ValueError):
        return fail
    if not all(math.isfinite(v) for v in (px, py, pyaw, width, rx, ry, ryaw)) or width < .6:
        return fail
    origin_raw = safety_rays.get('origin')
    ends_raw = safety_rays.get('ends')
    hits_raw = safety_rays.get('hits')
    if (
        origin_raw is None
        or ends_raw is None
        or hits_raw is None
        or len(origin_raw) < 2
        or len(ends_raw) == 0
        or len(ends_raw) != len(hits_raw)
    ):
        return fail
    nx, ny = math.cos(pyaw), math.sin(pyaw)
    tx, ty = -ny, nx
    if side is None:
        signed_r = (rx - px) * nx + (ry - py) * ny
        if abs(signed_r) < .15:
            return fail
        side = 1 if signed_r > 0. else -1
    through_x, through_y = -side * nx, -side * ny
    if rays_in_map_frame:
        ox, oy = float(origin_raw[0]), float(origin_raw[1])
        ends = np.asarray(ends_raw, dtype=float)
    else:
        c, s = math.cos(ryaw), math.sin(ryaw)
        ox = rx + c * float(origin_raw[0]) - s * float(origin_raw[1])
        oy = ry + s * float(origin_raw[0]) + c * float(origin_raw[1])
        arr = np.asarray(ends_raw, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2:
            return fail
        ends = np.column_stack((
            rx + c * arr[:, 0] - s * arr[:, 1],
            ry + s * arr[:, 0] + c * arr[:, 1],
        ))
    hits = np.asarray(hits_raw, dtype=bool)
    if ends.ndim != 2 or ends.shape[1] < 2 or not np.isfinite(ends[:, :2]).all():
        return fail
    # Express origin & ray endpoints in doorway coordinates (along through-normal, lateral along tangent).
    o_along = (ox - px) * through_x + (oy - py) * through_y
    o_lat = (ox - px) * tx + (oy - py) * ty
    if o_along >= -.15:
        return fail
    e_along = (ends[:, 0] - px) * through_x + (ends[:, 1] - py) * through_y
    e_lat = (ends[:, 0] - px) * tx + (ends[:, 1] - py) * ty
    # Exclude the doorway jamb posts + oblique triangulation reveal thickness
    # (12-25 cm per side) so laser hits on the jamb posts never falsely veto an
    # open doorway, while still catching any leaf or obstacle across the full
    # central passage core.
    jamb_margin = min(.25, max(.12, .14 * width))
    half_inner = max(.15, width * .5 - jamb_margin)
    half_block = max(.18, width * .5 - jamb_margin)

    blocking_hits = 0
    clear_rays = 0
    total_crossing = 0
    for ea, el, is_hit in zip(e_along, e_lat, hits):
        if is_hit and abs(ea) <= slab_half_m and abs(el) <= half_block:
            blocking_hits += 1
        denom = ea - o_along
        if denom <= 1e-6:
            continue
        t_plane = (0. - o_along) / denom
        if t_plane <= 0.:
            continue
        lat_at_plane = o_lat + t_plane * (el - o_lat)
        if abs(lat_at_plane) <= half_inner:
            total_crossing += 1
            if not (is_hit and abs(ea) <= slab_half_m) and ea >= min_past_m:
                clear_rays += 1
    if blocking_hits > 0:
        return {
            'status': 'blocked_barrier',
            'blocking_hits': blocking_hits,
            'clear_rays': clear_rays,
            'total_crossing_rays': total_crossing,
        }
    if clear_rays >= min_clear_rays and total_crossing > 0 and (clear_rays / total_crossing) >= .70:
        return {
            'status': 'clear_pass_through',
            'blocking_hits': 0,
            'clear_rays': clear_rays,
            'total_crossing_rays': total_crossing,
        }
    return {
        'status': 'insufficient_rays',
        'blocking_hits': 0,
        'clear_rays': clear_rays,
        'total_crossing_rays': total_crossing,
    }
