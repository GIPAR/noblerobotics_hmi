"""Room partitions and visual doorway measurements, using observed geometry only.

Partition labels are temporary; SemanticMemory supplies persistent place IDs.
A visible doorway is a hypothesis until its two jambs have metric support.
"""
import math
import cv2
import numpy as np
from nara_mapping import project_pixels

MIN_VISUAL_DOOR_WIDTH_M = .55
MIN_WHEELCHAIR_DOOR_WIDTH_M = .80


def partition_rooms(grid, meta, portals=()):
    free=((grid>=0)&(grid<25)).astype(np.uint8)
    free=free.copy()
    origin=np.asarray(meta['origin']);resolution=meta['resolution']
    for portal in portals:
        if portal.get('kind')!='visual_rgbd_door':continue
        tangent=np.array([-math.sin(portal['yaw']),math.cos(portal['yaw'])])
        center=np.array([portal['x'],portal['y']])
        a,b=[np.rint((center+sign*tangent*(portal['width_m']/2+.15)-origin)/resolution).astype(int) for sign in (-1,1)]
        cv2.line(free,tuple(a),tuple(b),0,max(1,round(.15/resolution)))
    # Wide free-space cores separate rooms joined by narrow entrances. These
    # boundaries do not themselves prove that an architectural door exists.
    distance=cv2.distanceTransform(free,cv2.DIST_L2,5)*resolution
    core=(distance>.8).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(core,8)
    markers=np.zeros(grid.shape,np.int32);markers[free==0]=1
    next_label=2
    for label in range(1,count):
        if stats[label,cv2.CC_STAT_AREA]*resolution**2<.6:continue
        markers[labels==label]=next_label;next_label+=1
    # Fallback secondary core for narrow corridors or cluttered small rooms
    # (<= 1.6 m clearance) bounded by walls and/or confirmed portals.
    free_count,free_labels=cv2.connectedComponents(free,8)
    for component in range(1,free_count):
        comp_mask=free_labels==component
        if np.any(markers[comp_mask]>=2):continue
        secondary=(comp_mask&(distance>.45)).astype(np.uint8)
        sec_count,sec_labels,sec_stats,_=cv2.connectedComponentsWithStats(secondary,8)
        for sec_label in range(1,sec_count):
            if sec_stats[sec_label,cv2.CC_STAT_AREA]*resolution**2<.35:continue
            markers[sec_labels==sec_label]=next_label;next_label+=1
    if next_label==2:return np.zeros(grid.shape,np.int32)
    # Simultaneous geodesic growth from all wide-space cores. Each iteration
    # advances one free cell; an occupied/unknown cell cannot transmit a label.
    # This avoids a background watershed seed absorbing corridor boundary cells.
    markers[free==0]=0
    kernel=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    while True:
        expanded=cv2.dilate(markers.astype(np.float32),kernel).astype(np.int32)
        fill=(markers==0)&(free>0)&(expanded>0)
        if not fill.any():break
        markers[fill]=expanded[fill]
    return markers


def label_at(labels,meta,point):
    ix,iy=np.floor((np.asarray(point[:2])-meta['origin'])/meta['resolution']).astype(int)
    if 0<=iy<labels.shape[0] and 0<=ix<labels.shape[1]:return int(labels[iy,ix])
    return 0


def object_place_label(labels,meta,point,camera_pose=None):
    label=label_at(labels,meta,point)
    if label:return label
    # A table/sofa/panel occupies its XY cell. Check nearby observed floor on the
    # viewing side (up to 1.2 m for deep sofas/tables, capped strictly on the
    # object-to-camera segment), rather than assigning every visible object to
    # the camera room.
    base=np.asarray(point[:2],dtype=float)
    if camera_pose is not None:
        toward=np.asarray([camera_pose['x']-point[0],camera_pose['y']-point[1]],dtype=float)
        length=float(np.linalg.norm(toward))
        if length>=1e-6:
            toward/=length
            max_step = max(0.65, min(1.25, length - 0.15))
            for offset in (.15,.3,.45,.6,.8,1.0,1.2):
                if offset > max_step + 1e-6:
                    break
                label=label_at(labels,meta,base+toward*offset)
                if label:return label
    # Fallback to an unambiguous local 4-direction floor neighborhood when the
    # single ray toward the latest camera pose hits an obstacle or wall edge.
    found=set()
    for direction in ((1.,0.),(-1.,0.),(0.,1.),(0.,-1.)):
        step=np.asarray(direction,dtype=float)
        for offset in (.15,.3,.45,.65):
            nearby=label_at(labels,meta,base+step*offset)
            if nearby:
                found.add(nearby)
                break
    return next(iter(found)) if len(found)==1 else 0


def is_portal_jamb_surface(instance, portals, *, frame_id=None):
    """Reject thin planar patches collapsing onto a confirmed portal's jamb column.

    Purely metric and scenario-agnostic: compares the measured 3D patch against
    each confirmed portal's rebased frame outline and upright jamb prisms.
    """
    if not portals or not isinstance(instance, dict):
        return False
    try:
        points = np.asarray(instance.get('points', []), dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 12 or not np.isfinite(points).all():
            return False
        centered = points - points.mean(axis=0)
        _, axes = np.linalg.eigh(np.cov(centered.T))
        projected = centered @ axes
        extents = np.percentile(projected, 95, axis=0) - np.percentile(projected, 5, axis=0)
        if float(np.min(extents)) >= .04:
            return False
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return False

    for portal in portals:
        if not isinstance(portal, dict) or portal.get('tracking_status') != 'confirmed':
            continue
        if frame_id and portal.get('frame_id') and portal['frame_id'] != frame_id:
            continue
        try:
            px, py, yaw, width = (float(portal[k]) for k in ('x', 'y', 'yaw', 'width_m'))
            if not all(math.isfinite(v) for v in (px, py, yaw, width)) or width <= 0.:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        center = np.array([px, py], dtype=float)
        normal = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
        tangent = np.array([-math.sin(yaw), math.cos(yaw)], dtype=float)
        half_width = width * .5
        outline = portal_frame_outline(portal)
        if outline is not None:
            rel_outline = outline[:, :2] - center
            outline_n = rel_outline @ normal
            outline_t = np.abs(rel_outline @ tangent)
            outer_half_width = max(half_width, float(np.max(outline_t)))
            n_min = min(0., float(np.min(outline_n))) - .25
            n_max = max(0., float(np.max(outline_n))) + .25
            z_min = float(np.min(outline[:, 2])) - .10
            z_max = float(np.max(outline[:, 2])) + .10
        else:
            outer_half_width = half_width + .20
            n_min, n_max = -.25, .25
            z_min, z_max = -.05, 2.60
        rel = points[:, :2] - center
        n_coord = rel @ normal
        t_coord = rel @ tangent
        z_coord = points[:, 2]
        in_depth_and_z = (n_coord >= n_min) & (n_coord <= n_max) & (z_coord >= z_min) & (z_coord <= z_max)
        lat_lo = max(0., half_width - .08)
        lat_hi = outer_half_width + .12
        for sign in (-1., 1.):
            in_jamb = in_depth_and_z & (sign * t_coord >= lat_lo) & (sign * t_coord <= lat_hi)
            if float(np.mean(in_jamb)) >= .80:
                return True
    return False


def _is_oblique_or_far_observation(item):
    """Return True when a doorway observation was taken at steep incidence or long range."""
    if not isinstance(item, dict):
        return False
    if item.get('view_regime') == 'oblique_or_far' or item.get('needs_frontal_inspection') is True:
        return True
    incidence = item.get('incidence_deg')
    if isinstance(incidence, (int, float)) and not isinstance(incidence, bool) and math.isfinite(incidence):
        if abs(float(incidence)) >= 35.:
            return True
    rng = item.get('range_m')
    if isinstance(rng, (int, float)) and not isinstance(rng, bool) and math.isfinite(rng):
        if float(rng) >= 3.5:
            return True
    return False


def compatible_portal_geometry(observation, portal):
    """Compare measured centers, unoriented planes and spans in one frame.

    Preserves smooth portal identity when approaching a doorway from an oblique
    corridor viewpoint (~70 deg) to a close frontal viewpoint (0 deg), accounting
    for physical wall/jamb thickness along the doorway normal and range-dependent
    far-jamb variance, while keeping strict partial-leaf separation on frontal
    observations.
    """
    keys = ('x', 'y', 'yaw', 'width_m')
    if any(not isinstance(item.get(key), (int, float)) or isinstance(item.get(key), bool)
           or not math.isfinite(item[key])
           for item in (observation, portal) for key in keys):
        return False
    dx = float(observation['x']) - float(portal['x'])
    dy = float(observation['y']) - float(portal['y'])
    dist = math.hypot(dx, dy)
    sin_dyaw = abs(math.sin(float(observation['yaw']) - float(portal['yaw'])))
    w_obs, w_port = float(observation['width_m']), float(portal['width_m'])
    dwidth = abs(w_obs - w_port)

    obs_oblique = _is_oblique_or_far_observation(observation)
    port_oblique = _is_oblique_or_far_observation(portal)
    # Use the more frontal observation's plane orientation as reference when available.
    ref_yaw = float(observation['yaw']) if (port_oblique and not obs_oblique) else float(portal['yaw'])
    c, s = math.cos(ref_yaw), math.sin(ref_yaw)
    dn = abs(dx * c + dy * s)
    dt = abs(-dx * s + dy * c)

    if obs_oblique or port_oblique:
        if not (dn <= .45 and dt <= .50 and dist <= .60 and sin_dyaw < .45 and dwidth < .40):
            return False
        if max(w_obs, w_port) <= 1e-6 or min(w_obs, w_port) / max(w_obs, w_port) < .72:
            return False
        if dwidth >= .30 and (partial_outer_frame(portal, observation) or partial_outer_frame(observation, portal)):
            return False
        return True

    within_center = dist < .35 or (dn <= .48 and dt <= .35 and dist <= .56)
    return bool(within_center and sin_dyaw < .35 and dwidth < .30)


def portal_frame_outline(door, *, inner_uprights=False):
    outline = np.asarray(door.get('frame_outline_3d'), dtype=float)
    if outline.shape != (4, 3) or not np.isfinite(outline).all():
        return None
    if inner_uprights:
        jambs = np.asarray(door.get('jambs'), dtype=float)
        if door.get('width_basis') != 'clear_aperture' or jambs.shape != (2, 3) or not np.isfinite(jambs).all():
            return None
        outline = outline.copy()
        outline[:, :2] = jambs[[0, 0, 1, 1], :2]
    anchor = door.get('anchor_pose')
    if anchor:
        angle = door['yaw'] - anchor['yaw']
        c, s = math.cos(angle), math.sin(angle)
        outline = outline.copy()
        outline[:, :2] = (outline[:, :2] - [anchor['x'], anchor['y']]) @ [[c, s], [-s, c]] + [door['x'], door['y']]
    return outline


def same_outer_jambs(first, second):
    """Compare both measured outer columns, independent of which side was observed."""
    a, b = portal_frame_outline(first), portal_frame_outline(second)
    if a is None or b is None:
        return False
    a, b = (outline[:, :2].reshape(2, 2, 2).mean(axis=1) for outline in (a, b))
    if min(math.dist(*a), math.dist(*b)) < .5:
        return False
    oblique_pair = _is_oblique_or_far_observation(first) or _is_oblique_or_far_observation(second)
    if oblique_pair:
        if all(isinstance(item.get('yaw'), (int, float)) and not isinstance(item.get('yaw'), bool)
               and math.isfinite(item['yaw']) for item in (first, second)):
            if abs(math.sin(float(first['yaw']) - float(second['yaw']))) >= .45:
                return False
        tol = .38
    else:
        tol = .12
    return any(max(math.dist(left, right) for left, right in zip(a, ordered)) <= tol
               for ordered in (b, b[::-1]))


def partial_outer_frame(frame, candidate):
    """A coplanar subspan with one shared column can be part of a moving leaf."""
    outer, inner = portal_frame_outline(frame), portal_frame_outline(candidate)
    if outer is None or inner is None:
        return False
    a, b = outer[:, :2].reshape(2, 2, 2).mean(axis=1)
    columns = inner[:, :2].reshape(2, 2, 2).mean(axis=1)
    span = math.dist(a, b)
    if span < .5 or math.dist(*columns) < .5:
        return False
    tangent = (b - a) / span
    offsets = columns - a
    start, end = sorted(offsets @ tangent)
    same_plane = np.max(np.abs(offsets @ [-tangent[1], tangent[0]])) <= .12
    same_height = abs(outer[:, 2].max() - inner[:, 2].max()) <= .18
    return bool(same_plane and same_height and (
        (abs(start) <= .12 and .12 < end < span - .12)
        or (.12 < start < span - .12 and abs(end - span) <= .12)))


def matching_portals(observation, portals, frame_id):
    """Prefer the measured outer frame over its fragments without widening its aperture."""
    local = [portal for portal in portals if portal.get('frame_id') == frame_id]
    matches = [portal for portal in local if compatible_portal_geometry(observation, portal)]
    if matches:
        exact = [portal for portal in local if portal.get('tracking_status') == 'confirmed'
                 and same_outer_jambs(observation, portal)]
        if len(exact) == 1:
            frame = exact[0]
            if all(portal is frame or partial_outer_frame(frame, portal)
                   or (portal.get('tracking_status') != 'confirmed' and same_outer_jambs(frame, portal))
                   for portal in matches):
                return [portal for portal in matches if portal is frame]
    return matches


def canonical_portal_cluster(
    observation,
    matches,
    *,
    max_sep_m=0.45,
    max_sin_dyaw=0.30,
    max_dw_m=0.35,
    normal_drift_max_m=0.65,
    tangent_drift_max_m=0.35,
    drift_max_dw_m=0.28,
):
    """Resolve a tight SLAM-drift duplicate cluster to one canonical portal, or None if ambiguous.

    Two genuinely distinct doorways (separated laterally, perpendicular, or
    incompatible widths) return None so ambiguity is strictly preserved.
    When SLAM drift creates duplicate confirmed records of the same doorway
    (either <= 0.45 m apart, or <= 0.65 m normal-axis drift with <= 0.32 m
    lateral shift, same wall orientation, near-identical width <= 0.18 m, and
    multi-frame confirmed history on both records), pick the best-observed
    confirmed record rather than stranding the live doorway as jamb-*.
    """
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    for idx, first in enumerate(matches):
        try:
            fx, fy, fyaw = float(first['x']), float(first['y']), float(first['yaw'])
            if not all(math.isfinite(v) for v in (fx, fy, fyaw)):
                return None
        except (KeyError, TypeError, ValueError):
            return None
        fw = first.get('width_m')
        f_confirmed_multi = (
            first.get('tracking_status') == 'confirmed'
            and len(first.get('observation_stamps', ())) >= 2
        )
        fc, fs = math.cos(fyaw), math.sin(fyaw)
        for second in matches[idx + 1:]:
            try:
                sx, sy, syaw = float(second['x']), float(second['y']), float(second['yaw'])
                if not all(math.isfinite(v) for v in (sx, sy, syaw)):
                    return None
            except (KeyError, TypeError, ValueError):
                return None
            dx, dy = fx - sx, fy - sy
            dist = math.hypot(dx, dy)
            sin_dyaw = abs(math.sin(fyaw - syaw))
            sw = second.get('width_m')
            dw = None
            if (
                isinstance(fw, (int, float)) and not isinstance(fw, bool) and math.isfinite(fw)
                and isinstance(sw, (int, float)) and not isinstance(sw, bool) and math.isfinite(sw)
            ):
                dw = abs(float(fw) - float(sw))
            tight_ok = (
                dist <= max_sep_m
                and sin_dyaw < max_sin_dyaw
                and (dw is None or dw <= max_dw_m)
            )
            if tight_ok:
                continue
            s_confirmed_multi = (
                second.get('tracking_status') == 'confirmed'
                and len(second.get('observation_stamps', ())) >= 2
            )
            dn = abs(dx * fc + dy * fs)
            dt = abs(-dx * fs + dy * fc)
            normal_drift_ok = (
                f_confirmed_multi
                and s_confirmed_multi
                and dn <= normal_drift_max_m
                and dt <= tangent_drift_max_m
                and dist <= max(max_sep_m, math.hypot(normal_drift_max_m, tangent_drift_max_m))
                and sin_dyaw < min(0.25, max_sin_dyaw)
                and dw is not None
                and dw <= drift_max_dw_m
            )
            if not normal_drift_ok:
                return None

    ox = observation.get('x') if isinstance(observation, dict) else None
    oy = observation.get('y') if isinstance(observation, dict) else None
    has_obs_xy = isinstance(ox, (int, float)) and isinstance(oy, (int, float)) and math.isfinite(ox) and math.isfinite(oy)

    def _rank(portal):
        confirmed = 1 if portal.get('tracking_status') == 'confirmed' else 0
        obs_count = len(portal.get('observation_stamps', ()))
        ev_count = len(portal.get('evidence_ids', ()))
        dist = math.hypot(float(portal['x']) - float(ox), float(portal['y']) - float(oy)) if has_obs_xy else 0.0
        pid = str(portal.get('id', ''))
        pnum = int(pid.split('-')[-1]) if pid.startswith('portal-') and pid.split('-')[-1].isdigit() else 999999
        return (-confirmed, -obs_count, -ev_count, round(dist, 4), pnum)

    return min(matches, key=_rank)


def is_confirmed_slam_drift_cluster(matches, *, max_dw_m=0.15, max_sin_dyaw=0.25):
    """Return True iff matches are confirmed multi-frame SLAM-drift duplicates of one doorway.

    Strictly rejects unconfirmed/synthetic 0-stamp portals and partial-leaf width
    mismatches (|dw| > 0.15 m), preserving genuine doorway ambiguity while unblocking
    real SLAM-drifted confirmed duplicate portals.
    """
    if not matches or len(matches) < 2:
        return False
    for portal in matches:
        if portal.get('tracking_status') != 'confirmed':
            return False
        if len(portal.get('observation_stamps', ())) < 2:
            return False
        w = portal.get('width_m')
        if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w)):
            return False
    return (
        canonical_portal_cluster(
            {},
            matches,
            max_sin_dyaw=max_sin_dyaw,
            max_dw_m=max_dw_m,
            drift_max_dw_m=max_dw_m,
        )
        is not None
    )


def dominant_reopened_portal(
    observation,
    matches,
    *,
    min_frame_stamps=10,
    max_partial_stamps=8,
    max_width_diff_m=0.28,
    min_narrower_m=0.25,
    max_sin_dyaw=0.35,
):
    """Preserve a long-established full-frame portal when a sliding door finishes reopening.

    While a motorized sliding door travels from closed to full-open, transient
    intermediate partial apertures (e.g. 0.56 m, 0.99 m, 1.34 m with <= 8
    observations) can be registered alongside the original established outer
    frame (>= 10 observations, e.g. 1.73 m). Once the live observation matches
    the full outer frame within <= 0.20 m, keep that canonical portal ID rather
    than stranding the live door as a provisional jamb-*.
    """
    if not matches or len(matches) < 2 or not isinstance(observation, dict):
        return None
    obs_w = observation.get('width_m')
    if not (isinstance(obs_w, (int, float)) and not isinstance(obs_w, bool) and math.isfinite(obs_w)):
        return None
    obs_w = float(obs_w)

    full_frames = []
    for portal in matches:
        if portal.get('tracking_status') != 'confirmed':
            continue
        if len(portal.get('observation_stamps', ())) < min_frame_stamps:
            continue
        pw = portal.get('width_m')
        pyaw = portal.get('yaw')
        if not (
            isinstance(pw, (int, float)) and not isinstance(pw, bool) and math.isfinite(pw)
            and isinstance(pyaw, (int, float)) and not isinstance(pyaw, bool) and math.isfinite(pyaw)
        ):
            continue
        if abs(obs_w - float(pw)) <= max_width_diff_m:
            full_frames.append(portal)
    if len(full_frames) != 1:
        return None

    frame = full_frames[0]
    fw = float(frame['width_m'])
    fyaw = float(frame['yaw'])
    for other in matches:
        if other is frame:
            continue
        if len(other.get('observation_stamps', ())) > max_partial_stamps:
            return None
        ow = other.get('width_m')
        oyaw = other.get('yaw')
        if not (
            isinstance(ow, (int, float)) and not isinstance(ow, bool) and math.isfinite(ow)
            and isinstance(oyaw, (int, float)) and not isinstance(oyaw, bool) and math.isfinite(oyaw)
        ):
            return None
        if float(ow) > fw - 0.20:
            return None
        if abs(math.sin(fyaw - float(oyaw))) >= max_sin_dyaw:
            return None
    return frame


MAX_UNCLIPPED_DOOR_BOTTOM_Z_M = 0.68
MAX_UNCLIPPED_MEASURED_DOOR_BOTTOM_Z_M = 0.72
MIN_UNCLIPPED_DOOR_FRAME_HEIGHT_M = 1.35
MIN_UNCLIPPED_DOOR_TOP_Z_M = 1.55
MAX_UNCLIPPED_DOOR_TOP_Z_M = 2.55


def _floor_referenced_camera(transform) -> bool:
    """Return True when optical->map TF places an upright camera >= 0.5 m above z=0 floor."""
    tf = np.asarray(transform, dtype=float)
    return (
        tf.shape == (4, 4)
        and bool(np.isfinite(tf).all())
        and float(tf[2, 3]) >= 0.5
        and abs(float(tf[2, 1])) >= 0.7
    )


def visual_door_geometry(proposal,depth,k,transform,*,inner_samples=None,max_depth_m=8.5,min_width_m=MIN_VISUAL_DOOR_WIDTH_M,max_width_m=3.2):
    """Measure jamb strips; never use the open doorway's background as its pose."""
    try:
        l,t,r,b=map(float,proposal['bbox'])
        if not (0<=l<r<=1 and 0<=t<b<=1):return None
        max_depth=float(max_depth_m)
        min_w,max_w=float(min_width_m),float(max_width_m)
        if not math.isfinite(max_depth) or max_depth<=.25 or not (0.<min_w<=max_w) or not math.isfinite(min_w+max_w):return None
        h,w=depth.shape;points=[];depths=[]
        span_px=max(1.,(r-l)*w)
        # Keep left/right foreground sampling strips disjoint on narrow oblique views.
        strip_half=max(3,min(int(.025*w),int(.35*span_px)))
        v_lo,v_hi=int((t+.12*(b-t))*h),int((b-.08*(b-t))*h)
        v_step=1 if (v_hi-v_lo)<28 else 2
        for index,edge in enumerate((l,r)):
            u_center=int(round(edge*w))
            lo=max(0,u_center-strip_half);hi=min(w,u_center+strip_half+1)
            u_step=1 if (hi-lo)<10 else 2
            v,u=np.mgrid[v_lo:v_hi:v_step,lo:hi:u_step]
            z=depth[v,u];valid=np.isfinite(z)&(z>.25)&(z<max_depth)
            strip_point=None;strip_depth=None;strip_v_med=None
            if valid.sum()>=12:
                # Prefer the nearby frame over the farther scene behind the opening.
                near=float(np.percentile(z[valid],30));valid&=np.abs(z-near)<.25
                if valid.sum()>=10:
                    strip_cloud=project_pixels(u[valid],v[valid],z[valid],k,transform)
                    if np.ptp(strip_cloud[:,2])>=.55:
                        strip_point=np.median(strip_cloud,axis=0)
                        strip_depth=float(np.median(z[valid]))
                        strip_v_med=float(np.median(v[valid]))
            if inner_samples is not None:
                samples=np.asarray(inner_samples['left' if index==0 else 'right'],dtype=float)
                if samples.ndim!=2 or samples.shape[1]!=3 or len(samples)<3 or not np.isfinite(samples).all():return None
                if not np.all((samples[:,2]>.25)&(samples[:,2]<max_depth)):return None
                cloud=project_pixels(samples[:,0],samples[:,1],samples[:,2],k,transform)
                if np.ptp(cloud[:,2])<.4:return None
                point=np.median(cloud,axis=0)
                sample_depth=float(np.median(samples[:,2]))
                # Keep the corridor-side jamb strip depth when clean and consistent;
                # fall back to the verified inner-jamb sample depth on narrow oblique views.
                chosen_depth=(strip_depth if strip_depth is not None and abs(strip_depth-sample_depth)<=.60
                              else sample_depth)
                depths.append(chosen_depth)
            else:
                if strip_point is None or strip_depth is None:return None
                depths.append(strip_depth)
                if proposal.get('width_basis')=='clear_aperture':
                    # Depth comes from the jamb, but the aperture boundary is its
                    # INNER edge, not the median of a strip spanning the whole jamb.
                    point=project_pixels(np.array([edge*w]),np.array([strip_v_med]),
                                         np.array([strip_depth]),k,transform)[0]
                else:
                    point=strip_point
            points.append(point)
        a,b_pt=points;width=float(np.linalg.norm(a[:2]-b_pt[:2]))
        if not min_w-1e-6<=width<=max_w+1e-6 or abs(a[2]-b_pt[2])>.6:return None
        outline=proposal.get('frame_outline');outline_3d=None
        if outline is not None and len(outline)==4:
            pixels=np.asarray(outline,dtype=float)*[w,h]
            outline_arr=project_pixels(pixels[:,0],pixels[:,1],np.array([depths[0],depths[0],depths[1],depths[1]]),k,transform)
            outline_3d=outline_arr.tolist()
        else:
            outline_arr=None
        # Reject wall-mounted posters, signs, windows, bulletin boards (floating
        # well above floor) and waist-high railings/guardrails/counters (top well
        # below architectural doorway headroom). Pure calibrated 3D geometry.
        if _floor_referenced_camera(transform) and (b < 0.92 or t > 0.06):
            if outline_arr is not None and outline_arr.shape == (4, 3) and np.isfinite(outline_arr).all():
                z_bot = float(min(outline_arr[0, 2], outline_arr[3, 2]))
                z_top = float(max(outline_arr[1, 2], outline_arr[2, 2]))
            else:
                corners = project_pixels(
                    np.array([l * w, l * w, r * w, r * w], dtype=float),
                    np.array([b * h, t * h, t * h, b * h], dtype=float),
                    np.array([depths[0], depths[0], depths[1], depths[1]], dtype=float),
                    k, transform,
                )
                z_bot = float(min(corners[0, 2], corners[3, 2]))
                z_top = float(max(corners[1, 2], corners[2, 2]))
            if t > 0.06 and (z_top < MIN_UNCLIPPED_DOOR_TOP_Z_M or z_top > MAX_UNCLIPPED_DOOR_TOP_Z_M):
                return None
            if b < 0.92:
                max_bot_z = MAX_UNCLIPPED_MEASURED_DOOR_BOTTOM_Z_M if inner_samples is not None else MAX_UNCLIPPED_DOOR_BOTTOM_Z_M
                if z_bot > max_bot_z:
                    return None
                if inner_samples is None and t > 0.06 and (z_top - z_bot) < MIN_UNCLIPPED_DOOR_FRAME_HEIGHT_M:
                    return None
        center=(a+b_pt)*.5;tangent=(b_pt-a)[:2]/width
        normal=np.array([tangent[1],-tangent[0]])
        return {'x':float(center[0]),'y':float(center[1]),'z':float(center[2]),
                'yaw':math.atan2(normal[1],normal[0]),'width_m':round(width,3),
                'frame_outline_3d':outline_3d,
                'jambs':[a.tolist(),b_pt.tolist()],'kind':'visual_rgbd_door',
                'state':proposal.get('state','unknown'),'geometry_status':'jamb_depth_measured'}
    except (KeyError,ValueError,TypeError,IndexError):return None


def choose_door_inspection(grid,meta,pose,labels,visited=()):
    """Look at an observed connection before traversing it. Not a door detector."""
    from nara_navigation import footprint_is_free
    from nara_exploration import clear_segment
    label=label_at(labels,meta,pose)
    if not label:return None
    mask=(labels==label).astype(np.uint8);resolution=meta['resolution'];origin=np.asarray(meta['origin'])
    radius=max(2,math.ceil(.25/resolution));kernel=np.ones((2*radius+1,)*2,np.uint8)
    nearby=cv2.dilate(mask,kernel).astype(bool)&(labels>0)&(labels!=label)
    if not nearby.any():return None
    free=((grid>=0)&(grid<25)).astype(np.uint8)
    clearance=cv2.distanceTransform(free,cv2.DIST_L2,5)*resolution
    candidates=[]
    for other in np.unique(labels[nearby]):
        boundary=nearby&(labels==other)
        count,parts,stats,_=cv2.connectedComponentsWithStats(boundary.astype(np.uint8),8)
        for component in range(1,count):
            if stats[component,cv2.CC_STAT_AREA]*resolution**2<.03:continue
            ys,xs=np.where(parts==component);door=origin+(np.array([xs.mean(),ys.mean()])+.5)*resolution
            toward=np.array(pose[:2])-door;distance=float(np.linalg.norm(toward))
            if not 1.2<distance<7:continue
            toward/=distance
            for offset in (1.7,2.2,2.7):
                point=door+toward*offset;yaw=math.atan2(door[1]-point[1],door[0]-point[0])
                if label_at(labels,meta,point)!=label or math.dist(point,pose[:2])<.7:continue
                if any(math.dist(point,p[:2])<.8 for p in visited):continue
                ix,iy=np.floor((point-origin)/resolution).astype(int)
                if clearance[iy,ix]<1.15:continue
                if not footprint_is_free(grid,origin,resolution,*point,yaw):continue
                if not clear_segment(grid,origin,resolution,point,door):continue
                candidates.append({'x':float(point[0]),'y':float(point[1]),'yaw':yaw,
                                   'kind':'door_inspection','path_estimate_m':round(math.dist(point,pose[:2]),2)})
                break
    return min(candidates,key=lambda goal:goal['path_estimate_m']) if candidates else None
