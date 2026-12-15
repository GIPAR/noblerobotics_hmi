"""Small sensor-derived context shared by dialogue and navigation tools."""
import math
import os
import time


_BRIDGE_LATCHED_STATUSES = frozenset({
    'estop',
    'estop_handshake_required',
    'gateway_watchdog_latched',
    'rogue_cmd_vel_publisher',
})


def _bridge_stop_latched(node) -> bool:
    status = getattr(node, 'safety_bridge_status', None)
    return isinstance(status, str) and status in _BRIDGE_LATCHED_STATUSES


def scene_identity(node, snapshot):
    odom_at = getattr(node, 'odom_received', None)
    linear = getattr(node, 'current_linear_speed', None)
    angular = getattr(node, 'current_angular_speed', None)
    base_stationary = None
    base_motion_detected = None
    if odom_at is not None:
        current = (all(isinstance(v, (int, float)) and math.isfinite(v) for v in (odom_at, linear, angular))
                   and 0 <= time.monotonic() - odom_at <= .5)
        if current:
            base_motion_detected = abs(linear) > .005 or abs(angular) > .01
        base_stationary = base_motion_detected is False
    raw_stop = getattr(node, 'stop_requested', None)
    bridge_latched = _bridge_stop_latched(node)
    effective_stop = True if bridge_latched else raw_stop
    return {'pose':snapshot.get('semantic_memory',{}).get('last_visit_pose'),
            'pose_received_monotonic_s':snapshot.get('last_visit_pose_received_monotonic_s'),
            'base_stationary':base_stationary,
            'base_motion_detected':base_motion_detected,
            'frame_id':snapshot.get('frame_id'),
            'map_id':snapshot.get('persistence',{}).get('map_id'),
            'generation':getattr(node.mapping,'generation',None),
            'epoch':getattr(node,'motion_epoch',None),
            'stop_latched':effective_stop,
            'control_release':getattr(node,'last_control_release',None)}


def _bearing_side(bearing_deg):
    if not isinstance(bearing_deg, (int, float)) or isinstance(bearing_deg, bool) or not math.isfinite(bearing_deg):
        return None
    return 'left' if bearing_deg > 12 else 'right' if bearing_deg < -12 else 'front'


def visible_portals(snapshot):
    memory=snapshot.get('semantic_memory',{})
    pose=memory.get('last_visit_pose')
    if not pose or snapshot.get('sensor_age_s') is None or snapshot['sensor_age_s']>2:return []
    stamp=memory.get('last_visit_stamp',0.)
    result=[]
    for portal in memory.get('portals',[]):
        observations=portal.get('observation_stamps',[])
        if portal.get('tracking_status')!='confirmed' or not observations or not 0<=stamp-max(observations)<=3:continue
        dx,dy=portal['x']-pose[0],portal['y']-pose[1]
        bearing=math.atan2(math.sin(math.atan2(dy,dx)-pose[2]),math.cos(math.atan2(dy,dx)-pose[2]))
        distance=math.hypot(dx,dy)
        if distance>6 or abs(bearing)>math.radians(65):continue
        bearing_deg=round(math.degrees(bearing),1)
        result.append({**portal,'distance_m':round(distance,2),'bearing_deg':bearing_deg,'side':_bearing_side(bearing_deg)})
    return sorted(result,key=lambda p:p['distance_m'])[:6]


def visible_closed_doors(snapshot,*,projected_ids=()):
    """Visual closed-door hypotheses, explicitly NOT measured open portals."""
    pose=snapshot.get('semantic_memory',{}).get('last_visit_pose')
    if not pose or snapshot.get('sensor_age_s') is None or snapshot['sensor_age_s']>2:return []
    result=[]
    for door in snapshot.get('closed_doors',[]):
        projected=door['id'] in projected_ids
        age=door.get('semantic_age_s',door.get('age_s')) if projected else door.get('age_s')
        if age is None or not 0<=age<(120. if projected else 20.) or door.get('frame_id')!=snapshot.get('frame_id'):continue
        old=door['capture_pose'];angle=math.atan2(math.sin(old['yaw']-pose[2]),math.cos(old['yaw']-pose[2]))
        if not projected and (math.hypot(old['x']-pose[0],old['y']-pose[1])>.5 or abs(angle)>.4):continue
        dx,dy=door['position'][0]-pose[0],door['position'][1]-pose[1]
        bearing=math.atan2(math.sin(math.atan2(dy,dx)-pose[2]),math.cos(math.atan2(dy,dx)-pose[2]))
        max_dist = 8.5 if projected else 6.0
        if math.hypot(dx,dy)>max_dist or abs(bearing)>math.radians(65):continue
        # A glass return may be background. Never describe this depth as a
        # measured distance to the door, nor use it to approach a handle.
        bearing_deg=round(math.degrees(bearing),1)
        entry={'id':door['id'],'state':door.get('state','closed_hypothesis'),'kind':door['kind'],
            'source':door.get('source'),
            'bearing_deg':bearing_deg,'side':_bearing_side(bearing_deg),'distance_m':None,'traversable':False}
        if door.get('glass_hypothesis') or door.get('glass_barrier_detected') or door.get('kind') == 'glass_sliding':
            entry['glass_barrier_detected'] = True
        if door.get('observed_portal_id'):
            entry['observed_portal_id']=door['observed_portal_id']
        result.append(entry)
    return result


def _same_projected_door(first,second):
    a,b=first.get('bbox'),second.get('bbox')
    if not a or not b or len(a)!=4 or len(b)!=4:return False
    intersection=(max(0.,min(a[2],b[2])-max(a[0],b[0]))*
                  max(0.,min(a[3],b[3])-max(a[1],b[1])))
    area_a=max(0.,(a[2]-a[0])*(a[3]-a[1]))
    area_b=max(0.,(b[2]-b[0])*(b[3]-b[1]))
    union=area_a+area_b-intersection
    if union<=0.:return False
    if intersection>=.55*union:return True
    # An inner closed door leaf sits inside its outer doorway frame; allow high
    # containment ONLY when both boxes have comparable scale (never merging a
    # distant doorway seen through a huge foreground open doorway).
    min_area=min(area_a,area_b);max_area=max(area_a,area_b)
    return min_area>0. and (intersection/min_area)>=.78 and (min_area/max_area)>=.35


def _fresh_registered_packet(mapping, snapshot, now):
    """Select fresh registered RGB-D packet under mapping.lock without sim flags."""
    persistence = snapshot.get('persistence', {})
    store = getattr(mapping, 'store', None)
    manifest_map_id = store.manifest.get('map_id') if store is not None and hasattr(store, 'manifest') else persistence.get('map_id')
    fixed_frame = getattr(mapping, 'fixed_frame', snapshot.get('frame_id'))
    if (getattr(mapping, 'suspended', False)
            or fixed_frame != snapshot.get('frame_id')
            or manifest_map_id != persistence.get('map_id')
            or persistence.get('localization') == 'awaiting_slam_relocalization'):
        return None
    packet = getattr(mapping, 'packet', None)
    return packet if isinstance(packet, tuple) and len(packet) >= 6 and 0 <= now - packet[-1] < .9 else None


def _opaque_aperture_packet(mapping, snapshot, now, *, packet=None):
    """Opt-in legacy simulator depth helper ONLY when explicitly enabled by unit tests."""
    if os.getenv('NARA_SIM_OPAQUE_DEPTH_APERTURES') == '1':
        return _fresh_registered_packet(mapping, snapshot, now) if packet is None else packet
    return None


def measure_rgbd_aperture(portal, packet):
    """Measure real registered RGB-D aperture clearance (no simulation flag).

    Note: inspect_aperture samples from -width/2 to +width/2 inclusive, so the
    outermost jamb edge columns legitimately return 'surface' on real doorways.
    Returned intervals_m strictly cover ONLY contiguous columns whose every
    depth layer and height is 'free' (zero surface/occluded pixels inside).
    """
    from nara_aperture import inspect_aperture
    from nara_safety import FOOTPRINT, SAFETY_MARGIN

    if packet is None or not isinstance(packet, tuple) or len(packet) < 4:
        return None
    sample = inspect_aperture(portal, *packet[1:4])
    if not sample:
        return None
    minimum = FOOTPRINT[3] - FOOTPRINT[2] + 2 * (SAFETY_MARGIN + .02)
    if sample['width_m'] >= minimum and sample.get('intervals_m'):
        return {**sample, 'clear': True, 'reason': 'rgbd_aperture_clear'}
    sampled = max(1, int(sample.get('sampled_columns', 0)))
    surface_cols = int(sample.get('surface_columns', 0))
    if surface_cols > max(4, int(.25 * sampled)):
        return {**sample, 'clear': False, 'reason': 'rgbd_blocking_surface'}
    return {**sample, 'clear': False, 'reason': 'rgbd_aperture_narrow_or_unknown'}


def _opaque_aperture_intervals(portal, packet):
    sample = measure_rgbd_aperture(portal, packet)
    if sample and sample.get('clear'):
        return sample['intervals_m']
    return None


def _yaw_from_outline(outline):
    try:
        import numpy as np
        arr = np.asarray(outline, dtype=float)
        if arr.shape != (4, 3) or not np.isfinite(arr).all():
            return None
        left = arr[:2, :2].mean(axis=0)
        right = arr[2:4, :2].mean(axis=0)
        span = float(math.hypot(right[0] - left[0], right[1] - left[1]))
        if span < .4:
            return None
        tx, ty = (right[0] - left[0]) / span, (right[1] - left[1]) / span
        return math.atan2(-tx, ty)
    except (TypeError, ValueError):
        return None


def current_door_geometry(mapping, snapshot, target_id):
    """Return calibrated 3D geometry for a confirmed portal or depth-measured jamb.

    Resolves observed_portal_id aliases when target_id is a merged closed-leaf ID,
    while strictly reading ONLY calibrated jamb/portal 3D geometry (never raw
    glass-leaf background depth).
    """
    if not isinstance(target_id, str) or not target_id:
        return None
    frame_id = snapshot.get('frame_id')
    lookup_ids = {target_id}
    for closed_rec in snapshot.get('closed_doors', ()):
        if isinstance(closed_rec, dict) and closed_rec.get('id') == target_id and closed_rec.get('observed_portal_id'):
            lookup_ids.add(closed_rec['observed_portal_id'])
    candidates = []
    if hasattr(mapping, 'detection_preview') and hasattr(mapping, 'lock'):
        from nara_detection_preview import door_camera_view
        now = time.monotonic()
        with mapping.lock:
            view = door_camera_view(mapping, now)
        for measured, items in ((True, view.get('doors', ())), (False, view.get('door_candidates', ()))):
            for item in items:
                if (item.get('id') in lookup_ids
                        and all(isinstance(item.get(k), (int, float)) and not isinstance(item.get(k), bool)
                                and math.isfinite(item.get(k)) for k in ('x', 'y'))):
                    candidates.append((measured, item))
        if not candidates:
            # If target_id is a projected closed leaf paired 1-to-1 with a measured door or
            # depth-measured jamb/portal frame candidate, use the calibrated frame geometry
            # (never the leaf's raw surface depth).
            def _has_xy(item):
                return all(
                    isinstance(item.get(k), (int, float)) and not isinstance(item.get(k), bool)
                    and math.isfinite(item.get(k))
                    for k in ('x', 'y')
                )
            # Check if door_camera_view already merged target_id into a measured door via closed_leaf_id.
            merged_parent = [
                (True, d) for d in view.get('doors', ())
                if d.get('closed_leaf_id') == target_id and _has_xy(d)
            ]
            if len(merged_parent) == 1:
                candidates.extend(merged_parent)
                matched_id = merged_parent[0][1].get('id')
                if isinstance(matched_id, str) and matched_id:
                    lookup_ids.add(matched_id)
            else:
                leaf_cand = next((d for d in view.get('door_candidates', ()) if d.get('id') == target_id), None)
                if leaf_cand is not None:
                    paired_geom = leaf_cand.get('paired_frame_geometry')
                    if isinstance(paired_geom, dict) and _has_xy(paired_geom):
                        candidates.append((False, paired_geom))
                        matched_id = paired_geom.get('id')
                        if isinstance(matched_id, str) and matched_id:
                            lookup_ids.add(matched_id)
                    elif leaf_cand.get('bbox'):
                        jamb_matches = [
                            (True, d) for d in view.get('doors', ())
                            if _has_xy(d) and _same_projected_door(d, leaf_cand)
                        ] + [
                            (False, d) for d in view.get('door_candidates', ())
                            if d.get('id') != target_id and _has_xy(d)
                            and ((d.get('id') or '').startswith(('jamb-', 'portal-'))
                                 or d.get('component') == 'door_frame'
                                 or d.get('frame_geometry_status') == 'jamb_depth_measured')
                            and _same_projected_door(d, leaf_cand)
                        ]
                        if len(jamb_matches) == 1:
                            candidates.extend(jamb_matches)
                            matched_id = jamb_matches[0][1].get('id')
                            if isinstance(matched_id, str) and matched_id:
                                lookup_ids.add(matched_id)
    portals_by_id = {}
    for portal in snapshot.get('semantic_memory', {}).get('portals', []):
        if isinstance(portal, dict) and portal.get('id'):
            portals_by_id[portal['id']] = portal
        if portal.get('id') in lookup_ids:
            candidates.append((True, portal))
    for measured, item in candidates:
        if frame_id and item.get('frame_id') not in {None, frame_id}:
            continue
        x, y = item.get('x'), item.get('y')
        if not (isinstance(x, (int, float)) and isinstance(y, (int, float))
                and not isinstance(x, bool) and not isinstance(y, bool)
                and math.isfinite(x) and math.isfinite(y)):
            continue
        stored_portal = portals_by_id.get(item.get('id'))
        yaw = item.get('yaw')
        if not (isinstance(yaw, (int, float)) and not isinstance(yaw, bool) and math.isfinite(yaw)):
            yaw = _yaw_from_outline(item.get('frame_outline_3d'))
        if yaw is None and isinstance(stored_portal, dict):
            sp_yaw = stored_portal.get('yaw')
            if isinstance(sp_yaw, (int, float)) and not isinstance(sp_yaw, bool) and math.isfinite(sp_yaw):
                yaw = sp_yaw
        if yaw is None or not math.isfinite(yaw):
            continue
        tracking_confirmed = (
            item.get('tracking_status') == 'confirmed'
            or (isinstance(stored_portal, dict) and stored_portal.get('tracking_status') == 'confirmed')
        )
        geom = {
            'id': target_id,
            'portal_id': item.get('id') or target_id,
            'x': float(x),
            'y': float(y),
            'yaw': float(yaw),
            'frame_id': item.get('frame_id') or frame_id,
            'width_m': item.get('width_m') if item.get('width_m') is not None else (stored_portal or {}).get('width_m'),
            'frame_span_m': item.get('frame_span_m'),
            'frame_outline_3d': item.get('frame_outline_3d') or (stored_portal or {}).get('frame_outline_3d'),
            'frame_geometry_status': item.get('frame_geometry_status'),
            'blocking_surface_measured': bool(item.get('blocking_surface_measured')),
            'portal_geometry_verified': bool(measured and tracking_confirmed),
        }
        return geom
    return None


def _has_overlapping_closed_or_glass_cue(portal, snapshot):
    """Fail-closed check against fresh closed/glass records for the same portal."""
    frame_id = snapshot.get('frame_id')
    map_id = snapshot.get('persistence', {}).get('map_id')
    portal_id = portal.get('id')
    px, py = portal.get('x'), portal.get('y')
    for door in snapshot.get('closed_doors', ()):
        if frame_id and door.get('frame_id') not in {None, frame_id}:
            continue
        age = door.get('age_s', door.get('semantic_age_s'))
        if age is not None and not (0 <= age <= 30.):
            continue
        # Skip a historical closed-door entry ONLY if it carries explicit fresher
        # real-sensor frontal RGB-D + VLM open_confirmed evidence on the same map/frame.
        open_ev = door.get('opening_evidence')
        if (isinstance(open_ev, dict)
                and open_ev.get('source') == 'frontal_rgbd_vlm'
                and open_ev.get('status') == 'open_confirmed'
                and open_ev.get('leaf_state') == 'open'
                and open_ev.get('blocking_surface_measured') is False
                and (frame_id is None or open_ev.get('frame_id') in {None, frame_id})
                and (map_id is None or open_ev.get('map_id') in {None, map_id})):
            ev_stamp = open_ev.get('stamp_s')
            door_stamp = door.get('stamp_s')
            if (isinstance(ev_stamp, (int, float)) and math.isfinite(ev_stamp)
                    and (door_stamp is None
                         or (isinstance(door_stamp, (int, float)) and math.isfinite(door_stamp)
                             and float(ev_stamp) >= float(door_stamp)))):
                continue
        if portal_id and door.get('observed_portal_id') == portal_id:
            return True, door
        pos = door.get('position')
        if (isinstance(pos, (list, tuple)) and len(pos) >= 2
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in (px, py, pos[0], pos[1]))
                and math.hypot(float(pos[0]) - float(px), float(pos[1]) - float(py)) <= .65):
            return True, door
    return False, None


def _iter_frontal_verdicts(mapping, snapshot):
    """Collect read-only frontal VLM verdicts from MappingService or snapshot."""
    items = []
    for source in (
        getattr(mapping, 'door_opening_evidence', None),
        getattr(mapping, 'frontal_door_verdicts', None),
        getattr(mapping, 'door_visual_states', None),
        snapshot.get('door_opening_evidence'),
        snapshot.get('frontal_door_verdicts'),
        snapshot.get('door_visual_states'),
    ):
        if source is None:
            continue
        if callable(getattr(source, 'snapshot', None)):
            try:
                source = source.snapshot()
            except Exception:
                continue
        if isinstance(source, dict):
            for key, val in source.items():
                if isinstance(val, dict):
                    items.append({**val, '_key': key})
        elif isinstance(source, (list, tuple)):
            for val in source:
                if isinstance(val, dict):
                    items.append(val)
    return items


def _classify_frontal_verdict(verdict):
    """Classify one structured frontal VLM verdict strictly fail-closed."""
    if not isinstance(verdict, dict) or verdict.get('error'):
        return 'uncertain'
    candidate = verdict.get(
        'candidate',
        'door' if (
            verdict.get('passage_class') or verdict.get('visual_state')
            or verdict.get('state') or verdict.get('open_visual_confirmed')
        ) else 'uncertain',
    )
    state = verdict.get('visual_state', verdict.get('state', 'unknown'))
    passage = verdict.get('passage_class')
    barrier = verdict.get('barrier_type')
    kind = verdict.get('kind', 'unknown')
    glass_cues = verdict.get('glass_cues_visible')
    floor_cont = verdict.get('floor_continues_unbroken')
    interior_vis = verdict.get('interior_clearly_visible')
    handle_bbox = verdict.get('handle_bbox')
    if (passage == 'closed_glass' or barrier == 'glass_or_transparent'
            or glass_cues is True or kind == 'glass_sliding'
            or verdict.get('glass_barrier_detected') is True):
        return 'closed_glass'
    if (passage == 'closed_solid' or barrier in {'solid_door', 'partial_obstruction'}
            or state == 'closed' or handle_bbox is not None
            or verdict.get('solid_barrier_detected') is True):
        return 'closed_solid'
    open_ok = (
        state in {'open', 'open_passage'}
        or verdict.get('open_visual_confirmed') is True
        or (passage == 'open_passage' and state != 'closed')
    )
    if (candidate == 'door' and open_ok
            and passage in {None, 'open_passage'}
            and barrier in {None, 'none_open_passage'}
            and glass_cues is not True
            and floor_cont is not False
            and interior_vis is not False
            and handle_bbox is None
            and kind != 'glass_sliding'):
        return 'open_passage'
    return 'uncertain'


def _fresh_frontal_vlm_verdict(mapping, snapshot, portal, now, *, max_age_s=20., alias_ids=()):
    """Find the newest valid chain-of-custody frontal VLM verdict for portal."""
    frame_id = snapshot.get('frame_id')
    map_id = snapshot.get('persistence', {}).get('map_id')
    generation = getattr(mapping, 'generation', None)
    portal_id = portal.get('id')
    accepted_ids = {i for i in (portal_id, *alias_ids) if i}
    px, py, pyaw = portal.get('x'), portal.get('y'), portal.get('yaw')
    matched = []
    for raw in _iter_frontal_verdicts(mapping, snapshot):
        if raw.get('frame_id') not in {None, frame_id}:
            continue
        if map_id is not None and raw.get('map_id') not in {None, map_id}:
            continue
        if generation is not None and raw.get('generation') not in {None, generation}:
            continue
        received = raw.get('received_at')
        age_s = raw.get('age_s')
        if isinstance(received, (int, float)) and math.isfinite(received):
            age = now - float(received)
            if not (0 <= age <= max_age_s):
                continue
            sort_ts = float(received)
        elif isinstance(age_s, (int, float)) and math.isfinite(age_s):
            if not (0 <= float(age_s) <= max_age_s):
                continue
            sort_ts = now - float(age_s)
        else:
            continue
        dist_m = raw.get('distance_m', raw.get('camera_range_m'))
        if isinstance(dist_m, (int, float)) and math.isfinite(dist_m) and dist_m > 2.85:
            continue
        inc_deg = raw.get('incidence_deg')
        max_verdict_inc = 48.0 if (isinstance(dist_m, (int, float)) and math.isfinite(dist_m) and dist_m <= 1.95) else 35.0
        if isinstance(inc_deg, (int, float)) and math.isfinite(inc_deg) and inc_deg > max_verdict_inc:
            continue
        direct_match = bool(
            accepted_ids and accepted_ids.intersection({
                raw.get('portal_id'), raw.get('door_id'), raw.get('target_id'), raw.get('_key'),
            })
        )
        geom_match = False
        if not direct_match and all(isinstance(v, (int, float)) and math.isfinite(v) for v in (px, py)):
            vx, vy = raw.get('x'), raw.get('y')
            if (isinstance(vx, (int, float)) and isinstance(vy, (int, float))
                    and math.isfinite(vx) and math.isfinite(vy)
                    and math.hypot(float(vx) - float(px), float(vy) - float(py)) <= .65):
                vyaw = raw.get('yaw')
                if (vyaw is None or pyaw is None
                        or (isinstance(vyaw, (int, float)) and isinstance(pyaw, (int, float))
                            and abs(math.sin(float(vyaw) - float(pyaw))) <= .40)):
                    geom_match = True
        if not (direct_match or geom_match):
            continue
        matched.append((sort_ts, _classify_frontal_verdict(raw), raw))
    if not matched:
        return None
    latest_ts = max(item[0] for item in matched)
    recent = [item for item in matched if latest_ts - item[0] <= 1.0]
    for status in ('closed_glass', 'closed_solid'):
        for _, st, raw in recent:
            if st == status:
                return {'status': st, 'verdict': raw}
    _, status, raw = max(matched, key=lambda item: item[0])
    return {'status': status, 'verdict': raw}


ACTIVE_CROSSING_LATCH_MAX_AGE_S = 90.0


def _get_active_crossing_latch(mapping, portal_id):
    store = getattr(mapping, '_active_crossing_confirmations', None)
    if not isinstance(store, dict) or not portal_id:
        return None
    entry = store.get(portal_id)
    return dict(entry) if isinstance(entry, dict) else None


def _set_active_crossing_latch(mapping, portal_id, entry):
    if mapping is None or not portal_id:
        return
    try:
        store = getattr(mapping, '_active_crossing_confirmations', None)
        if not isinstance(store, dict):
            store = {}
            setattr(mapping, '_active_crossing_confirmations', store)
        store[portal_id] = dict(entry)
        while len(store) > 16:
            store.pop(next(iter(store)))
    except Exception:
        pass


def _clear_active_crossing_latch(mapping, portal_id):
    store = getattr(mapping, '_active_crossing_confirmations', None)
    if isinstance(store, dict) and portal_id in store:
        store.pop(portal_id, None)


def _remap_intervals_to_portal(intervals, live_door, portal):
    """Transform tangent-axis aperture intervals from live_door into portal's tangent frame."""
    if not intervals:
        return intervals
    try:
        px, py, pyaw = float(portal['x']), float(portal['y']), float(portal['yaw'])
        lx, ly, lyaw = float(live_door['x']), float(live_door['y']), float(live_door['yaw'])
    except (KeyError, TypeError, ValueError):
        return intervals
    if not all(math.isfinite(v) for v in (px, py, pyaw, lx, ly, lyaw)):
        return intervals
    ptx, pty = -math.sin(pyaw), math.cos(pyaw)
    ltx, lty = -math.sin(lyaw), math.cos(lyaw)
    flip = (ptx * ltx + pty * lty) < 0.0
    delta_t = (lx - px) * ptx + (ly - py) * pty
    remapped = []
    for iv_lo, iv_hi in intervals:
        lo, hi = (-float(iv_hi), -float(iv_lo)) if flip else (float(iv_lo), float(iv_hi))
        remapped.append((lo + delta_t, hi + delta_t))
    return remapped


def _validated_live_door_geometry(portal, live_door, mapping, packet, pose, portal_view, check_now, frame_id):
    """Return a current-frame depth-verified frontal jamb geometry matching portal, else None.

    Used strictly when a stored portal registered from an oblique corridor view
    carries lateral/reveal parallax (e.g. 20-30 cm) against current walls/jambs.
    Never accepts a blocked door: requires current depth match on BOTH jambs,
    zero surface_in_measured_passage, geometric plane compatibility with portal,
    and matching departure side.
    """
    from backend.agent.door_crossing import door_viewing_geometry
    from nara_detection_preview import door_camera_view, portal_jambs_match_depth
    from nara_door_vision import surface_in_measured_passage
    from nara_place_geometry import compatible_portal_geometry, same_outer_jambs
    from nara_safety import FOOTPRINT

    candidate = live_door if isinstance(live_door, dict) else None
    if candidate is None and hasattr(mapping, 'detection_preview') and hasattr(mapping, 'lock'):
        try:
            with mapping.lock:
                view_now = door_camera_view(mapping, check_now)
            matches = [
                d for d in view_now.get('doors', ())
                if isinstance(d, dict) and d.get('id') == portal.get('id')
                and (frame_id is None or d.get('frame_id') in {None, frame_id})
            ]
            if len(matches) == 1:
                candidate = matches[0]
        except Exception:
            candidate = None
    if not isinstance(candidate, dict) or candidate.get('blocking_surface_measured'):
        return None
    if frame_id is not None and candidate.get('frame_id') not in {None, frame_id}:
        return None
    try:
        px, py, pyaw, pw = float(portal['x']), float(portal['y']), float(portal['yaw']), float(portal['width_m'])
        lx, ly, lw = float(candidate['x']), float(candidate['y']), float(candidate['width_m'])
        lyaw = candidate.get('yaw')
        if not (isinstance(lyaw, (int, float)) and not isinstance(lyaw, bool) and math.isfinite(lyaw)):
            lyaw = _yaw_from_outline(candidate.get('frame_outline_3d'))
        if lyaw is None:
            return None
        lyaw = float(lyaw)
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (px, py, pyaw, pw, lx, ly, lyaw, lw)):
        return None
    if lw < FOOTPRINT[3] - FOOTPRINT[2] + .20:
        return None
    if math.hypot(lx - px, ly - py) > .55 or abs(math.sin(lyaw - pyaw)) > .40 or abs(lw - pw) > .35:
        return None
    check_live = {**candidate, 'yaw': lyaw, 'width_m': lw}
    if not (compatible_portal_geometry(check_live, portal) or same_outer_jambs(check_live, portal)):
        return None
    live_view = door_viewing_geometry(check_live, pose)
    if live_view is None:
        return None
    normal_sign = 1 if math.cos(lyaw - pyaw) >= 0.0 else -1
    if portal_view is not None and live_view['side'] * normal_sign != portal_view['side']:
        return None
    if not portal_jambs_match_depth(check_live, packet, check_now, allow_inner=True):
        return None
    if check_live.get('frame_outline_3d') is not None and check_live.get('bbox') is not None:
        if surface_in_measured_passage(packet[1], packet[2], packet[3], check_live) is not None:
            return None
    return check_live, live_view


def _has_newer_non_open_vlm_verdict(mapping, snapshot, portal, since_ts, now, *, alias_ids=()):
    """Check if any VLM verdict recorded AFTER since_ts contradicted open_passage."""
    if not isinstance(since_ts, (int, float)) or not math.isfinite(since_ts):
        return False
    frame_id = snapshot.get('frame_id')
    map_id = snapshot.get('persistence', {}).get('map_id')
    generation = getattr(mapping, 'generation', None)
    accepted_ids = {i for i in (portal.get('id'), *alias_ids) if i}
    for raw in _iter_frontal_verdicts(mapping, snapshot):
        if raw.get('frame_id') not in {None, frame_id}:
            continue
        if map_id is not None and raw.get('map_id') not in {None, map_id}:
            continue
        if generation is not None and raw.get('generation') not in {None, generation}:
            continue
        received = raw.get('received_at', raw.get('recorded_monotonic'))
        if not (isinstance(received, (int, float)) and math.isfinite(received)):
            continue
        if float(received) <= float(since_ts) + 1e-6 or float(received) > float(now) + 1.0:
            continue
        if accepted_ids.intersection({raw.get('portal_id'), raw.get('door_id'), raw.get('target_id'), raw.get('_key')}):
            if _classify_frontal_verdict(raw) != 'open_passage':
                return True
    return False


def confirm_real_sensor_opening(mapping, snapshot, portal, *, packet=None, node=None, now=None, require_jamb_match=False, alias_ids=(), live_door=None, allow_provisional_jamb=False):
    """Real-wheelchair multimodal open-door confirmation (ZERO sim cheats).

    Works identically with NARA_SIM_OPAQUE_DEPTH_APERTURES=0.
    Strictly fail-closed on closed solid doors, closed glass doors, blocking
    surfaces, LiDAR barriers, oblique/far views, or missing visual verification.
    During an already-authorized cross_door execution on the same motion_epoch
    and door_id, preserves open confirmation across pre-crossing alignment
    unless ANY live physical sensor detects a blocking surface, obstacle,
    closed/glass cue, or stop/cancellation.
    """
    from backend.agent.door_crossing import door_viewing_geometry, lidar_doorway_pass_through
    from nara_safety import FOOTPRINT

    check_now = time.monotonic() if now is None else float(now)
    fail = lambda state, reason, **extra: {
        'confirmed': False, 'opening_confirmed': False, 'state': state,
        'aperture_intervals_m': None, 'aperture_source': None, 'reason': reason, **extra,
    }
    if not isinstance(portal, dict) or not portal.get('id'):
        return fail('opening_uncertain', 'missing_portal')
    portal_id = portal['id']
    if portal.get('blocking_surface_measured'):
        _clear_active_crossing_latch(mapping, portal_id)
        return fail('closed_hypothesis', 'blocking_surface_measured')
    frame_id = snapshot.get('frame_id')
    provisional_ok = bool(allow_provisional_jamb and str(portal_id).startswith('jamb-'))
    if (not provisional_ok and portal.get('tracking_status') != 'confirmed') or portal.get('frame_id') != frame_id:
        _clear_active_crossing_latch(mapping, portal_id)
        return fail('opening_uncertain', 'portal_not_confirmed')
    width_m = portal.get('width_m')
    if not isinstance(width_m, (int, float)) or not math.isfinite(width_m) or width_m < FOOTPRINT[3] - FOOTPRINT[2] + .20:
        return fail('opening_uncertain', 'portal_too_narrow')
    resolved_node = node if node is not None else getattr(mapping, 'node', None)
    if resolved_node is not None:
        from backend.doors import bound_device_runtime
        runtime = bound_device_runtime(resolved_node)
        persistence = snapshot.get('persistence', {})
        if runtime is not None and runtime.portal_has_binding(
                portal_id, persistence.get('map_id'), getattr(mapping, 'generation', None), frame_id):
            mech_fn = getattr(runtime, 'portal_mechanism_evidence', None)
            mech_ev = mech_fn(portal_id) if callable(mech_fn) else None
            if not (isinstance(mech_ev, dict) and mech_ev.get('state') == 'mechanism_open'):
                _clear_active_crossing_latch(mapping, portal_id)
                return fail('opening_uncertain', 'bound_mechanism_required')
    has_closed, closed_rec = _has_overlapping_closed_or_glass_cue(portal, snapshot)
    if has_closed:
        _clear_active_crossing_latch(mapping, portal_id)
        is_glass = (closed_rec or {}).get('kind') == 'glass_sliding'
        return fail('closed_hypothesis', 'overlapping_closed_door_record', glass_barrier_detected=is_glass)

    accepted_ids = {i for i in (portal_id, *alias_ids) if i}
    map_id = snapshot.get('persistence', {}).get('map_id')
    generation = getattr(mapping, 'generation', None)
    cur_epoch = getattr(resolved_node, 'motion_epoch', None) if resolved_node is not None else None
    latch = _get_active_crossing_latch(mapping, portal_id)
    active_crossing = False
    if latch is not None and resolved_node is not None:
        stop_latched = bool(getattr(resolved_node, 'stop_requested', False))
        last_dec = getattr(resolved_node, 'last_decision', None)
        last_chat_done = getattr(resolved_node, 'last_chat_activity_at', None)
        turn_still_running = (
            last_chat_done is None
            or not isinstance(last_chat_done, (int, float))
            or float(last_chat_done) <= float(latch['confirmed_at']) + 1e-6
        )
        chat_or_nav_active = bool(
            getattr(resolved_node, 'chat_in_flight', False)
            or getattr(getattr(resolved_node, 'navigation', None), 'active', False)
        )
        dec_matches = (
            isinstance(last_dec, dict)
            and last_dec.get('action_type') == 'cross_door'
            and last_dec.get('target_id') in accepted_ids
        )
        if (
            not stop_latched
            and dec_matches
            and chat_or_nav_active
            and turn_still_running
            and isinstance(cur_epoch, int)
            and not isinstance(cur_epoch, bool)
            and cur_epoch == latch.get('motion_epoch')
            and generation == latch.get('generation')
            and map_id == latch.get('map_id')
            and frame_id == latch.get('frame_id')
            and 0.0 <= check_now - float(latch['confirmed_at']) <= ACTIVE_CROSSING_LATCH_MAX_AGE_S
        ):
            active_crossing = True
        elif (
            stop_latched
            or not turn_still_running
            or (isinstance(cur_epoch, int) and cur_epoch != latch.get('motion_epoch'))
            or generation != latch.get('generation')
            or map_id != latch.get('map_id')
            or frame_id != latch.get('frame_id')
            or check_now - float(latch['confirmed_at']) > ACTIVE_CROSSING_LATCH_MAX_AGE_S
        ):
            _clear_active_crossing_latch(mapping, portal_id)
            latch = None

    pose = snapshot.get('semantic_memory', {}).get('last_visit_pose')
    view = door_viewing_geometry(portal, pose)
    min_standoff = 0.25 if active_crossing else 0.45
    max_inc = 50.0 if (view is not None and view['distance_m'] <= 1.85) else 35.0
    same_crossing_side = (not active_crossing) or (view is not None and view['side'] == latch.get('side'))
    if (view is None or not same_crossing_side
            or not (min_standoff <= view['normal_standoff_m'] <= 2.65 and view['distance_m'] <= 2.85 and view['incidence_deg'] <= max_inc)):
        return fail('opening_uncertain', 'vantage_not_frontal', viewing_geometry=view)
    # Inspect frontal VLM verdict early so closed/glass verdicts fail closed even before depth aperture.
    vlm = _fresh_frontal_vlm_verdict(mapping, snapshot, portal, check_now, alias_ids=alias_ids)
    used_crossing_latch_vlm = False
    if vlm is not None and vlm['status'] == 'closed_glass':
        _clear_active_crossing_latch(mapping, portal_id)
        return fail('closed_hypothesis', 'vlm_closed_glass', glass_barrier_detected=True, vlm=vlm)
    if vlm is not None and vlm['status'] == 'closed_solid':
        _clear_active_crossing_latch(mapping, portal_id)
        return fail('closed_hypothesis', 'vlm_closed_solid', glass_barrier_detected=False, vlm=vlm)
    if vlm is None and active_crossing and latch is not None and isinstance(latch.get('vlm'), dict):
        if _has_newer_non_open_vlm_verdict(mapping, snapshot, portal, latch.get('vlm_ts'), check_now, alias_ids=alias_ids):
            _clear_active_crossing_latch(mapping, portal_id)
            return fail('opening_uncertain', 'vlm_uncertain')
        vlm = dict(latch['vlm'])
        used_crossing_latch_vlm = True
    if packet is None:
        if hasattr(mapping, 'lock'):
            with mapping.lock:
                packet = _fresh_registered_packet(mapping, snapshot, check_now)
        else:
            packet = _fresh_registered_packet(mapping, snapshot, check_now)
    if packet is None:
        return fail('opening_uncertain', 'no_fresh_rgbd_packet')
    if require_jamb_match:
        from nara_detection_preview import portal_jambs_match_depth
        if not portal_jambs_match_depth(portal, packet, check_now, allow_inner=True):
            return fail('opening_uncertain', 'jambs_do_not_match_current_depth')
    sample = measure_rgbd_aperture(portal, packet)
    # Resolve any current-frame depth-verified live_door BEFORE acquiring node.lock
    # (strict lock ordering: mapping.lock -> release -> node.lock).
    verified_live = _validated_live_door_geometry(
        portal, live_door, mapping, packet, pose, view, check_now, frame_id
    )
    # Check live 2D LiDAR outside mapping.lock when available on node (always runs BEFORE any close-range FOV fallback).
    front_rays = None
    lidar_result = None
    if resolved_node is not None and hasattr(resolved_node, 'safety_rays'):
        front_age = float('inf')
        node_lock = getattr(resolved_node, 'lock', None)
        if node_lock is not None:
            with node_lock:
                scan_times = getattr(resolved_node, 'scan_times', {}) or {}
                front_time = scan_times.get('front', 0.)
                front_age = check_now - front_time if front_time else float('inf')
                if 0 <= front_age <= .5:
                    raw_rays = (getattr(resolved_node, 'safety_rays', {}) or {}).get('front')
                    if isinstance(raw_rays, dict):
                        front_rays = {
                            'origin': list(raw_rays.get('origin', ())),
                            'ends': list(raw_rays.get('ends', ())),
                            'hits': list(raw_rays.get('hits', ())),
                        }
        if front_rays is not None:
            lidar_result = lidar_doorway_pass_through(portal, pose, front_rays, side=view['side'])
    # When a portal registered from an oblique corridor view carries 15-35 cm
    # lateral/reveal parallax against the adjacent wall or jamb post, BOTH
    # measure_rgbd_aperture(portal) and lidar_doorway_pass_through(portal) can
    # clip the doorpost/wall even while the real doorway is completely open.
    # Re-evaluate BOTH RGB-D and LiDAR together on the current-frame depth-verified
    # live_door: accept ONLY when BOTH real sensors agree clear (never weakening
    # real closed/glass/obstacle vetoes, which block live_door identically!).
    portal_rgbd_failed = (not sample or not sample.get('clear'))
    portal_lidar_blocked = (lidar_result is not None and lidar_result['status'] == 'blocked_barrier')
    if (portal_rgbd_failed or portal_lidar_blocked) and verified_live is not None:
        live_geom, live_view = verified_live
        live_sample = measure_rgbd_aperture(live_geom, packet)
        live_lidar = (
            lidar_doorway_pass_through(live_geom, pose, front_rays, side=live_view['side'])
            if front_rays is not None else None
        )
        live_lidar_clear = (
            live_lidar is None
            or (live_lidar['status'] != 'blocked_barrier' and int(live_lidar.get('blocking_hits', 0)) == 0)
        )
        if live_sample and live_sample.get('clear') and live_lidar_clear:
            sample = {
                **live_sample,
                'intervals_m': _remap_intervals_to_portal(live_sample['intervals_m'], live_geom, portal),
            }
            lidar_result = live_lidar
        elif live_sample and live_sample.get('reason') == 'rgbd_blocking_surface':
            sample = live_sample
        elif live_lidar is not None and live_lidar['status'] == 'blocked_barrier':
            lidar_result = live_lidar
    elif portal_rgbd_failed and isinstance(live_door, dict):
        if not (sample and sample.get('reason') == 'rgbd_blocking_surface') and not live_door.get('blocking_surface_measured'):
            live_sample = measure_rgbd_aperture(live_door, packet)
            if live_sample and live_sample.get('clear'):
                sample = live_sample
            elif live_sample and live_sample.get('reason') == 'rgbd_blocking_surface':
                sample = live_sample
    if lidar_result is not None and lidar_result['status'] == 'blocked_barrier':
        _clear_active_crossing_latch(mapping, portal_id)
        return fail('closed_hypothesis', 'lidar_blocking_barrier', lidar=lidar_result)
    used_close_fov_fallback = False
    if not sample or not sample.get('clear'):
        reason = sample['reason'] if sample else 'rgbd_aperture_unavailable'
        if reason == 'rgbd_blocking_surface':
            _clear_active_crossing_latch(mapping, portal_id)
            return fail('closed_hypothesis', reason, lidar=lidar_result)
        # During an active pre-crossing alignment on an already-confirmed open
        # door, stepping within < 0.90 m clips floor-level depth rows below VFOV
        # even when the doorway is completely unobstructed. Preserve the latched
        # intervals ONLY when current RGB-D reports zero blocking_ratio, zero
        # occluded columns, and zero surface clutter AND live LiDAR reports zero
        # blocking hits.
        col_reasons = (sample or {}).get('column_reasons') or {}
        sampled_cols = max(1, int((sample or {}).get('sampled_columns', 0)))
        fov_clipped_only = (
            active_crossing
            and latch is not None
            and bool(latch.get('aperture_intervals_m'))
            and view['normal_standoff_m'] < 0.90
            and sample is not None
            and reason == 'rgbd_aperture_narrow_or_unknown'
            and int(col_reasons.get('fov_clipped', 0)) > 0
            and int(col_reasons.get('occluded', 0)) == 0
            and float(sample.get('blocking_ratio', 0.0) or 0.0) == 0.0
            and int(sample.get('surface_columns', 0)) <= max(4, int(0.10 * sampled_cols))
            and (lidar_result is None or int(lidar_result.get('blocking_hits', 0)) == 0)
        )
        if fov_clipped_only:
            sample = {**sample, 'clear': True, 'intervals_m': list(latch['aperture_intervals_m'])}
            used_close_fov_fallback = True
        else:
            return fail('opening_uncertain', reason, lidar=lidar_result)
    if vlm is None:
        return fail('opening_uncertain', 'missing_frontal_vlm_verdict', lidar=lidar_result)
    if vlm['status'] != 'open_passage':
        _clear_active_crossing_latch(mapping, portal_id)
        return fail('opening_uncertain', 'vlm_uncertain', vlm=vlm, lidar=lidar_result)
    if (lidar_result is not None and lidar_result['status'] != 'clear_pass_through'
            and lidar_result.get('total_crossing_rays', 0) >= 4
            and lidar_result.get('clear_rays', 0) == 0):
        return fail('opening_uncertain', 'lidar_no_passthrough', vlm=vlm, lidar=lidar_result)
    if not used_crossing_latch_vlm and not used_close_fov_fallback and isinstance(cur_epoch, int) and not isinstance(cur_epoch, bool):
        raw_vlm = vlm.get('verdict') if isinstance(vlm, dict) else None
        vlm_ts = (
            raw_vlm.get('received_at', raw_vlm.get('recorded_monotonic'))
            if isinstance(raw_vlm, dict) else None
        )
        _set_active_crossing_latch(mapping, portal_id, {
            'portal_id': portal_id,
            'motion_epoch': cur_epoch,
            'generation': generation,
            'map_id': map_id,
            'frame_id': frame_id,
            'side': view['side'],
            'confirmed_at': check_now,
            'vlm_ts': float(vlm_ts) if isinstance(vlm_ts, (int, float)) and math.isfinite(vlm_ts) else check_now,
            'vlm': dict(vlm),
            'aperture_intervals_m': list(sample['intervals_m']),
        })
    source = 'frontal_rgbd_lidar_vlm' if (lidar_result and lidar_result['status'] == 'clear_pass_through') else 'frontal_rgbd_vlm'
    return {
        'confirmed': True,
        'opening_confirmed': True,
        'state': 'open_measured',
        'aperture_intervals_m': sample['intervals_m'],
        'aperture_source': source,
        'reason': f'confirmed_{source}',
        'vlm': vlm,
        'lidar': lidar_result,
    }


def current_selected_portal_aperture(mapping, snapshot, portal):
    """Remeasure a known portal from one fresh depth frame during a preview gap."""
    from nara_detection_preview import portal_jambs_match_depth
    from nara_place_geometry import matching_portals

    from nara_place_geometry import (
        canonical_portal_cluster,
        dominant_reopened_portal,
        is_confirmed_slam_drift_cluster,
        matching_portals,
    )
    frame = snapshot.get('frame_id')
    portals = snapshot.get('semantic_memory', {}).get('portals', [])
    matches = matching_portals(portal, portals, frame)
    matched_unique = len(matches) == 1 and matches[0]['id'] == portal['id']
    matched_cluster = (
        len(matches) > 1
        and is_confirmed_slam_drift_cluster(matches)
        and (canonical_portal_cluster(portal, matches) or {}).get('id') == portal['id']
    )
    matched_reopened = (
        len(matches) > 1
        and (dominant_reopened_portal(portal, matches) or {}).get('id') == portal['id']
    )
    if (portal.get('tracking_status') != 'confirmed' or portal.get('frame_id') != frame
            or not (matched_unique or matched_cluster or matched_reopened)):
        return None
    now = time.monotonic()
    with mapping.lock:
        packet = _fresh_registered_packet(mapping, snapshot, now)
    if packet is None or not portal_jambs_match_depth(portal, packet, now, allow_inner=True):
        return None
    # Real-wheelchair multimodal confirmation works with NARA_SIM_OPAQUE_DEPTH_APERTURES=0.
    verdict = confirm_real_sensor_opening(
        mapping, snapshot, portal, packet=packet, node=getattr(mapping, 'node', None), now=now,
    )
    if verdict['confirmed']:
        return verdict['aperture_intervals_m']
    # Opt-in legacy simulator flag kept strictly for backwards-compatible unit tests.
    if os.getenv('NARA_SIM_OPAQUE_DEPTH_APERTURES') == '1':
        return _opaque_aperture_intervals(portal, packet)
    return None


def current_door_observations(mapping,snapshot):
    """Use the same currently projected jambs as the HMI, including uncertainty.

    Seeing a frame is a conversational reference, not permission to traverse.
    Navigation still requires a confirmed metric portal and a free footprint.
    """
    if not hasattr(mapping,'detection_preview'):
        return visible_portals(snapshot)+visible_closed_doors(snapshot)
    from nara_detection_preview import door_camera_view
    from nara_door_vision import surface_spans_frame
    from nara_place_geometry import (
        canonical_portal_cluster,
        dominant_reopened_portal,
        is_confirmed_slam_drift_cluster,
        matching_portals,
    )
    pose=snapshot.get('semantic_memory',{}).get('last_visit_pose')
    if not pose or snapshot.get('sensor_age_s') is None or snapshot['sensor_age_s']>2:return []
    now = time.monotonic()
    with mapping.lock:
        view = door_camera_view(mapping, now)
        fresh_packet = _fresh_registered_packet(mapping, snapshot, now)
        opaque_packet = _opaque_aperture_packet(mapping, snapshot, now, packet=fresh_packet)
    projected_ids={door['id'] for door in view['door_candidates'] if door.get('current_depth_verified') and door.get('id')}
    for door in view['doors']:
        if door.get('closed_leaf_id'):
            projected_ids.add(door['closed_leaf_id'])
    result=[];closed_by_id={door['id']:door for door in visible_closed_doors(snapshot,projected_ids=projected_ids)}
    # A provisional jamb or demoted door_frame candidate and an RGB-D
    # corroborated leaf can mark the same doorway. Suppress only a unique
    # one-to-one match from this projection. Keep the leaf observation ID
    # (carrying observed_portal_id when paired with a portal-* frame) and
    # never confer passage authority.
    def _is_frame_candidate(d):
        did = d.get('id') or ''
        if not did or d.get('frame_id') != snapshot.get('frame_id'):
            return False
        if did.startswith('jamb-'):
            return True
        return (
            (did.startswith('portal-') or d.get('component') == 'door_frame'
             or d.get('frame_geometry_status') == 'jamb_depth_measured')
            and all(isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool)
                    and math.isfinite(d.get(k)) for k in ('x', 'y'))
        )

    jambs=[d for d in view['door_candidates'] if _is_frame_candidate(d)]
    leaves=[d for d in view['door_candidates'] if d.get('id') in projected_ids and d['id'] in closed_by_id]
    closed_raw_by_id={d['id']:d for d in snapshot.get('closed_doors', []) if isinstance(d, dict) and d.get('id')}

    def _same_jamb_and_leaf(jamb, leaf):
        if _same_projected_door(jamb, leaf):
            return True
        raw_leaf = closed_raw_by_id.get(leaf.get('id'))
        if (isinstance(raw_leaf, dict) and all(isinstance(jamb.get(k), (int, float)) for k in ('x', 'y'))
                and isinstance(raw_leaf.get('position'), (list, tuple)) and len(raw_leaf['position']) >= 2):
            jx, jy = float(jamb['x']), float(jamb['y'])
            lx, ly = float(raw_leaf['position'][0]), float(raw_leaf['position'][1])
            if math.isfinite(jx + jy + lx + ly) and math.hypot(jx - lx, jy - ly) <= .75:
                jb = math.atan2(math.sin(math.atan2(jy - pose[1], jx - pose[0]) - pose[2]),
                                math.cos(math.atan2(jy - pose[1], jx - pose[0]) - pose[2]))
                lb = math.atan2(math.sin(math.atan2(ly - pose[1], lx - pose[0]) - pose[2]),
                                math.cos(math.atan2(ly - pose[1], lx - pose[0]) - pose[2]))
                if abs(math.degrees(jb - lb)) <= 12.0:
                    return True
        return False

    matches=[(jamb['id'],leaf['id']) for jamb in jambs for leaf in leaves if _same_jamb_and_leaf(jamb,leaf)]
    unique_jamb_pairs = [
        (jamb, leaf) for jamb, leaf in matches
        if sum(j==jamb for j,_ in matches)==1 and sum(l==leaf for _,l in matches)==1
    ]
    door_leaf_matches=[(door['id'],leaf['id']) for door in view['doors']
                       if door.get('id') and door.get('frame_id')==snapshot.get('frame_id')
                       for leaf in leaves if _same_jamb_and_leaf(door,leaf)]
    measured_leaf_by_door={did:lid for did,lid in door_leaf_matches
                           if sum(d==did for d,_ in door_leaf_matches)==1 and sum(l==lid for _,l in door_leaf_matches)==1}
    for door in view['doors']:
        if door.get('id') and door.get('closed_leaf_id') and door['id'] not in measured_leaf_by_door:
            measured_leaf_by_door[door['id']] = door['closed_leaf_id']
    surfaces = {d['id']:d for d in snapshot.get('closed_doors', [])
                if d['id'] in projected_ids and d.get('source') == 'rgbd_blocking_surface'}
    blocked_matches = [(door['id'], sid) for door in view['doors'] if door.get('blocking_surface_measured')
                       for sid, surface in surfaces.items() if surface_spans_frame(surface, door)]
    blocked_leaves = {pid:sid for pid,sid in blocked_matches
                      if sum(p == pid for p,_ in blocked_matches) == 1 and sum(s == sid for _,s in blocked_matches) == 1}
    for door in view['doors']:
        if (door.get('blocking_surface_measured') and door.get('id') and door.get('closed_leaf_id')
                and door['closed_leaf_id'] in surfaces and door['id'] not in blocked_leaves):
            blocked_leaves[door['id']] = door['closed_leaf_id']
    combined = set()
    _bound_cache = {}
    _runtime_loaded = False
    _runtime_obj = None

    def _is_bound(pid):
        nonlocal _runtime_loaded, _runtime_obj
        if not pid:
            return False
        if pid in _bound_cache:
            return _bound_cache[pid]
        if not _runtime_loaded:
            from backend.doors import bound_device_runtime
            _runtime_obj = bound_device_runtime(getattr(mapping, 'node', None))
            _runtime_loaded = True
        persistence = snapshot.get('persistence', {})
        res = bool(
            _runtime_obj and _runtime_obj.portal_has_binding(
                pid, persistence.get('map_id'), getattr(mapping, 'generation', None), snapshot.get('frame_id')
            )
        )
        _bound_cache[pid] = res
        return res

    paired = {
        jamb for jamb, _ in unique_jamb_pairs
        if not (jamb.startswith('portal-') and _is_bound(jamb))
    }
    paired_portal_by_leaf = {
        leaf: jamb for jamb, leaf in unique_jamb_pairs
        if jamb in paired and jamb.startswith('portal-')
    }

    opening_evidence_map = snapshot.get('door_opening_evidence') or {}
    portals_by_id = {
        p['id']: p
        for p in snapshot.get('semantic_memory', {}).get('portals', [])
        if isinstance(p, dict) and p.get('id')
    }
    confirmed_frame_portals = [
        p for p in portals_by_id.values()
        if p.get('tracking_status') == 'confirmed'
        and p.get('frame_id') == snapshot.get('frame_id')
        and isinstance(p.get('width_m'), (int, float))
        and not isinstance(p.get('width_m'), bool)
        and math.isfinite(p['width_m'])
        and all(isinstance(p.get(k), (int, float)) and math.isfinite(p[k]) for k in ('x', 'y'))
    ]
    emitted_portal_ids = set()
    for measured,items in ((True,view['doors']),(False,view['door_candidates'])):
        for door in items:
            if not door.get('id'):continue
            if not measured and door['id'] in paired:continue
            if not all(k in door for k in ('x','y')):
                # Closed-leaf annotations deliberately omit an alleged range to
                # glass. Join their current preview ID to the bounded record.
                closed=closed_by_id.get(door['id'])
                if closed and door['id'] not in combined:
                    paired_pid = paired_portal_by_leaf.get(door['id']) or door.get('observed_portal_id') or closed.get('observed_portal_id')
                    enriched_closed = dict(closed)
                    if paired_pid and not enriched_closed.get('observed_portal_id'):
                        enriched_closed['observed_portal_id'] = paired_pid
                    if enriched_closed.get('width_m') is None:
                        width_val = None
                        if paired_pid and paired_pid in portals_by_id:
                            pw = portals_by_id[paired_pid].get('width_m')
                            if isinstance(pw, (int, float)) and not isinstance(pw, bool) and math.isfinite(pw):
                                width_val = float(pw)
                        if width_val is None:
                            raw_closed = closed_raw_by_id.get(door['id'])
                            pos = raw_closed.get('position') if isinstance(raw_closed, dict) else None
                            if isinstance(pos, (list, tuple)) and len(pos) >= 2 and all(
                                isinstance(v, (int, float)) and math.isfinite(v) for v in pos[:2]
                            ):
                                near_p = [
                                    p for p in confirmed_frame_portals
                                    if math.hypot(float(p['x']) - float(pos[0]), float(p['y']) - float(pos[1])) <= 0.65
                                ]
                                if len(near_p) == 1:
                                    width_val = float(near_p[0]['width_m'])
                                    if not enriched_closed.get('observed_portal_id'):
                                        enriched_closed['observed_portal_id'] = near_p[0]['id']
                        if width_val is not None:
                            enriched_closed['width_m'] = width_val
                    result.append(enriched_closed)
                continue
            if door.get('frame_id')!=snapshot.get('frame_id'):continue
            raw_door_id = door['id']
            nearby = matching_portals(door, snapshot['semantic_memory'].get('portals', []), door['frame_id'])
            canonical_portal = canonical_portal_cluster(door, nearby) or dominant_reopened_portal(door, nearby)
            canonical_confirmed = (
                canonical_portal
                if (canonical_portal is not None and canonical_portal.get('tracking_status') == 'confirmed')
                else None
            )
            reopened_dominant = dominant_reopened_portal(door, nearby) if len(nearby) > 1 else None
            ev_raw = opening_evidence_map.get(raw_door_id) if isinstance(opening_evidence_map, dict) else None
            ev_canon = (
                opening_evidence_map.get(canonical_confirmed['id'])
                if (isinstance(opening_evidence_map, dict) and canonical_confirmed is not None)
                else None
            )
            ev_check = ev_raw if isinstance(ev_raw, dict) else (ev_canon if isinstance(ev_canon, dict) else {})
            door_raw_state = door.get('state')
            has_frontal_open_ev = bool(
                measured
                and not door.get('blocking_surface_measured')
                and (
                    door.get('opening_status') == 'open_confirmed'
                    or door_raw_state == 'open_confirmed'
                    or (
                        ev_check.get('source') == 'frontal_rgbd_vlm'
                        and ev_check.get('status') == 'open_confirmed'
                        and ev_check.get('leaf_state') == 'open'
                        and ev_check.get('blocking_surface_measured') is False
                    )
                )
            )
            resolved_id = raw_door_id
            target_portal = None
            geometry_verified = False
            if measured and len(nearby) == 1 and nearby[0]['id'] == raw_door_id and nearby[0].get('tracking_status') == 'confirmed':
                geometry_verified = True
                target_portal = nearby[0]
            elif (
                measured
                and len(nearby) > 1
                and canonical_confirmed is not None
                and canonical_confirmed['id'] not in emitted_portal_ids
                and (
                    is_confirmed_slam_drift_cluster(nearby)
                    or reopened_dominant is not None
                    or (has_frontal_open_ev and str(raw_door_id).startswith('jamb-'))
                )
            ):
                # Confirmed multi-frame SLAM-drift duplicate cluster (or tight cluster
                # with fresh frontal RGB-D+VLM open verification): resolve to the
                # canonical confirmed portal so cross_door can verify and traverse cleanly.
                resolved_id = canonical_confirmed['id']
                geometry_verified = True
                target_portal = canonical_confirmed
            if resolved_id.startswith('portal-'):
                emitted_portal_ids.add(resolved_id)
            dx,dy=door['x']-pose[0],door['y']-pose[1]
            bearing=math.atan2(math.sin(math.atan2(dy,dx)-pose[2]),math.cos(math.atan2(dy,dx)-pose[2]))
            bearing_deg=round(math.degrees(bearing),1)
            observation = {'id':resolved_id,'width_m':door.get('width_m') if door.get('width_m') is not None else door.get('clear_width_m'),
                'distance_m':round(math.hypot(dx,dy),2) if measured or door.get('frame_geometry_status')=='jamb_depth_measured' else None,
                'bearing_deg':bearing_deg,'side':_bearing_side(bearing_deg),
                'state':'closed_hypothesis' if door_raw_state=='closed_hypothesis' else 'opening_uncertain',
                'traversable':False,'distance_basis':'measured_jambs','source':door.get('source'),
                'portal_geometry_verified':geometry_verified}
            if door.get('frame_geometry_status'):
                observation['frame_geometry_status'] = door['frame_geometry_status']
            if door.get('human_blocking_doorway') is not None:
                observation['human_blocking_doorway'] = bool(door['human_blocking_doorway'])
            if door.get('glass_hypothesis') is not None:
                observation['glass_hypothesis'] = bool(door['glass_hypothesis'])
            if door.get('needs_approach') is not None:
                observation['needs_approach'] = bool(door['needs_approach'])
            ev = None
            if isinstance(opening_evidence_map, dict):
                ev = opening_evidence_map.get(raw_door_id) or opening_evidence_map.get(resolved_id)
            ev = ev if isinstance(ev, dict) else {}
            if ev.get('glass_hypothesis') is True and observation.get('glass_hypothesis') is None:
                observation['glass_hypothesis'] = True
            if door.get('blocking_surface_measured'):
                observation['blocking_surface_measured'] = True
                leaf_id = blocked_leaves.get(raw_door_id) or blocked_leaves.get(resolved_id)
                if geometry_verified and leaf_id in closed_by_id:
                    combined.add(leaf_id)
                    if not _is_bound(resolved_id):
                        preserved_width = observation.get('width_m')
                        if preserved_width is None and target_portal is not None:
                            preserved_width = target_portal.get('width_m')
                        observation = {**closed_by_id[leaf_id], 'observed_portal_id':resolved_id,
                                       'portal_geometry_verified':True}
                        if observation.get('width_m') is None and preserved_width is not None:
                            observation['width_m'] = preserved_width
                elif not _is_bound(resolved_id):
                    _, closed_rec = _has_overlapping_closed_or_glass_cue(door, snapshot)
                    if measured and isinstance(closed_rec, dict) and closed_rec.get('id') in closed_by_id:
                        combined.add(closed_rec['id'])
                    matched_block_leaf = measured_leaf_by_door.get(raw_door_id) or measured_leaf_by_door.get(resolved_id)
                    if measured and matched_block_leaf:
                        combined.add(matched_block_leaf)
                    is_glass = bool(
                        door.get('glass_detected')
                        or door.get('glass_hypothesis')
                        or door.get('glass_barrier_detected')
                        or door.get('kind') == 'glass_sliding'
                        or (closed_rec and closed_rec.get('kind') == 'glass_sliding')
                        or ev.get('glass_hypothesis')
                        or ev.get('glass_barrier_detected')
                    )
                    observation['state'] = 'unknown_hypothesis' if door_raw_state == 'unknown_hypothesis' else 'closed_hypothesis'
                    observation['kind'] = 'glass_sliding' if is_glass else ((closed_rec or {}).get('kind') or door.get('kind') or 'unknown')
                    if is_glass:
                        observation['glass_barrier_detected'] = True
            else:
                has_closed_cue, closed_rec = _has_overlapping_closed_or_glass_cue(door, snapshot)
                matched_leaf_id = (measured_leaf_by_door.get(raw_door_id) or measured_leaf_by_door.get(resolved_id)) if measured else None
                if not has_closed_cue and matched_leaf_id is not None:
                    matched_leaf_rec = closed_raw_by_id.get(matched_leaf_id) or closed_by_id.get(matched_leaf_id)
                    if isinstance(matched_leaf_rec, dict):
                        has_closed_cue, closed_rec = True, matched_leaf_rec
                explicit_closed = (
                    door_raw_state in {'closed_hypothesis', 'glass_hypothesis', 'unknown_hypothesis'}
                    or door.get('opening_status') == 'closed_or_glass'
                    or door.get('aperture_state') == 'closed_or_glass'
                    or ev.get('status') == 'closed_or_glass'
                    or ev.get('closed_hypothesis')
                    or ev.get('glass_hypothesis')
                    or has_closed_cue
                )
                if explicit_closed and not _is_bound(resolved_id):
                    if measured and isinstance(closed_rec, dict) and closed_rec.get('id') in closed_by_id:
                        combined.add(closed_rec['id'])
                    if matched_leaf_id is not None and matched_leaf_id in closed_by_id:
                        combined.add(matched_leaf_id)
                    is_glass = bool(
                        door_raw_state == 'glass_hypothesis'
                        or door.get('glass_detected')
                        or door.get('glass_hypothesis')
                        or door.get('glass_barrier_detected')
                        or door.get('kind') == 'glass_sliding'
                        or (closed_rec and closed_rec.get('kind') == 'glass_sliding')
                        or ev.get('glass_hypothesis')
                        or ev.get('glass_barrier_detected')
                    )
                    observation['state'] = 'unknown_hypothesis' if door_raw_state == 'unknown_hypothesis' else 'closed_hypothesis'
                    observation['kind'] = 'glass_sliding' if is_glass else ((closed_rec or {}).get('kind') or door.get('kind') or 'unknown')
                    if is_glass:
                        observation['glass_barrier_detected'] = True
                elif observation['state'] == 'opening_uncertain':
                    alias_ids = tuple(dict.fromkeys(i for i in (raw_door_id, resolved_id) if i))
                    if geometry_verified and target_portal is not None:
                        verdict = confirm_real_sensor_opening(
                            mapping, snapshot, target_portal, packet=fresh_packet,
                            node=getattr(mapping, 'node', None), now=now,
                            alias_ids=alias_ids,
                            live_door=door,
                        )
                        if verdict['confirmed']:
                            observation.update(
                                state='open_measured',
                                opening_confirmed=True,
                                aperture_intervals_m=verdict['aperture_intervals_m'],
                                aperture_source=verdict['aperture_source'],
                            )
                        elif verdict['state'] == 'closed_hypothesis':
                            is_glass = bool(verdict.get('glass_barrier_detected'))
                            observation.update(
                                state='closed_hypothesis',
                                kind='glass_sliding' if is_glass else (door.get('kind') or 'unknown'),
                                opening_confirmed=False,
                                glass_barrier_detected=is_glass,
                            )
                        elif opaque_packet is not None:
                            # Legacy opt-in simulator sensor model ONLY for backwards-compatible unit tests.
                            intervals = _opaque_aperture_intervals(target_portal, opaque_packet)
                            if intervals:
                                observation.update(state='open_measured', aperture_intervals_m=intervals,
                                                   aperture_source='simulated_opaque_leaf_rgbd')
                    elif (
                        measured
                        and str(raw_door_id).startswith('jamb-')
                        and isinstance(door.get('width_m'), (int, float))
                        and math.isfinite(door['width_m'])
                        and float(door['width_m']) >= 0.80
                        and isinstance(door.get('yaw'), (int, float))
                        and math.isfinite(door['yaw'])
                        and (
                            door.get('opening_status') == 'open_confirmed'
                            or door_raw_state == 'open_confirmed'
                            or (
                                ev.get('source') == 'frontal_rgbd_vlm'
                                and ev.get('status') == 'open_confirmed'
                                and ev.get('leaf_state') == 'open'
                                and ev.get('blocking_surface_measured') is False
                            )
                        )
                    ):
                        # Measured 3D jamb-* doorway that already passed frontal RGB-D+VLM
                        # verification: re-verify strictly against ALL 3 live sensors
                        # (calibrated RGB-D + Hokuyo LiDAR + fresh frontal VLM). Never
                        # relaxes closed/glass/narrow fail-closed vetoes.
                        verdict = confirm_real_sensor_opening(
                            mapping, snapshot, door, packet=fresh_packet,
                            node=getattr(mapping, 'node', None), now=now,
                            alias_ids=alias_ids,
                            live_door=door,
                            allow_provisional_jamb=True,
                        )
                        if verdict['confirmed']:
                            observation.update(
                                state='open_measured',
                                opening_confirmed=True,
                                portal_geometry_verified=True,
                                aperture_intervals_m=verdict['aperture_intervals_m'],
                                aperture_source=verdict['aperture_source'],
                            )
                        elif verdict['state'] == 'closed_hypothesis':
                            is_glass = bool(verdict.get('glass_barrier_detected'))
                            observation.update(
                                state='closed_hypothesis',
                                kind='glass_sliding' if is_glass else (door.get('kind') or 'unknown'),
                                opening_confirmed=False,
                                glass_barrier_detected=is_glass,
                            )
            result.append(observation)
    # Visual closed-door records can be queried only while matching a current
    # annotation. Do not append historical doors which the operator cannot see.
    result.sort(key=lambda d: (d['distance_m'] is None, d['distance_m'] if d['distance_m'] is not None else float('inf'), -d.get('bearing_deg', 0.0)))
    return result[:6]


def wait_for_door_view(node, reference_scene, select, *, epoch, until):
    """Wait for current observations while the request's scene remains valid."""
    from backend.agent.door_dialogue import same_scene

    if not reference_scene.get('pose') or not hasattr(node, 'mapping'):
        return None
    nav = node.navigation
    token = getattr(nav, 'token', None)
    while time.monotonic() < until:
        if node.stop_requested or node.motion_epoch != epoch or nav.active or getattr(nav, 'token', None) != token:
            return None
        snapshot = node.mapping.snapshot(1)
        scene = scene_identity(node, snapshot)
        if not same_scene(reference_scene, scene):
            return None
        if scene.get('base_stationary') is not False:
            selected = select(current_door_observations(node.mapping, snapshot))
            if selected and time.monotonic() < until:
                return snapshot, selected
        time.sleep(.1)
    return None


def current_portal_jambs_match(mapping, snapshot, portal):
    """Re-observe a selected map portal against the current calibrated depth."""
    from nara_detection_preview import portal_jambs_match_depth

    if (portal.get('tracking_status') != 'confirmed'
            or portal.get('frame_id') != snapshot.get('frame_id')
            or snapshot.get('persistence', {}).get('localization') == 'awaiting_slam_relocalization'):
        return False
    with mapping.lock:
        packet = mapping.packet
        if (mapping.suspended or mapping.fixed_frame != portal['frame_id']
                or mapping.store.manifest.get('map_id') != snapshot.get('persistence', {}).get('map_id')
                or packet is None):
            return False
    return portal_jambs_match_depth(portal, packet, time.monotonic())


def destination_landmarks(snapshot):
    """Expose established landmarks and freshly grounded RGB-D surfaces in this visit."""
    memory = snapshot.get('semantic_memory', {})
    active_region = memory.get('active_region')
    visits = memory.get('visits', [])
    visit = visits[-1] if visits and visits[-1]['region_id'] == active_region else {}
    frames = {frame['id']: frame for frame in memory.get('keyframes', [])
              if visit and frame.get('visit_id') == visit['id']
              and frame.get('region_id') == active_region and not frame.get('legacy')
              and frame.get('analysis_status') in {'done', 'partial', 'detector_only'}}
    now = memory.get('last_visit_stamp')
    sensor_age = snapshot.get('sensor_age_s')
    fresh = (isinstance(now, (int, float)) and isinstance(sensor_age, (int, float))
             and 0 <= sensor_age <= 2 and memory.get('last_visit_pose')
             and snapshot.get('persistence', {}).get('localization') != 'awaiting_slam_relocalization')
    objects = []
    _SEATING_FAMILY = frozenset({'sofa', 'poltrona', 'banco', 'cadeira'})
    for obj in snapshot.get('objects', []):
        if obj.get('semantic_status') in {'human_confirmed', 'multi_view_supported'}:
            objects.append(obj)
            continue
        has_conflict = bool(obj.get('label_conflict'))
        if has_conflict and obj.get('affordance') != 'table_approach':
            raw_aliases = obj.get('label_aliases') or []
            if len(raw_aliases) >= 2:
                try:
                    from nara_object_grounding import category_key
                    keys = {category_key(a) for a in raw_aliases if a}
                    if keys and keys <= _SEATING_FAMILY:
                        has_conflict = False
                except Exception:
                    pass
        if (not fresh or obj.get('semantic_status') not in {'vlm_proposal', 'detector_proposal'}
                or has_conflict
                or obj.get('frame_id') != snapshot.get('frame_id') or obj.get('region_id') != active_region
                or obj.get('place_association') != 'nearby_observed_floor'):
            continue
        frame = frames.get(obj.get('evidence_keyframe_id'))
        if not frame or obj['id'] not in frame.get('object_ids', []):
            continue
        stamp = frame.get('visit_time')
        max_fresh_s = 30 if obj.get('affordance') == 'table_approach' else 120
        if not (isinstance(stamp, (int, float)) and 0 <= now - stamp <= max_fresh_s):
            continue
        if obj.get('affordance') == 'table_approach':
            if any(
                surface.get('source') == 'registered_rgbd_horizontal_plane'
                and surface.get('stamp_s') == frame.get('stamp_s')
                for surface in obj.get('table_surface_evidence', [])
            ):
                objects.append(obj)
        elif (
            obj.get('geometry_status') == 'rgbd_segmented_surface'
            and any(
                patch.get('stamp_s') == frame.get('stamp_s')
                for patch in obj.get('instance_evidence', [])
            )
        ):
            objects.append(obj)
    return objects


def observed_context(node):
    if not hasattr(node,'mapping'):return {}
    snapshot=node.mapping.snapshot(1)
    with node.lock:
        received=getattr(node,'last_scan_time',0.)
        age=time.monotonic()-received
        front=getattr(node,'frontal_distance',float('inf'))
        bridge_latched = _bridge_stop_latched(node)
        bridge_status = getattr(node, 'safety_bridge_status', None)
        telemetry={'stop_latched':bool(node.stop_requested or bridge_latched),'lidar_front_m':round(front,2) if age<.5 and math.isfinite(front) and front<100 else None,
                   'lidar_age_s':round(age,2) if received else None,'navigation_active':node.navigation.active}
        if isinstance(bridge_status, str) and bridge_status:
            telemetry['safety_bridge_status'] = bridge_status
    objects = destination_landmarks(snapshot)
    observation=snapshot.get('visual_observation') or {}
    landmarks=[];pose=snapshot.get('semantic_memory',{}).get('last_visit_pose')
    for obj in objects:
        item={k:obj[k] for k in ('id','label','semantic_status')}
        item['label_aliases']=list(obj.get('label_aliases',[obj['label']]))[:8]
        item['label_conflict']=bool(obj.get('label_conflict'))
        item['affordance']=obj.get('affordance','landmark')
        if obj.get('slope_pct') is not None:
            item['slope_pct']=obj.get('slope_pct')
        if obj.get('nbr9050_ok') is not None:
            item['nbr9050_ok']=bool(obj.get('nbr9050_ok'))
        if pose and obj.get('frame_id')==snapshot.get('frame_id'):
            dx,dy=obj['x']-pose[0],obj['y']-pose[1]
            bearing=math.atan2(math.sin(math.atan2(dy,dx)-pose[2]),math.cos(math.atan2(dy,dx)-pose[2]))
            bearing_deg=round(math.degrees(bearing),1)
            item.update(distance_m=round(math.hypot(dx,dy),2),bearing_deg=bearing_deg,side=_bearing_side(bearing_deg))
        landmarks.append(item)
    landmarks.sort(key=lambda item: (item.get('distance_m') is None, item.get('distance_m', float('inf'))))
    landmarks = landmarks[:20]
    active_mission = None
    door_mission = getattr(node, 'door_inspection_mission', None)
    route_mission = getattr(node, 'route_mission', None)
    if isinstance(door_mission, dict) and door_mission.get('status') == 'running':
        active_mission = {
            'kind': 'door_inspection',
            'stage': door_mission.get('stage'),
            'door_id': door_mission.get('door_id'),
            'side': door_mission.get('side'),
        }
    elif isinstance(route_mission, dict) and route_mission.get('status') == 'running':
        active_mission = {
            'kind': 'corridor_mission',
            'stage': route_mission.get('stage'),
            'ordinal': route_mission.get('ordinal'),
            'side': route_mission.get('side'),
            'observed_doors': route_mission.get('observed', 0),
            'progress_m': route_mission.get('progress_m'),
        }
    elif getattr(getattr(node, 'exploration', None), 'active', False):
        active_mission = {'kind': 'exploration', 'stage': 'running'}
    elif telemetry.get('navigation_active'):
        last_action = (getattr(node, 'last_decision', None) or {}).get('action_type')
        active_mission = {'kind': 'navigation', 'action_type': last_action}
    from nara_safety import FOOTPRINT
    from backend.agent.navigation_goals import places
    places_ctx = []
    for r in places(snapshot)[:20]:
        place_item = {k: r.get(k) for k in ('id', 'name', 'room_type', 'status')}
        if r.get('aliases') is not None:
            place_item['aliases'] = list(r['aliases'])
        if r.get('slope_pct') is not None:
            place_item['slope_pct'] = r['slope_pct']
        if r.get('nbr9050_ok') is not None:
            place_item['nbr9050_ok'] = bool(r['nbr9050_ok'])
        places_ctx.append(place_item)
    result = {'robot':'NARA diferencial: não desliza lateralmente',
              'places':places_ctx,
              'collision_footprint_m':{'width':round(FOOTPRINT[3]-FOOTPRINT[2],3),
                                       'length':round(FOOTPRINT[1]-FOOTPRINT[0],3),
                                       'source':'configured collision envelope, not a new physical measurement'},
              'sensors':['LiDAR','ZED RGB-D','odometria das rodas'],
              'telemetry':telemetry,
              'scene_identity':scene_identity(node,snapshot),
              'visible_portals':current_door_observations(node.mapping,snapshot),
              'landmarks':landmarks,
              'last_visual_observation':str(observation.get('description',''))[:350],
              'visual_observation_is_history':True}
    from contextlib import nullcontext
    with getattr(node.mapping, 'lock', nullcontext()):
        raw_preview = getattr(node.mapping, 'detection_preview', None)
        preview = dict(raw_preview) if isinstance(raw_preview, dict) else None
    if preview is None:
        snap_preview = snapshot.get('detection_preview')
        preview = dict(snap_preview) if isinstance(snap_preview, dict) else None
    received_at = preview.get('received_at') if isinstance(preview, dict) else None
    preview_fresh = (
        received_at is None
        or (isinstance(received_at, (int, float)) and math.isfinite(received_at) and 0.0 <= time.monotonic() - float(received_at) <= 4.0)
    )
    perc_v2 = preview.get('perception_v2') if isinstance(preview, dict) and preview_fresh else None
    if isinstance(perc_v2, dict) and perc_v2.get('ramps'):
        result['ramps'] = [dict(r) for r in perc_v2['ramps'][:6] if isinstance(r, dict)]
    rt_profile = getattr(node, 'runtime_profile', None)
    if rt_profile is not None:
        rp_block: dict = {}
        mode_val = rt_profile.get('mode') if isinstance(rt_profile, dict) else getattr(rt_profile, 'mode', None)
        if isinstance(mode_val, str) and mode_val:
            rp_block['mode'] = mode_val
        for attr in ('single_lidar_360', 'shadow_mode', 'confirm_motion'):
            val = rt_profile.get(attr) if isinstance(rt_profile, dict) else getattr(rt_profile, attr, None)
            if isinstance(val, bool):
                rp_block[attr] = val
        if rp_block:
            result['runtime_profile'] = rp_block
    active_region = snapshot.get('semantic_memory', {}).get('active_region')
    if active_region:
        result['active_region'] = active_region
    if active_mission:
        result['active_mission'] = active_mission
    return result
