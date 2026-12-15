"""Reach-calibrated poses next to a measured handle; no fixture coordinates."""
import json
import copy
import math
import os
from pathlib import Path
import numpy as np
from nara_navigation import footprint_is_free


def resolve_handle_reference(snapshot,door_id,frame_id,*,anchor_poses=None):
    """Resolve an observed ID AFTER navigation in the current map snapshot.

    This is a geometry reference, never arrival/clearance/grip authority. The
    returned anchor is canonical at this snapshot; attaching its ORIGINAL pose
    to an already optimized point would apply the SLAM correction twice.
    """
    try:
        if snapshot.get('frame_id','').lstrip('/')!=frame_id.lstrip('/'):return None
        if snapshot.get('persistence',{}).get('localization')=='awaiting_slam_relocalization':return None
        matches=[d for d in snapshot.get('closed_doors',[]) if d.get('id')==door_id]
        if len(matches)!=1:return None
        door=matches[0];handle=door.get('handle')
        leaf_age=door.get('semantic_age_s',door.get('age_s'))
        age=(handle or {}).get('visual_age_s',leaf_age)
        if (not isinstance(age,(float,int)) or isinstance(age,bool) or not math.isfinite(age)
                or not 0<=age<120. or door.get('frame_id','').lstrip('/')!=frame_id.lstrip('/')
                or door.get('handle_conflict_stamp_s') is not None
                or not handle or handle.get('source')!='visual_rgbd_foreground'
                or type(handle.get('multi_view_count')) is not int or handle['multi_view_count']<3):return None
        point=np.asarray(handle.get('position'),float)
        if point.shape!=(3,) or not np.isfinite(point).all():return None
        result=copy.deepcopy(handle);anchor=door.get('anchor');current=None
        if anchor and anchor_poses and anchor['id'] in anchor_poses:
            pose=anchor_poses[anchor['id']]
            if not all(math.isfinite(pose[k]) for k in ('x','y','yaw')):return None
            current={'id':anchor['id'],'pose':copy.deepcopy(pose)}
        result['geometry_reference']={'door_id':door_id,'frame_id':frame_id.lstrip('/'),
            'keyframe_id':door.get('keyframe_id'),'semantic_age_s':leaf_age,'handle_visual_age_s':float(age),
            'position_scope':'current_snapshot_map','source_anchor':copy.deepcopy(anchor),'anchor':current}
        return result
    except (KeyError,TypeError,ValueError,AttributeError):return None


def handle_position_in_graph(handle,poses):
    """Update a resolved snapshot point using its own later graph correction."""
    if not isinstance(handle, dict):
        return None
    points = handle_points_in_graph(handle, poses, [handle.get('position')])
    return points[0] if points is not None else None


def handle_points_in_graph(handle, poses, samples):
    """Rebase measured sites with the same rigid correction as their handle."""
    try:
        points=np.asarray(samples,float)
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():return None
        anchor=handle['geometry_reference']['anchor']
        if anchor is None:return points.copy()
        if anchor['id'] not in poses:return None
        old=anchor['pose'];new=poses[anchor['id']]
        if not all(math.isfinite(p[k]) for p in (old,new) for k in ('x','y','yaw')):return None
        angle=new['yaw']-old['yaw'];c,s=math.cos(angle),math.sin(angle)
        points=points.copy()
        points[:,:2]=(points[:,:2]-[old['x'],old['y']])@np.array([[c,s],[-s,c]])+[new['x'],new['y']]
        return points
    except (KeyError,TypeError,ValueError):return None


def _validate_costmap(costmap):
    if costmap is None:
        return None
    if not isinstance(costmap, (tuple, list)) or len(costmap) != 2:
        raise ValueError('invalid costmap')
    cgrid, cmeta = costmap
    if cgrid is None or not isinstance(cmeta, dict):
        raise ValueError('invalid costmap')
    origin = cmeta['origin']
    resolution = float(cmeta['resolution'])
    if (len(origin) != 2 or not all(math.isfinite(float(v)) for v in (*origin, resolution))
            or resolution <= 0):
        raise ValueError('invalid costmap metadata')
    return cgrid, cmeta


def _body_transform(at):
    c, s = math.cos(at[2]), math.sin(at[2])
    return np.array([[c, -s, 0., at[0]], [s, c, 0., at[1]], [0., 0., 1., 0.], [0., 0., 0., 1.]])


def _unique_origins(origins, *, tol=1e-4):
    unique = []
    for origin in origins:
        vec = np.asarray(origin, float)
        if vec.shape != (3,) or not np.isfinite(vec).all():
            continue
        if not any(float(np.linalg.norm(vec - existing)) < tol for existing in unique):
            unique.append(vec)
    return unique


def triangulation_diagnostics(origins, handle_position, *, normal=None):
    """Structured multi-view triangulation spread and Fisher conditioning metrics.

    Purely geometric scalar telemetry derived from calibrated 3D camera origins
    and the observed handle point; never invents hidden faces or grasp authority.
    """
    result = {
        'view_count': 0,
        'unique_view_count': 0,
        'min_pairwise_parallax_rad': 0.,
        'max_pairwise_parallax_rad': 0.,
        'min_pairwise_baseline_m': 0.,
        'max_pairwise_baseline_m': 0.,
        'fisher_det': 0.,
        'fisher_min_eigenvalue': 0.,
        'fisher_condition_number': None,
        'mean_incidence_rad': None,
        'max_incidence_rad': None,
        'left_count': 0,
        'center_count': 0,
        'right_count': 0,
        'balanced_sides': False,
    }
    try:
        p = np.asarray(handle_position, float)
        if p.shape != (3,) or not np.isfinite(p).all():
            return result
        valid = []
        for item in origins or ():
            vec = np.asarray(item, float)
            if vec.shape == (3,) and np.isfinite(vec).all() and float(np.linalg.norm(vec - p)) > 1e-6:
                valid.append(vec)
        unique = _unique_origins(valid)
        result['view_count'] = len(valid)
        result['unique_view_count'] = len(unique)
        if not unique:
            return result
        rays = [v - p for v in unique]
        units = [r / float(np.linalg.norm(r)) for r in rays]
        info = np.zeros((3, 3), float)
        for u in units:
            info += np.eye(3) - np.outer(u, u)
        evals = np.linalg.eigvalsh(info)
        lmin = max(0., float(evals[0]))
        lmax = max(0., float(evals[2]))
        result['fisher_det'] = round(max(0., float(np.prod(evals))), 6)
        result['fisher_min_eigenvalue'] = round(lmin, 6)
        result['fisher_condition_number'] = round(lmax / lmin, 3) if lmin > 1e-9 else None
        if len(unique) >= 2:
            parallaxes, baselines = [], []
            for i, a in enumerate(unique):
                for j in range(i + 1, len(unique)):
                    b = unique[j]
                    baselines.append(float(np.linalg.norm(a - b)))
                    parallaxes.append(math.acos(float(np.clip(np.dot(units[i], units[j]), -1., 1.))))
            result['min_pairwise_parallax_rad'] = round(min(parallaxes), 6)
            result['max_pairwise_parallax_rad'] = round(max(parallaxes), 6)
            result['min_pairwise_baseline_m'] = round(min(baselines), 6)
            result['max_pairwise_baseline_m'] = round(max(baselines), 6)
        if normal is not None:
            n = np.asarray(normal, float)
            if n.shape == (3,) and np.isfinite(n).all() and abs(n[2]) <= .25 and np.linalg.norm(n[:2]) >= .5:
                n2 = n[:2] / float(np.linalg.norm(n[:2]))
                mean_ray_2d = np.mean([r[:2] for r in rays], axis=0)
                if np.dot(mean_ray_2d, n2) < 0:
                    n2 = -n2
                normal_angle = math.atan2(n2[1], n2[0])
                incidences = []
                for r in rays:
                    r2_norm = float(np.linalg.norm(r[:2]))
                    if r2_norm < 1e-6:
                        continue
                    r2 = r[:2] / r2_norm
                    incidences.append(math.acos(float(np.clip(np.dot(r2, n2), -1., 1.))))
                    az = math.remainder(math.atan2(r2[1], r2[0]) - normal_angle, math.tau)
                    if abs(az) <= .05:
                        result['center_count'] += 1
                    elif az > 0:
                        result['left_count'] += 1
                    else:
                        result['right_count'] += 1
                if incidences:
                    result['mean_incidence_rad'] = round(float(np.mean(incidences)), 6)
                    result['max_incidence_rad'] = round(float(max(incidences)), 6)
                result['balanced_sides'] = result['left_count'] > 0 and result['right_count'] > 0
        return result
    except (ValueError, TypeError, IndexError, np.linalg.LinAlgError):
        return result


def _evaluate_framing(points, context, at, k, w, h, *, u_bounds=(.08, .92)):
    inv_at = np.linalg.inv(at).T
    optical = np.column_stack((points, np.ones(len(points)))) @ inv_at
    if np.any(optical[:, 2] < .25):
        return None, None, 'handle_fov'
    pixels = optical[:, :3] @ k.T
    uv = pixels[:, :2] / pixels[:, 2, None] / [w, h]
    if not (((uv[:, 0] >= u_bounds[0]) & (uv[:, 0] <= u_bounds[1])
             & (uv[:, 1] >= .08) & (uv[:, 1] <= .92)).all()):
        return None, None, 'handle_fov'
    if context is None:
        return uv, None, None
    import cv2
    projected = np.column_stack((context, np.ones(len(context)))) @ inv_at
    if np.any(projected[:, 2] < .25):
        return None, None, 'context_framing'
    cpixels = projected[:, :3] @ k.T
    context_uv = cpixels[:, :2] / cpixels[:, 2, None] / [w, h]
    hull = cv2.convexHull(context_uv.astype(np.float32))
    area = cv2.contourArea(hull)
    if area < 1e-6:
        return None, None, 'context_framing'
    rectangle = np.array([[.02, .02], [.98, .02], [.98, .98], [.02, .98]], np.float32)
    intersection, _ = cv2.intersectConvexConvex(hull, rectangle)
    visible_context = float(np.clip(intersection / area, 0., 1.))
    if visible_context < .75:
        return None, visible_context, 'context_framing'
    return uv, visible_context, None


def inspection_candidates(handle,normal,grid,meta,robot_pose,base_to_optical,k,image_size,*,
                          visited=(),context_points=None,rejected_origins=(),costmap=None,
                          arrival_envelope=None,diagnostics=None):
    """Next-view hypotheses around an observed handle, not grasp authority.

    Camera translation/parallax comes from calibrated optical origins, not
    merely changing body yaw. Candidate bearings are sampled symmetrically
    within a bounded frontal cone around the observed door surface normal `n`,
    and ranked by Fisher-information triangulation conditioning weighted by
    RGB-D surface incidence relief, travel distance, and yaw-turn cost. Every
    endpoint fits the measured free map and keeps the observed handle within
    the calibrated image. Nav2 must separately verify/reach the route and a NEW
    image must verify the hypothesized gain. No hidden face, empty space behind
    glass or new handle is synthesized.
    """
    try:
        source=handle.get('source')
        if source not in {'visual_rgbd_foreground','vlm_with_rgbd_surface_support','rgbd_blocking_surface'} or grid is None or meta is None:return []
        checked_costmap = _validate_costmap(costmap)
        p=np.asarray(handle['position'],float);n=np.asarray(normal,float)
        sensor=np.asarray(base_to_optical,float);k=np.asarray(k,float);pose=np.asarray(robot_pose,float)
        w,h=image_size
        if (p.shape!=(3,) or n.shape!=(3,) or pose.shape!=(3,) or sensor.shape!=(4,4) or k.shape!=(3,3)
                or not np.isfinite([*p,*n,*pose,*sensor.ravel(),*k.ravel(),w,h]).all()
                or min(w,h,k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1])
                or not np.allclose(sensor[3],[0,0,0,1])
                or not np.allclose(sensor[:3,:3].T@sensor[:3,:3],np.eye(3),atol=1e-5)
                or not np.isclose(np.linalg.det(sensor[:3,:3]),1.) or abs(n[2])>.25
                or np.linalg.norm(n[:2])<.5):return []
        envelope = None
        if arrival_envelope is not None:
            if not isinstance(arrival_envelope, (tuple, list)) or len(arrival_envelope) != 2:
                return []
            xy_tol, yaw_tol = float(arrival_envelope[0]), float(arrival_envelope[1])
            if (isinstance(arrival_envelope[0], bool) or isinstance(arrival_envelope[1], bool)
                    or not (math.isfinite(xy_tol) and math.isfinite(yaw_tol))
                    or xy_tol < 0 or yaw_tol < 0):
                return []
            if xy_tol > 0 or yaw_tol > 0:
                envelope = (xy_tol, yaw_tol)
        camera=_body_transform(pose)@sensor;origin=camera[:3,3]
        n=n[:2]/np.linalg.norm(n[:2])
        if np.dot(origin[:2]-p[:2],n)<0:n=-n
        ray=origin[:2]-p[:2];distance=np.linalg.norm(ray)
        if distance<.5:return []
        confirmed=[np.asarray(v,float) for v in visited]
        previous=[origin,*confirmed]
        if any(v.shape!=(3,) or not np.isfinite(v).all() for v in previous):return []
        rejected=[np.asarray(v,float) for v in rejected_origins]
        if any(v.shape!=(3,) or not np.isfinite(v).all() for v in rejected):return []
        points=np.asarray(handle.get('points',[p]),float)
        if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():return []
        context=None;context_centroid=None
        if context_points is not None:
            context=np.asarray(context_points,float)
            if context.ndim!=2 or context.shape[1]!=3 or len(context)<3 or not np.isfinite(context).all():return []
            context_centroid=np.mean(context[:,:2],axis=0)
        heading_offset=math.atan2(sensor[1,2],sensor[0,2])
        normal_angle=math.atan2(n[1],n[0])
        # Build Fisher triangulation prior from confirmed handle views (or the
        # current vantage when acquiring the second view). Failed/current
        # unconfirmed poses still block re-sampling via `previous` below.
        info_origins=_unique_origins(confirmed if confirmed else [origin])
        H_prev=np.zeros((3,3),float)
        prior_units=[]
        for prior in info_origins:
            vec=prior-p;length=float(np.linalg.norm(vec))
            if length>1e-6:
                u=vec/length;prior_units.append(u);H_prev+=np.eye(3)-np.outer(u,u)
        fisher_eps=1e-2
        logdet_prev=float(np.linalg.slogdet(H_prev+fisher_eps*np.eye(3))[1])
        prior_max_spread=0.
        for i,ua in enumerate(prior_units):
            for ub in prior_units[i+1:]:
                prior_max_spread=max(prior_max_spread,math.acos(float(np.clip(np.dot(ua,ub),-1.,1.))))
        multiple_views=len(confirmed)>=2
        observed_bearings=[math.atan2(v[1]-p[1],v[0]-p[0]) for v in confirmed]
        # Bounded symmetrical frontal cone around the observed surface normal n.
        # Keeps candidates inside <= ~37 deg incidence rather than spiraling
        # deeper into oblique angles after a failed or off-axis vantage.
        offsets=(0., .12, -.12, .22, -.22, .35, -.35, .50, -.50, .65, -.65)
        radii=(1.05, 1.20, 1.45, 1.70, 2.00)
        rejected_counts={
            'behind_surface': 0, 'baseline': 0, 'rejected_origin': 0,
            'parallax': 0, 'handle_fov': 0, 'context_framing': 0,
            'arrival_envelope': 0, 'footprint_blocked': 0, 'costmap_blocked': 0,
        }
        result=[]
        for offset in offsets:
            for radius in radii:
                xy=p[:2]+radius*np.array([math.cos(normal_angle+offset),math.sin(normal_angle+offset)])
                yaw=math.atan2(p[1]-xy[1],p[0]-xy[0])-heading_offset
                # Optical origin may be offset from the body centre.
                for _ in range(3):
                    at=_body_transform([*xy,yaw])@sensor
                    yaw=math.atan2(p[1]-at[1,3],p[0]-at[0,3])-heading_offset
                at=_body_transform([*xy,yaw])@sensor
                uv,visible_context,framing_fail=_evaluate_framing(points,context,at,k,w,h)
                if framing_fail=='context_framing' and context_centroid is not None:
                    # Bounded yaw micro-adjustment toward observed door surface
                    # centroid keeps off-center handles framed without loosening
                    # handle FOV or context visibility gates.
                    opt0=at[:3,3]
                    yaw_ctx=math.atan2(context_centroid[1]-opt0[1],context_centroid[0]-opt0[0])-heading_offset
                    yaw_delta=math.remainder(yaw_ctx-yaw,math.tau)
                    for alpha in (.25, .50, .75):
                        trial_yaw=yaw+alpha*yaw_delta
                        trial_at=_body_transform([*xy,trial_yaw])@sensor
                        trial_uv,trial_ctx,trial_fail=_evaluate_framing(
                            points,context,trial_at,k,w,h,u_bounds=(.22,.78))
                        if trial_fail is None:
                            yaw,at,uv,visible_context,framing_fail=trial_yaw,trial_at,trial_uv,trial_ctx,None
                            break
                optical_origin=at[:3,3]
                if np.dot(optical_origin[:2]-p[:2],n)<.25:
                    rejected_counts['behind_surface']+=1;continue
                if rejected and any(float(np.linalg.norm(optical_origin-r))<.25 for r in rejected):
                    rejected_counts['rejected_origin']+=1;continue
                baseline=min(float(np.linalg.norm(optical_origin-v)) for v in previous)
                if baseline<.25:
                    rejected_counts['baseline']+=1;continue
                new_ray=optical_origin-p
                new_ray_norm=float(np.linalg.norm(new_ray))
                if new_ray_norm<1e-6:
                    rejected_counts['parallax']+=1;continue
                # Translation along the same spatial ray adds no parallax.
                # A different elevation angle can add it even when the
                # successful horizontal bearing is nearly unchanged.
                angles=[]
                for previous_origin in previous:
                    old_ray=previous_origin-p
                    denominator=float(np.linalg.norm(old_ray))*new_ray_norm
                    if denominator<1e-6:break
                    angles.append(math.acos(float(np.clip(np.dot(old_ray,new_ray)/denominator,-1,1))))
                if len(angles)!=len(previous) or min(angles)<.20:
                    rejected_counts['parallax']+=1;continue
                if framing_fail is not None:
                    rejected_counts[framing_fail]+=1;continue
                if envelope is not None:
                    xy_tol,yaw_tol=envelope
                    ray_2d=p[:2]-xy
                    ray_2d_len=float(np.linalg.norm(ray_2d))
                    fwd=ray_2d/ray_2d_len if ray_2d_len>1e-6 else -n
                    lat=np.array([-fwd[1],fwd[0]])
                    shifts=[np.zeros(2)]
                    if xy_tol>0:
                        shifts.extend([xy_tol*fwd,-xy_tol*fwd,xy_tol*lat,-xy_tol*lat])
                    yaw_shifts=[0.] if yaw_tol==0 else [-yaw_tol,0.,yaw_tol]
                    envelope_ok=True
                    for dxy in shifts:
                        for dyaw in yaw_shifts:
                            if not np.any(dxy) and dyaw==0.:
                                continue
                            p_at=_body_transform([xy[0]+dxy[0],xy[1]+dxy[1],yaw+dyaw])@sensor
                            p_opt=p_at[:3,3]
                            if np.dot(p_opt[:2]-p[:2],n)<.25:
                                envelope_ok=False;break
                            p_ray=p_opt-p;p_norm=float(np.linalg.norm(p_ray))
                            if p_norm<1e-6:
                                envelope_ok=False;break
                            if any(math.acos(float(np.clip(
                                    np.dot(pv-p,p_ray)/(float(np.linalg.norm(pv-p))*p_norm),-1.,1.)))<.20
                                   for pv in previous):
                                envelope_ok=False;break
                            _,_,p_fail=_evaluate_framing(points,context,p_at,k,w,h)
                            if p_fail is not None:
                                envelope_ok=False;break
                        if not envelope_ok:
                            break
                    if not envelope_ok:
                        rejected_counts['arrival_envelope']+=1;continue
                if not footprint_is_free(grid,meta['origin'],meta['resolution'],*xy,yaw,padding=.12):
                    rejected_counts['footprint_blocked']+=1;continue
                if checked_costmap is not None:
                    cgrid,cmeta=checked_costmap
                    if not footprint_is_free(cgrid,cmeta['origin'],cmeta['resolution'],*xy,yaw,padding=.12):
                        rejected_counts['costmap_blocked']+=1;continue
                parallax=angles[0]
                u_new=new_ray/new_ray_norm
                H_new=H_prev+(np.eye(3)-np.outer(u_new,u_new))
                evals=np.linalg.eigvalsh(H_new)
                fisher_det=max(0.,float(np.prod(evals)))
                fisher_lmin=max(0.,float(evals[0]))
                logdet_new=float(np.linalg.slogdet(H_new+fisher_eps*np.eye(3))[1])
                fisher_info_gain=max(0.,logdet_new-logdet_prev)
                spread=max([prior_max_spread,*[math.acos(float(np.clip(np.dot(u_new,u),-1.,1.))) for u in prior_units]])
                ray_2d_opt=new_ray[:2]
                ray_2d_opt_norm=float(np.linalg.norm(ray_2d_opt))
                ray_2d_unit=ray_2d_opt/ray_2d_opt_norm if ray_2d_opt_norm>1e-6 else n
                incidence_rad=math.acos(float(np.clip(np.dot(ray_2d_unit,n),-1.,1.)))
                normal_az=math.remainder(math.atan2(ray_2d_unit[1],ray_2d_unit[0])-normal_angle,math.tau)
                sector='center' if abs(normal_az)<=.05 else ('left' if normal_az>0 else 'right')
                travel_vec=xy-pose[:2]
                travel_dist=float(np.linalg.norm(travel_vec))
                if travel_dist>.05:
                    travel_heading=math.atan2(travel_vec[1],travel_vec[0])
                    yaw_turn=(abs(math.remainder(travel_heading-pose[2],math.tau))
                              +abs(math.remainder(yaw-travel_heading,math.tau)))
                else:
                    yaw_turn=abs(math.remainder(yaw-pose[2],math.tau))
                bearing=math.atan2(new_ray[1],new_ray[0])
                confirmed_delta=(min(abs(math.remainder(bearing-observed,math.tau)) for observed in observed_bearings)
                                 if observed_bearings else 0.)
                # Composite Next-Best-View utility: D/E-optimal Fisher
                # triangulation conditioning weighted by RGB-D protrusion
                # relief cos^2(incidence), balanced against travel distance,
                # differential-drive yaw drift, oblique incidence (>30 deg),
                # and optimal sensor range (~1.5 m).
                relief_factor=math.cos(incidence_rad)**2
                excess_inc=max(0.,incidence_rad-math.radians(30.))
                utility_score=(
                    .35*(.35*fisher_info_gain+fisher_lmin)*relief_factor
                    -.55*travel_dist
                    -.14*yaw_turn
                    -.45*(incidence_rad**2)
                    -.90*(excess_inc**2)
                    -.05*((new_ray_norm-1.5)**2)
                    -(.70*confirmed_delta if multiple_views else 0.)
                )
                framing_margin=float(min(np.min(uv-.08),np.min(.92-uv)))
                entry={'x':float(xy[0]),'y':float(xy[1]),'yaw':float(yaw),
                    'camera_origin':optical_origin.tolist(),'camera_baseline_m':baseline,
                    'view_parallax_rad':parallax,'min_observed_parallax_rad':min(angles),
                    'projected_handle':uv.tolist(),
                    'distance_m':travel_dist,
                    'camera_range_m':new_ray_norm,
                    'normal_azimuth_rad':round(normal_az,6),
                    'incidence_rad':round(incidence_rad,6),
                    'incidence_deg':round(math.degrees(incidence_rad),2),
                    'sector':sector,
                    'predicted_yaw_turn_rad':round(yaw_turn,6),
                    'fisher_info_gain':round(fisher_info_gain,6),
                    'fisher_min_eigenvalue':round(fisher_lmin,6),
                    'fisher_det':round(fisher_det,6),
                    'triangulation_spread_rad':round(spread,6),
                    'framing_margin_uv':round(framing_margin,4),
                    'utility_score':round(utility_score,6),
                    'target_semantics':'handle_hypothesis' if source=='visual_rgbd_foreground' else 'door_surface_hypothesis',
                    'source':'observed_handle_next_view'}
                if visible_context is not None:entry['context_visible_fraction']=visible_context
                if multiple_views:
                    entry['confirmed_bearing_delta_rad']=confirmed_delta
                result.append(entry)
        # Round continuous score terms so exact left/right symmetries keep
        # deterministic sampling order under SE(2) map transforms.
        ranked=sorted(result,key=lambda g:(-round(g['utility_score'],6),round(g['distance_m'],6)))
        if isinstance(diagnostics, dict):
            prior_diag=triangulation_diagnostics(info_origins,p,normal=[n[0],n[1],0.])
            top=ranked[0] if ranked else None
            diagnostics.clear()
            diagnostics.update({
                'normal_angle_rad':round(normal_angle,6),
                'cone_half_angle_rad':.65,
                'total_sampled':len(offsets)*len(radii),
                'feasible_count':len(ranked),
                'sector_counts':{
                    'left':sum(1 for g in ranked if g['sector']=='left'),
                    'center':sum(1 for g in ranked if g['sector']=='center'),
                    'right':sum(1 for g in ranked if g['sector']=='right'),
                },
                'rejected_counts':dict(rejected_counts),
                'prior_triangulation':prior_diag,
                'top_candidate':({
                    'utility_score':top['utility_score'],
                    'incidence_rad':top['incidence_rad'],
                    'incidence_deg':top['incidence_deg'],
                    'normal_azimuth_rad':top['normal_azimuth_rad'],
                    'sector':top['sector'],
                    'fisher_info_gain':top['fisher_info_gain'],
                    'fisher_min_eigenvalue':top['fisher_min_eigenvalue'],
                    'fisher_det':top['fisher_det'],
                    'min_observed_parallax_rad':round(top['min_observed_parallax_rad'],6),
                    'triangulation_spread_rad':top['triangulation_spread_rad'],
                    'predicted_yaw_turn_rad':top['predicted_yaw_turn_rad'],
                    'distance_m':round(top['distance_m'],6),
                    'camera_range_m':round(top['camera_range_m'],6),
                    'context_visible_fraction':top.get('context_visible_fraction'),
                } if top is not None else None),
            })
        return ranked
    except (ValueError,TypeError,KeyError,IndexError,np.linalg.LinAlgError):return []


def valid_profile(profile):
    try:
        if isinstance(profile,dict) and 'staging_distance_m' in profile:
            d=profile['staging_distance_m']
            if isinstance(d,bool) or not isinstance(d,(float,int)) or not math.isfinite(d) or not .1<=d<=2.:return False
        if isinstance(profile,dict) and 'arm_model' in profile:
            if profile['arm_model']!='study_avatar_right' or profile.get('hand_sides')!=['right']:return False
            offset=np.asarray(profile.get('base_link_in_footprint_m'),float)
            if offset.shape!=(3,) or not np.isfinite(offset).all():return False
            for key,low,high in [('approach_clearance_m',.25,.30),('position_margin_m',.01,.05),
                                 ('yaw_margin_rad',.01,.05),('height_margin_m',.01,.03)]:
                value=profile.get(key)
                if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or not low<=value<=high:return False
        return (isinstance(profile,dict) and all(isinstance(profile[k],(int,float)) and
            not isinstance(profile[k],bool) and math.isfinite(profile[k]) for k in
            ('lateral_m','forward_m','height_min_m','height_max_m')) and
            .45<=profile['lateral_m']<=.85 and abs(profile['forward_m'])<=.3 and
            .5<=profile['height_min_m']<profile['height_max_m']<=1.5 and
            isinstance(profile.get('align_to_surface',False),bool) and
            isinstance(profile.get('hand_sides',['left','right']),list) and
            bool(profile.get('hand_sides',['left','right'])) and
            all(s in ('left','right') for s in profile.get('hand_sides',['left','right'])))
    except (KeyError,TypeError,ValueError):return False


def study_workspace_checked(handle_in_footprint,profile):
    """Finite calibration-envelope check, not continuous collision validation.

    Check nominal + eight planar boundary offsets, three yaw and three height
    offsets. Actual final pose, TF, collision observations and joint feedback
    must be checked again before any arm actuation. The model is study-only.
    """
    from nara_arm_geometry import vertical_approach
    offset=np.asarray(profile['base_link_in_footprint_m'],float)
    p=np.asarray(handle_in_footprint,float)
    errors=[np.zeros(2),*[profile['position_margin_m']*np.array([math.cos(a),math.sin(a)])
                          for a in np.linspace(0,2*math.pi,8,endpoint=False)]]
    for error in errors:
        for yaw in (-profile['yaw_margin_rad'],0.,profile['yaw_margin_rad']):
            c,s=math.cos(yaw),math.sin(yaw)
            xy=np.array([[c,s],[-s,c]])@(p[:2]-error)-offset[:2]
            for dz in (-profile['height_margin_m'],0.,profile['height_margin_m']):
                target=[*xy,p[2]+dz-offset[2]]
                if vertical_approach(target,clearance_m=profile['approach_clearance_m']) is None:return False
    return True


def reach_profile():
    # There is deliberately no default human reach. A simulation fixture
    # profile may be configured explicitly; physical use needs calibration.
    path=os.getenv('NARA_HANDLE_REACH_PROFILE')
    if not path:return None
    try:
        data=json.loads(Path(path).read_text())
        return data if valid_profile(data) else None
    except (OSError,ValueError):return None


def preapproach_pose(goal,grid,meta,*,distance_m,costmap=None):
    """Observed straight corridor behind a goal; not an arm reach claim.

    A Nav2 through-poses action can reach this staging pose before the fine
    endpoint. Every body sample in between must be free in the measured map
    (and in the optional live costmap snapshot when supplied).
    A local controller and the independent LiDAR writer still check motion.
    """
    try:
        pose=[goal[k] for k in ('x','y','yaw')]
        if grid is None or meta is None or isinstance(distance_m,bool) or not isinstance(distance_m,(float,int)):
            return None
        if not .1<=distance_m<=2. or not all(math.isfinite(v) for v in [*pose,distance_m]):return None
        resolution=float(meta['resolution'])
        if not math.isfinite(resolution) or resolution<=0:return None
        checked_costmap=_validate_costmap(costmap)
        step=min(.05,resolution/2)
        if checked_costmap is not None:
            step=min(step,float(checked_costmap[1]['resolution'])/2)
        c,s=math.cos(pose[2]),math.sin(pose[2]);direction=np.array([c,s])
        for d in np.linspace(0,distance_m,math.ceil(distance_m/step)+1):
            xy=np.asarray(pose[:2])-d*direction
            if not footprint_is_free(grid,meta['origin'],resolution,*xy,pose[2],padding=.12):return None
            if checked_costmap is not None:
                cgrid,cmeta=checked_costmap
                if not footprint_is_free(cgrid,cmeta['origin'],cmeta['resolution'],*xy,pose[2],padding=.12):return None
        xy=np.asarray(pose[:2])-distance_m*direction
        return float(xy[0]),float(xy[1]),float(pose[2])
    except (KeyError,TypeError,ValueError,IndexError):return None


def candidates(handle,grid,meta,robot_pose,profile,*,normal=None,costmap=None):
    if (not valid_profile(profile) or grid is None or meta is None or
            handle.get('source')!='visual_rgbd_foreground' or handle.get('multi_view_count',0)<3):return []
    try:
        checked_costmap=_validate_costmap(costmap)
    except (KeyError,TypeError,ValueError):
        return []
    p=np.asarray(handle.get('position'),float)
    if p.shape!=(3,) or not np.isfinite(p).all() or not profile['height_min_m']<=p[2]<=profile['height_max_m']:return []
    result=[]
    # A configured hand can reach along a measured surface, without guessing
    # the hidden slider direction or using the simulator's fixture axes.
    aligned=profile.get('align_to_surface',False)
    if aligned:
        n=np.asarray(normal,float)
        if n.shape!=(3,) or not np.isfinite(n).all() or abs(n[2])>.25 or np.linalg.norm(n[:2])<.5:return []
        n=n[:2]/np.linalg.norm(n[:2])
        # Surface normals have sign ambiguity: use the observed robot side.
        if np.dot(np.asarray(robot_pose[:2])-p[:2],n)<0:n=-n
        tangent=math.atan2(n[0],-n[1]);headings=[tangent,tangent+math.pi]
    else:
        headings=[robot_pose[2]+float(o) for o in np.linspace(-math.pi,math.pi,24,endpoint=False)]
    for heading in headings:
        c,s=math.cos(heading),math.sin(heading)
        for hand_side in (-1,1):
            side='left' if hand_side>0 else 'right'
            if side not in profile.get('hand_sides',['left','right']):continue
            reach=np.array([c*profile['forward_m']-s*hand_side*profile['lateral_m'],
                            s*profile['forward_m']+c*hand_side*profile['lateral_m']])
            target=p[:2]-reach
            if aligned and np.dot(target-p[:2],n)<=0:continue
            workspace=profile.get('arm_model')=='study_avatar_right'
            if workspace and not study_workspace_checked(
                    [profile['forward_m'],hand_side*profile['lateral_m'],p[2]],profile):continue
            if not footprint_is_free(grid,meta['origin'],meta['resolution'],*target,heading,padding=.12):continue
            if not all(footprint_is_free(grid,meta['origin'],meta['resolution'],
                *(target-d*np.array([c,s])),heading,padding=.12) for d in np.linspace(0,.4,5)):continue
            if checked_costmap is not None:
                cgrid,cmeta=checked_costmap
                if not all(footprint_is_free(cgrid,cmeta['origin'],cmeta['resolution'],
                    *(target-d*np.array([c,s])),heading,padding=.12) for d in np.linspace(0,.4,5)):continue
            option={'x':float(target[0]),'y':float(target[1]),'yaw':heading,
                'hand_side':side,
                'distance_m':float(np.linalg.norm(target-np.asarray(robot_pose[:2])))}
            if workspace:option.update(arm_path_checked=True,position_margin_m=profile['position_margin_m'],
                                       yaw_margin_rad=profile['yaw_margin_rad'])
            if staging := profile.get('staging_distance_m'):
                offsets = (0., .2, .4, .6) if workspace else (0.,)
                for offset in offsets:
                    distance = staging + offset
                    stage = preapproach_pose(option, grid, meta, distance_m=distance, costmap=checked_costmap)
                    if stage is not None:
                        result.append({**option, 'preapproach_pose':list(stage), 'preapproach_distance_m':distance})
            else:
                result.append(option)
    # Equal-distance symmetric candidates retain the robot-relative sampling
    # order rather than changing sides due to floating-point roundoff.
    return sorted(result,key=lambda p:round(p['distance_m'],8))
