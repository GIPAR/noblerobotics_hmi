"""Approximate 2D visual coverage for choosing views, never motor authority.

Historical coverage uses measured RGB-D ray lengths and capture-time poses.
Candidate gain uses free occupancy rays as a forecast; it does NOT certify
object coverage, hidden surfaces, semantic recognition or collision-free motion.
"""
import math
import numpy as np


def capture_visibility(packet):
    _,depth,k,transform,_,_=packet
    h,w=depth.shape;columns=np.unique(np.linspace(0,w-1,48).astype(int));ends=[]
    for u in columns:
        stripe=depth[max(0,h//4):max(1,3*h//4),u]
        valid=stripe[np.isfinite(stripe)&(stripe>=.25)&(stripe<=8.)]
        if len(valid)<max(3,len(stripe)//4):continue
        # Near depth across the vertical stripe deliberately stops before a
        # foreground object rather than claiming to see behind it.
        z=float(np.percentile(valid,10));point=np.array([(u-k[0,2])*z/k[0,0],0.,z,1.])
        fixed=transform@point;ends.append(fixed[:2].tolist())
    return {'origin':transform[:2,3].tolist(),'ends':ends,'source':'capture_rgbd_near_depth_rays',
            'heading_rad':math.atan2(transform[1,2],transform[0,2])}


def camera_model(packet,base_pose):
    if packet is None:return None
    _,depth,k,tf,_,_=packet
    yaw=base_pose[2];c,s=math.cos(yaw),math.sin(yaw)
    delta=tf[:2,3]-base_pose[:2]
    optical_heading=math.atan2(tf[1,2],tf[0,2])
    return {'offset':[c*delta[0]+s*delta[1],-s*delta[0]+c*delta[1]],
        'yaw_offset':math.atan2(math.sin(optical_heading-yaw),math.cos(optical_heading-yaw)),
        'fov':float(2*math.atan(depth.shape[1]/(2*k[0,0]))),'range_m':4.}


def forecast_rays(pose,model):
    x,y,yaw=pose;c,s=math.cos(yaw),math.sin(yaw);ox,oy=model['offset']
    origin=np.array([x+c*ox-s*oy,y+s*ox+c*oy])
    angles=yaw+model['yaw_offset']+np.linspace(-model['fov']/2,model['fov']/2,48)
    ends=origin+model['range_m']*np.column_stack((np.cos(angles),np.sin(angles)))
    return {'origin':origin,'ends':ends}


def visible_mask(grid,meta,rays):
    mask=np.zeros(grid.shape,bool)
    origin=np.asarray(rays.get('origin'),float);ends=np.asarray(rays.get('ends'),float)
    if origin.shape!=(2,) or ends.ndim!=2 or ends.shape[1]!=2 or not len(ends):return mask
    if not np.isfinite(origin).all() or not np.isfinite(ends).all():return mask
    delta=ends-origin;length=np.linalg.norm(delta,axis=1);maximum=min(6.,float(length.max()))
    distances=np.arange(0.,maximum,meta['resolution']*.75)
    if not len(distances):return mask
    points=origin+delta[:,None,:]/np.maximum(length[:,None,None],1e-6)*distances[None,:,None]
    cells=np.floor((points-np.asarray(meta['origin']))/meta['resolution']).astype(int)
    x,y=cells[:,:,0],cells[:,:,1]
    inside=(x>=0)&(y>=0)&(x<grid.shape[1])&(y<grid.shape[0])&(distances[None,:]<=length[:,None])
    values=grid[np.clip(y,0,grid.shape[0]-1),np.clip(x,0,grid.shape[1]-1)]
    free=(values>=0)&(values<25)
    # Ignore a small UNKNOWN camera mounting shadow only; occupied cells veto
    # visibility even at the origin. Never clear map data or measured obstacles.
    allowed=inside&(free|((values<0)&(distances[None,:]<.3)))
    visible=np.logical_and.accumulate(allowed,axis=1)&free
    mask[y[visible],x[visible]]=True
    return mask


def analyzed_coverage(frames,grid,meta,poses=None,region_id=None):
    result=np.zeros(grid.shape,bool)
    for frame in frames:
        if region_id and frame.get('region_id')!=region_id:continue
        if frame.get('analysis_status','done')!='done':continue
        capture=frame.get('pose',{})
        if (frame.get('context_role')=='door_detail' or capture.get('context_role')=='door_detail'
                or capture.get('inspection_kind')=='requested_door_handle'
                or capture.get('jamb_target_region')):
            # The packet still contains the whole depth image, while the
            # semantic model saw only a door crop or a focused task.
            continue
        rays=capture.get('visibility')
        if not rays:continue  # Legacy captures have no measured ray bounds.
        anchor=capture.get('slam_anchor')
        if anchor and poses and anchor['id'] in poses:
            old=anchor['pose'];new=poses[anchor['id']];angle=new['yaw']-old['yaw'];c,s=math.cos(angle),math.sin(angle)
            points=np.array([rays['origin'],*rays['ends']],float)
            if points.ndim!=2 or points.shape[1]!=2:continue
            points=(points-[old['x'],old['y']])@np.array([[c,s],[-s,c]])+[new['x'],new['y']]
            rays={'origin':points[0],'ends':points[1:]}
        result|=visible_mask(grid,meta,rays)
    return result


def _visibility_ray_area(visibility):
    """Estimate measured 2D RGB-D fan area from captured near-depth ray ends."""
    if not isinstance(visibility, dict):
        return 1.0
    try:
        origin = np.asarray(visibility.get('origin'), dtype=float)
        ends = np.asarray(visibility.get('ends'), dtype=float)
        if origin.shape != (2,) or ends.ndim != 2 or ends.shape[1] != 2 or len(ends) < 2:
            return 1.0
        if not np.isfinite(origin).all() or not np.isfinite(ends).all():
            return 1.0
        vecs = ends - origin
        cross = np.abs(vecs[:-1, 0] * vecs[1:, 1] - vecs[:-1, 1] * vecs[1:, 0])
        return max(.05, float(.5 * np.sum(cross)))
    except (TypeError, ValueError):
        return 1.0


def angular_heading_diversity(frames, *, num_bins=6, region_id=None, include_transition=False):
    """Information-theoretic 360-degree camera-heading diversity across views.

    Bins measured camera headings into K equal sectors around 360 degrees and
    computes sector coverage ratio, normalized Shannon entropy H_ang in [0, 1]
    weighted by measured RGB-D ray area when available, and the minimal
    circular arc span (360 deg minus the largest unobserved blind wedge).
    """
    bins = max(2, int(num_bins))
    bin_weights = [0.0] * bins
    bin_counts = [0] * bins
    headings = []
    for frame in frames:
        if region_id and frame.get('region_id') != region_id:
            continue
        status = frame.get('analysis_status', 'done')
        if status in {'pending', 'canceled'}:
            continue
        capture = frame.get('pose', {}) if isinstance(frame.get('pose'), dict) else {}
        role = frame.get('context_role', capture.get('context_role', 'interior'))
        if (role == 'door_detail'
                or capture.get('inspection_kind') == 'requested_door_handle'
                or capture.get('jamb_target_region')):
            continue
        if role == 'door_transition' and not include_transition:
            continue
        vis = capture.get('visibility') if isinstance(capture.get('visibility'), dict) else None
        raw_heading = vis.get('heading_rad') if vis is not None else None
        if not isinstance(raw_heading, (int, float)) or not math.isfinite(raw_heading):
            raw_heading = capture.get('yaw')
        if not isinstance(raw_heading, (int, float)) or not math.isfinite(raw_heading):
            continue
        theta = math.atan2(math.sin(float(raw_heading)), math.cos(float(raw_heading)))
        headings.append(theta)
        shifted = (theta + math.pi) % math.tau
        idx = int(math.floor(shifted / (math.tau / bins))) % bins
        bin_counts[idx] += 1
        bin_weights[idx] += _visibility_ray_area(vis)

    distinct_bins = sum(1 for count in bin_counts if count > 0)
    coverage_ratio = round(distinct_bins / bins, 4)
    total_weight = sum(bin_weights)
    if total_weight > 0. and distinct_bins >= 2:
        entropy = -sum((w / total_weight) * math.log(w / total_weight) for w in bin_weights if w > 0.)
        normalized_entropy = round(max(0.0, min(1.0, entropy / math.log(bins))), 4)
    else:
        normalized_entropy = 0.0

    if len(headings) < 2:
        yaw_span_deg = 0.0
        unobserved_arc_deg = 360.0
    else:
        ordered = sorted((h % math.tau) for h in headings)
        gaps = [ordered[i + 1] - ordered[i] for i in range(len(ordered) - 1)]
        gaps.append(math.tau - (ordered[-1] - ordered[0]))
        max_gap = max(gaps)
        yaw_span_deg = round(max(0.0, math.degrees(math.tau - max_gap)), 1)
        unobserved_arc_deg = round(min(360.0, math.degrees(max_gap)), 1)

    return {
        'angular_coverage_ratio': coverage_ratio,
        'distinct_heading_bins': distinct_bins,
        'covered_sectors': distinct_bins,
        'total_heading_bins': bins,
        'heading_entropy_normalized': normalized_entropy,
        'yaw_span_deg': yaw_span_deg,
        'unobserved_arc_deg': unobserved_arc_deg,
        'view_count': len(headings),
        'bin_counts': bin_counts,
    }


def best_heading(grid,meta,position,arrival_yaw,seen,model,mask=None):
    """Rank views whose shortest turn from arrival fits measured free space.

    Endpoint validity alone can demand a turn through a wall with the chair's
    asymmetric footprint. This conservative sampling ranks observations only;
    Nav2 and the final sensor interlock still validate the actual trajectory.
    """
    from nara_navigation import footprint_is_free
    candidates=[]
    for offset in (0.,math.pi/4,-math.pi/4,math.pi/2,-math.pi/2,3*math.pi/4,-3*math.pi/4,math.pi):
        yaw=math.atan2(math.sin(arrival_yaw+offset),math.cos(arrival_yaw+offset))
        if not footprint_is_free(grid,meta['origin'],meta['resolution'],*position,yaw):continue
        visible=visible_mask(grid,meta,forecast_rays((*position,yaw),model))
        new=visible&~seen
        if mask is not None:new&=mask
        gain=float(np.count_nonzero(new)*meta['resolution']**2)
        score=gain-.15*abs(offset)
        candidates.append({'yaw':yaw,'gain_m2':gain,'score':score})
    for candidate in sorted(candidates,key=lambda c:c['score'],reverse=True):
        delta=math.atan2(math.sin(candidate['yaw']-arrival_yaw),math.cos(candidate['yaw']-arrival_yaw))
        # Bound the maximum corner movement between samples to half a cell.
        from nara_safety import FOOTPRINT
        xmin,xmax,ymin,ymax=FOOTPRINT
        radius=math.hypot(max(abs(xmin),abs(xmax))+.05,max(abs(ymin),abs(ymax))+.05)
        steps=max(1,math.ceil(abs(delta)*radius/(meta['resolution']*.5)))
        if all(footprint_is_free(grid,meta['origin'],meta['resolution'],*position,arrival_yaw+delta*t)
               for t in np.linspace(0,1,steps+1)):
            return candidate
    return None


def object_viewpoint(grid,meta,pose,objects,frames,model,failed=(),attempts=None,room_mask=None):
    """Propose a distinct observation of an already measured, unconfirmed object.

    Unlike metric coverage, semantic evidence may need another view of known
    space. No pose or label from a simulator inventory enters this selection.
    The proposal still requires an actual Nav2 path and sensor-vetoed execution.
    """
    from nara_exploration import clear_segment
    from nara_navigation import footprint_is_free
    attempts=attempts or {};candidates=[]
    for obj in objects:
        if obj.get('semantic_status') not in {'vlm_proposal','detector_proposal'}:continue
        if attempts.get(obj['id'],0)>=4:continue
        if not (obj.get('instance_evidence') or obj.get('table_surface_evidence')):continue
        history=[f['pose'] for f in frames if obj['id'] in f.get('object_ids',[]) and not f.get('legacy')]
        if not history:continue
        target=np.array([obj['x'],obj['y']],float)
        bearings=[math.atan2(p['y']-target[1],p['x']-target[0]) for p in history
                  if math.hypot(p['y']-target[1],p['x']-target[0])>1e-6]
        for radius in (1.6,2.2):
            for angle in np.linspace(-math.pi,math.pi,24,endpoint=False):
                position=target+radius*np.array([math.cos(angle),math.sin(angle)])
                if math.dist(position,pose[:2])<.55:continue
                if any(math.dist(position,p[:2])<.9 for p in failed):continue
                yaw=math.atan2(target[1]-position[1],target[0]-position[0])-model['yaw_offset']
                yaw=math.atan2(math.sin(yaw),math.cos(yaw))
                if any(math.dist(position,[p['x'],p['y']])<.65 and abs(math.atan2(math.sin(yaw-p['yaw']),math.cos(yaw-p['yaw'])))<.55 for p in history):continue
                cell=np.floor((position-meta['origin'])/meta['resolution']).astype(int)
                if room_mask is not None and (not (0<=cell[1]<grid.shape[0] and 0<=cell[0]<grid.shape[1]) or not room_mask[cell[1],cell[0]]):continue
                if not footprint_is_free(grid,meta['origin'],meta['resolution'],*position,yaw):continue
                # Verify line-of-sight stopping 0.35 m short of the target so
                # the object's own occupied cell does not self-block while
                # walls or barriers between candidate and target are rejected.
                to_target=target-position
                dist_target=float(np.linalg.norm(to_target))
                if dist_target>.35:
                    stop=target-to_target/dist_target*.35
                    if not clear_segment(grid,meta['origin'],meta['resolution'],position,stop):continue
                distance=math.dist(position,pose[:2])
                turn=abs(math.atan2(math.sin(yaw-pose[2]),math.cos(yaw-pose[2])))
                min_az_diff=min((abs(math.remainder(angle-b,math.tau)) for b in bearings),default=math.pi)
                az_bonus=2.5*min(min_az_diff,math.radians(90))
                candidates.append((distance+.35*turn+attempts.get(obj['id'],0)-az_bonus,{
                    'x':float(position[0]),'y':float(position[1]),'yaw':yaw,
                    'kind':'object_inspection','object_id':obj['id'],
                    'min_azimuth_diff_deg':round(math.degrees(min_az_diff),1),
                    'path_estimate_m':round(distance*1.4,2),'predicted_new_visible_m2':0.}))
    return min(candidates,key=lambda p:p[0])[1] if candidates else None
