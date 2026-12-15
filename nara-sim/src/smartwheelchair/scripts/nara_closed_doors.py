"""Visual hypotheses of closed doors, bound to RGB-D captures and SLAM poses.

These observations NEVER assert a traversable aperture. A supporting depth
plane may be a surface behind glass, so it cannot authorize handle approach.
"""
import copy
import math
import threading
import time
import uuid
from itertools import product
import cv2
import numpy as np
from nara_mapping import project_pixels
from nara_local_observation import local_observation,local_tracking_context


def capture_map_correction(capture,poses=None):
    correction=np.eye(4);anchor=capture.get('slam_anchor')
    if anchor and poses and anchor['id'] in poses:
        old=anchor['pose'];new=poses[anchor['id']];angle=new['yaw']-old['yaw']
        c,s=math.cos(angle),math.sin(angle);correction[:2,:2]=[[c,-s],[s,c]]
        correction[:2,3]=[new['x'],new['y']]-correction[:2,:2]@np.array([old['x'],old['y']])
    return correction


def handle_view_diversity(views,position):
    """Measured optical baseline/parallax; counts do not reveal hidden faces."""
    origins=[v.get('camera_origin') for v in views if v.get('camera_origin') is not None]
    result={'optical_views':len(origins),'max_baseline_m':0.,'max_parallax_rad':0.,
            'scope':'observed_camera_origins_not_opposing_surface_proof'}
    try:
        points=np.asarray(origins,float).reshape(-1,3);target=np.asarray(position,float)
        if target.shape!=(3,) or not np.isfinite([*target,*points.ravel()]).all():return result
        for i,a in enumerate(points):
            for b in points[i+1:]:
                baseline=float(np.linalg.norm(a-b));ra=a-target;rb=b-target
                distance=float(np.linalg.norm(ra)*np.linalg.norm(rb))
                if distance<1e-6:continue
                angle=math.acos(float(np.clip(np.dot(ra,rb)/distance,-1.,1.)))
                result['max_baseline_m']=max(result['max_baseline_m'],baseline)
                result['max_parallax_rad']=max(result['max_parallax_rad'],angle)
        return result
    except (ValueError,TypeError):return result


def surface_support(depth,k,transform,bbox,*,support_polygon=None):
    try:
        l,t,r,b_norm=map(float,bbox)
        if not 0<=l<r<=1 or not 0<=t<b_norm<=1:return None
        h,w=depth.shape
        v,u=np.mgrid[int(t*h):int(b_norm*h):4,int(l*w):int(r*w):4]
        z=depth[v,u];valid=np.isfinite(z)&(z>=.25)&(z<=8.)
        if support_polygon is not None:
            polygon=np.asarray(support_polygon,float)
            if (polygon.ndim!=2 or polygon.shape[1]!=2 or not 3<=len(polygon)<=16
                    or not np.isfinite(polygon).all() or np.max(np.abs(polygon))>8.):return None
            contour=np.rint(polygon*[w,h]).astype(np.int32)
            if not cv2.isContourConvex(contour) or cv2.contourArea(contour)<16:return None
            mask=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(mask,contour,1)
            valid&=mask[v,u]>0
        if valid.sum()<40:return None
        points=project_pixels(u[valid],v[valid],z[valid],k,transform)
        centre=np.median(points,axis=0)
        values,axes=np.linalg.eigh(np.cov((points-centre).T));normal=axes[:,0]
        residual=np.abs((points-centre)@normal)
        threshold=.03+.005*float(np.median(z[valid]))
        method='pca_plane'
        if abs(normal[2])>.25 or np.mean(residual<threshold)<.85:
            # Door ROIs can include floor, lintel and background. Fit an
            # actually observed majority plane instead of rotating the global
            # PCA to their average. No plane is identified as glass or a leaf.
            sample=points[::max(1,math.ceil(len(points)/512))]
            rng=np.random.default_rng(7);triples=rng.integers(0,len(sample),size=(96,3))
            a,b,c=[sample[triples[:,i]] for i in range(3)]
            normals=np.cross(b-a,c-a);lengths=np.linalg.norm(normals,axis=1)
            admissible=lengths>1e-6;normals[admissible]/=lengths[admissible,None]
            admissible&=np.abs(normals[:,2])<=.25
            if not admissible.any():return None
            normals=normals[admissible];a=a[admissible]
            distances=np.abs(np.einsum('ijk,ik->ij',sample[None,:,:]-a[:,None,:],normals))
            votes=np.mean(distances<threshold,axis=1);best=int(np.argmax(votes))
            if votes[best]<.55:return None
            normal=normals[best];centre=a[best]
            for _ in range(2):
                mask=np.abs((points-centre)@normal)<threshold
                if mask.mean()<.55:return None
                centre=np.median(points[mask],axis=0)
                _,axes=np.linalg.eigh(np.cov((points[mask]-centre).T));normal=axes[:,0]
            residual=np.abs((points-centre)@normal);method='majority_vertical_ransac'
            if abs(normal[2])>.25 or np.mean(residual<threshold)<.55:return None
        inlier_fraction=float(np.mean(residual<threshold))
        points=points[residual<threshold];centre=np.median(points,axis=0)
        tangent=np.array([-normal[1],normal[0],0.]);tangent/=np.linalg.norm(tangent)
        width=float(np.ptp(points@tangent));height=float(np.ptp(points[:,2]))
        if not .45<=width<=3. or height<.7:return None
        tf_arr=np.asarray(transform,dtype=float)
        if (tf_arr.shape==(4,4) and np.isfinite(tf_arr).all()
                and float(tf_arr[2,3])>=0.5 and abs(float(tf_arr[2,1]))>=0.7):
            # Wall-mounted posters, signs, and bulletin boards float well above
            # the floor; an unclipped architectural door surface reaches down.
            if b_norm<0.92 and float(points[:,2].min())>0.68:
                return None
            # Waist-high ramp railings, guardrails, parapets, and low counters
            # terminate well below architectural doorway headroom when unclipped.
            if t>0.08 and float(points[:,2].max())<1.48:
                return None
            if t>0.08 and b_norm<0.92 and height<1.15:
                return None
        camera=tf_arr[:3,3]
        if np.dot(camera-centre,normal)<0:normal=-normal
        up=np.cross(normal,tangent);up/=np.linalg.norm(up)
        if up[2]<0:up=-up
        horizontal=(points-centre)@tangent;vertical=(points-centre)@up
        outline=[centre+a*tangent+b*up for a,b in [(horizontal.min(),vertical.min()),
            (horizontal.min(),vertical.max()),(horizontal.max(),vertical.max()),(horizontal.max(),vertical.min())]]
        return {'position':np.round(centre,4).tolist(),'normal':np.round(normal,5).tolist(),
                'surface_outline_3d':np.round(outline,4).tolist(),
                'surface_width_m':round(width,3),'surface_height_m':round(height,3),
                'plane_fit':method,'plane_inlier_fraction':round(inlier_fraction,3),
                'depth_is_door_surface':False}
    except (ValueError,TypeError,IndexError,np.linalg.LinAlgError):return None


def handle_support(depth,k,transform,bbox):
    """Connected foreground relief; axial depth may vary along a tilted bar."""
    try:
        l,t,r,b=map(float,bbox)
        if not 0<=l<r<=1 or not 0<=t<b<=1:return None
        h,w=depth.shape;left,right=int(l*w),int(r*w);top,bottom=int(t*h),int(b*h)
        if right-left<3 or bottom-top<3:return None
        v,u=np.mgrid[top:bottom,left:right];z=depth[v,u]
        valid=np.isfinite(z)&(z>=.25)&(z<=5.)
        if valid.sum()<12 or valid.mean()<.4:return None
        pad=max(3,int(max(right-left,bottom-top)*.35))
        y0,y1=max(0,top-pad),min(h,bottom+pad);x0,x1=max(0,left-pad),min(w,right+pad)
        from nara_object_grounding import _boundary_support
        flood=np.zeros((z.shape[0]+2,z.shape[1]+2),np.uint8)
        flood[1:-1,1:-1][~valid]=1
        image=np.where(valid,z,0).astype(np.float32);candidates=[]
        threshold=.020+.005*float(np.median(z[valid]))
        for component in range(16):
            unseen=valid&(flood[1:-1,1:-1]==0)
            if not unseen.any():break
            sy,sx=np.argwhere(unseen)[0]
            label=component+2
            # Floating-range flood follows local continuity, not one fixed
            # depth band. An inclined bar remains one surface.
            cv2.floodFill(image,flood,(int(sx),int(sy)),0.,loDiff=threshold,upDiff=threshold,
                          flags=4|cv2.FLOODFILL_MASK_ONLY|(label<<8))
            selected=flood[1:-1,1:-1]==label
            if selected.sum()<12 or selected.sum()/valid.sum()<.3:continue
            foreground=np.zeros((y1-y0,x1-x0),bool)
            foreground[top-y0:bottom-y0,left-x0:right-x0]=selected
            if _boundary_support(foreground,depth[y0:y1,x0:x1])<.25:continue
            points=project_pixels(u[selected],v[selected],z[selected],k,transform)
            centre=np.median(points,axis=0)
            if np.max(np.linalg.norm(points-centre,axis=1))>.25:continue
            candidates.append(points)
        if (valid&(flood[1:-1,1:-1]==0)).any() or len(candidates)!=1:return None
        return _handle_measurement(candidates[0])
    except (ValueError,TypeError,IndexError):return None


DEFAULT_VIEW_TTL_S = 120.
DEFAULT_MAX_INTER_VIEW_GAP_S = 120.
DEFAULT_MAX_CHAIN_SPAN_S = 240.
DEFAULT_MAX_ODOM_DRIFT_M = .08


def _graspable_protrusion_shape(points):
    """Classify physically plausible graspable protrusions by 3D metric extent.

    Never uses color, material, or simulator metadata. Supports vertical pull
    bars, horizontal levers/push bars, and compact knobs/latches while
    rejecting broad panels and tiny depth noise.
    """
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 12 or not np.isfinite(points).all():
        return None
    centre = np.median(points, axis=0)
    if float(np.max(np.linalg.norm(points - centre, axis=1))) > .25:
        return None
    sizes = np.quantile(points, .95, axis=0) - np.quantile(points, .05, axis=0)
    horizontal = float(np.linalg.norm(sizes[:2]))
    vertical = float(sizes[2])
    if .015 <= horizontal <= .12 and .10 <= vertical <= .50:
        return 'vertical_bar'
    if .09 <= horizontal <= .32 and .015 <= vertical <= .10:
        return 'horizontal_lever'
    if .035 <= horizontal <= .11 and .035 <= vertical <= .11:
        return 'compact_knob'
    return None


def _extract_odom_ref(packet, capture):
    """Capture same-stamp map<-odom transform for bounded drift verification."""
    meta = capture.get('odometry_camera') if isinstance(capture, dict) else None
    if not isinstance(meta, dict):
        return None
    try:
        frame_id = meta['frame_id']
        session_id = meta['session_id']
        generation = meta['generation']
        stamp_s = meta['stamp_s']
        if (not isinstance(frame_id, str) or not frame_id.strip()
                or not isinstance(session_id, str) or not session_id.strip()
                or type(generation) is not int or generation < 0
                or not math.isfinite(stamp_s) or stamp_s < 0
                or abs(stamp_s - float(packet[4])) > 1e-6):
            return None
        odom_camera = np.asarray(meta['transform'], float)
        fixed_camera = np.asarray(packet[3], float)
        for matrix in (odom_camera, fixed_camera):
            if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
                    or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
                    or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-5)):
                return None
        map_from_odom = fixed_camera @ np.linalg.inv(odom_camera)
        return {
            'frame_id': frame_id,
            'session_id': session_id,
            'generation': generation,
            'map_from_odom': map_from_odom.tolist(),
        }
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError):
        return None


def _odom_drift_between(view_ref, anchor_ref, corr_view, corr_anchor, target):
    """Return handle-point discrepancy (m) between two views' map<-odom frames."""
    if not isinstance(view_ref, dict) or not isinstance(anchor_ref, dict):
        return None
    if any(view_ref.get(k) != anchor_ref.get(k) for k in ('frame_id', 'session_id', 'generation')):
        return float('inf')
    try:
        t_view = corr_view @ np.asarray(view_ref['map_from_odom'], float)
        t_anchor = corr_anchor @ np.asarray(anchor_ref['map_from_odom'], float)
        delta = t_view @ np.linalg.inv(t_anchor)
        reprojected = (delta @ np.r_[target, 1.])[:3]
        if not np.isfinite(reprojected).all():
            return float('inf')
        return float(math.dist(reprojected, target))
    except (ValueError, TypeError, KeyError, np.linalg.LinAlgError):
        return float('inf')


def _handle_measurement(points):
    position = np.median(points, axis=0)
    semantics = 'visible_surface_centroid'
    low, high = np.quantile(points, [.02, .98], axis=0)
    extent = high - low
    horizontal_span = float(np.linalg.norm(extent[:2]))
    if extent[2] >= .12 and extent[2] >= 3 * horizontal_span:
        # An oblique view can give one end of a vertical bar many more
        # pixels. Choose an observed point near the middle of its visible
        # span. A gap there provides no contact reference.
        middle = (low[2] + high[2]) / 2
        band = points[np.abs(points[:, 2] - middle) <= .015]
        if len(band) < 4:
            return None
        centre = np.median(band, axis=0)
        position = band[np.argmin(np.linalg.norm(band - centre, axis=1))]
        semantics = 'observed_central_band'
    elif horizontal_span >= .12 and horizontal_span >= 3 * extent[2]:
        xy = points[:, :2]
        centered = xy - np.median(xy, axis=0)
        _, axes = np.linalg.eigh(np.cov(centered.T))
        major = axes[:, -1]
        proj = centered @ major
        p_low, p_high = np.quantile(proj, [.02, .98])
        middle = (p_low + p_high) / 2.
        band = points[np.abs(proj - middle) <= .015]
        if len(band) >= 4:
            centre = np.median(band, axis=0)
            position = band[np.argmin(np.linalg.norm(band - centre, axis=1))]
            semantics = 'observed_central_band'
    return {'position': position.round(4).tolist(), 'source': 'visual_rgbd_foreground',
            'depth_support_pixels': len(points), 'multi_view_count': 1,
            'position_semantics': semantics,
            'extent_status': 'visible_surface_only', 'opposing_surfaces_confirmed': False,
            'points': points[::max(1, math.ceil(len(points) / 180))].round(4).tolist(),
            'bounds_3d': np.stack((points.min(axis=0), points.max(axis=0))).round(4).tolist()}


def _oblique_handle_support(depth, k, transform, proposal, support):
    """Isolate one metric protrusion within a currently verified visual ROI."""
    try:
        if proposal.get('handle_evaluation') != 'pull_handle':
            return None
        left, top, right, bottom = map(float, proposal.get('handle_bbox'))
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            return None
        door_left, door_top, door_right, door_bottom = proposal['bbox']
        height, width = depth.shape
        dx, dy = .20 * (right - left), .20 * (bottom - top)
        x0, x1 = math.floor(max(door_left, left - dx) * width), math.ceil(min(door_right, right + dx) * width)
        y0, y1 = math.floor(max(door_top, top - dy) * height), math.ceil(min(door_bottom, bottom + dy) * height)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None

        rows, cols = np.mgrid[y0:y1, x0:x1]
        distances = depth[rows, cols]
        valid = np.isfinite(distances) & (distances >= .25) & (distances <= 5.)
        polygon = proposal.get('support_polygon')
        if polygon is not None:
            mask = np.zeros(rows.shape, dtype=np.uint8)
            pixels = np.rint(np.asarray(polygon) * [width, height] - [x0, y0]).astype(np.int32)
            cv2.fillConvexPoly(mask, pixels, 1)
            valid &= mask != 0
        points = np.full((*rows.shape, 3), np.nan)
        points[valid] = project_pixels(cols[valid], rows[valid], distances[valid], k, transform)
        relief = (points - support['position']) @ np.asarray(support['normal'])
        foreground = (relief > .035) & (relief < .25)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), connectivity=4)
        inside = (cols >= left * width) & (cols < right * width) & (rows >= top * height) & (rows < bottom * height)
        candidates = []
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if area < 12 or x == 0 or y == 0 or x + w == x1 - x0 or y + h == y1 - y0:
                continue
            component = labels == label
            if np.count_nonzero(component & inside) < .60 * area:
                continue
            xyz = points[component]
            if _graspable_protrusion_shape(xyz) is not None:
                candidates.append(xyz)
                if len(candidates) > 1:
                    return None
        if not candidates:
            return None
        measurement = _handle_measurement(candidates[0])
        if measurement is not None:
            measurement['depth_method'] = 'connected_relief_from_door_plane'
        return measurement
    except (ValueError, TypeError, IndexError, KeyError, cv2.error):
        return None


def handle_candidates(depth,k,transform,bbox,*,support_polygon=None,prior_position=None):
    """Measured protrusions inside a visual doorway, not semantic handles.

    Gates use physical extent and foreground relief, never colors/world names.
    These candidates only choose a detail image; they cannot authorize reach.
    """
    support=surface_support(depth,k,transform,bbox,support_polygon=support_polygon)
    if support is None:return []
    try:
        l,t,r,b=map(float,bbox);h,w=depth.shape
        y0,y1=int(t*h),int(b*h);x0,x1=int(l*w),int(r*w)
        if prior_position is not None:
            # An off-axis view can project the foreground bar past the leaf.
            # Fit the leaf in its own polygon, then bound the foreground
            # search by the previously observed assembly in metres.
            prior_position = np.asarray(prior_position, dtype=float)
            if prior_position.shape != (3,) or not np.isfinite(prior_position).all():
                return []
            corners = prior_position + np.array(list(product((-.12, .12), (-.12, .12), (-.27, .27))))
            optical = np.column_stack((corners, np.ones(len(corners)))) @ np.linalg.inv(transform).T
            if np.any(optical[:,2] < .25):
                return []
            pixels = optical[:,:3] @ k.T
            uv = pixels[:,:2] / pixels[:,2,None] / [w,h]
            low, high = np.clip(uv.min(axis=0),0.,1.), np.clip(uv.max(axis=0),0.,1.)
            l,t,r,b = [*low,*high]
            y0,y1=math.floor(t*h),math.ceil(b*h)
            x0,x1=math.floor(l*w),math.ceil(r*w)
        def _scan(sx0, sx1, sy0, sy1, region_mask=None, ownership_mask=None):
            v, u = np.mgrid[sy0:sy1, sx0:sx1]
            z = depth[v, u]
            valid = np.isfinite(z) & (z >= .25) & (z <= 5.)
            if region_mask is not None:
                valid &= region_mask[v, u] > 0
            xyz = np.full((*z.shape, 3), np.nan)
            xyz[valid] = project_pixels(u[valid], v[valid], z[valid], k, transform)
            relief = (xyz - np.asarray(support['position'])) @ np.asarray(support['normal'])
            mask = valid & (relief > .035) & (relief < .25)
            if prior_position is not None:
                mask &= (np.abs(xyz - prior_position) <= [.12, .12, .27]).all(axis=2)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            found = []
            for label in range(1, count):
                x, y, width, height, area = stats[label]
                if area < 12 or min(width, height) < 2 or max(width, height) < 3:
                    continue
                component = labels == label
                if ownership_mask is not None:
                    owned = ownership_mask[sy0:sy1, sx0:sx1] > 0
                    if np.count_nonzero(component & owned) < max(6, int(.40 * area)):
                        continue
                points = xyz[component]
                shape = _graspable_protrusion_shape(points)
                if shape is None:
                    continue
                # Quantiles tolerate isolated depth edge artifacts.
                sizes = np.quantile(points, .95, axis=0) - np.quantile(points, .05, axis=0)
                horizontal = float(np.linalg.norm(sizes[:2]))
                vertical = float(sizes[2])
                box = [(sx0 + x) / w, (sy0 + y) / h,
                       (sx0 + x + width) / w, (sy0 + y + height) / h]
                if handle_support(depth, k, transform, box) is None:
                    continue
                found.append({'bbox': box, 'source': 'rgbd_protrusion_candidate', 'support_pixels': int(area),
                              'vertical_extent_m': vertical, 'horizontal_extent_m': horizontal,
                              'protrusion_shape': shape})
            return found

        if support_polygon is not None and prior_position is None:
            # The same current perspective region bounds both the supporting
            # plane and candidate pixels. Nearby coplanar walls/objects are not
            # evidence of a handle on the selected door.
            full_poly = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(full_poly, np.rint(np.asarray(support_polygon) * [w, h]).astype(np.int32), 1)
            result = _scan(x0, x1, y0, y1, region_mask=full_poly)
            if not result:
                # If a handle sits right on the inner leaf-hull margin (e.g., 2 px
                # inside and 2 px outside the recessed-leaf polygon), allow a tiny
                # 3-px dilation while requiring >=40% ownership inside full_poly.
                dilated = cv2.dilate(full_poly, np.ones((7, 7), np.uint8))
                result = _scan(max(0, x0 - 3), min(w, x1 + 3), max(0, y0 - 3), min(h, y1 + 3),
                               region_mask=dilated, ownership_mask=full_poly)
        else:
            result = _scan(x0, x1, y0, y1)
        return sorted(result, key=lambda p: -p['support_pixels'])[:3]
    except (ValueError,TypeError,IndexError,np.linalg.LinAlgError,cv2.error):return []


def consistent_handle_history(
    history,
    handle,
    packet,
    capture,
    poses,
    now,
    *,
    view_ttl_s=DEFAULT_VIEW_TTL_S,
    max_inter_view_gap_s=DEFAULT_MAX_INTER_VIEW_GAP_S,
    max_chain_span_s=DEFAULT_MAX_CHAIN_SPAN_S,
    max_odom_drift_m=DEFAULT_MAX_ODOM_DRIFT_M,
    door_id=None,
):
    """Retain evidence through abstention; count only a corroborated metric cluster.

    Bounded chain-of-custody freshness:
    - Latest corroborated view age MUST be <= view_ttl_s (default 120 s).
    - Every consecutive corroborated inter-view gap MUST be <= max_inter_view_gap_s (120 s).
    - Total view age / chain span MUST be <= max_chain_span_s (240 s).
    - Strictly invalidated on frame/map switch, door-id change, or excessive
      odometry drift (> max_odom_drift_m) or odometry session change.
    - Old timestamps and per-capture anchors are never renewed or mutated.
    """
    frame = capture['frame_id']
    stamp, received = packet[4:]
    map_id = capture.get('map_id')
    retained = []
    for view in history:
        if view.get('frame_id') != frame:
            continue
        if map_id is not None and view.get('map_id') != map_id:
            continue
        if map_id is None and view.get('map_id') is not None:
            continue
        if door_id is not None and view.get('door_id') not in {None, door_id}:
            continue
        rec = view.get('received_at', float('nan'))
        if not math.isfinite(rec) or not 0 <= now - rec <= max_chain_span_s:
            continue
        retained.append(copy.deepcopy(view))
    history = retained[-24:]
    if not handle:
        return history, []
    if not any(view['stamp_s'] == stamp for view in history) and 0 <= now - received <= view_ttl_s:
        entry = {
            **{name: capture[name] for name in ('x', 'y', 'yaw')},
            'frame_id': frame,
            'stamp_s': stamp,
            'received_at': received,
            'position': copy.deepcopy(handle['position']),
            'camera_origin': np.asarray(packet[3])[:3, 3].tolist(),
            'anchor': copy.deepcopy(capture.get('slam_anchor')),
        }
        if map_id is not None:
            entry['map_id'] = map_id
        if door_id is not None:
            entry['door_id'] = door_id
        odom_ref = _extract_odom_ref(packet, capture)
        if odom_ref is not None:
            entry['odom_ref'] = odom_ref
        if 'odometry_drift_m' in capture:
            try:
                drift_val = float(capture['odometry_drift_m'])
                if math.isfinite(drift_val):
                    entry['odometry_drift_m'] = drift_val
            except (TypeError, ValueError):
                pass
        history.append(entry)
    history = history[-24:]
    target = (capture_map_correction(capture, poses) @ np.r_[handle['position'], 1.])[:3]
    selected = []
    points = []
    locations = []
    prev_received = None
    anchor_odom_ref = None
    anchor_corr = None
    for view in reversed(history):
        rec = view['received_at']
        age = now - rec
        if not selected:
            if not 0 <= age <= view_ttl_s:
                continue
        else:
            if not 0 <= age <= max_chain_span_s:
                continue
            gap = prev_received - rec
            if not 0 <= gap <= max_inter_view_gap_s:
                continue
        explicit_drift = view.get('odometry_drift_m')
        if explicit_drift is not None and (not math.isfinite(explicit_drift) or explicit_drift > max_odom_drift_m):
            continue
        correction = capture_map_correction({'slam_anchor': view.get('anchor')}, poses)
        position = (correction @ np.r_[view['position'], 1.])[:3]
        if math.dist(position, target) > .08 or any(math.dist(position, p) > .08 for p in points):
            continue
        at = (correction @ np.array([view['x'], view['y'], 0., 1.]))[:2]
        yaw = view['yaw'] + math.atan2(correction[1, 0], correction[0, 0])
        if any(math.dist(at, p[:2]) <= .10 and abs(math.atan2(math.sin(yaw - p[2]), math.cos(yaw - p[2]))) <= .15 for p in locations):
            continue
        view_odom_ref = view.get('odom_ref')
        if anchor_odom_ref is not None and view_odom_ref is not None:
            drift = _odom_drift_between(view_odom_ref, anchor_odom_ref, correction, anchor_corr, target)
            if drift is not None and drift > max_odom_drift_m:
                continue
        selected.append({k: copy.deepcopy(v) for k, v in view.items() if k != 'frame_id'})
        points.append(position)
        locations.append([*at, yaw])
        prev_received = rec
        if anchor_odom_ref is None and view_odom_ref is not None:
            anchor_odom_ref = view_odom_ref
            anchor_corr = correction
        if len(selected) == 6:
            break
    return history, list(reversed(selected))


class ClosedDoorObservations:
    def __init__(
        self,
        capacity=32,
        clock=time.monotonic,
        *,
        view_ttl_s=DEFAULT_VIEW_TTL_S,
        max_inter_view_gap_s=DEFAULT_MAX_INTER_VIEW_GAP_S,
        max_chain_span_s=DEFAULT_MAX_CHAIN_SPAN_S,
        max_odom_drift_m=DEFAULT_MAX_ODOM_DRIFT_M,
    ):
        self.lock = threading.RLock()
        self.entries = []
        self.capacity = capacity
        self.clock = clock
        self.view_ttl_s = float(view_ttl_s)
        self.max_inter_view_gap_s = float(max_inter_view_gap_s)
        self.max_chain_span_s = float(max_chain_span_s)
        self.max_odom_drift_m = float(max_odom_drift_m)

    def invalidate_map(self, active_map_id):
        """Strictly revoke handle views belonging to any prior map session."""
        with self.lock:
            for door in self.entries:
                if door.get('map_id') != active_map_id:
                    door.update(
                        handle=None,
                        handle_views=[],
                        handle_evidence=[],
                        local_observation=None,
                        handle_visual_received_at=None,
                    )
                    door.pop('handle_conflict_stamp_s', None)
                    door.pop('opening_evidence', None)

    def set_opening_evidence(self, door_id, evidence, *, poses=None):
        """Attach or revoke real-sensor opening evidence on a matching closed-door record."""
        ev_xy = None
        ev_frame = None
        ev_stamp = None
        if (
            isinstance(evidence, dict)
            and evidence.get('status') == 'open_confirmed'
            and evidence.get('blocking_surface_measured') is False
            and all(isinstance(evidence.get(k), (int, float)) and math.isfinite(evidence[k]) for k in ('x', 'y'))
        ):
            ev_xy = (float(evidence['x']), float(evidence['y']))
            ev_frame = evidence.get('frame_id')
            st = evidence.get('stamp_s')
            ev_stamp = float(st) if isinstance(st, (int, float)) and math.isfinite(st) else None
        with self.lock:
            changed = False
            for door in self.entries:
                id_match = door.get('id') == door_id or door.get('observed_portal_id') == door_id
                geom_match = False
                if not id_match and ev_xy is not None:
                    if ev_frame is None or door.get('frame_id') in {None, ev_frame}:
                        pos = door.get('position')
                        d_stamp = door.get('stamp_s')
                        stamp_ok = (
                            ev_stamp is not None
                            and (
                                d_stamp is None
                                or (isinstance(d_stamp, (int, float)) and math.isfinite(d_stamp) and ev_stamp >= float(d_stamp))
                            )
                        )
                        if (
                            stamp_ok
                            and isinstance(pos, (list, tuple))
                            and len(pos) >= 2
                            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pos[:2])
                            and math.hypot(float(pos[0]) - ev_xy[0], float(pos[1]) - ev_xy[1]) <= .65
                        ):
                            geom_match = True
                if id_match or geom_match:
                    if evidence is None:
                        if 'opening_evidence' in door:
                            door.pop('opening_evidence', None)
                            changed = True
                    else:
                        door['opening_evidence'] = copy.deepcopy(evidence)
                        changed = True
            return changed

    def record_transparent_hypothesis(
        self,
        portal_id,
        *,
        state,
        packet,
        capture,
        keyframe_id,
        geometry,
        kind='glass_sliding',
        bbox=None,
        support_polygon=None,
        description=None,
        poses=None,
    ):
        """Record a fail-closed glass/closed hypothesis anchored to measured jamb geometry.

        Transparent glass doors often transmit stereo depth through the clear pane so
        surface_support() returns None. Anchoring the visual hypothesis to the
        measured doorway plane preserves fail-closed protection without fabricating
        surface depth or a graspable handle.
        """
        if state not in {'closed_hypothesis', 'glass_hypothesis', 'unknown_hypothesis'}:
            return None
        if not isinstance(geometry, dict):
            return None
        try:
            gx = float(geometry['x'])
            gy = float(geometry['y'])
            gyaw = float(geometry['yaw'])
            if not all(math.isfinite(v) for v in (gx, gy, gyaw)):
                return None
        except (KeyError, TypeError, ValueError):
            return None
        _, _, _, transform, stamp, received = packet
        normal = np.array([math.cos(gyaw), math.sin(gyaw), 0.], dtype=float)
        camera = np.asarray(transform, dtype=float)[:3, 3]
        raw_width = geometry.get('width_m')
        valid_geom_width = (
            isinstance(raw_width, (int, float))
            and not isinstance(raw_width, bool)
            and math.isfinite(float(raw_width))
            and float(raw_width) > 0.0
        )
        outline = geometry.get('frame_outline_3d')
        if outline is not None:
            pts = np.asarray(outline, dtype=float)
            if pts.shape == (4, 3) and np.isfinite(pts).all():
                z_mid = float(np.mean(pts[:, 2]))
                surface_outline = np.round(pts, 4).tolist()
                surf_h = round(float(np.ptp(pts[:, 2])), 3)
                outline_w = float(np.hypot(pts[2, 0] - pts[1, 0], pts[2, 1] - pts[1, 1]))
                surf_w = round(float(raw_width) if valid_geom_width else outline_w, 3)
            else:
                outline = None
        if outline is None:
            z_mid = 1.0
            surf_w = round(float(raw_width) if valid_geom_width else 1.0, 3)
            surf_h = 2.0
            tangent = np.array([-normal[1], normal[0], 0.], dtype=float)
            half = surf_w / 2.
            centre_pt = np.array([gx, gy, z_mid], dtype=float)
            surface_outline = [
                np.round(centre_pt - half * tangent + np.array([0., 0., -1.]), 4).tolist(),
                np.round(centre_pt - half * tangent + np.array([0., 0., 1.]), 4).tolist(),
                np.round(centre_pt + half * tangent + np.array([0., 0., 1.]), 4).tolist(),
                np.round(centre_pt + half * tangent + np.array([0., 0., -1.]), 4).tolist(),
            ]
        centre = np.array([gx, gy, z_mid], dtype=float)
        if float(np.dot(camera - centre, normal)) < 0.:
            normal = -normal
        correction = capture_map_correction(capture, poses)
        optimized_xy = (correction @ np.array([gx, gy, z_mid, 1.0], dtype=float))[:2]
        capture_map_id = capture.get('map_id')
        with self.lock:
            corrected = self.snapshot(poses, map_id=capture_map_id)
            match = next(
                (
                    d for d in corrected
                    if d.get('frame_id') == capture['frame_id']
                    and (capture_map_id is None or d.get('map_id') in {None, capture_map_id})
                    and (
                        (portal_id and d.get('observed_portal_id') == portal_id)
                        or (portal_id and d.get('id') == portal_id)
                        or self._same_closed_door_plane(d, np.array([optimized_xy[0], optimized_xy[1], z_mid]), normal, surf_w)
                    )
                ),
                None,
            )
            matched = next((d for d in self.entries if match and d['id'] == match['id']), None)
            if matched is None:
                matched = {'id': 'closed-door-' + uuid.uuid4().hex[:12]}
                self.entries.append(matched)
            elif stamp < matched.get('stamp_s', float('-inf')):
                return matched['id']
            matched.pop('opening_evidence', None)
            matched.update(
                position=np.round(centre, 4).tolist(),
                normal=np.round(normal, 5).tolist(),
                surface_outline_3d=surface_outline,
                surface_width_m=surf_w,
                surface_height_m=surf_h,
                plane_fit='measured_jamb_plane',
                plane_inlier_fraction=0.0,
                depth_is_door_surface=False,
                frame_id=capture['frame_id'],
                stamp_s=stamp,
                received_at=received,
                semantic_received_at=received,
                bbox=list(bbox) if bbox is not None else list(geometry.get('bbox', [0., 0., 1., 1.])),
                kind=kind,
                support_polygon=copy.deepcopy(support_polygon),
                handle_bbox=None,
                state=state,
                glass_hypothesis=bool(state == 'glass_hypothesis' or kind == 'glass_sliding'),
                handle=matched.get('handle') if matched.get('stamp_s') == stamp else None,
                handle_views=matched.get('handle_views', []) if matched.get('stamp_s') == stamp else [],
                handle_evidence=matched.get('handle_evidence', []),
                local_observation=matched.get('local_observation') if matched.get('stamp_s') == stamp else None,
                capture_pose={name: capture[name] for name in ('x', 'y', 'yaw')},
                anchor=copy.deepcopy(capture.get('slam_anchor')),
                keyframe_id=keyframe_id,
                source='focused_vlm_door_hypothesis',
                traversable=False,
            )
            if portal_id and not str(portal_id).startswith('closed-door-'):
                matched['observed_portal_id'] = portal_id
            if description:
                matched['description'] = str(description)[:350]
            if capture_map_id is not None:
                matched['map_id'] = capture_map_id
            self.entries = self.entries[-self.capacity:]
            return matched['id']

    def add(self,proposals,packet,capture,keyframe_id,poses=None,*,expected_door_id=None,
            geometry_only=False):
        _,depth,k,transform,stamp,received=packet
        # Inference freezes its RGB-D/TF before the SLAM graph may optimize.
        # Compare both observations in the current graph, but store the raw
        # geometry with its original anchor for subsequent optimizations.
        correction=capture_map_correction(capture,poses)
        optimized=lambda point:(correction@np.r_[point,1.])[:3]
        capture_map_id = capture.get('map_id')
        with self.lock:
            corrected = None
            for proposal in proposals:
                if proposal.get('state') not in {'closed','unknown','glass_hypothesis'}:continue
                support=surface_support(depth,k,transform,proposal['bbox'],support_polygon=proposal.get('support_polygon'))
                if support is None:continue
                if corrected is None:
                    corrected = self.snapshot(poses, map_id=capture_map_id)
                p=optimized(support['position']);normal=correction[:3,:3]@np.asarray(support['normal'])
                portal_ref_cand = proposal.get('observed_portal_id') or proposal.get('prior_observation_id')
                match=next((d for d in corrected if d['frame_id']==capture['frame_id'] and
                    (capture_map_id is None or d.get('map_id') in {None, capture_map_id}) and
                    (
                        (isinstance(portal_ref_cand, str) and portal_ref_cand and d.get('observed_portal_id') == portal_ref_cand)
                        or self._same_closed_door_plane(d, p, normal, support.get('surface_width_m', .8))
                    )),None)
                matched=next((d for d in self.entries if match and d['id']==match['id']),None)
                if expected_door_id is not None and (matched is None or matched['id']!=expected_door_id):continue
                if matched is not None and capture_map_id is not None and matched.get('map_id') not in {None, capture_map_id}:
                    continue
                handle_only = proposal.get('handle_only') is True
                if handle_only and (expected_door_id is None or matched is None):continue
                geometry_batch = bool(matched and matched.get('source')=='rgbd_blocking_surface' and not matched.get('handle'))
                # A newer geometric frame may arrive during a model query. It
                # did not supersede the first visual verdict. A visual rejection did.
                first_visual_handle = handle_only and geometry_batch and not matched.get('handle_rejection')
                if matched and stamp<matched.get('stamp_s',float('-inf')) and not first_visual_handle:continue
                if handle_only and stamp <= matched.get('handle_conflict_stamp_s', float('-inf')):continue
                if geometry_only and matched and not geometry_batch:
                    # Continuous depth must not refresh or erase VLM evidence
                    # about the leaf or its handle.
                    continue
                if matched is None:
                    matched={'id':'closed-door-'+uuid.uuid4().hex[:12]};self.entries.append(matched)
                previous = match.get('handle') if match else None
                previous_age = previous.get('visual_age_s') if previous else None
                handle=handle_support(depth,k,transform,proposal.get('handle_bbox'))
                tracking = handle_only and proposal.get('handle_evaluation')=='uncertain'
                if tracking:
                    handle = None
                    if (previous_age is None or previous_age>=120.
                            or stamp<=matched['stamp_s']
                            or not 0<=self.clock()-received<20.
                            or abs(np.dot(p-np.asarray(match['position']),match['normal']))>.08):
                        continue
                elif handle_only and (handle is None or proposal.get('handle_evaluation')!='pull_handle'):
                    continue
                if proposal.get('handle_evaluation')=='other':handle=None
                elif handle is None and not geometry_only and not tracking:handle=_oblique_handle_support(depth,k,transform,proposal,support)
                if handle is None and previous and proposal.get('handle_evaluation')!='other':
                    # A visual abstention is not evidence that an observed
                    # handle disappeared. Track it only with NEW foreground
                    # depth at the same localized point, never stale pixels.
                    consistent=[]
                    polygon = proposal.get('support_polygon')
                    candidates = handle_candidates(depth,k,transform,proposal['bbox'],support_polygon=polygon)
                    if not candidates and proposal.get('prior_handle_position') is not None:
                        candidates = handle_candidates(depth,k,transform,proposal['bbox'],support_polygon=polygon,
                                                       prior_position=proposal['prior_handle_position'])
                    for candidate in candidates:
                        measured=handle_support(depth,k,transform,candidate['bbox'])
                        if measured and math.dist(optimized(measured['position']),previous['position'])<.08:
                            consistent.append((measured,candidate['bbox']))
                    if len(consistent)==1:
                        handle,tracked_box=consistent[0]
                        proposal={**proposal,'handle_bbox':tracked_box}
                        handle['verification']='prior_visual_hypothesis_with_current_rgbd_tracking'
                if tracking and handle is None:continue
                if (handle_only and handle and previous_age is not None and previous_age < 120.
                        and math.dist(optimized(handle['position']), previous['position']) > .08):
                    # A new label and a real protrusion can refer to a
                    # different part of the leaf. Retain the old cluster for
                    # inspection, but revoke its authority to plan a reach.
                    matched['handle_conflict_stamp_s'] = stamp
                    continue
                if handle:
                    matched.pop('handle_conflict_stamp_s', None)
                visual_handle_at = None
                if handle and not geometry_only:
                    if handle.get('verification') == 'prior_visual_hypothesis_with_current_rgbd_tracking':
                        visual_handle_at = matched.get('handle_visual_received_at')
                    else:
                        visual_handle_at = received
                history,views=consistent_handle_history(
                    matched.get('handle_evidence',[]),handle,
                    packet,capture,poses,self.clock(),
                    view_ttl_s=self.view_ttl_s,
                    max_inter_view_gap_s=self.max_inter_view_gap_s,
                    max_chain_span_s=self.max_chain_span_s,
                    max_odom_drift_m=self.max_odom_drift_m,
                    door_id=matched['id'],
                )
                if handle:handle['multi_view_count']=len(views)
                local=local_observation(support,handle,packet,capture) if handle else None
                if local is None and proposal.get('handle_evaluation')!='other':
                    # Retain only a short-lived crop hint through abstention.
                    # Its original stamp/session remain unchanged, and current
                    # depth must corroborate it before any subsequent query.
                    local=matched.get('local_observation')
                kind = matched['kind'] if handle_only else proposal.get('kind','unknown')
                raw_state = proposal['state']
                leaf_state = matched['state'] if handle_only else (
                    raw_state if raw_state == 'glass_hypothesis' else raw_state + '_hypothesis'
                )
                semantic_at = matched['semantic_received_at'] if handle_only else received
                source = (matched['source'] if handle_only else
                          'rgbd_blocking_surface' if geometry_only else 'vlm_with_rgbd_surface_support')
                is_glass = bool(
                    matched.get('glass_hypothesis') if handle_only else (
                        proposal.get('glass_hypothesis')
                        or leaf_state == 'glass_hypothesis'
                        or kind == 'glass_sliding'
                        or proposal.get('barrier_type') == 'glass_or_transparent'
                        or proposal.get('glass_cues_visible') is True
                    )
                )
                matched.pop('opening_evidence', None)
                matched.update(**support,frame_id=capture['frame_id'],stamp_s=stamp,received_at=received,semantic_received_at=semantic_at,
                    bbox=list(proposal['bbox']),kind=kind,
                    support_polygon=copy.deepcopy(proposal.get('support_polygon')),
                    handle_bbox=proposal.get('handle_bbox'),state=leaf_state,
                    handle=handle,handle_views=views[-6:],handle_evidence=history,
                    handle_visual_received_at=visual_handle_at,
                    local_observation=local,
                    capture_pose={name:capture[name] for name in ('x','y','yaw')},
                    anchor=copy.deepcopy(capture.get('slam_anchor')),keyframe_id=keyframe_id,
                    source=source,traversable=False)
                if is_glass:
                    matched['glass_hypothesis'] = True
                portal_ref = proposal.get('observed_portal_id') or proposal.get('prior_observation_id')
                if isinstance(portal_ref, str) and portal_ref and not portal_ref.startswith('closed-door-'):
                    matched['observed_portal_id'] = portal_ref
                if capture.get('map_id') is not None:
                    matched['map_id'] = capture['map_id']
                handle_snap = None
                if handle:
                    v_age = self.clock() - visual_handle_at if visual_handle_at is not None else float('inf')
                    handle_snap = {
                        **handle,
                        'position': optimized(handle['position']).tolist(),
                        'visual_age_s': round(v_age, 3) if math.isfinite(v_age) and v_age >= 0. else None,
                    }
                updated_corr = {
                    'id': matched['id'],
                    'frame_id': capture['frame_id'],
                    'map_id': matched.get('map_id'),
                    'position': p.tolist(),
                    'normal': normal.tolist(),
                    'surface_width_m': support.get('surface_width_m', .8),
                    'observed_portal_id': matched.get('observed_portal_id'),
                    'handle': handle_snap,
                }
                if match is not None:
                    match.update(updated_corr)
                else:
                    corrected.append(updated_corr)
            self.entries=self.entries[-self.capacity:]

    def snapshot(self, poses=None, *, map_id=None, odometry_drift_m=None):
        with self.lock:
            entries = copy.deepcopy(self.entries)
        now = self.clock()
        for door in entries:
            door.pop('handle_evidence', None)  # Private evidence is not current authority.
            visual_handle_at = door.pop('handle_visual_received_at', None)
            anchor = door.get('anchor')
            if anchor and poses and anchor['id'] in poses:
                old = anchor['pose']; new = poses[anchor['id']]; a = new['yaw'] - old['yaw']; c, s = math.cos(a), math.sin(a)
                for name in ('position',):
                    x, y = door[name][:2]
                    door[name][:2] = [new['x'] + c * (x - old['x']) - s * (y - old['y']),
                                      new['y'] + s * (x - old['x']) + c * (y - old['y'])]
                x, y = door['normal'][:2]; door['normal'][:2] = [c * x - s * y, s * x + c * y]
                outline = np.asarray(door.get('surface_outline_3d'), float)
                if outline.shape == (4, 3):
                    outline[:, :2] = (outline[:, :2] - [old['x'], old['y']]) @ np.array([[c, s], [-s, c]]) + [new['x'], new['y']]
                    door['surface_outline_3d'] = outline.tolist()
                if door.get('handle'):
                    x, y = door['handle']['position'][:2]
                    door['handle']['position'][:2] = [new['x'] + c * (x - old['x']) - s * (y - old['y']),
                                                      new['y'] + s * (x - old['x']) + c * (y - old['y'])]
                    points = np.asarray(door['handle'].get('points', []), float)
                    if points.ndim == 2 and points.shape[1] == 3 and len(points):
                        points[:, :2] = (points[:, :2] - [old['x'], old['y']]) @ np.array([[c, s], [-s, c]]) + [new['x'], new['y']]
                        door['handle'].update(points=points.tolist(),
                                              bounds_3d=[points.min(axis=0).tolist(), points.max(axis=0).tolist()])
                pose = door['capture_pose']; x, y = pose['x'], pose['y']
                pose.update(x=new['x'] + c * (x - old['x']) - s * (y - old['y']),
                            y=new['y'] + s * (x - old['x']) + c * (y - old['y']), yaw=pose['yaw'] + a)
            view_corrs = []
            for view in door.get('handle_views', []):
                view_anchor = view.get('anchor', anchor)
                corr = capture_map_correction({'slam_anchor': view_anchor}, poses)
                view_corrs.append(corr)
                if not (view_anchor and poses and view_anchor['id'] in poses):
                    continue
                old = view_anchor['pose']; new = poses[view_anchor['id']]
                angle = new['yaw'] - old['yaw']; c, s = math.cos(angle), math.sin(angle)
                x, y = view['x'], view['y']
                view.update(x=new['x'] + c * (x - old['x']) - s * (y - old['y']),
                            y=new['y'] + s * (x - old['x']) + c * (y - old['y']), yaw=view['yaw'] + angle)
                if view.get('camera_origin') is not None:
                    x, y = view['camera_origin'][:2]
                    view['camera_origin'][:2] = [new['x'] + c * (x - old['x']) - s * (y - old['y']),
                                                 new['y'] + s * (x - old['x']) + c * (y - old['y'])]
                if view.get('position') is not None:
                    x, y = view['position'][:2]
                    view['position'][:2] = [new['x'] + c * (x - old['x']) - s * (y - old['y']),
                                            new['y'] + s * (x - old['x']) + c * (y - old['y'])]
            if door.get('handle'):
                confirmed = []
                confirmed_ages = []
                target = np.asarray(door['handle']['position'], float)
                prev_received = None
                anchor_odom_ref = None
                anchor_corr = None
                max_drift = None
                door_map_id = door.get('map_id')
                map_mismatch = map_id is not None and door_map_id is not None and door_map_id != map_id
                global_drift_bad = (
                    odometry_drift_m is not None
                    and (not math.isfinite(odometry_drift_m) or odometry_drift_m > self.max_odom_drift_m)
                )
                views_list = door.get('handle_views', [])
                for view, corr_view in reversed(list(zip(views_list, view_corrs))):
                    rec = view.pop('received_at', float('-inf'))
                    view_odom_ref = view.pop('odom_ref', None)
                    view_odom_drift = view.pop('odometry_drift_m', None)
                    view_map_id = view.get('map_id')
                    view_door_id = view.get('door_id')
                    age = now - rec
                    point = np.asarray(view.get('position'), float)
                    valid = (
                        not map_mismatch
                        and not global_drift_bad
                        and (map_id is None or view_map_id in {None, map_id})
                        and (view_door_id is None or view_door_id == door['id'])
                        and point.shape == (3,) and np.isfinite(point).all()
                        and math.isfinite(age) and age >= 0.
                    )
                    if valid and view_odom_drift is not None:
                        if not math.isfinite(view_odom_drift) or view_odom_drift > self.max_odom_drift_m:
                            valid = False
                        else:
                            max_drift = view_odom_drift if max_drift is None else max(max_drift, view_odom_drift)
                    if valid:
                        if not confirmed:
                            valid = age <= self.view_ttl_s
                        else:
                            gap = prev_received - rec
                            valid = age <= self.max_chain_span_s and 0 <= gap <= self.max_inter_view_gap_s
                    if valid:
                        valid = math.dist(point, target) <= .08 and all(
                            math.dist(point, other['position']) <= .08 and
                            (math.hypot(view['x'] - other['x'], view['y'] - other['y']) > .10 or
                             abs(math.atan2(math.sin(view['yaw'] - other['yaw']),
                                            math.cos(view['yaw'] - other['yaw']))) > .15)
                            for other in confirmed)
                    if valid and anchor_odom_ref is not None and view_odom_ref is not None:
                        drift = _odom_drift_between(view_odom_ref, anchor_odom_ref, corr_view, anchor_corr, target)
                        if drift is not None:
                            if drift > self.max_odom_drift_m:
                                valid = False
                            else:
                                max_drift = drift if max_drift is None else max(max_drift, drift)
                    view['metric_consistent'] = bool(valid)
                    view['age_s'] = round(max(0., age), 3) if math.isfinite(age) else None
                    if valid:
                        confirmed.append(view)
                        confirmed_ages.append(age)
                        prev_received = rec
                        if anchor_odom_ref is None and view_odom_ref is not None:
                            anchor_odom_ref = view_odom_ref
                            anchor_corr = corr_view
                door['handle']['multi_view_count'] = len(confirmed)
                door['handle']['view_diversity'] = handle_view_diversity(confirmed, door['handle']['position'])
                v_age = now - visual_handle_at if visual_handle_at is not None else float('inf')
                door['handle']['visual_age_s'] = round(v_age, 3) if math.isfinite(v_age) and v_age >= 0. else None
                if confirmed_ages:
                    oldest_age = max(confirmed_ages)
                    newest_age = min(confirmed_ages)
                    remaining = min(
                        max(0., self.view_ttl_s - newest_age),
                        max(0., self.max_chain_span_s - oldest_age),
                    )
                    door['handle']['oldest_view_age_s'] = round(oldest_age, 3)
                    door['handle']['newest_view_age_s'] = round(newest_age, 3)
                    door['handle']['chain_span_s'] = round(oldest_age - newest_age, 3)
                    door['handle']['remaining_freshness_s'] = round(remaining, 3)
                    door['handle']['freshness_basis'] = (
                        'chain_of_custody' if oldest_age > self.view_ttl_s else 'base_ttl'
                    )
                else:
                    door['handle']['oldest_view_age_s'] = None
                    door['handle']['newest_view_age_s'] = None
                    door['handle']['chain_span_s'] = None
                    door['handle']['remaining_freshness_s'] = 0.0
                    door['handle']['freshness_basis'] = 'expired'
                if max_drift is not None:
                    door['handle']['max_odom_drift_m'] = round(max_drift, 4)
            age = now - door.pop('received_at', float('-inf'))
            door['age_s'] = round(max(0., age), 3) if math.isfinite(age) else None
            age = now - door.pop('semantic_received_at', float('-inf'))
            door['semantic_age_s'] = round(max(0., age), 3) if math.isfinite(age) else None
        return entries

    def region_candidates(self,packet,capture,poses=None,*,expected_door_id,localized=False,snapshot=None):
        """Depth agreement selects where to ASK about a door, never its identity.

        Can reobserve a localized saved region without reusing its expired
        semantic authority. No protrusion, handle or traversability is inferred.
        """
        if not localized:return []
        try:
            _,depth,k,transform,_,_=packet;h,w=depth.shape
            correction=capture_map_correction(capture,poses);inverse=np.linalg.inv(correction@transform)
            doors = self.snapshot(poses) if snapshot is None else snapshot
            for door in doors:
                if door['id']!=expected_door_id or door['frame_id']!=capture['frame_id']:continue
                # Prefer loop-closed SLAM map over drifted odometry when pose
                # graph poses exist, keeping odometry as fallback for map jumps.
                local = local_tracking_context(door.get('local_observation'), packet, capture)
                map_ctx = {'basis': 'map', 'geometry': door,
                           'optical_from_basis': inverse, 'fixed_to_basis': correction}
                if poses:
                    alternatives = [map_ctx] + ([local] if local else [])
                else:
                    alternatives = ([local] if local else []) + [map_ctx]
                for context in alternatives:
                    geometry=context['geometry']
                    points=np.asarray(geometry.get('surface_outline_3d'),float);normal=np.asarray(geometry['normal'],float)
                    if (points.shape!=(4,3) or normal.shape!=(3,) or not np.isfinite(points).all()
                            or not np.isfinite(normal).all() or abs(normal[2])>.25
                            or not .99<=np.linalg.norm(normal)<=1.01):continue
                    optical=np.column_stack((points,np.ones(4)))@context['optical_from_basis'].T
                    if np.any(optical[:,2]<.25):continue
                    pixels=optical[:,:3]@k.T;uv=pixels[:,:2]/pixels[:,2,None]/[w,h]
                    low,high=np.clip(uv.min(0),0,1),np.clip(uv.max(0),0,1)
                    if np.any((high-low)*[w,h]<16):continue
                    v,u=np.mgrid[int(low[1]*h):int(high[1]*h):4,int(low[0]*w):int(high[0]*w):4]
                    z=depth[v,u];valid=np.isfinite(z)&(z>=.25)&(z<=8.)
                    if valid.sum()<40 or valid.mean()<.4:continue
                    xyz=project_pixels(u[valid],v[valid],z[valid],k,context['fixed_to_basis']@transform)
                    error=np.abs((xyz-np.asarray(geometry['position']))@normal)
                    fraction=float(np.mean(error<=.08))
                    if fraction<.70:continue
                    region = {'bbox':[*low.tolist(),*high.tolist()],
                        'prior_observation_id':door['id'],'proposal_origin':'depth_corroborated_region_only',
                        'depth_agreement_fraction':round(fraction,4),'support_pixels':int(valid.sum()),
                        'support_polygon':uv.tolist(),'reprojection_basis':context['basis']}
                    handle = geometry.get('handle')
                    age = (door.get('handle') or {}).get('visual_age_s')
                    if handle and age is not None and age < 120.:
                        predicted = np.linalg.solve(context['fixed_to_basis'], np.r_[handle['position'],1.])
                        region['prior_handle_position'] = predicted[:3].tolist()
                    return [region]
            return []
        except (ValueError,TypeError,KeyError,IndexError,np.linalg.LinAlgError):return []

    def reject_handle(self,door_id,*,stamp_s,reason):
        """A newer explicit visual contradiction revokes, never renews, evidence."""
        if not isinstance(stamp_s,(int,float)) or isinstance(stamp_s,bool) or not math.isfinite(stamp_s):return False
        with self.lock:
            door=next((d for d in self.entries if d['id']==door_id),None)
            if door is None or stamp_s < max(door.get('stamp_s', float('-inf')),
                                             door.get('handle_conflict_stamp_s', float('-inf'))):return False
            door.update(handle=None,handle_views=[],handle_evidence=[],local_observation=None,
                        stamp_s=stamp_s,handle_rejection=reason,handle_visual_received_at=None)
            door.pop('handle_conflict_stamp_s', None)
            return True

    def reprojection_candidates(self,packet,capture,poses=None,*,expected_door_id=None):
        """Known geometry proposes a NEW visual crop, never a positive label.

        Current depth must corroborate the surface and protrusion. No view
        count or semantic timestamp is changed here; the detail model must
        reconfirm the proposal before it can contribute another observation.
        """
        _,depth,k,transform,_,_=packet;h,w=depth.shape;result=[]
        try:
            correction=capture_map_correction(capture,poses)
            def project(points,inverse):
                points=np.asarray(points,float)
                if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():return None
                optical=np.column_stack((points,np.ones(len(points))))@inverse.T
                if np.any(optical[:,2]<.25):return None
                pixels=optical[:,:3]@k.T;uv=pixels[:,:2]/pixels[:,2,None]/[w,h]
                low,high=uv.min(0),uv.max(0)
                if np.any(high<=0) or np.any(low>=1):return None
                box=np.clip([*(low-[1/w,1/h]),*(high+[1/w,1/h])],0,1)
                return box.tolist() if box[2]-box[0]>=3/w and box[3]-box[1]>=3/h else None
            for door in self.snapshot(poses):
                if expected_door_id is not None and door['id'] != expected_door_id:
                    continue
                handle_age = (door.get('handle') or {}).get('visual_age_s')
                if door['frame_id'] != capture['frame_id'] or handle_age is None or handle_age >= 120.:
                    continue
                local=local_tracking_context(door.get('local_observation'),packet,capture)
                alternatives=([local] if local else [])+[{'basis':'map','geometry':door,
                    'optical_from_basis':np.linalg.inv(correction@transform),'fixed_to_basis':correction}]
                for context in alternatives:
                    geometry=context['geometry'];comparison=context['fixed_to_basis']
                    parent=project(geometry.get('surface_outline_3d'),context['optical_from_basis'])
                    box=project(geometry['handle'].get('points'),context['optical_from_basis'])
                    if parent is None or box is None:continue
                    support=surface_support(depth,k,transform,parent);handle=handle_support(depth,k,transform,box)
                    if support is None or handle is None:continue
                    at=(comparison@np.r_[handle['position'],1.])[:3]
                    plane=(comparison@np.r_[support['position'],1.])[:3]
                    normal=comparison[:3,:3]@np.asarray(support['normal'])
                    if (math.dist(at,geometry['handle']['position'])>.08 or
                            abs(np.dot(plane-np.asarray(geometry['position']),geometry['normal']))>.08 or
                            abs(np.dot(normal,geometry['normal']))<.9):continue
                    result.append({'bbox':parent,'handle_bbox':box,'state':'unknown','kind':door['kind'],
                        'proposal_origin':'rgbd_reprojection','prior_observation_id':door['id'],
                        'reprojection_basis':context['basis']})
                    break  # One corroborated crop per observed door, not a duplicate view.
            return result[:2]
        except (ValueError,TypeError,KeyError,IndexError,np.linalg.LinAlgError):return []

    def track(self,packet,capture,poses=None):
        """Refresh geometry from a NEW image at the same pose, never a timer.

        Semantic hypotheses expire after two minutes even if geometry stays.
        Independent-view counts and original image/capture metadata are kept.
        A restored session cannot refresh until the localizer permits captures.
        """
        _,depth,k,transform,stamp,received=packet
        with self.lock:
            for door in self.snapshot(poses):
                if door['semantic_age_s'] is None or door['semantic_age_s']>120:continue
                old=door['capture_pose']
                angle=abs(math.atan2(math.sin(old['yaw']-capture['yaw']),math.cos(old['yaw']-capture['yaw'])))
                if capture['frame_id']!=door['frame_id'] or math.dist((old['x'],old['y']),(capture['x'],capture['y']))>.05 or angle>.04:continue
                item=next(d for d in self.entries if d['id']==door['id'])
                if stamp<=item.get('last_tracking_stamp_s',item['stamp_s']) or received<=item['received_at']:continue
                support=surface_support(depth,k,transform,door['bbox'],support_polygon=door.get('support_polygon'))
                if support is None or math.dist(support['position'],door['position'])>.15:continue
                if door.get('handle'):
                    handle=handle_support(depth,k,transform,door.get('handle_bbox'))
                    if handle is None or math.dist(handle['position'],door['handle']['position'])>.08:continue
                item.update(received_at=received,last_tracking_stamp_s=stamp,
                    geometry_tracking='current_rgbd_same_pose')

    @staticmethod
    def _same_closed_door_plane(existing, pos_3d, normal_3d, width_m=.8):
        """Merge two observations on the same coplanar door leaf without merging adjacent doors."""
        try:
            d_pos = np.asarray(existing['position'], dtype=float)
            d_norm = np.asarray(existing['normal'], dtype=float)
            p_arr = np.asarray(pos_3d, dtype=float)
            n_arr = np.asarray(normal_3d, dtype=float)
            if abs(float(np.dot(d_norm[:2], n_arr[:2]))) <= .80:
                return False
            diff = p_arr[:2] - d_pos[:2]
            perp = abs(float(np.dot(diff, d_norm[:2])))
            if perp > .35:
                return False
            d_w = float(existing.get('surface_width_m') or .8)
            w_ref = max(d_w, float(width_m or .8))
            lat_limit = min(1.20, max(.70, .55 * w_ref))
            return math.hypot(float(diff[0]), float(diff[1])) <= lat_limit
        except (KeyError, TypeError, ValueError, IndexError):
            return False

    def projected_preview(self,packet,capture,poses=None,*,localized=False):
        """Current-depth display references; never renew semantic/reach evidence.

        A slow visual answer need not disappear at 20 seconds if a new calibrated
        image corroborates its projected region. The existing 120-second semantic
        expiry still applies. Projection alone never supplies a handle or opening.
        """
        if not localized or packet is None or not 0<=self.clock()-packet[-1]<2.:return []
        result=[]
        snap = self.snapshot(poses)
        # Prefer richer semantic/handle/glass records and fresher observations
        # when deduplicating overlapping projected boxes on the same door leaf.
        snap_ranked = sorted(
            snap,
            key=lambda d: (
                d.get('handle') is not None,
                d.get('source') != 'rgbd_blocking_surface',
                d.get('state') in {'glass_hypothesis', 'closed_hypothesis'},
                -(d.get('semantic_age_s') if d.get('semantic_age_s') is not None else 1e9),
            ),
            reverse=True,
        )
        for door in snap_ranked:
            age=door.get('semantic_age_s')
            if age is None or not 0<=age<120. or door['frame_id']!=capture['frame_id']:continue
            regions=self.region_candidates(packet,capture,poses,expected_door_id=door['id'],localized=True,snapshot=snap)
            if not regions:continue
            region=regions[0]
            box = region['bbox']
            duplicate = False
            for prev in result:
                a, b = box, prev['bbox']
                inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
                area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
                area_b = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
                iou = inter / max(1e-9, area_a + area_b - inter)
                containment = inter / min(area_a, area_b)
                if iou > .45 or containment > .70:
                    duplicate = True
                    break
            if duplicate:
                continue
            try:
                inverse=np.linalg.inv(capture_map_correction(capture,poses))
                points=np.asarray(door['surface_outline_3d'],float)
                raw=(np.column_stack((points,np.ones(4)))@inverse.T)[:,:3].tolist()
            except (ValueError,KeyError,np.linalg.LinAlgError):continue
            label = (
                'porta de vidro (hipótese)' if door['state'] == 'glass_hypothesis'
                else 'porta fechada' if door['state'] == 'closed_hypothesis'
                else 'porta: estado incerto'
            )
            result.append({'id':door['id'],'frame_id':door['frame_id'],'bbox':region['bbox'],'component':'door_leaf',
                'frame_outline':region['support_polygon'],'frame_outline_3d':raw,
                'label':label,
                'measurement_state':'unconfirmed','state':door['state'],
                'opening_status':'closed_or_glass',
                'glass_hypothesis':bool(door.get('glass_hypothesis') or door['state']=='glass_hypothesis' or door.get('kind')=='glass_sliding'),
                'current_depth_verified':True,'depth_agreement_fraction':region['depth_agreement_fraction'],
                'semantic_age_s':age,'source':'current_rgbd_closed_door_projection',
                'reason':('Superfície medida no vão. Estado da folha incerto.'
                          if door['source'] == 'rgbd_blocking_surface' else
                          'Hipótese visual anterior reprojetada com profundidade atual; passagem não autorizada.')})
        return result[:6]

    def preview(self,packet,capture,poses=None):
        result=[]
        for door in self.snapshot(poses):
            old=door['capture_pose']
            angle=abs(math.atan2(math.sin(old['yaw']-capture['yaw']),math.cos(old['yaw']-capture['yaw'])))
            if door['age_s'] is None or door['age_s']>20 or math.dist((old['x'],old['y']),(capture['x'],capture['y']))>.05 or angle>.04:continue
            # Recheck the supporting surface in the CURRENT RGB-D frame before
            # painting an old visual hypothesis on the live camera.
            support=surface_support(packet[1],packet[2],packet[3],door['bbox'],support_polygon=door.get('support_polygon'))
            if support is None or math.dist(support['position'],door['position'])>.15:continue
            label = (
                'porta de vidro (hipótese)' if door['state'] == 'glass_hypothesis'
                else 'porta fechada' if door['state'] == 'closed_hypothesis'
                else 'porta: estado incerto'
            )
            result.append({'id':door['id'],'frame_id':door['frame_id'],'bbox':door['bbox'],'label':label,
                'measurement_state':'unconfirmed','component':'door_leaf','state':door['state'],
                'opening_status':'closed_or_glass',
                'reason':'Hipótese visual com superfície de profundidade reobservada; passagem não autorizada.'})
        return result

    def persist(self):
        with self.lock:
            entries=copy.deepcopy(self.entries)
            for door in entries:
                door.pop('received_at',None);door.pop('semantic_received_at',None)
                door.pop('handle_visual_received_at', None)
                door.pop('handle_evidence',None)
                door.pop('opening_evidence',None)
                for view in door.get('handle_views',[]):
                    view.pop('received_at',None)
                    view.pop('odom_ref',None)
                    view.pop('odometry_drift_m',None)
            return entries

    def restore(self,entries):
        with self.lock:
            self.entries=copy.deepcopy(entries[-self.capacity:])
            for door in self.entries:
                door.pop('local_observation',None)
                door.pop('handle_evidence',None)
                door.pop('handle_conflict_stamp_s', None)
                door.pop('handle_visual_received_at', None)
                door.pop('opening_evidence', None)
                for view in door.get('handle_views',[]):
                    view.pop('received_at',None)
                    view.pop('odom_ref',None)
                    view.pop('odometry_drift_m',None)
                door.update(received_at=float('-inf'),semantic_received_at=float('-inf'))
