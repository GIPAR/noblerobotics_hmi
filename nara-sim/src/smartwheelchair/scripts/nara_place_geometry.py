"""Room partitions and visual doorway measurements, using observed geometry only.

Partition labels are temporary; SemanticMemory supplies persistent place IDs.
A visible doorway is a hypothesis until its two jambs have metric support.
"""
import math
import cv2
import numpy as np
from nara_mapping import project_pixels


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
    # A table/panel occupies its XY cell. Check nearby observed floor on the
    # viewing side, rather than assigning every visible object to the camera room.
    if camera_pose is None:return 0
    toward=np.asarray([camera_pose['x']-point[0],camera_pose['y']-point[1]],dtype=float)
    length=float(np.linalg.norm(toward))
    if length<1e-6:return 0
    toward/=length
    for offset in (.15,.3,.45,.6):
        label=label_at(labels,meta,np.asarray(point[:2])+toward*offset)
        if label:return label
    return 0


def visual_door_geometry(proposal,depth,k,transform):
    """Measure jamb strips; never use the open doorway's background as its pose."""
    try:
        l,t,r,b=map(float,proposal['bbox'])
        if not (0<=l<r<=1 and 0<=t<b<=1):return None
        h,w=depth.shape;points=[]
        for edge in (l,r):
            lo=max(0,int((edge-.025)*w));hi=min(w,int((edge+.025)*w)+1)
            v,u=np.mgrid[int((t+.12*(b-t))*h):int((b-.08*(b-t))*h):2,lo:hi:2]
            z=depth[v,u];valid=np.isfinite(z)&(z>.25)&(z<6)
            if valid.sum()<12:return None
            # Prefer the nearby frame over the farther scene behind the opening.
            near=float(np.percentile(z[valid],30));valid&=np.abs(z-near)<.25
            if valid.sum()<10:return None
            cloud=project_pixels(u[valid],v[valid],z[valid],k,transform)
            if np.ptp(cloud[:,2])<.55:return None
            points.append(np.median(cloud,axis=0))
        a,b=points;width=float(np.linalg.norm(a[:2]-b[:2]))
        if not .85<=width<=3.2 or abs(a[2]-b[2])>.6:return None
        center=(a+b)*.5;tangent=(b-a)[:2]/width
        normal=np.array([tangent[1],-tangent[0]])
        return {'x':float(center[0]),'y':float(center[1]),'z':float(center[2]),
                'yaw':math.atan2(normal[1],normal[0]),'width_m':round(width,3),
                'jambs':[a.tolist(),b.tolist()],'kind':'visual_rgbd_door',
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
