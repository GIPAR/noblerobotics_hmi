"""Conservative same-process continuity for SLAM without a pose graph.

An identical occupancy grid from the SAME live DDS writer and a non-rewound
clock can retain its existing map frame after a gateway restart. Changed maps,
new writers or saved unlocalized sessions require independent relocalization.
"""
import hashlib,json,math
import numpy as np


def fingerprint(msg,publisher_gid):
    info=msg.info;origin=info.origin
    raw_scalars=[info.resolution,origin.position.x,origin.position.y,origin.position.z,
        origin.orientation.x,origin.orientation.y,origin.orientation.z,origin.orientation.w]
    if not publisher_gid or not all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in raw_scalars):return {}
    scalars=[0.0 if float(x)==0.0 else float(x) for x in raw_scalars]
    if not info.width>0 or not info.height>0 or not info.resolution>0:return {}
    grid=np.asarray(msg.data,dtype=np.int16)
    if len(grid)!=info.width*info.height or np.count_nonzero(grid>=0)<16:return {}
    if np.any((grid< -1)|(grid>100)):return {}
    sec=msg.header.stamp.sec;nanosec=msg.header.stamp.nanosec
    if (isinstance(sec,bool) or isinstance(nanosec,bool)
            or not isinstance(sec,int) or not isinstance(nanosec,int)
            or sec<0 or not 0<=nanosec<1_000_000_000):return {}
    stamp=sec+nanosec/1e9
    if not math.isfinite(stamp) or stamp<=0:return {}
    meta={'frame_id':msg.header.frame_id.lstrip('/'),'width':int(info.width),'height':int(info.height),'metric':scalars}
    if not meta['frame_id']:return {}
    digest=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()+grid.astype('<i2').tobytes()).hexdigest()
    return {'source':'occupancy_grid','frame_id':meta['frame_id'],'publisher_gid':publisher_gid,
        'stamp_s':stamp,'geometry_sha256':digest}


def can_resume(saved,current,*,pose_graph_present=False):
    if pose_graph_present or not isinstance(saved,dict) or not isinstance(current,dict):return False
    if saved.get('localized') is not True:return False
    if not current or saved.get('source')!='occupancy_grid' or current.get('source')!='occupancy_grid':return False
    if not all(saved.get(k) and saved.get(k)==current.get(k) for k in ('publisher_gid','frame_id','geometry_sha256')):return False
    a,b=saved.get('stamp_s'),current.get('stamp_s')
    return (type(a) in (float,int) and type(b) in (float,int) and math.isfinite(a) and math.isfinite(b) and 0<a<=b)
