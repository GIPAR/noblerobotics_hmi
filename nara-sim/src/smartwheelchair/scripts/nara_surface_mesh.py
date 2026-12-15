"""SLAM-anchored RGB-D surfaces with a bounded hot cache and durable archive.

Keeps organized depth connectivity, rejects jumps/invalid pixels and rebases
captured patches against their SLAM node. This is not a watertight TSDF mesh.
"""
import math,os,threading,tempfile,gzip,json,hashlib
from collections import OrderedDict,deque
from pathlib import Path
import numpy as np
from nara_mapping import project_pixels
from nara_map_store import atomic_json

_ANGLE_KEYS=('yaw','roll','pitch')


def _quantize_pose(pose):
    """Quantize pose coordinates to 1 mm and angles to 0.1 deg for stable cache keys."""
    quantized=[]
    for key,value in sorted(pose.items()):
        if isinstance(value,(int,float)) and not isinstance(value,bool):
            fval=float(value)
            if not math.isfinite(fval):
                quantized.append((key,str(fval)))
            elif key in _ANGLE_KEYS:
                quantized.append((key,int(round(math.degrees(fval)*10.0))%3600))
            else:
                quantized.append((key,int(round(fval*1000.0))))
        else:
            quantized.append((key,value))
    return tuple(quantized)


def _order_quad_strips(triangles):
    """Order grid triangles into paired-quad row-major strips without changing winding."""
    if len(triangles)<=1:return triangles
    is_lower=(triangles[:,1]<triangles[:,2]).astype(np.int8)
    b=np.where(is_lower,triangles[:,0],triangles[:,2])
    c=triangles[:,1]
    return triangles[np.lexsort((is_lower,b,c))]


def _extract_quads(triangles):
    """Pair organized upper-left (a,c,b) and lower-right (b,c,d) triangles into quads (a,b,c,d)."""
    if len(triangles)<2:return np.empty((0,4),dtype=np.int64)
    is_upper=(triangles[:,0]<triangles[:,2])&(triangles[:,2]<triangles[:,1])
    is_lower=(triangles[:,0]<triangles[:,1])&(triangles[:,1]<triangles[:,2])
    upper=triangles[is_upper];lower=triangles[is_lower]
    if not len(upper) or not len(lower):return np.empty((0,4),dtype=np.int64)
    n_v=int(triangles.max())+1
    ukey=upper[:,2].astype(np.int64)*n_v+upper[:,1]
    lkey=lower[:,0].astype(np.int64)*n_v+lower[:,1]
    u_order=np.argsort(ukey)
    ukey_s=ukey[u_order];upper_s=upper[u_order]
    pos=np.searchsorted(ukey_s,lkey)
    in_bounds=pos<len(ukey_s)
    valid=np.zeros(len(lkey),dtype=bool)
    valid[in_bounds]=ukey_s[pos[in_bounds]]==lkey[in_bounds]
    if not np.any(valid):return np.empty((0,4),dtype=np.int64)
    matched_l=lower[valid];matched_u=upper_s[pos[valid]]
    quads=np.column_stack((matched_u[:,0],matched_l[:,0],matched_l[:,1],matched_l[:,2]))
    return quads[np.argsort(quads[:,0])]


def _quad_neighbors(quads):
    """Compute edge-verified (right, left, down, up) quad adjacency arrays."""
    count=len(quads)
    n_v=int(quads.max())+1
    a=quads[:,0];b=quads[:,1];c=quads[:,2];d=quads[:,3]
    at_a=np.full(n_v,-1,dtype=np.int32)
    at_a[a]=np.arange(count,dtype=np.int32)

    r_idx=at_a[b]
    r_ok=r_idx>=0
    r_ok[r_ok]&=quads[r_idx[r_ok],2]==d[r_ok]
    r_idx=np.where(r_ok,r_idx,-1)

    d_idx=at_a[c]
    d_ok=d_idx>=0
    d_ok[d_ok]&=quads[d_idx[d_ok],1]==d[d_ok]
    d_idx=np.where(d_ok,d_idx,-1)

    l_idx=np.full(count,-1,dtype=np.int32)
    valid_r=r_idx>=0
    l_idx[r_idx[valid_r]]=np.flatnonzero(valid_r).astype(np.int32)

    u_idx=np.full(count,-1,dtype=np.int32)
    valid_d=d_idx>=0
    u_idx[d_idx[valid_d]]=np.flatnonzero(valid_d).astype(np.int32)
    return at_a,r_idx,l_idx,d_idx,u_idx


def _coarsen_quads(quads,mode='2x2'):
    """Merge edge-connected 2x1 or 2x2 quads while strictly preserving depth discontinuities."""
    count=len(quads)
    if count<2:return np.empty((0,4),dtype=np.int64)
    a=quads[:,0];b=quads[:,1];c=quads[:,2];d=quads[:,3]
    at_a,r_idx,l_idx,d_idx,u_idx=_quad_neighbors(quads)

    r_list=r_idx.tolist();l_list=l_idx.tolist()
    d_list=d_idx.tolist();u_list=u_idx.tolist()
    row_p=[-1]*count;col_p=[-1]*count
    for start in range(count):
        if row_p[start]!=-1:continue
        row_p[start]=0;col_p[start]=0
        stack=[start]
        while stack:
            i=stack.pop();rp=row_p[i];cp=col_p[i]
            nxt=r_list[i]
            if nxt!=-1 and row_p[nxt]==-1:row_p[nxt]=rp;col_p[nxt]=cp^1;stack.append(nxt)
            nxt=l_list[i]
            if nxt!=-1 and row_p[nxt]==-1:row_p[nxt]=rp;col_p[nxt]=cp^1;stack.append(nxt)
            nxt=d_list[i]
            if nxt!=-1 and row_p[nxt]==-1:row_p[nxt]=rp^1;col_p[nxt]=cp;stack.append(nxt)
            nxt=u_list[i]
            if nxt!=-1 and row_p[nxt]==-1:row_p[nxt]=rp^1;col_p[nxt]=cp;stack.append(nxt)

    rp_arr=np.asarray(row_p,dtype=np.int8)
    cp_arr=np.asarray(col_p,dtype=np.int8)
    if mode=='2x1':
        mi=np.flatnonzero((cp_arr==0)&(r_idx>=0))
        if not len(mi):return np.empty((0,4),dtype=np.int64)
        mr=r_idx[mi]
        return np.column_stack((a[mi],b[mr],c[mi],d[mr]))

    dr_idx=at_a[d]
    ci=np.flatnonzero((rp_arr==0)&(cp_arr==0)&(r_idx>=0)&(d_idx>=0)&(dr_idx>=0))
    if not len(ci):return np.empty((0,4),dtype=np.int64)
    ri=r_idx[ci];di=d_idx[ci];dri=dr_idx[ci]
    ok=(quads[dri,1]==quads[ri,3])&(quads[dri,2]==quads[di,3])
    ci=ci[ok];ri=ri[ok];di=di[ok];dri=dri[ok]
    if not len(ci):return np.empty((0,4),dtype=np.int64)
    return np.column_stack((a[ci],b[ri],c[di],d[dri]))


def _quads_to_triangles(quads):
    if not len(quads):return np.empty((0,3),dtype=np.int64)
    t1=quads[:,[0,2,1]];t2=quads[:,[1,2,3]]
    return np.stack((t1,t2),axis=1).reshape(-1,3)


def _select_coherent_quad_blocks(quads,target_tris):
    """Grow compact 2D edge-connected quad patches from opposite ends to preserve coverage and shared edges."""
    if target_tris<=0:return np.empty((0,3),dtype=np.int64)
    if len(quads)*2<=target_tris:return _quads_to_triangles(quads)
    target_quads=target_tris//2
    if target_quads<=0:return _quads_to_triangles(quads[:1])[:target_tris]
    count=len(quads)
    _,r_idx,l_idx,d_idx,u_idx=_quad_neighbors(quads)
    r_l=r_idx.tolist();l_l=l_idx.tolist();d_l=d_idx.tolist();u_l=u_idx.tolist()
    picked=bytearray(count);deg=bytearray(count);selected=[]
    q1=(target_quads+1)//2 if target_quads>=2 else target_quads
    q2=target_quads-q1
    seeds=[(0,q1)]+([(count-1,q2)] if q2>0 else [])
    for seed,quota in seeds:
        taken=0
        queue=deque()
        if not picked[seed]:
            picked[seed]=1;selected.append(seed);taken+=1;queue.append(seed)
            for nxt in (r_l[seed],d_l[seed],l_l[seed],u_l[seed]):
                if nxt!=-1 and not picked[nxt]:
                    deg[nxt]+=1;queue.append(nxt)
        while queue and taken<quota:
            cur=queue.popleft()
            if picked[cur]:continue
            picked[cur]=1;selected.append(cur);taken+=1
            if taken>=quota:break
            for nxt in (r_l[cur],d_l[cur],l_l[cur],u_l[cur]):
                if nxt!=-1 and not picked[nxt]:
                    deg[nxt]+=1
                    if deg[nxt]>=2:queue.appendleft(nxt)
                    else:queue.append(nxt)
        if taken<quota:
            scan=range(count) if seed==0 else range(count-1,-1,-1)
            for idx in scan:
                if not picked[idx]:
                    picked[idx]=1;selected.append(idx);taken+=1
                    if taken>=quota:break
    selected.sort()
    tris=_quads_to_triangles(quads[selected])
    if len(tris)<target_tris:
        for idx in range(count):
            if not picked[idx]:
                tris=np.concatenate((tris,_quads_to_triangles(quads[idx:idx+1])[:target_tris-len(tris)]),axis=0)
                break
    return tris[:target_tris]


def _trim_quad_strips(ordered_triangles,target):
    """Select `target` triangles in contiguous quad-aligned strips preserving coverage."""
    if target<=0:return np.empty((0,3),dtype=np.int64)
    if len(ordered_triangles)<=target:return ordered_triangles
    if target<4:return ordered_triangles[:target]
    s1=target//2
    if s1%2==1 and s1+1<target:s1+=1
    s2=target-s1
    return np.concatenate((ordered_triangles[:s1],ordered_triangles[len(ordered_triangles)-s2:]),axis=0)


def _decimate_patch_triangles(triangles,target):
    """Spatially coherent sub-grid and 2D quad-block decimation avoiding confetti triangles."""
    if len(triangles)<=target:return triangles
    if target<=0:return np.empty((0,3),dtype=np.int64)
    quads=_extract_quads(triangles)
    if len(quads)>=4:
        if len(triangles)<=target*2.2:
            coarsened_q=_coarsen_quads(quads,'2x1')
            if len(coarsened_q)*2>=max(2,min(target,len(triangles)//6)):
                return _select_coherent_quad_blocks(coarsened_q,target) if len(coarsened_q)*2>target else _quads_to_triangles(coarsened_q)
        coarsened_q=_coarsen_quads(quads,'2x2')
        if len(coarsened_q)*2>=max(2,min(target,len(triangles)//10)):
            return _select_coherent_quad_blocks(coarsened_q,target) if len(coarsened_q)*2>target else _quads_to_triangles(coarsened_q)
        coarsened_q=_coarsen_quads(quads,'2x1')
        if len(coarsened_q)*2>=max(2,min(target,len(triangles)//6)):
            return _select_coherent_quad_blocks(coarsened_q,target) if len(coarsened_q)*2>target else _quads_to_triangles(coarsened_q)
    return _trim_quad_strips(_order_quad_strips(triangles),target)

_DECIMATION_CACHE_MAX=64

class SurfaceMesh:
    def __init__(self,max_patches=18,stride=8,archive_dir=None,max_storage_bytes=1024**3):
        self.lock=threading.RLock();self.patches=[];self.max_patches=max_patches;self.stride=stride;self.version=0
        self.archive_dir=Path(archive_dir) if archive_dir else None
        self.archive=[];self.storage_bytes=0;self.max_storage_bytes=max_storage_bytes;self.storage_full=False
        self.archive_error=None
        self.cache_key=None;self.cache=None
        self._decimation_cache=OrderedDict()
        self._patch_seq=0
        self._restore_epoch=0
        if self.archive_dir:
            try:
                self.archive_dir.mkdir(parents=True,exist_ok=True)
                index=self.archive_dir/'index.json'
                if index.exists():
                    data=json.loads(index.read_text())
                    for item in data.get('patches',[]):
                        identifier=item.get('id','')
                        if len(identifier)!=32 or any(c not in '0123456789abcdef' for c in identifier):raise ValueError('Invalid mesh patch identity')
                        if not (self.archive_dir/(identifier+'.json.gz')).is_file():raise ValueError('Mesh archive patch missing')
                    self.archive=data['patches'];self.version=int(data.get('version',0))
                    self.storage_bytes=sum(p['bytes'] for p in self.archive)
            except (OSError,ValueError,TypeError,KeyError,AttributeError) as exc:
                self.archive=[];self.archive_error=type(exc).__name__+': '+str(exc)[:160]

    def _archive_patch(self,patch):
        if self.archive_dir is None:return True
        if self.archive_error:return False
        # Each gzip is independent; an interrupted write cannot corrupt previous
        # surfaces. The atomic index defines the committed set for this session.
        identifier=patch.get('id') or hashlib.sha256(json.dumps(patch,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:32]
        if any(p['id']==identifier for p in self.archive):return True
        patch['id']=identifier
        raw=gzip.compress(json.dumps(patch,separators=(',',':')).encode(),compresslevel=3)
        if self.storage_bytes+len(raw)>self.max_storage_bytes:
            self.storage_full=True;return False
        path=self.archive_dir/(identifier+'.json.gz')
        entry={'id':identifier,'bytes':len(raw),'triangles':len(patch['indices']),
               'frame_id':patch['frame_id'],'anchor':patch.get('anchor')}
        temporary=None
        try:
            fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=self.archive_dir)
            temporary=Path(name)
            try:
                stream=os.fdopen(fd,'wb')
            except BaseException:
                os.close(fd)
                raise
            with stream:
                stream.write(raw)
            temporary.replace(path)
            atomic_json(self.archive_dir/'index.json',{'version':self.version+1,'patches':[*self.archive,entry]})
        except OSError as exc:
            self.archive_error=type(exc).__name__+': '+str(exc)[:160];return False
        finally:
            if temporary is not None:
                try:temporary.unlink(missing_ok=True)
                except OSError:pass
        self.archive.append(entry);self.storage_bytes+=len(raw)
        return True

    def add(self,rgb,depth,k,transform,frame_id,stamp,anchor=None):
        position=np.asarray(transform)[:3,3];forward=np.asarray(transform)[:3,2]
        with self.lock:
            frame=self.patches[0]['frame_id'] if self.patches else self.archive[0]['frame_id'] if self.archive else frame_id
            if frame!=frame_id:raise ValueError('Mesh frame changed')
            if self.patches:
                old=self.patches[-1]
                if np.linalg.norm(position-np.asarray(old['camera']))<.6 and np.dot(forward,old['forward'])>math.cos(.4):return False
        v,u=np.mgrid[0:depth.shape[0]:self.stride,0:depth.shape[1]:self.stride];z=depth[v,u]
        valid=np.isfinite(z)&(z>=.25)&(z<=8.)
        safe=np.where(valid,z,0.)
        points=project_pixels(u.ravel(),v.ravel(),safe.ravel(),k,transform)
        colors=rgb[v,u,:3].reshape(-1,3)/255.
        a=np.arange(z.size).reshape(z.shape)[:-1,:-1].ravel();b=a+1;c=a+z.shape[1];d=c+1
        triangles=np.stack((np.column_stack((a,c,b)),np.column_stack((b,c,d))),axis=1).reshape(-1,3)
        keep=valid.ravel()[triangles].all(axis=1)
        depths=safe.ravel()[triangles];near=depths.min(axis=1)
        keep&=np.ptp(depths,axis=1)<(.15+.04*near)
        for i,j in ((0,1),(1,2),(2,0)):
            keep&=np.linalg.norm(points[triangles[:,i]]-points[triangles[:,j]],axis=1)<(.1+.12*near)
        triangles=triangles[keep]
        if not len(triangles):return False
        used,inverse=np.unique(triangles,return_inverse=True)
        patch={'frame_id':frame_id,'stamp_s':stamp,'camera':position.tolist(),'forward':forward.tolist(),
            'positions':np.round(points[used],4).tolist(),'colors':np.round(colors[used],3).tolist(),
            'indices':inverse.reshape(-1,3).tolist(),'anchor':anchor}
        with self.lock:
            if not self._archive_patch(patch):return False
            if not patch.get('id'):
                self._patch_seq=getattr(self,'_patch_seq',0)+1
                patch['_cache_id']=f'mem-{self._patch_seq}'
            self.patches.append(patch);self.patches=self.patches[-self.max_patches:];self.version+=1
        return True
    def snapshot(self,poses=None,max_triangles=120000):
        with self.lock:
            restore_epoch=getattr(self,'_restore_epoch',0)
            hot=list(self.patches);archive=list(self.archive);version=self.version
            if not archive:
                for p in hot:
                    if not p.get('id') and not p.get('_cache_id'):
                        self._patch_seq=getattr(self,'_patch_seq',0)+1
                        p['_cache_id']=f'mem-{self._patch_seq}'
            anchors={p['anchor']['id'] for p in archive+hot if p.get('anchor')}
            correction=tuple((i,_quantize_pose(poses[i])) for i in sorted(anchors) if poses and i in poses)
            key=(version,correction,max_triangles,self.storage_full,self.archive_error)
            if self.cache_key==key:return self.cache
            storage_bytes=self.storage_bytes;storage_full=self.storage_full
        hot_by_id={p.get('id'):p for p in hot}
        descriptors=archive if archive else hot
        # Retain spatial coverage in the preview: sample original triangles from
        # EVERY retained view, never join vertices across depth discontinuities.
        per_patch=max(1,int(max_triangles)//max(1,len(descriptors)))
        vertices=[];colors=[];indices=[];patch_ranges=[]
        total_triangles=0;frame_id='';unavailable=0
        decimation_cache=getattr(self,'_decimation_cache',None)
        if decimation_cache is None:
            decimation_cache=OrderedDict()
            with self.lock:
                self._decimation_cache=decimation_cache
        for patch_index,descriptor in enumerate(descriptors):
            patch_id=descriptor['id'] if archive else (descriptor.get('id') or descriptor['_cache_id'])
            dec_key=(patch_id,per_patch)
            with self.lock:
                cached_patch=decimation_cache.get(dec_key)
                if cached_patch is not None:
                    decimation_cache.move_to_end(dec_key)
            if cached_patch is None:
                if archive:
                    patch=hot_by_id.get(descriptor['id'])
                    if patch is None:
                        try:
                            with gzip.open(self.archive_dir/(descriptor['id']+'.json.gz'),'rt') as stream:patch=json.load(stream)
                        except (OSError,ValueError,EOFError):
                            unavailable+=1;continue
                else:
                    patch=descriptor
                p_frame_id=patch['frame_id']
                p_stamp_s=patch.get('stamp_s')
                p_anchor=patch.get('anchor')
                raw_tris=np.asarray(patch['indices'],dtype=np.int64).reshape(-1,3)
                raw_tri_count=int(len(raw_tris))
                triangles=_decimate_patch_triangles(raw_tris,per_patch) if raw_tri_count>per_patch else raw_tris
                if len(triangles):
                    used,inverse=np.unique(triangles,return_inverse=True)
                    pos_f32=np.ascontiguousarray(np.asarray(patch['positions'],dtype=np.float32)[used])
                    col_f32=np.ascontiguousarray(np.asarray(patch['colors'],dtype=np.float32)[used])
                    idx_i32=np.ascontiguousarray(inverse.reshape(-1,3),dtype=np.int32)
                else:
                    pos_f32=np.empty((0,3),dtype=np.float32)
                    col_f32=np.empty((0,3),dtype=np.float32)
                    idx_i32=np.empty((0,3),dtype=np.int32)
                pos_f32.setflags(write=False)
                col_f32.setflags(write=False)
                idx_i32.setflags(write=False)
                cached_patch=(pos_f32,col_f32,idx_i32,p_frame_id,p_stamp_s,p_anchor,raw_tri_count)
                with self.lock:
                    if getattr(self,'_restore_epoch',0)==restore_epoch:
                        decimation_cache[dec_key]=cached_patch
                        decimation_cache.move_to_end(dec_key)
                        while len(decimation_cache)>_DECIMATION_CACHE_MAX:
                            decimation_cache.popitem(last=False)
            pos_f32,col_f32,idx_i32,p_frame_id,p_stamp_s,p_anchor,raw_tri_count=cached_patch
            frame_id=p_frame_id;total_triangles+=raw_tri_count
            if not len(idx_i32):continue
            points=pos_f32.astype(np.float64,copy=True)
            rebased=bool(p_anchor and poses and p_anchor['id'] in poses)
            if rebased:
                old=p_anchor['pose'];new=poses[p_anchor['id']];angle=new['yaw']-old['yaw'];c,s=math.cos(angle),math.sin(angle)
                xy=(points[:,:2]-[old['x'],old['y']])@np.array([[c,s],[-s,c]])+[new['x'],new['y']]
                points[:,:2]=xy
            offset=len(vertices)
            vertices.extend(np.round(points,4).tolist())
            colors.extend(np.round(col_f32.astype(np.float64),3).tolist())
            indices.extend((idx_i32.astype(np.int64)+offset).tolist())
            patch_ranges.append({'index':patch_index,'stamp_s':p_stamp_s,
                'vertex_start':offset,'vertex_count':int(len(pos_f32)),
                'anchored':bool(p_anchor),'rebased':rebased})
        # Include loop-closure changes in the version seen by Three.js. Mesh
        # captures can stay stationary while their global SLAM anchors move.
        display_version=hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        elevation_bounds=[round(min(v[2] for v in vertices),4),round(max(v[2] for v in vertices),4)] if vertices else None
        result={'version':display_version,'frame_id':frame_id,
            'vertices':vertices,'colors':colors,'triangles':indices,'patches':len(descriptors),
            'vertex_count':len(vertices),'patch_ranges':patch_ranges,'elevation_bounds':elevation_bounds,
            'archived':bool(archive),'storage_bytes':storage_bytes,'storage_full':storage_full,
            'storage_limit_bytes':self.max_storage_bytes,'total_triangles':total_triangles,
            'archive_error':self.archive_error,'unavailable_patches':unavailable,
            'preview_simplified':len(indices)<total_triangles,
            'method':'observed_rgbd_surface_patches','hidden_surfaces_reconstructed':False,'watertight':False}
        with self.lock:
            if getattr(self,'_restore_epoch',0)==restore_epoch and self.version==version:
                self.cache_key=key;self.cache=result
        return result
    def export_ply(self,poses=None,max_triangles=120000,color_mode='rgb'):
        return format_ascii_ply(self.snapshot(poses=poses,max_triangles=max_triangles),color_mode=color_mode)
    export_ascii_ply=export_ply
    def persist(self):
        with self.lock:
            patches=[
                ({k:v for k,v in p.items() if k!='_cache_id'} if '_cache_id' in p else dict(p))
                for p in self.patches
            ]
            return {'patches':patches,'version':self.version}
    def restore(self,data):
        with self.lock:
            restored=[
                {k:v for k,v in p.items() if k!='_cache_id'}
                for p in list(data.get('patches',[]))[-self.max_patches:]
            ]
            # Migrate the former sliding window once; no old views are invented.
            if self.archive_dir:
                for patch in restored:
                    if not self._archive_patch(patch):break
            for patch in restored:
                if not patch.get('id'):
                    self._patch_seq=getattr(self,'_patch_seq',0)+1
                    patch['_cache_id']=f'mem-{self._patch_seq}'
            self._restore_epoch=getattr(self,'_restore_epoch',0)+1
            self.patches=restored;self.version=max(self.version,int(data.get('version',0)))
            self.cache_key=None;self.cache=None
            decimation_cache=getattr(self,'_decimation_cache',None)
            if decimation_cache is not None:decimation_cache.clear()


_ELEVATION_STOPS=np.array([
    [16,44,68],
    [22,127,108],
    [56,208,162],
    [244,196,76],
],dtype=float)


def _elevation_rgb(vertices,bounds=None):
    if not len(vertices):return np.zeros((0,3),dtype=np.uint8)
    z=np.asarray([v[2] for v in vertices],dtype=float)
    if bounds and len(bounds)==2 and math.isfinite(bounds[0]) and math.isfinite(bounds[1]):
        lo,hi=float(bounds[0]),float(bounds[1])
    else:
        lo,hi=float(np.min(z)),float(np.max(z))
    span=max(hi-lo,1e-4)
    t=np.clip((z-lo)/span,0.,1.)*(len(_ELEVATION_STOPS)-1)
    idx=np.minimum(np.floor(t).astype(int),len(_ELEVATION_STOPS)-2)
    frac=(t-idx)[:,None]
    rgb=_ELEVATION_STOPS[idx]*(1.-frac)+_ELEVATION_STOPS[idx+1]*frac
    return np.clip(np.rint(rgb),0,255).astype(np.uint8)


def _confidence_rgb(vertex_count,patch_ranges):
    rgb=np.full((vertex_count,3),[92,164,208],dtype=np.uint8)
    if not patch_ranges or not vertex_count:return rgb
    total=max(1,len(patch_ranges))
    for i,entry in enumerate(patch_ranges):
        start=max(0,int(entry.get('vertex_start',0)))
        count=max(0,int(entry.get('vertex_count',0)))
        end=min(vertex_count,start+count)
        if end<=start:continue
        recency=(i+1)/total
        if entry.get('rebased'):
            color=np.array([28,178+round(52*recency),132+round(40*recency)],dtype=np.uint8)
        elif entry.get('anchored'):
            color=np.array([34,132+round(55*recency),148+round(42*recency)],dtype=np.uint8)
        else:
            color=np.array([96+round(48*recency),144+round(36*recency),205],dtype=np.uint8)
        rgb[start:end]=color
    return rgb


def format_ascii_ply(snapshot,color_mode='rgb'):
    """Serialize a SurfaceMesh snapshot into standard ASCII .PLY for export."""
    if color_mode not in {'rgb','elevation','confidence'}:
        raise ValueError(f'Unsupported color_mode: {color_mode}')
    vertices=snapshot.get('vertices') or []
    colors=snapshot.get('colors') or []
    triangles=snapshot.get('triangles') or []
    n_verts=len(vertices)
    valid_tris=[tri for tri in triangles if len(tri)==3 and all(0<=int(idx)<n_verts for idx in tri)]
    if color_mode=='rgb':
        if n_verts and len(colors)==n_verts:
            rgb=np.clip(np.rint(np.asarray(colors,dtype=float)*255.),0,255).astype(np.uint8)
        else:
            rgb=np.full((n_verts,3),180,dtype=np.uint8)
    elif color_mode=='elevation':
        rgb=_elevation_rgb(vertices,snapshot.get('elevation_bounds'))
    else:
        rgb=_confidence_rgb(n_verts,snapshot.get('patch_ranges') or [])
    header=[
        'ply',
        'format ascii 1.0',
        f"comment frame_id {snapshot.get('frame_id') or 'unknown'}",
        f"comment method {snapshot.get('method') or 'observed_rgbd_surface_patches'}",
        f"comment color_mode {color_mode}",
        'comment watertight false',
        'comment hidden_surfaces_reconstructed false',
        f'element vertex {n_verts}',
        'property float x',
        'property float y',
        'property float z',
        'property uchar red',
        'property uchar green',
        'property uchar blue',
        f'element face {len(valid_tris)}',
        'property list uchar int vertex_indices',
        'end_header',
    ]
    rows=header
    for i,v in enumerate(vertices):
        x,y,z=(float(v[0]),float(v[1]),float(v[2]))
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            x,y,z=0.,0.,0.
        r,g,b=int(rgb[i,0]),int(rgb[i,1]),int(rgb[i,2])
        rows.append(f'{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}')
    for tri in valid_tris:
        rows.append(f'3 {int(tri[0])} {int(tri[1])} {int(tri[2])}')
    return '\n'.join(rows)+'\n'
