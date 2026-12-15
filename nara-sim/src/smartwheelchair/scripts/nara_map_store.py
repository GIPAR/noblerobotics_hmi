"""Artefatos de mapa com identidade e escrita atômica; sem estado de atuação."""
import hashlib
import json
from pathlib import Path
import threading
import time
import uuid
import tempfile
import os
import re


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Unique sibling avoids concurrent saves sharing/truncating active.tmp.
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    temporary=Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(data,stream,ensure_ascii=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class MapStore:
    def __init__(self,root,frame_id,world_path):
        self.root=Path(root);self.frame_id=frame_id;self.lock=threading.RLock()
        # The immutable launch snapshot identifies what Gazebo actually loaded.
        # Editing a source world must not switch a running robot's map/DB.
        runtime=Path(os.getenv('NARA_RUNTIME_WORLD_FILE',str(self.root/'runtime-world.sdf')))
        self.world_path=runtime if runtime.is_file() else Path(world_path)
        self.world_hash=hashlib.sha256(self.world_path.read_bytes()).hexdigest() if self.world_path.exists() else 'unknown'
        self.manifest_path=self.root/'active.json';self.manifest=None
        if self.manifest_path.exists():
            try:
                data=json.loads(self.manifest_path.read_text())
                if data.get('world_hash')==self.world_hash and data.get('frame_id')==frame_id:self.manifest=data
            except (OSError,ValueError,AttributeError):
                self.manifest_path.rename(self.root/f'active-corrupt-{int(time.time())}.json')
        if self.manifest is None:self.new_session()
        else:atomic_json(self.session_dir/'manifest.json',self.manifest)

    def new_session(self):
        with self.lock:
            manifest={'schema_version':1,'map_id':uuid.uuid4().hex,'frame_id':self.frame_id,
                           'world_hash':self.world_hash,'world_source':str(self.world_path),'created_at':time.time()}
            atomic_json(self.manifest_path,manifest)
            self.manifest=manifest
            atomic_json(self.session_dir/'manifest.json',manifest)

    @property
    def session_dir(self):return self.root/'sessions'/self.manifest['map_id']

    def save(self,snapshot):
        with self.lock:
            if snapshot.get('frame_id')!=self.frame_id:raise ValueError('Frame incompatível com o mapa persistente')
            atomic_json(self.session_dir/'geometry.json',{'map_id':self.manifest['map_id'],**snapshot})
            return {'map_id':self.manifest['map_id'],'saved_at':time.time(),'artifact':str(self.session_dir)}

    def load(self):
        path=self.session_dir/'geometry.json'
        if not path.exists():return None
        data=json.loads(path.read_text())
        if data.get('map_id')!=self.manifest['map_id'] or data.get('frame_id')!=self.frame_id:
            raise ValueError('Mapa salvo incompatível; não mesclar coordenadas de sessões distintas')
        return data

    def archive_rgbd(self,keyframe_id,packet,capture,image_sha256,*,quota_bytes=512*1024*1024):
        """Persist the exact sensor packet for reproducible perception replay.

        Per-session bounded storage, no pickle, no simulator object metadata.
        Existing captures are never evicted when the research quota is reached.
        """
        import numpy as np
        if not re.fullmatch(r'view-[1-9][0-9]*',keyframe_id):raise ValueError('Invalid keyframe id')
        if not re.fullmatch('[a-f0-9]{64}',image_sha256):raise ValueError('Invalid inference image hash')
        rgb,depth,k,transform,stamp,_=packet
        if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.shape[:2]!=depth.shape or k.shape!=(3,3) or transform.shape!=(4,4):raise ValueError('Invalid registered RGB-D packet')
        with self.lock:
            path=self.session_dir/(keyframe_id+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                with np.load(path,allow_pickle=False) as saved:
                    if str(saved['image_sha256'])!=image_sha256:raise ValueError('Capture identity mismatch')
                return {'status':'stored','file':path.name,'bytes':path.stat().st_size,'image_sha256':image_sha256}
            used=sum(p.stat().st_size for p in path.parent.glob('view-*.npz'))
            if used>=quota_bytes:return {'status':'quota_reached','quota_bytes':quota_bytes}
            fd,name=tempfile.mkstemp(prefix=keyframe_id+'.',suffix='.npz.tmp',dir=path.parent)
            temporary=Path(name)
            try:
                with os.fdopen(fd,'wb') as stream:
                    np.savez_compressed(stream,rgb=rgb,depth=depth,k=k,transform=transform,stamp=float(stamp),
                        capture=json.dumps(capture,ensure_ascii=False),frame_id=self.frame_id,
                        map_id=self.manifest['map_id'],image_sha256=image_sha256)
                size=temporary.stat().st_size
                if used+size>quota_bytes:return {'status':'quota_reached','quota_bytes':quota_bytes}
                temporary.replace(path)
                return {'status':'stored','file':path.name,'bytes':size,'image_sha256':image_sha256,
                        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            finally:temporary.unlink(missing_ok=True)
