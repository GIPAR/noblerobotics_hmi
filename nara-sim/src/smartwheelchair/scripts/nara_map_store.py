"""Artefatos de mapa com identidade e escrita atômica; sem estado de atuação."""
import hashlib
import json
from pathlib import Path
import threading
import time
import uuid
import tempfile
import os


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
        self.world_hash=hashlib.sha256(Path(world_path).read_bytes()).hexdigest() if Path(world_path).exists() else 'unknown'
        self.manifest_path=self.root/'active.json';self.manifest=None
        if self.manifest_path.exists():
            try:
                data=json.loads(self.manifest_path.read_text())
                if data.get('world_hash')==self.world_hash and data.get('frame_id')==frame_id:self.manifest=data
            except (OSError,ValueError,AttributeError):
                self.manifest_path.rename(self.root/f'active-corrupt-{int(time.time())}.json')
        if self.manifest is None:self.new_session()

    def new_session(self):
        with self.lock:
            manifest={'schema_version':1,'map_id':uuid.uuid4().hex,'frame_id':self.frame_id,
                           'world_hash':self.world_hash,'created_at':time.time()}
            atomic_json(self.manifest_path,manifest)
            self.manifest=manifest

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
