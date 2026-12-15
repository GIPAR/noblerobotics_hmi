"""Production perception graph on frozen real RGB-D/Antigravity captures.

No ROS node, publishers, simulator inventory or actuator access. Each response
must match its exact historical inference JPEG. Geometry only is being replayed.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'nara-sim/src/smartwheelchair/scripts'))
from nara_rgbd_mapping import MappingService
from nara_mapping import RGBDMap
from nara_visit_memory import VisitMemory
from nara_closed_doors import ClosedDoorObservations
from nara_map_store import MapStore
from nara_surface_mesh import SurfaceMesh
from nara_object_detector import YoloXDetector
from nara_detection_preview import project_grounded_objects,annotate


def replay_service(output,world_path):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    os.environ.update(NARA_VLM_PROVIDER='antigravity',NARA_AI_ENABLED='0')
    service=MappingService.__new__(MappingService)
    service.lock=threading.RLock();service.generation=0;service.suspended=False
    service.status={};service.vlm_retry_after=0.;service.slam_poses={};service.slam_continuity={}
    service.fixed_frame='noblenara/alfa/map';service.map=RGBDMap()
    service.store=MapStore(output/f'replay-{time.time_ns()}',service.fixed_frame,
        world_path)
    service.memory=VisitMemory(service.store.session_dir/'observations.json',service.store.manifest['map_id'])
    service.surface=SurfaceMesh(archive_dir=service.store.session_dir/'mesh-patches')
    service.persistence_status={'localization':'replay_only'}
    service.closed_doors=ClosedDoorObservations();service.object_detector=YoloXDetector()
    service.node=SimpleNamespace(navigation=None,get_logger=lambda:SimpleNamespace(debug=lambda text:None))
    service.perception_graph=service._build_perception_graph()
    return service


def run(source,output):
    source=Path(source);output=Path(output)
    service=replay_service(output,ROOT/'nara-sim/evidence/table-navigation-20261113/table.world')
    for record in json.loads((source/'captures.json').read_text()):
        i=record['index'];a=np.load(source/f'view-{i}.npz');answer=json.loads((source/f'answer-{i}.json').read_text())
        def infer(image,answer=answer,record=record):
            assert hashlib.sha256(base64.b64decode(image)).hexdigest()==record['image_sha256']
            return answer
        packet=tuple(a[n] for n in ('rgb','depth','k','transform'))+(float(a['stamp']),time.monotonic())
        service.surface.add(*packet[:4],service.fixed_frame,packet[4])
        capture=record['capture'].copy()
        with patch('backend.agent.advisor_client.inspect_image',side_effect=infer):
            service._infer(packet,'antigravity',capture,0,service.map,service.memory)
        assert service.status['job']=='done',service.status
    snapshot=service.map.snapshot(1)
    chairs=[o for o in snapshot['objects'] if o['label'].casefold().startswith('cadeira')]
    supported=[o for o in chairs if o['semantic_status']=='multi_view_supported']
    report={'scope':'frozen real captures through production perception, exact vision-response replay; no live exploration',
            'objects':snapshot['objects'],'chairs':len(chairs),'supported_chairs':len(supported),
            'semantic_memory':service.memory.snapshot(),'frame_id':service.fixed_frame,
            'persistence':{'map_id':service.store.manifest['map_id']}}
    (output/'replay.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    (output/'surface.json').write_text(json.dumps(service.surface.snapshot(),separators=(',',':')))
    print(json.dumps({'chairs':len(chairs),'supported_chairs':len(supported),
        'labels':[(o['id'],o['label'],o['semantic_status']) for o in snapshot['objects']]}),flush=True)
    assert len(chairs)==4 and len(supported)==4,'Four observed chairs must retain independent supported identities'
    # Present the last historical image as the current replay frame. This is
    # a renderer check, not a claim that its original wall-clock age is fresh.
    current=packet[:-1]+(time.monotonic(),)
    projected=project_grounded_objects(service.map.surface_objects(),current,time.monotonic())
    (output/'projected.json').write_text(json.dumps(projected,indent=2,ensure_ascii=False))
    (output/'annotated.jpg').write_bytes(annotate(packet[0],[],projected,packet[4]))
    assert len(projected)==5,'Expected one measured table and four visible chairs in this captured scene'


if __name__=='__main__':run(sys.argv[1],sys.argv[2])
