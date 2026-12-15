"""Full perception replay on archived sensor packets and actual visual replies.

No ROS node or actuators. Geometry comparisons use the final saved SLAM anchors;
this does not recreate historical scheduling or measure recognition ground truth.
"""
import base64,hashlib,json,sys,time
from pathlib import Path
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.check_object_grounding_replay import replay_service


def run(session,responses,output):
    session=Path(session);responses=Path(responses);output=Path(output)
    geometry=json.loads((session/'geometry.json').read_text())
    memory=json.loads((session/'observations.json').read_text())
    answers={}
    for request in responses.glob('**/*.request.json'):
        response=request.with_name(request.name.replace('.request.','.response.'))
        if not response.exists():continue
        data=json.loads(response.read_text())
        if 'result' in data:answers.setdefault(data['image_sha256'],[]).append(data['result'])
    service=replay_service(output,ROOT/'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world')
    service.slam_poses={int(k):v for k,v in geometry.get('slam_continuity',{}).get('poses',{}).items()}
    records=[]
    for frame in sorted(memory['keyframes'],key=lambda f:f['stamp_s']):
        if frame.get('analysis_status')!='done':continue
        reference=frame.get('sensor_archive',{})
        if reference.get('status')!='stored':raise ValueError('Completed frame lacks its original sensor packet')
        path=session/reference['file']
        with np.load(path,allow_pickle=False) as data:
            digest=str(data['image_sha256'])
            choices=[a for a in answers.get(digest,[]) if a['answer']['description']==frame['description']]
            if not choices:raise ValueError('No image/description-bound visual response for '+frame['id'])
            answer=choices[0]
            if any(a['answer']!=answer['answer'] for a in choices):raise ValueError('Ambiguous repeated-image response')
            capture=json.loads(str(data['capture']))
            packet=tuple(data[n].copy() for n in ('rgb','depth','k','transform'))+(float(data['stamp']),time.monotonic())
        def infer(image):
            assert hashlib.sha256(base64.b64decode(image)).hexdigest()==digest
            return answer
        with patch('backend.agent.advisor_client.inspect_image',side_effect=infer):
            service._infer(packet,'antigravity',capture,0,service.map,service.memory)
        assert service.status['job']=='done',service.status
        records.append({'frame':frame['id'],'sensor_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'image_sha256':digest,'object_count':len(service.map.objects)})
    report={'scope':__doc__,'records':records,'objects':service.map.snapshot(1)['objects'],
        'semantic_memory':service.memory.snapshot()}
    (output/'registered-replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({'replayed':len(records),'objects':len(report['objects']),
        'labels':[(o['label'],o['semantic_status'],o.get('label_conflict')) for o in report['objects']]},ensure_ascii=False))


if __name__=='__main__':run(*sys.argv[1:4])
