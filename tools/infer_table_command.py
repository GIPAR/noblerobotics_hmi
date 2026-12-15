"""Actual local Qwen intent for a live isolated ROS context; no ROS imports."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent


def run(folder):
    folder=Path(folder);request=json.loads((folder/'intent-request.json').read_text())
    digest=hashlib.sha256(json.dumps(request['context'],sort_keys=True).encode()).hexdigest()
    if digest!=request['context_sha256']:raise ValueError('Context hash mismatch')
    started=time.monotonic()
    result=parse_robot_intent(request['text'],model='qwen2.5:3b',context=request['context'],binary_router=True)
    record=asdict(result);record['action']=result.action.model_dump()
    record.update(nonce=request['nonce'],context_sha256=digest,latency_s=time.monotonic()-started)
    temporary=folder/'intent-response.tmp';temporary.write_text(json.dumps(record,indent=2,ensure_ascii=False))
    temporary.replace(folder/'intent-response.json')
    print(json.dumps({'action':record['action'],'source':record['source'],'latency_s':record['latency_s']},ensure_ascii=False))


if __name__=='__main__':
    if '--wait' in sys.argv:
        deadline=time.monotonic()+90.
        while not (Path(sys.argv[1])/'intent-request.json').exists() and time.monotonic()<deadline:time.sleep(.1)
    run(sys.argv[1])
