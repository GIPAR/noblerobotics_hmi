"""Host-local Qwen file transport; synthetic person turns, no ROS publishers."""
from dataclasses import asdict
import hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent


def run(folder,timeout=240.,turns=2):
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True);end=time.monotonic()+timeout;processed=0
    while time.monotonic()<end and processed<turns:
        for request in sorted(folder.glob('*.request.json')):
            response=request.with_name(request.name.replace('.request.','.response.'))
            if response.exists():continue
            data=json.loads(request.read_text());digest=hashlib.sha256(json.dumps(data['context'],sort_keys=True).encode()).hexdigest()
            assert digest==data['context_sha256']
            before=time.perf_counter();result=parse_robot_intent(data['text'],model='qwen2.5:3b',context=data['context'],binary_router=True)
            record=asdict(result);record['action']=result.action.model_dump();record.update(nonce=data['nonce'],context_sha256=digest,latency_s=time.perf_counter()-before)
            temporary=response.with_suffix('.tmp');temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2));temporary.replace(response)
            print(json.dumps({'text':data['text'],'choice':result.action.door_assistance,'latency_s':record['latency_s']}),flush=True)
            processed+=1
        time.sleep(.1)
    assert processed==turns, f'Interpreted {processed} of {turns} test person turns'


if __name__=='__main__':run(sys.argv[1],float(sys.argv[2]) if len(sys.argv)>2 else 240.,
                            int(sys.argv[3]) if len(sys.argv)>3 else 2)
