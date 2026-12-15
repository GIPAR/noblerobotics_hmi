"""Unpaid host-local vision/Qwen relay for the network-isolated handle trial."""
import hashlib,json,os,sys,time
from requests import HTTPError
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.advisor_client import inspect_image
from backend.agent.intent import parse_robot_intent


def run(folder):
    folder=Path(folder);end=time.monotonic()+400.
    while time.monotonic()<end:
        for request in sorted(folder.glob('request-*.json')):
            response=request.with_name(request.name.replace('request-','response-'))
            if response.exists():continue
            data=json.loads(request.read_text());payload=data['payload']
            assert hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()==data['sha256']
            record={'nonce':data['nonce'],'sha256':data['sha256']};start=time.monotonic()
            try:
                if data['kind']=='vision':
                    # The operator's consultant can be busy. Bounded retries
                    # happen in this test relay, never in a robot control loop.
                    for attempt in range(5):
                        try:
                            extra={'context_image_base64':payload['context_image_base64']} if 'context_image_base64' in payload else {}
                            result=inspect_image(payload['image_base64'],task=payload.get('task','scene'),**extra)
                            record['busy_retries']=attempt;break
                        except HTTPError as exc:
                            if exc.response is None or exc.response.status_code!=429 or attempt==4:raise
                            time.sleep(.5*2**attempt)
                elif data['kind']=='intent':
                    parsed=parse_robot_intent(payload['text'],context=payload['context'],binary_router=True)
                    result=asdict(parsed);result['action']=parsed.action.model_dump()
                else:raise ValueError('Unexpected relay operation')
                record['result']=result
            except Exception as exc:record['error']=str(exc)[:200]
            record['elapsed_s']=time.monotonic()-start
            temporary=response.with_suffix('.tmp');temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2));temporary.replace(response)
            print(json.dumps({'request':request.name,'kind':data['kind'],'elapsed_s':record['elapsed_s'],'error':record.get('error')}),flush=True)
        if (folder/'trial.done.json').exists():return
        time.sleep(.1)
    raise TimeoutError('Handle trial relay deadline')


if __name__=='__main__':run(sys.argv[1])
