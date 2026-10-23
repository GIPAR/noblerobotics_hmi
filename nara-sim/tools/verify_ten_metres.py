"""Live audit: preserve requested distance and every intermediate stop reason."""
import concurrent.futures
import json
import time
from pathlib import Path
import requests

base='http://127.0.0.1:8000'
def get(path):return requests.get(base+path,timeout=8).json()
def post(path,body=None):
    r=requests.post(base+path,json=body or {},timeout=180);r.raise_for_status();return r.json()

samples=[]
try:
    post('/api/simulation/reset')
    for _ in range(60):
        state=get('/api/state')
        if not state['reset']['active']:break
        time.sleep(1)
    assert state['reset']['status']=='done',state['reset']
    post('/api/control/resume')
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        task=pool.submit(post,'/api/chat',{'message':'ande 10 metrios para frente'})
        start=time.monotonic()
        while not task.done():
            s=get('/api/state');sample={k:s[k] for k in ('x','y','decision','motion','safety_bridge','safety_reason','safety_scan_ages_s')}
            sample['elapsed']=round(time.monotonic()-start,2);samples.append(sample)
            print(sample['elapsed'],sample['x'],sample['motion'],sample['safety_bridge'],flush=True)
            time.sleep(1)
        result={'reply':task.result(),'final':get('/api/state'),'samples':samples}
        Path('docs/unified/evidence/ten-metres-live.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(result['reply'],flush=True)
        motion=result['final']['motion']
        assert motion['requested_m']==10.0,motion
        assert motion['status']=='completed',result['reply']
        assert 9.95<=motion['traveled_m']<=10.15,motion
finally:post('/api/explore/stop')
