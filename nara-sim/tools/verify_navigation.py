"""Ensaio no Gazebo: cancelamento, trava, meta em corredor e erro de chegada."""
import json
import os
import math
import time
from pathlib import Path
import requests
API='http://localhost:8000'
out=Path(os.environ.get('NARA_EVIDENCE_DIR',str(Path(__file__).resolve().parents[2]/'docs/evidence/navigation')));out.mkdir(parents=True,exist_ok=True)
def get(path):
    r=requests.get(API+path,timeout=3);r.raise_for_status();return r.json()
def post(path,data=None):return requests.post(API+path,json=data,timeout=3)
result={'type':'engineering_integration_test_not_human_study','time':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
try:
    post('/api/explore/stop')
    for _ in range(50):
        if not get('/api/navigation')['active']:break
        time.sleep(.1)
    for _ in range(120):
        nav=get('/api/navigation')
        if nav['grid'] and nav['server_ready']:break
        time.sleep(.25)
    result['initial']=nav
    target={'x':round(get('/api/state')['x']+1.3,1),'y':0.,'yaw':0.}
    result['requested_target']=target
    post('/api/control/resume').raise_for_status()
    first=post('/api/navigation/goal',target);first.raise_for_status()
    for _ in range(20):
        nav=get('/api/navigation')
        if nav['status']=='navigating':break
        time.sleep(.1)
    time.sleep(1)
    result['manual_during_nav_http']=post('/api/motion',{'linear':.1}).status_code
    before=time.monotonic();post('/api/explore/stop').raise_for_status()
    result['stop_http_latency_ms']=round((time.monotonic()-before)*1000,2)
    result['goal_while_stopped_http']=post('/api/navigation/goal',{'x':3.,'y':0.}).status_code
    for _ in range(40):
        nav=get('/api/navigation')
        if not nav['active']:break
        time.sleep(.1)
    result['cancel']=nav
    if nav['status']!='canceled':raise AssertionError('Missão não cancelada: '+nav['status'])
    post('/api/control/resume').raise_for_status()
    post('/api/navigation/goal',target).raise_for_status()
    start=time.monotonic();samples=[]
    while time.monotonic()-start<65:
        nav=get('/api/navigation');state=get('/api/state')
        samples.append({'t':round(time.monotonic()-start,2),'nav':nav['status'],'feedback':nav['feedback'],'state':{key:state[key] for key in ('x','y','yaw')}})
        if not nav['active']:break
        time.sleep(.5)
    result['arrival']=nav;result['duration_wall_s']=round(time.monotonic()-start,2);result['samples']=samples
    result['final_state']=get('/api/state')
    tf=nav['map_to_odom'];state=result['final_state']
    goal=nav['goal'];c,s=math.cos(tf['yaw']),math.sin(tf['yaw'])
    tx=tf['x']+c*goal['x']-s*goal['y'];ty=tf['y']+s*goal['x']+c*goal['y']
    result['arrival_error_m']=round(math.hypot(state['x']-tx,state['y']-ty),3)
    if nav['status']!='succeeded':raise AssertionError('Destino não alcançado: '+nav['status'])
    result['unknown_goal_http']=post('/api/navigation/goal',{'x':100.,'y':100.}).status_code
    result['passed']=True
except Exception as exc:
    result['passed']=False;result['error']=str(exc);raise
finally:
    post('/api/explore/stop')
    (out/'integration.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('samples','initial','final_state','arrival','cancel')},ensure_ascii=False))
