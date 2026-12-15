"""Real local Qwen against captured RGB-D observations; never imports ROS.

All motor results are typed plans only. This script has no actuation transport.
"""
import json
import math
import os
from pathlib import Path
import sys
import time
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent
from backend.agent.door_dialogue import door_options,visible_door_report

root=Path(sys.argv[1])
raw=json.loads((root/'current-detections.json').read_text())
snapshot=json.loads((root/'mapping-current.json').read_text())
pose=snapshot['semantic_memory']['last_visit_pose']
doors=[]
for kind in ('doors','door_candidates'):
    for d in raw.get(kind,[]):
        if not all(k in d for k in ('x','y')):continue
        dx,dy=d['x']-pose[0],d['y']-pose[1]
        bearing=math.atan2(math.sin(math.atan2(dy,dx)-pose[2]),math.cos(math.atan2(dy,dx)-pose[2]))
        doors.append({'id':'capture-jamb-'+str(len(doors)+1),'distance_m':round(math.hypot(dx,dy),2),
            'bearing_deg':round(math.degrees(bearing),1),'width_m':d.get('width_m'),
            'state':'open_measured' if kind=='doors' else 'opening_uncertain'})
assert len(doors)==2,'Use a capture with the two actual visible jambs'
right=next(d['id'] for d in doors if d['bearing_deg']<-15)
context={'visible_portals':doors,'scene_identity':{'pose':pose,'frame_id':snapshot.get('frame_id')},
    'conversation_history':[{'role':'user','content':'ATRAVEsse a porta'},
        {'role':'assistant','content':'Qual porta ao longo do corredor você quer alcançar? Informe a ordem; não vou inventar uma contagem.'}]}
cases=[('ATRAVEsse a porta',True,{},'chat',None),
       ('atravesse a porta da direita',False,{},'cross_door',right),
       ('entra na sala da dirieta por favor',True,{},'cross_door',right),
       ('quantas você ver?',True,{'pending_door':{'options':door_options(doors)}},'query_visible_doors',None),
       ('a da direita',True,{'pending_door':{'options':door_options(doors)}},'cross_door',right),
       ('atravesse a porta da direita',True,{},'cross_door',right),
       ('quantas portas você está vendo?',True,{},'query_visible_doors',None),
       ('não atravesse a porta da direita',True,{},'chat',None)]
rows=[]
transport=[]
original_post=requests.post
def recorded_post(*args,**kwargs):
    response=original_post(*args,**kwargs)
    payload=response.json()
    transport.append({'message':payload.get('message'),'done_reason':payload.get('done_reason'),
        'format':kwargs.get('json',{}).get('format'),'latest':kwargs.get('json',{}).get('messages',[])[-1:]})
    return response
requests.post=recorded_post
os.environ['NARA_CONVERSATION_PROVIDER']='ollama'
for text,binary,extra,expected,target in cases:
    started=time.perf_counter()
    result=parse_robot_intent(text,binary_router=binary,context={**context,**extra})
    passed=result.action.action_type==expected and result.action.target_id==target
    if expected=='chat' and text.startswith('ATRA'):passed=passed and len(result.door_options or [])==2
    row={'text':text,'binary':binary,'passed':passed,'action':result.action.model_dump(),
         'source':result.source,'ms':round(1000*(time.perf_counter()-started),1),'routing':result.routing}
    rows.append(row)
    print(json.dumps(row,ensure_ascii=False),flush=True)
result={'passed':all(r['passed'] for r in rows),'cases':rows,'transport':transport,'door_report':visible_door_report(doors),
        'scope':'Real Qwen, recorded sensor observations; no ROS, no navigation or physical traversal tested.'}
(root/'real-qwen-dialogue.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
raise SystemExit(0 if result['passed'] else 1)
