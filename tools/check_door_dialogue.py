"""Real local LLM + synthetic observed doors; never imports ROS or actuators."""
import json
import os
import statistics
import sys
import time
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent
from backend.agent.door_dialogue import door_options
import requests
original_post=requests.post
transport=[]
def recorded_post(*args,**kwargs):
    response=original_post(*args,**kwargs)
    data=response.json()
    transport.append({k:data.get(k) for k in ('message','prompt_eval_count','prompt_eval_duration','eval_count','eval_duration','load_duration')})
    return response

doors=[{'id':'door-left','bearing_deg':40.,'distance_m':3.,'width_m':1.2},
       {'id':'door-right','bearing_deg':-35.,'distance_m':3.2,'width_m':1.1}]
pending={'goal':'cross_door','options':door_options(doors),'invalidated':False}
cases=[
 ('atravesse a porta',{},'chat',None,True),
 ('entre pela porta ao lado',{},'chat',None,True),
 ('atravesse a porta da direita',{},'cross_door','door-right',False),
 ('pode entrar pela porta da esquerda por favor?',{},'cross_door','door-left',False),
 ('a da direita',{'pending_door':pending},'cross_door','door-right',False),
 ('a segunda',{'pending_door':pending},'cross_door','door-right',False),
 ('a da esquerda',{'pending_door':pending},'cross_door','door-left',False),
 ('sim',{'pending_door':pending},'chat',None,True),
 ('deixa pra lá, cancele esse pedido',{'pending_door':pending},'chat',None,False),
 ('qual a largura da cadeira?',{'pending_door':pending},'chat',None,False),
 ('a da direita',{'pending_door':{**pending,'invalidated':True}},'chat',None,True),
 ('não atravesse a porta da direita',{},'chat',None,False),
 ('frear',{'pending_door':pending},'stop',None,False),
]
rows=[]
for text,extra,action,target,ask in cases:
    start=time.perf_counter()
    with patch('backend.agent.intent.requests.post',side_effect=recorded_post):
        result=parse_robot_intent(text,context={'visible_portals':doors,**extra})
    row={'text':text,'pending':bool(extra.get('pending_door')),'expected_action':action,
         'expected_target':target,'action':result.action.model_dump(),'options':result.door_options,
         'source':result.source,'transport':transport[-1] if result.source!='deterministic' else None,'ms':round((time.perf_counter()-start)*1000,2),
         'correct':result.action.action_type==action and result.action.target_id==target
                   and (not ask or (result.action.action_type=='chat' and ('?' in result.action.explanation)))}
    rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
report={'robot_execution':False,'scene':'synthetic observed portal IDs, not a live navigation trial',
        'model':'qwen2.5:3b','correct':sum(r['correct'] for r in rows),'total':len(rows),
        'median_ms':statistics.median(r['ms'] for r in rows),'max_ms':max(r['ms'] for r in rows),'results':rows}
Path(os.getenv('NARA_DOOR_DIALOGUE_REPORT','nara-sim/evidence/door-dialogue-model.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('DOOR_DIALOGUE',report['correct'],report['total'])
