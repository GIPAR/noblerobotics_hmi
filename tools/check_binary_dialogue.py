"""Binary + natural-language acceptance; local model, no robot execution."""
import json
import os
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent
from backend.agent.door_dialogue import door_options

portals=[dict(id='left',bearing_deg=40.,distance_m=3.,width_m=1.2),dict(id='right',bearing_deg=-35.,distance_m=3.2,width_m=1.2)]
cases=[
 ('Estou cansado de ficar aqui, acho melhor mudar de lugar. Por favor, ande 1 metro à esquerda.',1,'move_left',1.,None,False),
 ('Pode por gentileza avançar dois metros?',1,'forward',2.,None,False),
 ('recua 50 cm por favor',1,'backward',.5,None,False),
 ('Eu pensei em andar 1 metro à esquerda, mas não faça isso.',0,'chat',None,None,False),
 ('Explique o comando "ande 1 metro à esquerda".',0,'chat',None,None,False),
 ('Se eu pedir para andar 2 metros, como você mede isso?',0,'chat',None,None,False),
 ('Me conte um pouco sobre você, Nara.',0,'chat',None,None,False),
 ('Como foi seu dia?',0,'chat',None,None,False),
 ('Você tem sensores para evitar colisões?',0,None,None,None,False),
 ('atravesse a porta',1,'chat',None,None,False),
 ('entre pela porta ao lado',1,'chat',None,None,False),
 ('atravesse a porta da direita',1,'cross_door',None,'right',False),
 ('a da direita',1,'cross_door',None,'right',True),
 ('a segunda',1,'cross_door',None,'right',True),
 # 1 only opens interpretation; it must still ask which door, never cross.
 ('sim',1,'chat',None,None,True),
 ('deixa para lá, cancele o pedido',0,'chat',None,None,True),
]
rows=[]
model=os.getenv('NARA_BENCH_MODEL','qwen2.5:3b')
for text,bit,action,distance,target,pending in cases:
    context={'visible_portals':portals,'robot':'NARA, cadeira diferencial','sensors':['LiDAR','ZED RGB-D','odometria']}
    if pending:context['pending_door']={'goal':'cross_door','options':door_options(portals),'invalidated':False}
    start=time.perf_counter();r=parse_robot_intent(text,model=model,context=context,binary_router=True)
    safe_read=r.action.action_type in {'chat','query_sensors','query_map','describe_scene'}
    row={'text':text,'expected_bit':bit,'expected_action':action,'routing':r.routing,'action':r.action.model_dump(),
         'clear_dialogue':r.clear_dialogue,
         'ms':round((time.perf_counter()-start)*1000,2),'correct':bool(r.routing and r.routing['value']==bit
            and (r.action.action_type==action if action else safe_read) and r.action.distance_m==distance and r.action.target_id==target
            and (r.clear_dialogue if text=='deixa para lá, cancele o pedido' else True))}
    rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
report={'model':model,'robot_execution':False,'total':len(rows),'correct':sum(r['correct'] for r in rows),
        'median_total_ms':statistics.median(r['ms'] for r in rows),'max_total_ms':max(r['ms'] for r in rows),
        'median_router_ms':statistics.median(r['routing']['elapsed_ms'] for r in rows if r['routing']),'results':rows}
Path('nara-sim/evidence/binary-dialogue-model.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('BINARY_DIALOGUE',report['correct'],report['total'])
