"""Actual local inference regression; imports no ROS node and cannot actuate."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent
from backend.agent.door_dialogue import door_options
portals=[{'id':'left','bearing_deg':40.,'distance_m':2.},{'id':'right','bearing_deg':-40.,'distance_m':2.}]
history=[{'role':'user','content':'Entre na sala a direita'}, {'role':'assistant','content':'Não posso iniciar movimento por aqui.'}]
base={'conversation_history':history,'visible_portals':portals}
cases=[('ir para trás','backward',None,{}),('voltar','backward',None,{}),('ande para frente','forward',None,{}),
 ('Entre na sala a direita','cross_door','right',{}),('Entre na sala a direitra','cross_door','right',{}),
 ('entre na sala da esquerda','cross_door','left',{}),('ande 2 metros para esquerda','move_left',None,{}),
 ('vá reto pelo corredor e entre na terceira porta da direita','follow_corridor',None,{}),
 ('atravesse a porta','chat',None,{}),
 ('a da esquerda','cross_door','left',{'pending_door':{'options':door_options(portals)}}),
 ('a da direita','cross_door','right',{'pending_door':{'options':door_options(portals)}}),
 ('não ande para frente','chat',None,{}),('o que significa andar para frente?','chat',None,{})]
rows=[]
for text,action,target,extra in cases:
 start=time.perf_counter();result=parse_robot_intent(text,context={**base,**extra},binary_router=True);a=result.action
 # A prohibition may be acknowledged or actively stop an existing movement;
 # both satisfy it. No displacement/rotation/navigation tool is acceptable.
 ok=(a.action_type in {'chat','stop'} if text=='não ande para frente' else a.action_type==action) and a.target_id==target
 if text=='atravesse a porta':ok=ok and len(result.door_options or [])==2
 if action=='follow_corridor':ok=ok and a.door_ordinal==3 and a.door_side=='right'
 if action=='move_left':ok=ok and a.distance_m==2.
 rows.append({'text':text,'ok':ok,'action':a.model_dump(),'routing':result.routing,'ms':round(1000*(time.perf_counter()-start),2)})
report={'passed':sum(r['ok'] for r in rows),'total':len(rows),'cases':rows,'scope':'inference only, synthetic portal context; no navigation dispatch'}
print(json.dumps(report,ensure_ascii=False,indent=2))
if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps(report,ensure_ascii=False,indent=2))
sys.exit(0 if report['passed']==report['total'] else 1)
