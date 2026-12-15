"""Real local inference on closed visual hypotheses; never starts ROS or motion."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent
from backend.agent.door_dialogue import door_options
doors=[{'id':'closed-left','bearing_deg':35.,'distance_m':None,'state':'closed_hypothesis','kind':'glass_sliding'},
       {'id':'open-right','bearing_deg':-35.,'distance_m':2.,'width_m':1.7}]
rows=[]
for text,target,pending in [('atravesse a porta da esquerda','closed-left',False),('entre pela porta da direita','open-right',False),
                             ('atravesse a porta',None,False),('a da esquerda','closed-left',True)]:
 context={'visible_portals':doors}
 if pending:context['pending_door']={'options':door_options(doors)}
 start=time.perf_counter();r=parse_robot_intent(text,context=context,binary_router=True)
 ok=r.action.target_id==target and r.action.action_type==('cross_door' if target else 'chat')
 rows.append({'text':text,'ok':ok,'action':r.action.model_dump(exclude_none=True),'ms':round(1000*(time.perf_counter()-start),2)})
report={'passed':sum(r['ok'] for r in rows),'total':len(rows),'scope':'synthetic closed/open context; interpretation only, no movement','cases':rows}
print(json.dumps(report,ensure_ascii=False,indent=2))
if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps(report,ensure_ascii=False,indent=2))
sys.exit(0 if all(r['ok'] for r in rows) else 1)
