"""Live Qwen interpretation only: never creates a ROS node or sends a goal."""
import json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent
cases=[
 ('vá reto pelo corredor e vire na terceira porta','follow_corridor',3,'unspecified'),
 ('siga no corredor até a terceira porta da direita e entre','follow_corridor',3,'right'),
 ('estou cansado, vamos continuar até a segunda porta da esquerda','follow_corridor',2,'left'),
 ('vá até a quinta porta do corredor, contando só do lado direito','follow_corridor',5,'right'),
 ('ande 2 metros para frente','forward',None,None),
 ('não quero que entre na terceira porta','chat',None,None),
 ('o que significa seguir pela terceira porta?','chat',None,None),
]
results=[]
for text,action,ordinal,side in cases:
 t=time.perf_counter();r=parse_robot_intent(text,binary_router=True,context={})
 ok=r.action.action_type==action and r.action.door_ordinal==ordinal and r.action.door_side==side
 results.append({'text':text,'ok':ok,'action':r.action.model_dump(),'ms':round((time.perf_counter()-t)*1000,2),'routing':r.routing})
print(json.dumps({'passed':sum(r['ok'] for r in results),'total':len(results),'cases':results},ensure_ascii=False,indent=2))
