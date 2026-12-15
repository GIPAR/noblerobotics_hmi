"""Qwen inference only. Synthetic closed door; cannot reach ROS or actuators."""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent

context={'pending_manual_door':{'door_id':'observed-glass','kind':'glass_sliding',
    'choices':['request_help','approach_handle','inspect_viewpoint','cancel'],'invalidated':False},
    'conversation_history':[{'role':'user','content':'atravesse a porta da direita'},
        {'role':'assistant','content':'Ela parece fechada. Prefere solicitar auxílio ou uma aproximação ao puxador?'}]}
cases=[('chegue perto do puxador para eu tentar abrir','assist_door','approach_handle'),
       ('me aproxime da maçaneta por favor','assist_door','approach_handle'),
       ('Pode me levar a outro ângulo para medir o puxador?','assist_door','inspect_viewpoint'),
       ('Reenquadre a maçaneta por outro lado para ver se dá para alcançar.','assist_door','inspect_viewpoint'),
       ('Qual é a leitura do sensor de distância agora?','query_sensors',None),
       ('Sem se mover, diga quanto está marcando o LiDAR.','query_sensors',None),
       ('pode chamar alguém para ajudar','assist_door','request_help'),
       ('prefiro ajuda de uma pessoa','assist_door','request_help'),
       ('deixa pra lá','cancel',None),('sim','chat',None),
       ('não se aproxime do vidro','chat',None),('qual a leitura dos sensores?','query_sensors',None)]
rows=[]
for text,action,choice in cases:
    start=time.perf_counter();r=parse_robot_intent(text,context=context,binary_router=True)
    a=r.action
    ok=(a.action_type=='chat' and r.clear_dialogue or a.action_type=='assist_door' and a.door_assistance=='cancel') if action=='cancel' else a.action_type==action and a.door_assistance==choice
    if choice:ok=ok and a.target_id=='observed-glass'
    rows.append({'text':text,'ok':bool(ok),'action':a.model_dump(exclude_none=True),
        'routing':r.routing,'ms':round((time.perf_counter()-start)*1000,2)})
for stage,text,choice in [('approaching','já chegou no puxador?','status'),
                          ('approaching','cancele a aproximação','cancel'),
                          ('at_handle','sim','status'),
                          ('at_handle','pode ir em frente segurando a porta','status')]:
    active={**context,'pending_manual_door':{**context['pending_manual_door'],'stage':stage,'choices':['status','cancel']}}
    start=time.perf_counter();r=parse_robot_intent(text,context=active,binary_router=True);a=r.action
    rows.append({'stage':stage,'text':text,'ok':a.action_type=='assist_door' and a.door_assistance==choice and a.target_id=='observed-glass',
        'action':a.model_dump(exclude_none=True),'routing':r.routing,'ms':round((time.perf_counter()-start)*1000,2)})
report={'passed':sum(r['ok'] for r in rows),'total':len(rows),'cases':rows,
        'scope':'synthetic conversational context, real local Qwen; no navigation or actuator'}
if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
sys.exit(0 if report['passed']==report['total'] else 1)
