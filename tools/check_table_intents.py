"""Real local model regression, synthetic observations, NO ROS imports or actuation."""
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent

os.environ['NARA_CONVERSATION_PROVIDER'] = 'ollama'
context = {'landmarks': [
    {'id': 'table-a', 'label': 'mesa', 'bearing_deg': 35., 'distance_m': 2.1, 'affordance': 'table_approach'},
    {'id': 'table-b', 'label': 'mesa', 'bearing_deg': -30., 'distance_m': 3.2, 'affordance': 'table_approach'},
], 'visible_portals': [
    {'id': 'door-a', 'bearing_deg': 35., 'distance_m': 2.},
    {'id': 'door-b', 'bearing_deg': -30., 'distance_m': 2.},
]}
cases = [
    ('me leve até a mesa', 'chat', None),
    ('me leve à mesa da direita', 'navigate_to_landmark', 'table-b'),
    ('quero ir para a mesa da esquerda onde não tem cadeira', 'navigate_to_landmark', 'table-a'),
    ('pode me deixar na mesa mais próxima?', 'navigate_to_landmark', 'table-a'),
    ('estou cansado, me leva pra mesa da direita por favor', 'navigate_to_landmark', 'table-b'),
    ('não vá à mesa da direita', 'chat', None),
    ('explique a frase "vá à mesa da esquerda"', 'chat', None),
    ('entre na sala da direita onde não tem cadeira', 'cross_door', 'door-b'),
    ('vá até a mesa mais distante', 'navigate_to_landmark', 'table-b'),
    ('me leve até o bebedouro', 'chat', None),
]
rows = []
for text, action, target in cases:
    start = time.perf_counter()
    r = parse_robot_intent(text, context=context, binary_router=True)
    rows.append({'text': text, 'ok': (r.action.action_type, r.action.target_id) == (action, target),
                 'action': r.action.model_dump(exclude_none=True), 'routing': r.routing,
                 'ms': round(1000*(time.perf_counter()-start), 2)})
    print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
for side,target in [('a da direita','table-b'),('a da esquerda','table-a')]:
    pending={**context,'pending_landmark':{'options':context['landmarks'],'invalidated':False},
             'conversation_history':[{'role':'user','content':'me leve até a mesa'},
                                     {'role':'assistant','content':'Qual mesa você quer alcançar?'}]}
    start=time.perf_counter();r=parse_robot_intent(side,context=pending,binary_router=True)
    rows.append({'text':side,'pending':'table choice','ok':(r.action.action_type,r.action.target_id)==('navigate_to_landmark',target),
                 'action':r.action.model_dump(exclude_none=True),'routing':r.routing,
                 'ms':round(1000*(time.perf_counter()-start),2)})
    print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
report = {'passed': sum(r['ok'] for r in rows), 'total': len(rows), 'model': 'qwen2.5:3b',
          'scope': 'inference only, synthetic object/portal context; no movement', 'cases': rows}
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(report, ensure_ascii=False, indent=2))
print('TABLE_INTENTS', report['passed'], report['total'])
sys.exit(0 if all(r['ok'] for r in rows) else 1)
