"""Local LLM acceptance corpus; no ROS imports, no motor commands."""
import json,time,statistics,sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent
CASES=[
 ('andar 2 metros para esquerda','move_left',2.),
 ('andar 2 metros pra esqurda','move_left',2.),
 ('anda 2m pra esq pfv','move_left',2.),
 ('nara pode deslocar dois metros pro lado esquerdo por favor?','move_left',2.),
 ('andar 2 metros pra direira','move_right',2.),
 ('poderia avançar vinte metros por favor?','forward',20.),
 ('ande 20 metros','forward',20.),
 ('dá uma andadinha de 1,5 metros pra frente','forward',1.5),
 ('recua 50 cm por favor','backward',.5),
 ('mova a cadeira 2 metros para o lado direito','move_right',2.),
 ('pode andar 2 metros para trás?','backward',2.),
 ('não ande 2 metros para esquerda','chat',None),
 ('ande 40 metros','chat',None),
 ('ande 2 metros para lá','chat',None),
 ('me explique como o robô mede a distância que anda','chat',None),
 ('frear','stop',None),
]
model=os.getenv('NARA_LLM_MODEL','qwen2.5:3b')
rows=[]
for text,action,distance in CASES:
 start=time.perf_counter();result=parse_robot_intent(text,model=model)
 row={'text':text,'expected_action':action,'expected_distance_m':distance,
      'action':result.action.model_dump(),'source':result.source,'error':result.error,
      'elapsed_ms':round((time.perf_counter()-start)*1000,2),
      'correct':result.action.action_type==action and result.action.distance_m==distance}
 rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
latencies=[r['elapsed_ms'] for r in rows if r['source']=='ollama']
report={'model':model,'total':len(rows),'correct':sum(r['correct'] for r in rows),'robot_execution':False,
        'llm_latency_median_ms':statistics.median(latencies) if latencies else None,'llm_latency_max_ms':max(latencies,default=None),'results':rows}
Path(os.getenv('NARA_INTENT_REPORT','nara-sim/evidence/natural-intents.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False))
sys.exit(0 if report['correct']==report['total'] else 1)
