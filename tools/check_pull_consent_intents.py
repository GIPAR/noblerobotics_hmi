"""Real local Qwen, bounded synthetic consent contexts; no ROS or actuators."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.agent.intent import parse_robot_intent


def run(output):
    rows=[]
    cases=[
        ('awaiting_grip','Já estou segurando o puxador com firmeza.','confirm_grip'),
        ('awaiting_grip','Sim, estou com a mão firme.','confirm_grip'),
        ('awaiting_grip','Ainda não estou segurando.','chat'),
        ('awaiting_grip','Se eu segurar, você consegue abrir?','chat'),
        ('awaiting_grip','Qual a força que está medindo?','query_sensors'),
        ('awaiting_consent','Sim, pode puxar devagar.','authorize_pull'),
        ('awaiting_consent','Pode começar esse trecho.','authorize_pull'),
        ('awaiting_consent','Estou segurando.','status'),
        ('awaiting_consent','Não puxe ainda.','chat'),
        ('awaiting_consent','Você conseguiria puxar?','chat'),
        ('awaiting_consent','Sim, pode puxar?','chat'),
        ('awaiting_consent','Se eu disser sim, pode puxar.','chat'),
        ('awaiting_consent','Talvez possa começar esse trecho.','chat'),
        ('awaiting_consent','Ela disse: "sim, pode puxar".','chat'),
        ('awaiting_consent','Cancele a assistência.','cancel'),
        ('pulling','Já terminou o trecho?','status'),
        ('pulling','Pode andar mais.','status'),
    ]
    for stage,text,expected in cases:
        choice='confirm_grip' if stage=='awaiting_grip' else 'authorize_pull' if stage=='awaiting_consent' else None
        pending={'door_id':'observed-door','stage':stage,'choices':([choice] if choice else [])+['status','cancel'],
            'operation_id':'not-a-motor-permit','revision':1,'invalidated':False}
        pending['prompt']={'awaiting_grip':'Segure o puxador e confirme quando estiver segurando com firmeza.',
            'awaiting_consent':'Pegada medida e confirmada. Posso puxar a porta devagar por até 0,25 m?',
            'pulling':'O trecho autorizado está em andamento.'}[stage]
        before=time.perf_counter();parsed=parse_robot_intent(text,context={'pending_manual_door':pending},binary_router=True)
        action=parsed.action;actual=action.door_assistance if action.action_type=='assist_door' else action.action_type
        rows.append({'stage':stage,'text':text,'expected':expected,'actual':actual,'passed':actual==expected,
            'latency_ms':round((time.perf_counter()-before)*1000,2),'action':action.model_dump(),'routing':parsed.routing})
    report={'scope':__doc__,'passed':sum(r['passed'] for r in rows),'total':len(rows),'rows':rows}
    Path(output).write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
    if report['passed']!=report['total']:raise SystemExit(1)


if __name__=='__main__':run(sys.argv[1])
