"""Bounded live simulation trial; always stops the mission in finally."""
import argparse,json,time,requests
from pathlib import Path

base='http://localhost:8000'
parser=argparse.ArgumentParser();parser.add_argument('--duration',type=int,default=180)
parser.add_argument('--output',default='docs/unified/evidence/exploration-fix.json')
args=parser.parse_args()
samples=[]
try:
    print(requests.post(base+'/api/explore/start',timeout=10).text,flush=True)
    started=time.monotonic()
    while time.monotonic()-started<args.duration:
        state=requests.get(base+'/api/state',timeout=8).json()
        sample={key:state[key] for key in ('x','y','yaw','exploration','safety_bridge','safety_reason','stop_latched','active_state_node')}
        sample['elapsed']=round(time.monotonic()-started,1);samples.append(sample)
        mapping=requests.get(base+'/api/mapping',timeout=8).json()
        memory=mapping.get('semantic_memory',{})
        sample['mapping']={key:mapping.get(key) for key in ('status','persistence')}
        sample['mapping'].update(keyframe_count=memory.get('keyframe_count'),regions=memory.get('regions',[]))
        e=sample['exploration'];print(sample['elapsed'],e['status'],e['distance_m'],e['goals_reached'],
            'cells',e.get('unique_trajectory_cells'),'captures',memory.get('keyframe_count'),
            sample['safety_bridge']['status'],e['detail'],flush=True)
        if not e['active']:break
        time.sleep(3)
finally:
    requests.post(base+'/api/explore/stop',timeout=8)
    Path(args.output).write_text(json.dumps(samples,ensure_ascii=False,indent=2))

assert samples and samples[-1]['exploration']['active'], 'Exploração encerrou antes da parada do ensaio'
assert samples[-1]['elapsed']>=args.duration-5, 'Ensaio encerrou prematuramente'
assert samples[-1]['exploration']['distance_m']>1, 'Missão ativa, mas sem deslocamento significativo'
