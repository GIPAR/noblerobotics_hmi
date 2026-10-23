"""Replay real captured evidence through the LLM; never changes the live map."""
import argparse, copy, json, sys, threading
from pathlib import Path
from types import SimpleNamespace
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_rgbd_mapping import MappingService
from nara_semantic_memory import SemanticMemory

p=argparse.ArgumentParser();p.add_argument('--region',required=True);p.add_argument('--output',required=True)
a=p.parse_args()
snapshot=requests.get('http://localhost:8000/api/mapping',timeout=10).json()['semantic_memory']
memory=SemanticMemory();memory.keyframes=copy.deepcopy(snapshot['keyframes']);memory.regions=copy.deepcopy(snapshot['regions'])
region=next(r for r in memory.regions if r['id']==a.region);region['summary_views']=0
request=memory.summary_input(a.region)
if not request:raise SystemExit('Sem vistas independentes suficientes')
service=object.__new__(MappingService);service.lock=threading.RLock();service.generation=1
service.node=SimpleNamespace(get_logger=lambda:SimpleNamespace(debug=print))
service._summarize(request,memory,1)
result={'request':request,'result':next(r for r in memory.regions if r['id']==a.region)}
Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2))
print({k:result['result'].get(k) for k in ('name','room_type','summary_evidence_sufficient','description')})
