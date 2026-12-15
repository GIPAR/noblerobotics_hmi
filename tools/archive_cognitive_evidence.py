"""Freeze the small, explicitly selected research evidence; no credentials."""
import hashlib,json,platform,shutil,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'nara-sim/evidence/cognitive-2026-11';out.mkdir(exist_ok=True)
files=['nara-sim/evidence/cognitive-demo.json','nara-sim/evidence/phase1-live-new.json',
       'nara-sim/evidence/cognitive-ui.json','nara-sim/evidence/room-crossing-live.json',
       'nara-sim/evidence/door-training/evaluation.json','nara-sim/evidence/door-training/manifest.json',
       'nara-sim/evidence/door-training/pilot/results.csv','docs/cognitive-demo-2026-11.md']
manifest=[]
for name in files:
    p=ROOT/name
    if not p.exists():continue
    target=out/p.name;shutil.copyfile(p,target)
    manifest.append({'source':name,'artifact':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
sources=['backend/agent/graph.py','backend/agent/intent.py','backend/agent/state.py','core/safety_bridge.py',
         'nara-sim/src/smartwheelchair/launch/research_navigation.launch.py','run_unified.sh','run_cognitive_demo.sh','tools/train_doors.py','tools/check_cognitive_demo.py',
         'tools/check_room_crossing.py','tools/check_hmi_cognitive.cjs']
sources+=['nara-sim/src/smartwheelchair/scripts/'+n+'.py' for n in
          ('nara_agent_node','nara_navigation','nara_rgbd_mapping','nara_perception_events','nara_door_vision','nara_visit_memory','nara_exploration','nara_recovery','nara_web_server')]
for name in sources:
    p=ROOT/name;target=out/'sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    manifest.append({'source':name,'artifact':str(target.relative_to(out)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
def command(args):return subprocess.check_output(args,cwd=ROOT,text=True).strip()
metadata={'captured_at':time.time(),'branch':command(['git','branch','--show-current']),
          'base_commit':command(['git','rev-parse','HEAD']),'dirty':True,'platform':platform.platform(),
          'docker_images':[json.loads(line) for line in command(['docker','image','inspect','nara-hmi:vision','nara-sim:jazzy','--format','{{json .Id}}']).splitlines()],
          'files':manifest}
models=json.load(urllib.request.urlopen('http://127.0.0.1:11434/api/tags'))['models']
metadata['models']=[{k:model[k] for k in ('name','digest','size','details')} for model in models if model['name'] in ('qwen2.5:3b','qwen3.5:2b')]
metadata['versions']=command(['docker','run','--rm','--network','none','nara-hmi:vision','python3','-c',
    'import importlib.metadata as m,json;print(json.dumps({k:m.version(k) for k in ["torch","torchvision","ultralytics","langgraph","pydantic","fastapi"]}))'])
(out/'provenance.json').write_text(json.dumps(metadata,indent=2));print(out)
