"""Mesmo frame/schema para modelos locais. Não mede sucesso de navegação."""
import argparse,base64,io,json,time
from pathlib import Path
import requests
import numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--frame',required=True);p.add_argument('--output',required=True)
p.add_argument('--models',nargs='+',default=['moondream:latest','llava:7b','qwen3-vl:2b','qwen3.5:2b'])
a=p.parse_args();data=np.load(a.frame);img=Image.fromarray(data['rgb']);img.thumbnail((480,360));b=io.BytesIO();img.save(b,format='JPEG')
schema={'type':'object','properties':{'description':{'type':'string'},'objects':{'type':'array','maxItems':3,'items':{'type':'object','properties':{'label':{'type':'string'},'bbox':{'type':'array','items':{'type':'number','minimum':0,'maximum':1},'minItems':4,'maxItems':4}},'required':['label','bbox']}}},'required':['description','objects']}
results=[]
for model in a.models:
    start=time.monotonic()
    try:
        response=requests.post('http://localhost:11434/api/chat',json={'model':model,'stream':False,'think':False,'keep_alive':0,
            'format':schema,'options':{'temperature':0,'num_predict':280,'num_ctx':4096},
            'messages':[{'role':'user','images':[base64.b64encode(b.getvalue()).decode()],
            'content':'Describe only visible architecture and objects in Portuguese. At most 2 sentences. '
            'List at most 3 confidently visible objects with normalized bbox [left,top,right,bottom] in 0..1. '
            'Do not invent objects, distances or safety. Return JSON matching this schema: '+json.dumps(schema)}]},timeout=(5,90))
        response.raise_for_status();out=response.json();parsed=json.loads(out['message']['content'])
        item={'model':model,'latency_s':round(time.monotonic()-start,3),'output':parsed,'tokens':out.get('eval_count'),
            'eval_s':out.get('eval_duration',0)/1e9,'load_s':out.get('load_duration',0)/1e9,'image_sent':True}
    except Exception as exc:item={'model':model,'latency_s':round(time.monotonic()-start,3),'error':str(exc)}
    results.append(item);Path(a.output).write_text(json.dumps({'frame':a.frame,'results':results,'type':'single_frame_engineering_probe_not_benchmark'},ensure_ascii=False,indent=2));print(model,item['latency_s'],item.get('output',item.get('error')),flush=True)
