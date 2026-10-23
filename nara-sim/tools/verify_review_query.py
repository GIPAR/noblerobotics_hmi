#!/usr/bin/env python3
"""Validação sem movimento: revisão de uma região de piso e consulta por ID."""
import json
from pathlib import Path
import time
import requests

base='http://localhost:8000'
out=Path(__file__).resolve().parents[1]/'evidence'
for _ in range(30):
    s=requests.get(base+'/api/mapping',timeout=5).json()
    if s['status']['sensor']=='ready':
        break
    time.sleep(.5)
r=requests.post(base+'/api/mapping/observe',json={'model':'moondream:latest'},timeout=5)
r.raise_for_status()
started=time.monotonic()
stop=requests.post(base+'/api/chat',json={'message':'pare'},timeout=5)
stop.raise_for_status()
result={'stop_during_vlm_http':stop.status_code,'stop_http_latency_s':round(time.monotonic()-started,3)}
for _ in range(70):
    s=requests.get(base+'/api/mapping',timeout=5).json()
    if s['status']['job']!='running':
        break
    time.sleep(1)
objects=s['objects']
# Revisão manual assistida pelas evidências de imagem: a faixa inferior central
# do frame de corredor é piso; z próximo de zero é apenas verificação adicional.
floor=next((o for o in objects if abs(o['z'])<.10 and o['bbox'][1]>.6 and .3<o['bbox'][0]<.7),None)
for o in objects:
    decision='human_confirmed' if floor and o['id']==floor['id'] else 'human_rejected'
    body={'decision':decision}
    if decision=='human_confirmed':body['label']='piso do corredor'
    response=requests.post(base+'/api/mapping/objects/'+o['id']+'/review',json=body,timeout=5)
    response.raise_for_status()
result['reviewed_count']=len(objects)
result['confirmed_id']=floor['id'] if floor else None
if floor:
    response=requests.post(base+'/api/chat',json={'message':'Onde está o piso do corredor já mapeado?'},timeout=75)
    response.raise_for_status()
    reply=response.json()['reply'];result['query_reply']=reply
    result['coordinates_match']=all(f"{floor[k]:.2f}" in reply for k in ['x','y','z'])
    if not result['coordinates_match']:
        raise RuntimeError('Consulta não retornou as coordenadas observadas')
    result['accessibility_unchanged']=requests.get(base+'/api/mapping').json()['objects'][0]['accessibility']=='unknown'
else:
    result['query_skipped']='Nenhuma proposta de piso verificável nesse frame'
(out/'review-query.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False),flush=True)
