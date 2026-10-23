#!/usr/bin/env python3
"""Ensaio de integração no simulador; não é benchmark estatístico de navegação."""
import json
import os
from pathlib import Path
import time
import requests

BASE = "http://localhost:8000"
OUT = Path(os.getenv('NARA_EVIDENCE_DIR', str(Path(__file__).resolve().parents[1] / 'evidence')))
OUT.mkdir(parents=True, exist_ok=True)

def get(route):
    response = requests.get(BASE + route, timeout=8)
    response.raise_for_status()
    return response.json()

def post(route, data=None):
    return requests.post(BASE + route, json=data, timeout=8)

before = get('/api/state')
release = post('/api/control/resume')
motion = {"release_http": release.status_code, "before": [before['x'], before['y']]}
if release.ok and before['laser']['front'] > 1.5:
    try:
        for _ in range(20):
            post('/api/motion', {'linear': .15, 'angular': 0}).raise_for_status()
            time.sleep(.1)
    finally:
        post('/api/motion', {'linear': 0, 'angular': 0})
    time.sleep(1)
after = get('/api/state')
motion['after'] = [after['x'], after['y']]
motion['distance_odom_m'] = round(((after['x']-before['x'])**2+(after['y']-before['y'])**2)**.5, 3)
post('/api/explore/stop').raise_for_status()
motion['latched_motion_http'] = post('/api/motion', {'linear': .1, 'angular': 0}).status_code
results = {"date": "2026-09-26", "scope": "single-frame integration only", "motion": motion, "models": []}
for model in ['moondream:latest', 'llava:7b']:
    for _ in range(10):
        response = post('/api/mapping/observe', {'model':model})
        if response.ok:
            break
        time.sleep(.5)
    if not response.ok:
        results['models'].append({'model':model,'accepted':False,'http':response.status_code})
        continue
    started = time.monotonic()
    while time.monotonic()-started < 80:
        snapshot = get('/api/mapping')
        if snapshot['status']['job'] != 'running':
            break
        time.sleep(1)
    item = {'model':model, 'accepted':True, **snapshot['status'], 'objects':snapshot['objects']}
    results['models'].append(item)
    print(json.dumps({k:v for k,v in item.items() if k!='objects'},ensure_ascii=False),flush=True)
    (OUT/'integration.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
snapshot=get('/api/mapping')
results['map']={k:v for k,v in snapshot.items() if k not in ['points','objects']}
(OUT/'integration.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
(OUT/'observations.json').write_text(json.dumps(snapshot['objects'],ensure_ascii=False,indent=2))
(OUT/'observed-map.ply').write_text(requests.get(BASE+'/api/mapping/export.ply',timeout=8).text)
print(json.dumps(results['motion']),flush=True)
