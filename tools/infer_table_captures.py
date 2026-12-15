"""Host-only installed-advisor transport for isolated table evaluation images.

No robot tools, no actuator access, no user-selected prompts. Uses the existing
authenticated loopback vision service and checks each capture's image hash.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request


def run(folder):
    folder=Path(folder)
    records=json.loads((folder/'captures.json').read_text())
    if len(records)!=3:raise ValueError('Three completed capture records required')
    token=Path(os.environ['NARA_ADVISOR_TOKEN_FILE']).read_text().strip()
    for record in records:
        i=record['index'];image=(folder/f'view-{i}.jpg').read_bytes()
        if hashlib.sha256(image).hexdigest()!=record['image_sha256']:raise ValueError('Image/capture mismatch')
        request=urllib.request.Request('http://127.0.0.1:8767/vision',
            data=json.dumps({'image_base64':base64.b64encode(image).decode()}).encode(),
            headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        started=time.monotonic()
        with urllib.request.urlopen(request,timeout=45) as response:result=json.load(response)
        result['evaluation_capture']={'image_sha256':record['image_sha256'],'capture':record['capture'],
            'latency_s':time.monotonic()-started}
        (folder/f'answer-{i}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
        print(json.dumps({'view':i,'provider':result.get('provider'),'latency_s':round(time.monotonic()-started,2),
            'labels':[o['label'] for o in result['answer']['objects']]}),flush=True)


if __name__=='__main__':run(sys.argv[1])
