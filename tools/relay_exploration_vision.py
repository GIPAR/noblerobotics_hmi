"""Host read-only vision transport; no robot tool or actuator access."""
import json,os,sys,time,urllib.request
from pathlib import Path


def run(folder,seconds=210.):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    token=Path(os.environ['NARA_ADVISOR_TOKEN_FILE']).read_text().strip()
    end=time.monotonic()+seconds;calls=0
    while time.monotonic()<end and calls<16:
        pending=[p for p in sorted(folder.glob('*.request.json')) if not p.with_name(p.name.replace('.request.','.response.')).exists()]
        if not pending:time.sleep(.2);continue
        path=pending[0];request=json.loads(path.read_text());started=time.monotonic()
        record={'image_sha256':request['image_sha256']}
        try:
            req=urllib.request.Request('http://127.0.0.1:8767/vision',
                data=json.dumps({'image_base64':request['image_base64']}).encode(),
                headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=45) as response:record['result']=json.load(response)
        except Exception as exc:record['error']=type(exc).__name__+': '+str(exc)[:160]
        record['elapsed_s']=time.monotonic()-started
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2,ensure_ascii=False))
        temp.replace(path.with_name(path.name.replace('.request.','.response.')))
        calls+=1;print(json.dumps({'id':request['id'],'elapsed_s':record['elapsed_s'],'ok':'error' not in record}),flush=True)


if __name__=='__main__':run(sys.argv[1],float(sys.argv[2]) if len(sys.argv)>2 else 210.)
