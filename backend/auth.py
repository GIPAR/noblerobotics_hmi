"""Signed local HMI sessions shared by login and robot administration."""
import binascii, base64, hashlib, hmac, json, os, secrets, time
from pathlib import Path
from fastapi import HTTPException, Request, Response

DATA_ROOT=Path(os.getenv('NARA_HMI_DATA',str(Path(__file__).resolve().parents[1]/'data/hmi')))
COOKIE='nara_hmi'

def signing_key():
    configured=os.getenv('NARA_HMI_SESSION_KEY')
    if configured:return configured.encode()
    DATA_ROOT.mkdir(parents=True,exist_ok=True)
    path=DATA_ROOT/'.session-key'
    try:
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w') as out:out.write(secrets.token_hex(32))
    except FileExistsError:pass
    return path.read_bytes()

def issue_session(response:Response,username:str,role:str,secure=False):
    payload=base64.urlsafe_b64encode(json.dumps({'username':username,'role':role,'expires':time.time()+43200}).encode()).decode()
    signature=hmac.new(signing_key(),payload.encode(),hashlib.sha256).hexdigest()
    response.set_cookie(COOKIE,payload+'.'+signature,httponly=True,samesite='strict',secure=secure,max_age=43200)

def session(request:Request):
    try:
        payload,signature=request.cookies[COOKIE].rsplit('.',1)
        expected=hmac.new(signing_key(),payload.encode(),hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature,expected):raise ValueError()
        user=json.loads(base64.urlsafe_b64decode(payload))
        if user['expires']<=time.time():raise ValueError()
        return user
    except (KeyError,ValueError,TypeError,binascii.Error,UnicodeDecodeError):raise HTTPException(401,'Faça login para continuar')

def admin(request:Request):
    user=session(request)
    if user['role']!='admin':raise HTTPException(403,'Somente administradores podem alterar os robôs')
    return user
