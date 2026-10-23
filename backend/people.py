"""Optional local face profiles; recognition is a hypothesis, not authorization."""
import os, time, threading
from collections import Counter
from fastapi import APIRouter, UploadFile, File, Form, Request, Response
from .auth import issue_session, session, COOKIE
import cv2
import numpy as np
from .lbp_utils import detectar_e_recortar_rosto, calcular_histograma_lbp, distancia_qui_quadrado
router=APIRouter()

class PersonRecognizer:
    def __init__(self):
        self.collection=None;self.state={'status':'not_configured','person':None};self.lock=threading.Lock()
        uri=os.getenv('MONGO_URI_LOCAL') or os.getenv('MONGODB_URI')
        if uri:
            try:
                from pymongo import MongoClient
                self.collection=MongoClient(uri,serverSelectionTimeoutMS=1000,connectTimeoutMS=1000,socketTimeoutMS=1000)['reconhecimento_db']['vetores_faciais']
                self.state['status']='ready'
            except ImportError:self.state['status']='dependency_missing'
    def match(self,frame):
        if self.collection is None:return {'status':self.state['status'],'person':None}
        face=detectar_e_recortar_rosto(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
        if face is None:return {'status':'no_face','person':None}
        vector=calcular_histograma_lbp(face);matches=[]
        try:
            for doc in self.collection.find({}, {'username':1,'name':1,'nome':1,'vetores':1,'preferences':1}).limit(200):
                distances=[distancia_qui_quadrado(vector,v) for v in doc.get('vetores',[]) if len(v)==256]
                if distances:matches.append((min(distances),doc))
        except Exception:return {'status':'database_unavailable','person':None}
        matches.sort(key=lambda item:item[0])
        if not matches or matches[0][0]>.22:return {'status':'unknown','person':None}
        if len(matches)>1 and matches[1][0]-matches[0][0]<.03:return {'status':'ambiguous','person':None}
        distance,doc=matches[0];name=doc.get('name') or doc.get('nome') or doc.get('username')
        if not name:return {'status':'profile_without_name','person':None}
        return {'status':'candidate','person':{'id':str(doc['_id']),'name':str(name)[:80],
                'preferences':doc.get('preferences',{}),'distance':round(distance,4)}}
    def start(self,node):
        if self.collection is None:return
        def worker():
            recent=[]
            while True:
                time.sleep(3)
                with node.lock:frame=node.latest_cv_frame.copy() if node.latest_cv_frame is not None else None
                if frame is None:continue
                result=self.match(frame);person=result.get('person')
                recent.append(person['id'] if person else None);recent=recent[-3:]
                if person and len(recent)==3 and len(set(recent))==1:result['status']='multi_frame_hypothesis'
                with self.lock:self.state={**result,'observed_at':time.time()}
        threading.Thread(target=worker,name='nara-person-recognition',daemon=True).start()
    def snapshot(self):
        with self.lock:return dict(self.state)

PEOPLE=PersonRecognizer()

@router.get('/api/people')
def people_status():return PEOPLE.snapshot()

@router.post('/api/login-form')
def login_form(request:Request,response:Response,username:str=Form(...),password:str=Form(...)):
    # Retain the incumbent local development accounts. Deployment config replaces them.
    configured=os.getenv('NARA_HMI_PASSWORD','usergipar')
    import hmac
    if username not in {'gipar','user'} or not hmac.compare_digest(password,configured):
        return {'sucesso':False,'mensagem':'Credenciais inválidas'}
    role='admin' if username=='gipar' else 'usuario'
    issue_session(response,username,role,request.url.scheme=='https')
    return {'sucesso':True,'username':username,'tipo_usuario':role}

@router.get('/api/session')
def current_session(request:Request):
    user=session(request)
    return {'username':user['username'],'role':user['role']}

@router.post('/api/logout')
def logout(response:Response):
    response.delete_cookie(COOKIE)
    return {'success':True}

@router.post('/api/login-face')
async def login_face(file:UploadFile=File(...)):
    data=await file.read(5_000_001)
    if len(data)>5_000_000:return {'sucesso':False,'mensagem':'Imagem muito grande'}
    frame=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if frame is None:return {'sucesso':False,'mensagem':'Imagem inválida'}
    import asyncio
    result=await asyncio.to_thread(PEOPLE.match,frame)
    # No privilege escalation through texture similarity. Explicit login remains available.
    return {'sucesso':False,'mensagem':'Use o login para autorizar a sessão. Reconhecimento visual: '+result['status']}
