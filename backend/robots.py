"""Persistent robot profiles and live ROS graph; no model decides actuation."""
import asyncio, hashlib, json, os, re, struct, tempfile, threading, time, weakref
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, File
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from .auth import DATA_ROOT, admin, require_session_if_configured, session

router=APIRouter()
_PROFILE_LOCK=threading.RLock()
_STREAM_LOCK=threading.RLock()
MAX_CAMERA_VIEWERS_PER_TOPIC=16
MAX_MODELS_DIR_BYTES=500*1024*1024
NODE=lambda:None
STREAMS={}
_USER_CAM_VIEWERS=0

class Topics(BaseModel):
    cmd_vel:str
    camera_main:str
    camera_secondary:str=''
    map:str
    pose:str
    goal:str
    battery:str=''
    pose_type:Literal['nav_msgs/msg/Odometry','geometry_msgs/msg/PoseWithCovarianceStamped','geometry_msgs/msg/PoseStamped']='nav_msgs/msg/Odometry'
    @field_validator('cmd_vel','camera_main','camera_secondary','map','pose','goal','battery')
    @classmethod
    def topic_name(cls,value):
        if value and not re.fullmatch(r'/[A-Za-z_][A-Za-z0-9_/]*',value):raise ValueError('Use um tópico ROS absoluto, sem espaços')
        return value
    @model_validator(mode='after')
    def required_channels(self):
        if not all((self.cmd_vel,self.camera_main,self.map,self.pose,self.goal)):raise ValueError('Preencha controle, câmera, mapa, pose e destino')
        return self

class RobotProfile(BaseModel):
    id:str=Field(pattern=r'^[a-z][a-z0-9_-]{0,47}$')
    name:str=Field(min_length=1,max_length=80)
    description:str=Field(default='',max_length=240)
    namespace:str=Field(pattern=r'^/?[A-Za-z_][A-Za-z0-9_/]*$')
    frame_map:str=Field(min_length=1,max_length=140)
    transport:Literal['gateway','rosbridge']='rosbridge'
    bridge_url:str='ws://localhost:9090'
    video_url:str='http://localhost:8080'
    model_url:str='builtin:nara'
    model_up:Literal['y','z']='y'
    topics:Topics
    @field_validator('bridge_url','video_url')
    @classmethod
    def connection_url(cls,value,info):
        parsed=urlparse(value)
        allowed={'ws','wss'} if info.field_name=='bridge_url' else {'http','https'}
        if parsed.scheme not in allowed or not parsed.hostname or parsed.username or parsed.password:raise ValueError('Informe uma URL válida sem credenciais')
        return value
    @field_validator('model_url')
    @classmethod
    def model_asset(cls,value):
        if value=='builtin:nara':return value
        parsed=urlparse(value)
        if not (value.startswith('/api/robot-models/') or parsed.scheme=='https'):raise ValueError('Use arquivo enviado ou URL HTTPS de um GLB, STL ou OBJ')
        if Path(parsed.path).suffix.lower() not in {'.glb','.stl','.obj'}:raise ValueError('Modelo deve ser GLB, STL ou OBJ')
        return value

def configure(node_provider):
    global NODE
    NODE=node_provider

def default_robot():
    code=getattr(NODE(),'robot_codename','alfa');ns=f'noblenara/{code}';prefix='/'+ns
    return RobotProfile(id='nara-'+code,name='NARA · '+code.capitalize(),description='Cadeira de rodas inteligente',
        namespace=ns,frame_map=ns+'/map',transport='gateway',model_up='z',topics=Topics(
        cmd_vel=prefix+'/cmd_vel',camera_main=prefix+'/camera_link/image',camera_secondary=prefix+'/camera_user',
        map=prefix+'/map',pose=prefix+'/odom',goal=prefix+'/goal_pose',battery=prefix+'/battery_status')).model_dump()

def read_profiles():
    path=DATA_ROOT/'robots.json'
    if not path.exists():return [default_robot()]
    return [RobotProfile.model_validate(p).model_dump() for p in json.loads(path.read_text())]

def find_robot(identifier):
    with _PROFILE_LOCK:robot=next((p for p in read_profiles() if p['id']==identifier),None)
    if robot is None:raise HTTPException(404,'Robô não encontrado')
    return robot

def write_profiles(profiles):
    DATA_ROOT.mkdir(parents=True,exist_ok=True)
    path=DATA_ROOT/'robots.json'
    payload=json.dumps(profiles,ensure_ascii=False,indent=2)
    fd,tmp_name=tempfile.mkstemp(prefix='.robots.',suffix='.tmp',dir=str(DATA_ROOT))
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as out:
            out.write(payload)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp_name,path)
    finally:
        if os.path.exists(tmp_name):
            try:os.unlink(tmp_name)
            except OSError:pass

@router.get('/api/robots',dependencies=[Depends(session)])
def robots():
    with _PROFILE_LOCK:return {'robots':read_profiles(),'ai_enabled':os.getenv('NARA_AI_ENABLED','0')=='1'}

def validate_gateway(robot):
    if robot.transport=='gateway':
        ns=f'noblenara/{getattr(NODE(),"robot_codename","alfa")}'
        expected=default_robot()['topics']
        if robot.namespace.strip('/')!=ns or any(getattr(robot.topics,k)!=expected[k] for k in ('cmd_vel','map','pose','goal')):
            raise HTTPException(422,'Gateway atende a NARA local; para outros tópicos de controle use ROSBridge')

@router.post('/api/robots',dependencies=[Depends(admin)],status_code=201)
def create_robot(robot:RobotProfile):
    validate_gateway(robot)
    with _PROFILE_LOCK:
        profiles=read_profiles()
        if any(p['id']==robot.id for p in profiles):raise HTTPException(409,'Este identificador já está cadastrado')
        profiles.append(robot.model_dump());write_profiles(profiles)
    return robot

@router.put('/api/robots/{identifier}',dependencies=[Depends(admin)])
def update_robot(identifier:str,robot:RobotProfile):
    if identifier!=robot.id:raise HTTPException(422,'O identificador não pode mudar')
    validate_gateway(robot)
    with _PROFILE_LOCK:
        profiles=read_profiles();index=next((i for i,p in enumerate(profiles) if p['id']==identifier),None)
        if index is None:raise HTTPException(404,'Robô não encontrado')
        profiles[index]=robot.model_dump();write_profiles(profiles)
    return robot

@router.get('/api/ros/topics',dependencies=[Depends(session)])
def live_topics():
    node=NODE()
    if node is None:return {'topics':[],'source':'ros_graph','available':False}
    return {'topics':[{'name':name,'types':types} for name,types in sorted(node.get_topic_names_and_types())],
            'source':'ros_graph','available':True,'observed_at':time.time()}

def _store_model_file(directory:Path,path:Path,content:bytes)->None:
    directory.mkdir(parents=True,exist_ok=True)
    with _PROFILE_LOCK:
        if path.exists():return
        current_bytes=sum(item.stat().st_size for item in directory.iterdir() if item.is_file())
        if current_bytes+len(content)>MAX_MODELS_DIR_BYTES:
            raise HTTPException(507,'Cota de armazenamento de modelos excedida')
        fd,tmp_name=tempfile.mkstemp(prefix=f'.{path.name}.',suffix='.tmp',dir=str(directory))
        tmp_path=Path(tmp_name)
        try:
            with os.fdopen(fd,'wb') as out:
                out.write(content)
                out.flush()
                os.fsync(out.fileno())
            tmp_path.replace(path)
        finally:
            if tmp_path.exists():
                try:tmp_path.unlink()
                except OSError:pass

@router.post('/api/robot-models',dependencies=[Depends(admin)],status_code=201)
async def upload_model(file:UploadFile=File(...)):
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in {'.glb','.stl','.obj'}:raise HTTPException(415,'Use GLB, STL ou OBJ')
    content=await file.read(50_000_001)
    if len(content)>50_000_000:raise HTTPException(413,'Modelo deve ter até 50 MB')
    valid=False
    if suffix=='.glb' and len(content)>=20:
        magic,version,length=struct.unpack('<III',content[:12]);valid=magic==0x46546c67 and version==2 and length==len(content)
    elif suffix=='.stl':
        valid=(len(content)>=84 and 84+50*struct.unpack('<I',content[80:84])[0]==len(content)) or content.lstrip().startswith(b'solid ')
    elif suffix=='.obj':valid=bool(re.search(rb'(?m)^v\s+[-+.0-9]+\s+[-+.0-9]+\s+[-+.0-9]+',content))
    if not valid:raise HTTPException(422,'Conteúdo incompatível com o formato informado')
    digest=hashlib.sha256(content).hexdigest();directory=DATA_ROOT/'models'
    path=directory/(digest+suffix)
    await asyncio.to_thread(_store_model_file,directory,path,content)
    return {'model_url':'/api/robot-models/'+path.name,'filename':file.filename,'bytes':len(content)}

@router.get('/api/robot-models/{filename}',dependencies=[Depends(require_session_if_configured)])
def model_file(filename:str):
    if not re.fullmatch(r'[a-f0-9]{64}\.(glb|stl|obj)',filename):raise HTTPException(404,'Modelo não encontrado')
    path=DATA_ROOT/'models'/filename
    if not path.is_file():raise HTTPException(404,'Modelo não encontrado')
    return FileResponse(
        path,
        headers={
            'X-Content-Type-Options':'nosniff',
            'Content-Disposition':f'attachment; filename="{filename}"',
        },
    )

def _encode_user_cam_jpeg(snap:dict)->bytes|None:
    raw_data=snap.get('data') if isinstance(snap,dict) else None
    if not raw_data:return None
    raw=bytes(raw_data)
    fmt=str(snap.get('format') or '').lower()
    if raw[:2]==b'\xff\xd8' or 'jpeg' in fmt or 'jpg' in fmt:
        return raw
    import cv2, numpy as np
    decoded=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
    if decoded is None:return None
    ok,encoded=cv2.imencode('.jpg',decoded,[cv2.IMWRITE_JPEG_QUALITY,80])
    return encoded.tobytes() if ok else None

class _ManagedStreamResponse(StreamingResponse):
    def __init__(self,content,*,on_release,**kwargs):
        super().__init__(content,**kwargs)
        self._on_release=on_release
    async def __call__(self,scope,receive,send):
        try:await super().__call__(scope,receive,send)
        finally:self._on_release()

def _stream_user_camera(node)->StreamingResponse:
    global _USER_CAM_VIEWERS
    with _STREAM_LOCK:
        if _USER_CAM_VIEWERS>=MAX_CAMERA_VIEWERS_PER_TOPIC:
            raise HTTPException(429,'Limite de visualizadores simultâneos atingido para esta câmera')
        _USER_CAM_VIEWERS+=1
    state={'released':False}
    def _release_once()->None:
        global _USER_CAM_VIEWERS
        with _STREAM_LOCK:
            if state['released']:return
            state['released']=True
            _USER_CAM_VIEWERS=max(0,_USER_CAM_VIEWERS-1)
    async def frames():
        last_raw=None
        try:
            while True:
                cur_node=NODE() or node
                snap=cur_node.user_cam_snapshot() if callable(getattr(cur_node,'user_cam_snapshot',None)) else None
                raw_ref=snap.get('data') if isinstance(snap,dict) else None
                if raw_ref is not None and raw_ref is not last_raw:
                    jpeg=await asyncio.to_thread(_encode_user_cam_jpeg,snap)
                    if jpeg:
                        last_raw=raw_ref
                        yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+jpeg+b'\r\n'
                        await asyncio.sleep(1.0/15.0)
                        continue
                await asyncio.sleep(.20)
        except (asyncio.CancelledError,GeneratorExit):
            return
        finally:
            _release_once()
    resp=_ManagedStreamResponse(frames(),on_release=_release_once,media_type='multipart/x-mixed-replace; boundary=frame')
    weakref.finalize(resp,_release_once)
    return resp

@router.get('/api/robots/{identifier}/camera/{slot}',dependencies=[Depends(session)])
async def robot_camera(identifier:str,slot:Literal['main','secondary']):
    robot=find_robot(identifier);topic=robot['topics']['camera_'+slot]
    if not topic:raise HTTPException(404,'Esta câmera ainda não foi configurada')
    node=NODE()
    if node is None:raise HTTPException(503,'ROS indisponível')
    code=getattr(node,'robot_codename','alfa')
    profile=getattr(node,'runtime_profile',None)
    default_main=f'/noblenara/{code}/camera_link/image'
    profile_main=getattr(profile,'camera_rgb_topic',None) if profile is not None else None
    # The gateway already encodes the primary ZED once for perception/streaming;
    # route before get_topic_names_and_types() so real_chair topics work seamlessly.
    if slot=='main' and (topic==default_main or (isinstance(profile_main,str) and profile_main and topic==profile_main)):
        from nara_web_server import _stream_primary_camera
        return await _stream_primary_camera(node_provider=NODE)
    user_cam_topic=getattr(profile,'user_cam_topic',None) if profile is not None else None
    default_secondary=f'/noblenara/{code}/camera_user'
    if (slot=='secondary' and isinstance(user_cam_topic,str) and user_cam_topic
            and callable(getattr(node,'user_cam_snapshot',None))
            and topic in {default_secondary,user_cam_topic}):
        return _stream_user_camera(node)
    topic_types=dict(await asyncio.to_thread(node.get_topic_names_and_types))
    if topic not in topic_types:raise HTTPException(503,'Tópico da câmera não está publicado')
    if 'sensor_msgs/msg/Image' not in topic_types[topic]:
        raise HTTPException(422,'O tópico selecionado não publica sensor_msgs/msg/Image')
    import cv2
    from sensor_msgs.msg import Image
    from rclpy.qos import qos_profile_sensor_data
    # One subscription per topic with reference counting; never hold _STREAM_LOCK
    # across rclpy create_subscription/destroy_subscription to prevent AB-BA deadlocks
    # with the executor thread invoking receive().
    need_subscribe=False
    with _STREAM_LOCK:
        entry=STREAMS.get(topic)
        if entry is None:
            entry={'jpeg':None,'sequence':0,'users':1,'subscription':None,'closing':False}
            STREAMS[topic]=entry
            need_subscribe=True
        else:
            if entry['users']>=MAX_CAMERA_VIEWERS_PER_TOPIC:
                raise HTTPException(429,'Limite de visualizadores simultâneos atingido para esta câmera')
            entry['users']+=1
    if need_subscribe:
        def receive(message):
            with _STREAM_LOCK:
                if entry['closing']:return
            try:
                frame=node.bridge.imgmsg_to_cv2(message,desired_encoding='bgr8')
                ok,encoded=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,80])
                if ok:
                    with _STREAM_LOCK:
                        if not entry['closing']:
                            entry['jpeg']=encoded.tobytes();entry['sequence']+=1
            except Exception:pass
        async def _setup_subscription():
            try:
                subscription=await asyncio.to_thread(node.create_subscription,Image,topic,receive,qos_profile_sensor_data)
            except BaseException:
                with _STREAM_LOCK:
                    entry['closing']=True
                    if STREAMS.get(topic) is entry:STREAMS.pop(topic,None)
                raise
            destroy_now=None
            with _STREAM_LOCK:
                if entry['closing'] or entry['users']<=0:
                    entry['closing']=True
                    if STREAMS.get(topic) is entry:STREAMS.pop(topic,None)
                    destroy_now=subscription
                else:
                    entry['subscription']=subscription
            if destroy_now is not None:
                try:await asyncio.to_thread(node.destroy_subscription,destroy_now)
                except BaseException:pass
        setup_task=asyncio.create_task(_setup_subscription())
        def _on_setup_done(task:asyncio.Task)->None:
            with _STREAM_LOCK:
                if entry.get('setup_task') is task:entry.pop('setup_task',None)
            if not task.cancelled():
                try:task.exception()
                except BaseException:pass
        with _STREAM_LOCK:entry['setup_task']=setup_task
        setup_task.add_done_callback(_on_setup_done)
        try:
            await asyncio.shield(setup_task)
        except asyncio.CancelledError:
            # Viewer 1 disconnected mid-create_subscription; keep setup_task running so it
            # attaches for any remaining viewer or destroys the subscription if users hit 0.
            sub_to_destroy=None
            with _STREAM_LOCK:
                entry['users']-=1
                if entry['users']<=0:
                    entry['closing']=True
                    if STREAMS.get(topic) is entry:STREAMS.pop(topic,None)
                    sub_to_destroy=entry['subscription']
                    entry['subscription']=None
            if sub_to_destroy is not None:
                try:await asyncio.shield(asyncio.to_thread(node.destroy_subscription,sub_to_destroy))
                except BaseException:pass
            raise
        except BaseException:
            with _STREAM_LOCK:entry['users']-=1
            raise
    async def frames():
        sequence=-1
        try:
            while True:
                with _STREAM_LOCK:
                    closing=entry['closing'];jpeg=entry['jpeg'];current=entry['sequence']
                if closing:return
                if jpeg is not None and sequence!=current:
                    sequence=current
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+jpeg+b'\r\n'
                await asyncio.sleep(.02)
        finally:
            sub_to_destroy=None
            with _STREAM_LOCK:
                entry['users']-=1
                if entry['users']<=0:
                    entry['closing']=True
                    if STREAMS.get(topic) is entry:STREAMS.pop(topic,None)
                    sub_to_destroy=entry['subscription']
                    entry['subscription']=None
            if sub_to_destroy is not None:
                try:await asyncio.shield(asyncio.to_thread(node.destroy_subscription,sub_to_destroy))
                except BaseException:pass
    return StreamingResponse(frames(),media_type='multipart/x-mixed-replace; boundary=frame')

@router.get('/api/code-map',dependencies=[Depends(session)])
def code_map():
    path=Path(__file__).resolve().parents[1]/'docs/interface/code-map.json'
    if not path.is_file():raise HTTPException(503,'Gere o mapa com python3 tools/build_code_map.py')
    return FileResponse(path,media_type='application/json')
