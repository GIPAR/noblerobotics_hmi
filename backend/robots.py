"""Persistent robot profiles and live ROS graph; no model decides actuation."""
import asyncio, hashlib, json, os, re, struct, threading, time
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, File
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from .auth import DATA_ROOT, admin, session

router=APIRouter()
LOCK=threading.RLock()
NODE=lambda:None
STREAMS={}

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
    with LOCK:robot=next((p for p in read_profiles() if p['id']==identifier),None)
    if robot is None:raise HTTPException(404,'Robô não encontrado')
    return robot

def write_profiles(profiles):
    DATA_ROOT.mkdir(parents=True,exist_ok=True)
    path=DATA_ROOT/'robots.json';temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(profiles,ensure_ascii=False,indent=2));temporary.replace(path)

@router.get('/api/robots',dependencies=[Depends(session)])
def robots():
    with LOCK:return {'robots':read_profiles(),'ai_enabled':os.getenv('NARA_AI_ENABLED','0')=='1'}

def validate_gateway(robot):
    if robot.transport=='gateway':
        ns=f'noblenara/{getattr(NODE(),"robot_codename","alfa")}'
        expected=default_robot()['topics']
        if robot.namespace.strip('/')!=ns or any(getattr(robot.topics,k)!=expected[k] for k in ('cmd_vel','map','pose','goal')):
            raise HTTPException(422,'Gateway atende a NARA local; para outros tópicos de controle use ROSBridge')

@router.post('/api/robots',dependencies=[Depends(admin)],status_code=201)
def create_robot(robot:RobotProfile):
    validate_gateway(robot)
    with LOCK:
        profiles=read_profiles()
        if any(p['id']==robot.id for p in profiles):raise HTTPException(409,'Este identificador já está cadastrado')
        profiles.append(robot.model_dump());write_profiles(profiles)
    return robot

@router.put('/api/robots/{identifier}',dependencies=[Depends(admin)])
def update_robot(identifier:str,robot:RobotProfile):
    if identifier!=robot.id:raise HTTPException(422,'O identificador não pode mudar')
    validate_gateway(robot)
    with LOCK:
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
    digest=hashlib.sha256(content).hexdigest();directory=DATA_ROOT/'models';directory.mkdir(parents=True,exist_ok=True)
    path=directory/(digest+suffix)
    with LOCK:
        if not path.exists():path.write_bytes(content)
    return {'model_url':'/api/robot-models/'+path.name,'filename':file.filename,'bytes':len(content)}

@router.get('/api/robot-models/{filename}')
def model_file(filename:str):
    if not re.fullmatch(r'[a-f0-9]{64}\.(glb|stl|obj)',filename):raise HTTPException(404,'Modelo não encontrado')
    path=DATA_ROOT/'models'/filename
    if not path.is_file():raise HTTPException(404,'Modelo não encontrado')
    return FileResponse(path)

@router.get('/api/robots/{identifier}/camera/{slot}',dependencies=[Depends(session)])
async def robot_camera(identifier:str,slot:Literal['main','secondary']):
    robot=find_robot(identifier);topic=robot['topics']['camera_'+slot]
    if not topic:raise HTTPException(404,'Esta câmera ainda não foi configurada')
    node=NODE()
    if node is None:raise HTTPException(503,'ROS indisponível')
    if topic not in {name for name,_ in node.get_topic_names_and_types()}:raise HTTPException(503,'Tópico da câmera não está publicado')
    import cv2
    from sensor_msgs.msg import Image
    from rclpy.qos import qos_profile_sensor_data
    # One subscription per topic with reference counting; no duplicate webcam.
    with LOCK:
        if topic not in STREAMS:
            entry={'jpeg':None,'sequence':0,'users':0}
            def receive(message):
                try:
                    frame=node.bridge.imgmsg_to_cv2(message,desired_encoding='bgr8')
                    ok,encoded=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,80])
                    if ok:
                        with LOCK:entry['jpeg']=encoded.tobytes();entry['sequence']+=1
                except Exception:pass
            entry['subscription']=node.create_subscription(Image,topic,receive,qos_profile_sensor_data)
            STREAMS[topic]=entry
        entry=STREAMS[topic];entry['users']+=1
    async def frames():
        sequence=-1
        try:
            while True:
                with LOCK:jpeg=entry['jpeg'];current=entry['sequence']
                if jpeg is not None and sequence!=current:
                    sequence=current
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+jpeg+b'\r\n'
                await asyncio.sleep(.07)
        finally:
            with LOCK:
                entry['users']-=1
                if entry['users']==0:
                    node.destroy_subscription(entry['subscription']);STREAMS.pop(topic,None)
    return StreamingResponse(frames(),media_type='multipart/x-mixed-replace; boundary=frame')

@router.get('/api/code-map',dependencies=[Depends(session)])
def code_map():
    path=Path(__file__).resolve().parents[1]/'docs/interface/code-map.json'
    if not path.is_file():raise HTTPException(503,'Gere o mapa com python3 tools/build_code_map.py')
    return FileResponse(path,media_type='application/json')
