"""Adaptador ROS/TF/Ollama do mapa 3D. Não publica comandos de movimento."""
import base64
import concurrent.futures
import json
import io
import os
import threading
import time
import sqlite3
from pathlib import Path
from typing import Literal

import cv2
import message_filters
import numpy as np
import requests
from cv_bridge import CvBridge
from pydantic import BaseModel, ConfigDict, Field
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from rtabmap_msgs.msg import Info, MapGraph
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener

from nara_mapping import RGBDMap
from nara_semantic_memory import rebase_pose
from nara_visit_memory import VisitMemory
from nara_orchestration import TracedStateGraph
from langgraph.graph import END
from nara_door_vision import detect_doors
from nara_map_store import MapStore


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=1, max_length=80)
    bbox: list[float] = Field(min_length=4, max_length=4)


class DoorProposal(BaseModel):
    model_config=ConfigDict(extra='forbid')
    bbox: list[float]=Field(min_length=4,max_length=4)
    state: Literal['open','closed','unknown']


class Observations(BaseModel):
    model_config = ConfigDict(extra="forbid")
    room_type: Literal['sala_de_aula','laboratorio','galeria','descanso','corredor','deposito','desconhecido']
    description: str = Field(min_length=1, max_length=350)
    objects: list[Proposal] = Field(max_length=8)
    doors: list[DoorProposal] = Field(default_factory=list,max_length=6)


class PlaceSummary(BaseModel):
    model_config = ConfigDict(extra='forbid')
    room_type: Literal['sala_de_aula','laboratorio','galeria','descanso','corredor','deposito','desconhecido']
    name: str = Field(min_length=1,max_length=80)
    description: str = Field(min_length=1,max_length=1200)
    evidence_ids: list[str] = Field(min_length=2,max_length=6)
    evidence_sufficient: bool
    exploration_action: Literal['inspect_more','allow_exit']='inspect_more'
    exploration_reason: str=Field(default='',max_length=300)


def transform_matrix(t):
    q = t.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    norm = np.linalg.norm([x, y, z, w])
    if norm < 1e-6:
        raise ValueError("Quaternion TF inválido")
    x, y, z, w = np.array([x, y, z, w]) / norm
    matrix = np.eye(4)
    matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    p = t.transform.translation
    matrix[:3, 3] = [p.x, p.y, p.z]
    return matrix


class MappingService:
    def __init__(self, node):
        self.node = node
        self.map = RGBDMap(voxel_m=.07, stride=4, max_voxels=100000)
        self.bridge = CvBridge()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, node)
        self.lock = threading.RLock()
        self.generation = 0
        self.suspended = False
        self.packet = None
        self.pending = None
        self.last_fuse = 0.0
        self.status = {"sensor": "waiting", "detail": "Aguardando RGB, profundidade e calibração",
                       "job": "idle", "model": None, "latency_s": None}
        self.visual_observation = None
        self.fixed_frame = os.getenv('NARA_MAP_FRAME',f'noblenara/{node.robot_codename}/map')
        self.store=MapStore(os.getenv('NARA_MAP_STORE','/workspace/nara-sim/evidence/maps'),self.fixed_frame,
                           Path(__file__).resolve().parents[1]/'worlds/nara_research.world')
        self.memory=VisitMemory(self.store.session_dir/'observations.json',self.store.manifest['map_id'],autoload=True)
        self.persistence_status={'loaded':False,'saved_at':None,'map_id':self.store.manifest['map_id']}
        try:
            saved=self.store.load()
            if saved:
                self.map.frame_id=self.fixed_frame;self.map.objects=saved.get('objects',[])
                for point in saved.get('points',[]):
                    self.map.voxels[tuple(np.floor(np.asarray(point[:3])/.07).astype(int))]=np.asarray(point)
                self.persistence_status['loaded']=True
        except (OSError,ValueError,TypeError) as exc:self.persistence_status['error']=str(exc)
        self.persistence_status['localization']='awaiting_slam_relocalization' if self.persistence_status['loaded'] else 'current_session'
        self.slam_reference_ids=set()
        database=self.store.root/f'rtabmap-{self.store.world_hash[:12]}.db'
        if database.exists():
            try:
                with sqlite3.connect(f'file:{database}?mode=ro',uri=True,timeout=1) as db:
                    self.slam_reference_ids={row[0] for row in db.execute('SELECT id FROM Node')}
            except sqlite3.Error:pass
        self.info_sub=node.create_subscription(Info,f'/noblenara/{node.robot_codename}/info',self._on_slam_info,10)
        self.worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="nara-vlm")
        self.future = None
        from nara_object_detector import YoloXDetector
        self.object_detector=YoloXDetector()
        self.vlm_retry_after=0.
        self.geometry_worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="nara-rgbd")
        self.geometry_future = None
        self.summary_worker=concurrent.futures.ThreadPoolExecutor(max_workers=1,thread_name_prefix='nara-place-summary')
        self.summary_future=None
        self.last_partition=0.;self.partition_future=None
        self.door_worker=concurrent.futures.ThreadPoolExecutor(max_workers=1,thread_name_prefix="nara-door-cv")
        self.door_future=None;self.last_door_stamp=-1.
        self.perception_graph=self._build_perception_graph()
        self.slam_poses={}
        self.graph_sub=node.create_subscription(MapGraph,f'/noblenara/{node.robot_codename}/mapGraph',self._on_pose_graph,
                           QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.optimized_cloud = None
        self.cloud_received = 0.0
        self.cloud_future = None
        self.pending_cloud = None
        # RTAB-Map publishes a latched map: receive it even after a gateway restart
        # while the robot is stationary and no new map update is produced.
        cloud_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.cloud_sub = node.create_subscription(PointCloud2,
            f"/noblenara/{node.robot_codename}/cloud_map", self._on_cloud, cloud_qos)
        prefix = f"/noblenara/{node.robot_codename}/camera_link"
        # O ros_gz_bridge atual oferece RELIABLE. Neste ambiente a assinatura
        # BEST_EFFORT perdeu os pacotes RGB grandes; fila confiável e limitada
        # mantém a sincronização. Para câmera real BEST_EFFORT, configure 0.
        qos = QoSProfile(depth=5) if os.getenv("NARA_RGBD_RELIABLE", "1") == "1" else qos_profile_sensor_data
        self.subscribers = [message_filters.Subscriber(node, Image, f"{prefix}/image", qos_profile=qos),
                            message_filters.Subscriber(node, Image, f"{prefix}/depth_image", qos_profile=qos),
                            message_filters.Subscriber(node, CameraInfo, f"{prefix}/camera_info", qos_profile=qos)]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.subscribers, queue_size=6, slop=.08)
        self.sync.registerCallback(self._on_rgbd)
        self.retry_timer = node.create_timer(.05, self._fuse_pending)
        self.cloud_retry_timer = node.create_timer(.2, self._fuse_cloud)
        self.persist_timer=node.create_timer(30.,self._periodic_save)
        self.place_timer=node.create_timer(2.,self._schedule_partition)
        self.door_timer=node.create_timer(.5,self._schedule_doors)

    def _schedule_partition(self):
        if self.suspended or (self.partition_future and not self.partition_future.done()):return
        nav=getattr(self.node,'navigation',None)
        if nav is None:return
        with nav.lock:
            if nav.grid is None or nav.meta is None:return
            grid=nav.grid.copy();meta=dict(nav.meta)
        self.partition_future=self.geometry_worker.submit(self._partition_places,grid,meta,self.memory,self.map,self.generation)

    def _partition_places(self,grid,meta,memory,target_map,generation):
        with self.lock:
            if generation!=self.generation:return
        self._rebase_semantics(memory,target_map)
        memory.update_partition(grid,meta)
        try:
            tf=self.tf.lookup_transform(self.fixed_frame,f'noblenara/{self.node.robot_codename}/robot_footprint',Time())
            matrix=transform_matrix(tf)
            memory.track_pose((float(matrix[0,3]),float(matrix[1,3]),float(np.arctan2(matrix[1,0],matrix[0,0]))),grid,meta,self.node.get_clock().now().nanoseconds/1e9)
        except Exception:pass
        state=memory.snapshot()
        # Leaving a place must not strand the last one or two observations
        # below the normal three-new-views synthesis cadence.
        for region in state['regions']:
            if region['id']!=state.get('active_region'):
                request=memory.summary_input(region['id'])
                if request and self._schedule_summary(request,memory,generation):break
        # Room assignments belong to the capture's pose; reassociate objects by
        # their measured 3D coordinates rather than the latest camera view.
        from nara_place_geometry import object_place_label
        with memory.lock,target_map.lock:
            if memory.partition is not None:
                frames={frame['id']:frame for frame in memory.keyframes}
                for obj in target_map.objects:
                    frame=frames.get(obj.get('evidence_keyframe_id'))
                    label=object_place_label(memory.partition,meta,(obj['x'],obj['y']),frame['pose'] if frame else None)
                    region=memory.partition_ids.get(label)
                    obj['region_id']=region;obj['place_association']='nearby_observed_floor' if region else 'unknown'
    def _on_pose_graph(self,msg):
        if msg.header.frame_id.lstrip('/')!=self.fixed_frame:return
        poses={}
        for identifier,pose in zip(msg.poses_id,msg.poses):
            q=pose.orientation
            yaw=float(np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
            poses[int(identifier)]={'x':pose.position.x,'y':pose.position.y,'yaw':yaw}
        with self.lock:self.slam_poses=poses

    def _rebase_semantics(self,memory,target_map):
        with self.lock:poses=dict(self.slam_poses)
        memory.apply_pose_graph(poses)
        with target_map.lock:
            for obj in target_map.objects:
                anchor=obj.get('slam_anchor')
                if anchor and anchor['id'] in poses:obj.update(rebase_pose(anchor,poses[anchor['id']],obj['anchor_position']))

    def _periodic_save(self):
        if self.suspended or (self.geometry_future is not None and not self.geometry_future.done()):return
        self.geometry_future=self.geometry_worker.submit(self.save,self.generation,self.map,self.memory)

    def _on_slam_info(self,msg):
        matched=msg.loop_closure_id in self.slam_reference_ids or msg.proximity_detection_id in self.slam_reference_ids
        if matched:
            with self.lock:self.persistence_status['localization']='slam_match_observed'

    def save_bundle(self):
        """Backup RTAB-Map deliberately pauses its internal mapping; require stop."""
        result=self.save()
        with self.node.lock:
            if (not self.node.stop_requested or self.node.navigation.active or
                    getattr(self.node,'map_backup_in_progress',False) or getattr(self.node,'reset_in_progress',False)):
                result['slam_backup']='deferred_until_stop';return result
            self.node.map_backup_in_progress=True
        from std_srvs.srv import Empty
        client=self.node.create_client(Empty,f'/noblenara/{self.node.robot_codename}/rtabmap/backup')
        try:
            if not client.wait_for_service(timeout_sec=2):raise RuntimeError('Backup SLAM indisponível')
            future=client.call_async(Empty.Request());done=threading.Event()
            future.add_done_callback(lambda _:done.set())
            if not done.wait(15):future.cancel();raise RuntimeError('Prazo do backup SLAM excedido')
            future.result();result['slam_backup']='done'
            self.persistence_status['slam_backup']='done'
        except Exception as exc:result['slam_backup']='failed';result['slam_error']=str(exc)
        finally:
            self.node.destroy_client(client)
            with self.node.lock:self.node.map_backup_in_progress=False
        return result

    def save(self,generation=None,target_map=None,memory=None):
        generation=self.generation if generation is None else generation
        target_map=target_map or self.map;memory=memory or self.memory
        snapshot=target_map.snapshot(12000)
        if not snapshot['frame_id']:snapshot['frame_id']=self.fixed_frame
        with self.lock:
            if generation!=self.generation:return {'status':'obsolete'}
            result=self.store.save(snapshot);memory.persist();self.persistence_status.update(result)
        return {'status':'saved',**result}

    def _associate(self,a,b):
        from nara_exploration import clear_segment
        nav=getattr(self.node,'navigation',None)
        if nav is None:return False
        with nav.lock:
            if nav.grid is None or nav.meta is None:return False
            return clear_segment(nav.grid,nav.meta['origin'],nav.meta['resolution'],a,b)

    def _summarize(self,request,memory,generation):
        model=os.getenv('NARA_LLM_MODEL','qwen2.5:3b')
        try:
            response=requests.post(os.getenv('OLLAMA_BASE_URL','http://localhost:11434').rstrip('/')+'/api/chat',
                json={'model':model,'stream':False,'format':PlaceSummary.model_json_schema(),
                      'options':{'temperature':0,'num_predict':512,'num_ctx':8192},
                      'messages':[{'role':'system','content':'Sintetize as observações em português. Use somente evidências fornecidas. '
                                   'Reúna as evidências das diferentes vistas para inferir a função provável do lugar. '
                                   'evidence_sufficient significa suporte para uma hipótese revisável, não certeza absoluta. '
                                   'Um corredor pode ser reconhecido por passagem alongada entre paredes e portas, mesmo sem móveis. '
                                   'Detector sem objetos não é evidência de ausência: seu vocabulário é limitado. '
                                   'Use class_votes e room_type de cada vista como hipóteses, verificando-as contra as descrições. '
                                   'Considere spatial_evidence: dimensões observadas ajudam a distinguir corredor de sala; ausência de móveis não exige função desconhecida se a geometria e as vistas sustentam corredor. '
                                   'Se há consenso de classe, preserve-o; caso contrário escolha desconhecido se a evidência não sustenta uma função. '
                                   'evidence_sufficient deve ser false quando houver ambiguidade. Nomeie o lugar e descreva objetos e suas funções prováveis. '
                                   'Decida exploration_action: inspect_more para evidência insuficiente ou contraditória; allow_exit para função sustentada por vistas distintas. '
                                   'Justifique exploration_reason. Imagens através de uma porta podem mostrar o cômodo vizinho: não misture sua função com a posição da captura. '
                                   'Declare ambiguidade, não invente objetos, coordenadas, pessoas nem acessibilidade. Inclua IDs das vistas que sustentam o texto.'},
                                  {'role':'user','content':json.dumps(request,ensure_ascii=False)}]},timeout=(3,30))
            response.raise_for_status();summary=PlaceSummary.model_validate_json(response.json()['message']['content'])
            with self.lock:
                if generation!=self.generation:return
                memory.apply_summary(request,summary.model_dump(),model)
        except Exception as exc:
            self.node.get_logger().debug(f'Resumo de lugar indisponível: {type(exc).__name__}')

    def _on_cloud(self, msg):
        if self.suspended:return
        if Time.from_msg(msg.header.stamp).nanoseconds < getattr(self,'reset_after_ns',0):return
        self.pending_cloud = msg

    def _fuse_cloud(self):
        if self.suspended:return
        if self.pending_cloud is None:
            return
        if self.cloud_future is not None and not self.cloud_future.done():
            return
        msg=self.pending_cloud
        try:
            matrix=transform_matrix(self.tf.lookup_transform(self.fixed_frame,msg.header.frame_id,Time()))
        except Exception:
            # A latched map may arrive before /tf on startup. Keep only the latest
            # map and retry without blocking the ROS executor or movement gateway.
            return
        self.pending_cloud=None
        self.cloud_future=self.geometry_worker.submit(self._convert_cloud,msg,matrix,self.generation)

    def _convert_cloud(self, msg, matrix, generation):
        try:
            records=point_cloud2.read_points(msg,field_names=("x","y","z","rgb"),skip_nans=True)
            if not len(records):
                return
            records=records[::max(1,len(records)//12000)]
            xyz=np.column_stack([records[k] for k in ("x","y","z")]).astype(float)
            xyz=xyz @ matrix[:3,:3].T+matrix[:3,3]
            raw=np.asarray(records["rgb"]).astype(np.float32).view(np.uint32)
            colors=np.column_stack(((raw>>16)&255,(raw>>8)&255,raw&255))/255
            with self.lock:
                if generation != self.generation:return
                self.optimized_cloud=np.column_stack((xyz,colors)).round(4).tolist()
                self.cloud_received=time.monotonic()
        except Exception as exc:
            self.node.get_logger().debug(f"Nuvem otimizada indisponível: {exc}")

    def _on_rgbd(self, rgb_msg, depth_msg, info):
        if self.suspended:return
        if Time.from_msg(depth_msg.header.stamp).nanoseconds < getattr(self,'reset_after_ns',0):return
        # TF costuma chegar depois da imagem. Retém um pacote por até 1 s,
        # permitindo resolver a transformação sem bloquear o executor ROS.
        if self.pending is None or time.monotonic() - self.pending[-1] > 1:
            self.pending = (rgb_msg, depth_msg, info, time.monotonic())

    def _fuse_pending(self):
        if self.suspended:return
        if self.geometry_future is not None and not self.geometry_future.done():
            return
        if self.pending is None:
            return
        if time.monotonic() - self.last_fuse < .5:
            return
        rgb_msg, depth_msg, info, received = self.pending
        try:
            source = depth_msg.header.frame_id
            transform = self.tf.lookup_transform(self.fixed_frame, source,
                                                 Time.from_msg(depth_msg.header.stamp),
                                                 timeout=Duration(seconds=0))
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, "rgb8").copy()
            depth = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough").astype(float)
            if depth_msg.encoding == "16UC1":
                depth *= .001
            elif depth_msg.encoding != "32FC1":
                raise ValueError(f"Profundidade não suportada: {depth_msg.encoding}")
            k = np.array(info.k).reshape(3, 3)
            if (info.width, info.height) != (rgb.shape[1], rgb.shape[0]):
                raise ValueError("CameraInfo não corresponde à resolução RGB")
            optical_to_fixed = transform_matrix(transform)
            if "optical" not in source:
                # Gazebo declara camera_link no frame de corpo REP-103, X à frente.
                optical_to_body = np.eye(4)
                optical_to_body[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
                optical_to_fixed = optical_to_fixed @ optical_to_body
            stamp = depth_msg.header.stamp.sec + depth_msg.header.stamp.nanosec * 1e-9
            self.geometry_future = self.geometry_worker.submit(
                self._fuse_geometry, rgb, depth, k, optical_to_fixed, stamp, self.map)
            self.last_fuse = time.monotonic()
            self.pending = None
            with self.lock:
                self.packet = (rgb, depth, k, optical_to_fixed, stamp, time.monotonic())
                self.status.update(sensor="ready", sensor_detail="RGB-D sincronizado com TF", sensor_error=None)
                if self.status.get('detail_source') == 'sensor':
                    self.status.update(detail='RGB-D sincronizado com TF', detail_source=None)
        except Exception as exc:
            expired = time.monotonic() - received > 1
            if expired:
                self.pending = None
            with self.lock:
                self.status.update(sensor="unavailable" if expired else "waiting_tf",
                    sensor_error=str(exc)[:240], detail_source='sensor',
                    detail='Transformação da captura indisponível; tentando o próximo frame' if expired
                           else 'Aguardando transformação no instante da captura')

    def _fuse_geometry(self, rgb, depth, k, transform, stamp, target_map):
        try:
            target_map.fuse(rgb, depth, k, transform, self.fixed_frame, stamp)
        except Exception as exc:
            with self.lock:
                self.status.update(sensor="unavailable", detail=str(exc)[:240])

    def export_ply(self):
        with self.lock:
            points=self.optimized_cloud
        if points is None:
            return self.map.ply()
        rows=["ply","format ascii 1.0","comment frame "+self.fixed_frame,
              "comment source RTAB-Map optimized cloud, sampled",f"element vertex {len(points)}",
              "property float x","property float y","property float z",
              "property uchar red","property uchar green","property uchar blue","end_header"]
        rows += [f"{p[0]} {p[1]} {p[2]} {int(p[3]*255)} {int(p[4]*255)} {int(p[5]*255)}" for p in points]
        return "\n".join(rows)+"\n"

    def export_keyframe(self):
        with self.lock:
            packet=self.packet
        if packet is None or time.monotonic()-packet[-1]>2:
            raise ValueError('Aguardando um pacote RGB-D recente')
        rgb,depth,k,transform,stamp,_=packet
        stream=io.BytesIO()
        np.savez_compressed(stream,rgb=rgb,depth_m=depth.astype(np.float32),
                            intrinsics=k,optical_to_fixed=transform,
                            stamp_s=np.array(stamp),frame_id=np.array(self.fixed_frame))
        return stream.getvalue()

    def snapshot(self, limit=12000):
        result = self.map.snapshot(limit)
        with self.lock:
            status = dict(self.status)
            observation = self.visual_observation
            age = time.monotonic() - self.packet[-1] if self.packet else None
        if age is not None and age > 2:
            status.update(sensor="stale", detail="Fluxo RGB-D sem atualização recente")
        result["status"] = status
        result["sensor_age_s"] = round(age, 2) if age is not None else None
        result["visual_observation"] = observation
        result["semantic_memory"] = self.memory.snapshot()
        result['persistence']=dict(self.persistence_status)
        with self.lock:
            result["geometry_source"]="rtabmap" if self.optimized_cloud else "rgbd_odometry"
            if self.optimized_cloud:
                result["points"]=self.optimized_cloud[:limit]
                result["version"]+=int(self.cloud_received*1000)
                result["optimized_cloud_age_s"]=round(time.monotonic()-self.cloud_received,2)
        return result

    def observe(self, model):
        if os.getenv('NARA_AI_ENABLED','0') != '1':
            return {'accepted':False,'detail':'Percepção cognitiva desativada nesta fase'}
        with self.lock:
            if self.suspended or getattr(self.node, 'reset_in_progress', False):
                return {'accepted':False,'reason':'Reset em andamento; aguardando a nova sessão'}
            if self.future and not self.future.done():
                return {"accepted": False, "reason": "Análise VLM já em andamento"}
            if self.packet is None or time.monotonic() - self.packet[-1] > 2:
                return {"accepted": False, "reason": "RGB-D/TF indisponível; ative o modo RGB-D na simulação"}
            packet = self.packet
            try:
                tf=self.tf.lookup_transform(self.fixed_frame,
                    f'noblenara/{self.node.robot_codename}/robot_footprint',
                    Time(nanoseconds=int(packet[4]*1e9)))
                matrix=transform_matrix(tf)
                capture={'x':float(matrix[0,3]),'y':float(matrix[1,3]),
                         'yaw':float(np.arctan2(matrix[1,0],matrix[0,0])),
                         'frame_id':self.fixed_frame,'stamp_s':packet[4]}
            except Exception:
                return {'accepted':False,'reason':'Pose da captura ainda indisponível; aguardando TF'}
            if self.slam_poses:
                identifier,pose=min(self.slam_poses.items(),key=lambda pair:np.hypot(pair[1]['x']-capture['x'],pair[1]['y']-capture['y']))
                if np.hypot(pose['x']-capture['x'],pose['y']-capture['y'])<1.:
                    capture['slam_anchor']={'id':identifier,'pose':dict(pose),
                                            'capture_pose':{key:capture[key] for key in ('x','y','yaw')}}
            capture['region_id']=self.memory.reserve(capture,self._associate)
            self.status.update(job="running", model=model, detail="Analisando um frame RGB-D",detail_source='inference')
            self.future = self.worker.submit(self._infer, packet, model, capture,
                                            self.generation, self.map, self.memory)
        return {"accepted": True, "model": model}

    def _build_perception_graph(self):
        graph=TracedStateGraph(dict,'perception')
        for name,fn in [('CaptureContext',self._perception_context),('ObjectDetector',self._perception_detect),('VLMExtract',self._perception_extract),
                        ('GroundAndStore',self._perception_store),('EvidenceGate',self._perception_evidence),
                        ('SynthesizePlace',self._perception_summary),('PersistObservation',self._perception_finish)]:
            graph.add_node(name,fn)
        graph.set_entry_point('CaptureContext')
        graph.add_edge('CaptureContext','ObjectDetector');graph.add_edge('ObjectDetector','VLMExtract');graph.add_edge('VLMExtract','GroundAndStore')
        graph.add_edge('GroundAndStore','EvidenceGate')
        graph.add_conditional_edges('EvidenceGate',lambda state:'summarize' if state.get('summary_request') else 'persist',
                                   {'summarize':'SynthesizePlace','persist':'PersistObservation'})
        graph.add_edge('SynthesizePlace','PersistObservation');graph.add_edge('PersistObservation',END)
        return graph.compile()

    def _check_generation(self,state):
        with self.lock:
            if state['generation']!=self.generation or self.suspended:raise RuntimeError('Captura invalidada pelo reset')

    def _perception_context(self,state):
        self._check_generation(state)
        state['region_id']=state['memory'].reserve(state['capture'],self._associate)
        state['capture_stamp_s']=state['packet'][4]
        rgb=state['packet'][0]
        ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(cv2.resize(rgb,(480,360)),cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('Falha ao arquivar a captura')
        state['encoded']=encoded
        frame=state['memory'].add(state['capture'],{'room_type':'desconhecido',
            'description':'Captura registrada; análise pendente.','analysis_status':'pending'},[],
            base64.b64encode(encoded).decode(),state['model'],state['packet'][4],self._associate,state['region_id'])
        state['frame']=frame;state['keyframe_id']=frame['id']
        with self.lock:self.status['last_archived_keyframe']=frame['id']
        return state

    def _perception_detect(self,state):
        self._check_generation(state)
        state['detector_proposals']=self.object_detector.detect(state['packet'][0])
        with self.lock:self.status['object_detector']=dict(self.object_detector.status)
        return state

    def _perception_extract(self,state):
        """VLM outages cannot discard images or detector evidence."""
        try:
            if time.monotonic()<self.vlm_retry_after:raise ConnectionError('VLM indisponível; nova tentativa após intervalo de 15 s')
            self._extract_vlm(state)
            self.vlm_retry_after=0.;state['analysis_status']='done'
            with self.lock:self.status['vlm']={'state':'ready','error':None}
        except Exception as exc:
            self._check_generation(state)
            self.vlm_retry_after=time.monotonic()+15 if not isinstance(exc,ConnectionError) else self.vlm_retry_after
            detail=f'{type(exc).__name__}: {str(exc)[:160]}'
            labels=[p['label'] for p in state.get('detector_proposals',[])]
            state.update(observations=Observations(room_type='desconhecido',description=
                'VLM indisponível. '+('Detector sugere: '+', '.join(labels) if labels else 'Nenhum objeto sustentado pelo detector nesta vista.'),
                objects=[],doors=[]),proposals=[],door_proposals=[],output={},analysis_status='detector_only')
            with self.lock:self.status['vlm']={'state':'unavailable','error':detail}
        # Visual language proposals stay as context; only detector boxes create
        # new object pins. RGB-D still has to localize each accepted box.
        state['vlm_proposals']=state.get('proposals',[])
        state['proposals']=state.get('detector_proposals',[])
        state['object_proposal_count']=len(state['proposals'])
        return state

    def _extract_vlm(self,state):
        self._check_generation(state)
        rgb,depth,k,transform,stamp,_=state['packet'];model=state['model']
        qwen=model.startswith('qwen3');unit='coordinates 0..1000' if qwen else 'normalized to 0..1'
        # Redução só do frame de inferência; bbox normalizada preserva calibração original.
        scaled = cv2.resize(rgb, (480, 360))
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(scaled, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("Falha na codificação da imagem")
        schema=Observations.model_json_schema()
        if 'doors' not in schema['required']:schema['required'].append('doors')
        if qwen:
            schema["$defs"]["Proposal"]["properties"]["bbox"]["items"]={"type":"integer","minimum":0,"maximum":1000}
            schema['$defs']['DoorProposal']['properties']['bbox']['items']={'type':'integer','minimum':0,'maximum':1000}
        payload = {"model": model, "stream": False,
                   "format": schema, "keep_alive": "5m", "think": False,
                   "options": {"temperature": 0, "num_predict": 1024, "num_ctx":4096},
                   "messages": [{"role": "user", "images": [base64.b64encode(encoded).decode()],
                                 "content": "Describe only this image. Classify room_type using the schema enum; choose desconhecido when ambiguous. "
                                            "Write description in Portuguese, explaining visible evidence for that hypothesis. "
                                            "Identify at most 6 concrete visible objects, prioritize mesas, cadeiras, computadores, paineis and portas. "
                                            "Avoid floor/ceiling/wall boxes and duplicate instances. "
                                            "IMPORTANT: separately list EVERY visible architectural door or doorway/opening in doors, with its bounding box and state open/closed/unknown. "
                                            "Include open passages without a door leaf. Do not mistake panels, furniture or windows for doors. Box edges should follow the two jambs. "
                                            "Use state open when you can see through the architectural opening; use unknown when its state is occluded or ambiguous. "
                                            "Return objects with label in Portuguese and bbox [left,top,right,bottom] " +
                                            unit+". Do not infer metric distance or accessibility. "
                                            "Return an empty objects list when unsure. JSON schema: " +
                                            json.dumps(schema)}]}
        url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        response = requests.post(f"{url}/api/chat", json=payload, timeout=(3, 20))
        response.raise_for_status()
        output = response.json()
        observations = Observations.model_validate_json(output["message"]["content"])
        proposals=[o.model_dump() for o in observations.objects]
        door_proposals=[o.model_dump() for o in observations.doors]
        if qwen:
            for proposal in proposals:
                proposal["bbox"]=[v/1000 for v in proposal["bbox"]]
            for proposal in door_proposals:proposal['bbox']=[v/1000 for v in proposal['bbox']]
        # Architectural labels are evidence, not generic object pins. Door identity
        # requires measured jambs and temporal confirmation in the fast CV worker.
        proposals=[p for p in proposals if p['label'].strip().casefold() not in
                   {'porta','portas','door','doorway','janela','parede','chão','piso','teto'}]
        state.update(observations=observations,proposals=proposals,door_proposals=door_proposals,
                     encoded=encoded,output=output,object_proposal_count=len(proposals))
        return state

    def _perception_store(self,state):
        self._check_generation(state)
        rgb,depth,k,transform,stamp,_=state['packet']
        model=state['model'];capture=state['capture'];memory=state['memory'];target_map=state['target_map']
        observations=state['observations'];proposals=state['proposals'];door_proposals=state['door_proposals'];encoded=state['encoded']
        objects = target_map.add_proposals(proposals,
                                        depth, k, transform, model, self.fixed_frame, stamp)
        image_b64=base64.b64encode(encoded).decode()
        frame=memory.complete_frame(state['keyframe_id'],{'room_type':observations.room_type,
                'description':observations.description,'visible_labels':[p['label'] for p in proposals],
                'proposals':proposals,'analysis_status':state.get('analysis_status','done'),
                'detector_evidence':[{'label':p['label'],'score':p['score'],'source':p['source']} for p in proposals]},objects,model)
        measured=[]  # Doors are registered by the independent CV + RGB-D worker.
        with memory.lock:
            saved=next(f for f in memory.keyframes if f['id']==frame['id'])
            saved['door_proposals']=door_proposals;saved['doors_measured']=len(measured)
            memory.persist()
        with target_map.lock:
            for obj in target_map.objects:
                if obj['id'] in frame['object_ids']:
                    obj['evidence_keyframe_id']=frame['id']
                    # Visible objects may be beyond a doorway, in another room.
                    if 'region_id' not in obj:obj['region_id']=frame['region_id']
                    if capture.get('slam_anchor') and 'slam_anchor' not in obj:
                        obj['slam_anchor']=capture['slam_anchor'];obj['anchor_position']={key:obj[key] for key in ('x','y')}
                    if frame['independent_view']:
                        evidence=obj.setdefault('independent_evidence_ids',[])
                        evidence.append(frame['id']);obj['independent_evidence_ids']=evidence[-20:]
                        if len(evidence)>=3 and obj['semantic_status'] in {'vlm_proposal','detector_proposal'}:obj['semantic_status']='multi_view_supported'
        state.update(frame=frame,objects=objects,image_b64=image_b64,region_id=frame['region_id'],keyframe_id=frame['id'])
        return state

    def _perception_evidence(self,state):
        self._check_generation(state)
        request=state['memory'].summary_input(state['frame']['region_id'])
        state.update(summary_request=request,evidence_sufficient=bool(request))
        return state

    def _perception_summary(self,state):
        self._check_generation(state)
        request=state['summary_request']
        with state['memory'].lock:
            region=next(r for r in state['memory'].regions if r['id']==request['id'])
            enough_new=request['views']-region.get('summary_views',0)>=3
        scheduled=enough_new and self._schedule_summary(request,state['memory'],state['generation'])
        state['summary_scheduled']=bool(scheduled)
        return state

    def _schedule_summary(self,request,memory,generation):
        if os.getenv('NARA_AI_ENABLED','0') != '1':return False
        with self.lock:
            if generation!=self.generation or self.suspended or time.monotonic()<self.vlm_retry_after:return False
            if self.summary_future is not None and not self.summary_future.done():return False
            self.summary_future=self.summary_worker.submit(self._summarize,request,memory,generation)
            return True

    def _perception_finish(self,state):
        self._check_generation(state)
        self.save(state['generation'],state['target_map'],state['memory'])
        with self.lock:
            self._check_generation(state)
            self.visual_observation={'stamp_s':state['packet'][4],'model':state['model'],
                'description':state['observations'].description,'received_monotonic':time.monotonic(),
                'image':state['image_b64'],'proposals':state['proposals'],'keyframe_id':state['frame']['id'],
                'located_ids':[o['id'] for o in state['objects']],
                'note':'Identidade do lugar por travessia; classificação visual é uma hipótese.'}
            self.status.update(job='done',latency_s=round(time.monotonic()-state['started'],3),
                               objects_added=len(state['objects']),detail=f"Captura salva; {len(state['objects'])} detecções localizadas em 3D"+
                               ('; VLM indisponível' if state.get('analysis_status')=='detector_only' else ''))
        return state

    def _infer(self,packet,model,capture,generation,target_map,memory):
        started=time.monotonic()
        try:
            self.perception_graph.invoke(dict(packet=packet,model=model,capture=capture,generation=generation,
                                             target_map=target_map,memory=memory,started=started))
        except Exception as exc:
            with self.lock:
                if generation==self.generation:
                    self.status.update(job='failed',latency_s=round(time.monotonic()-started,3),detail=f'Análise falhou: {str(exc)[:180]}')

    def _schedule_doors(self):
        if self.suspended or (self.door_future and not self.door_future.done()):return
        with self.lock:
            packet=self.packet
            if packet is None or packet[4]<=self.last_door_stamp or time.monotonic()-packet[-1]>2:return
            try:
                tf=self.tf.lookup_transform(self.fixed_frame,f'noblenara/{self.node.robot_codename}/robot_footprint',
                                            Time(nanoseconds=int(packet[4]*1e9)))
                matrix=transform_matrix(tf)
                capture={'x':float(matrix[0,3]),'y':float(matrix[1,3]),'yaw':float(np.arctan2(matrix[1,0],matrix[0,0])),
                         'frame_id':self.fixed_frame,'stamp_s':packet[4]}
                if self.slam_poses:
                    identifier,pose=min(self.slam_poses.items(),key=lambda pair:np.hypot(pair[1]['x']-capture['x'],pair[1]['y']-capture['y']))
                    if np.hypot(pose['x']-capture['x'],pose['y']-capture['y'])<1:
                        capture['slam_anchor']={'id':identifier,'pose':dict(pose),'capture_pose':{k:capture[k] for k in ('x','y','yaw')}}
            except Exception:return
            self.last_door_stamp=packet[4]
            self.door_future=self.door_worker.submit(self._detect_doors,packet,capture,self.memory,self.generation)

    def _detect_doors(self,packet,capture,memory,generation):
        started=time.monotonic()
        doors=detect_doors(*packet[:4])
        with self.lock:
            if generation!=self.generation:return
            if doors:memory.register_doors(doors,capture,f"cv-{packet[4]:.3f}")
            self.status['door_detector']={'profile':'museum_bluegrey_frames_v1','latency_ms':round((time.monotonic()-started)*1000,2),
                                         'proposals':len(doors),'stamp_s':packet[4]}

    def begin_reset(self):
        with self.lock:
            # Persist identity first; permission failure must not clear half a map.
            self.store.new_session()
            self.suspended=True;self.generation+=1
            self.map=RGBDMap(voxel_m=.07,stride=4,max_voxels=100000)
            self.memory=VisitMemory(self.store.session_dir/'observations.json',self.store.manifest['map_id'])
            self.persistence_status={'loaded':False,'saved_at':None,'map_id':self.store.manifest['map_id']}
            self.persistence_status['localization']='current_session'
            self.slam_reference_ids=set()
            self.packet=None;self.pending=None;self.pending_cloud=None
            self.optimized_cloud=None;self.cloud_received=0
            self.visual_observation=None
            self.status={'sensor':'waiting','job':'idle','model':None,'latency_s':None,
                         'detail':'Novo mapa: aguardando RGB-D'}
            self.tf.clear()

    def end_reset(self):
        with self.lock:
            if self.suspended:
                self.reset_after_ns=self.node.get_clock().now().nanoseconds
                self.pending=None;self.pending_cloud=None
            self.suspended=False

    def close(self):
        self.save()
        self.summary_worker.shutdown(wait=False,cancel_futures=True)
        self.door_worker.shutdown(wait=False,cancel_futures=True)
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.geometry_worker.shutdown(wait=False, cancel_futures=True)
