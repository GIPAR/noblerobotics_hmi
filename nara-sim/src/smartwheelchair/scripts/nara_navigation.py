"""Gateway assíncrono Nav2: autorização por época, mapa observado e cancelamento."""
import math
import threading
import time
import io
import json
import zipfile
import cv2
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import Twist
from action_msgs.msg import GoalStatus
from lifecycle_msgs.srv import GetState


ACTIVE = {'sending', 'navigating', 'canceling'}


def footprint_is_free(grid, origin, resolution, x, y, yaw, padding=.05):
    """Rejeita área desconhecida, bordas e células sob a projeção da cadeira."""
    # Caixa conservadora: inclui os cantos e margem. Não substitui o costmap Nav2.
    from nara_safety import FOOTPRINT
    xmin,xmax,ymin,ymax=FOOTPRINT
    local_x = np.arange(xmin-padding,xmax+padding, resolution / 2)
    local_y = np.arange(ymin-padding,ymax+padding, resolution / 2)
    xx, yy = np.meshgrid(local_x, local_y)
    c, s = math.cos(yaw), math.sin(yaw)
    gx = np.floor((x + c*xx-s*yy-origin[0])/resolution).astype(int)
    gy = np.floor((y + s*xx+c*yy-origin[1])/resolution).astype(int)
    if gx.min()<0 or gy.min()<0 or gx.max()>=grid.shape[1] or gy.max()>=grid.shape[0]:
        return False
    return bool(np.all((grid[gy,gx]>=0)&(grid[gy,gx]<25)))


class NavigationService:
    def __init__(self, node):
        self.node=node
        self.lock=threading.RLock()
        self.ns=f'/noblenara/{node.robot_codename}'
        self.frame=self.ns.strip('/')+'/map'
        self.client=ActionClient(node,NavigateToPose,self.ns+'/navigate_to_pose')
        self.lifecycle=node.create_client(GetState,self.ns+'/bt_navigator/get_state')
        self.navigator_active=False;self.lifecycle_future=None;self.lifecycle_started=0.0
        node.create_timer(1.0,self._check_lifecycle)
        self.status='idle'; self.detail='Aguardando SLAM e Nav2'
        self.goal=None; self.handle=None; self.token=0; self.feedback={}; self.plan=[]
        self.grid=None; self.meta=None; self.png=b''; self.version=0; self.map_time=0.0
        self.safe_command=Twist(); self.safe_time=0.0
        self.sent_time=0.0
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(OccupancyGrid,self.ns+'/map',self._map,qos)
        node.create_subscription(Path,self.ns+'/plan',self._path,10)
        node.create_subscription(Twist,self.ns+'/cmd_vel/safe',self._velocity,10)

    @property
    def active(self):
        with self.lock: return self.status in ACTIVE

    def _check_lifecycle(self):
        if self.lifecycle_future is not None and not self.lifecycle_future.done():
            if time.monotonic()-self.lifecycle_started<2:return
            self.lifecycle_future.cancel()
            self.navigator_active=False
        if not self.lifecycle.service_is_ready():
            self.navigator_active=False;return
        self.lifecycle_future=self.lifecycle.call_async(GetState.Request())
        self.lifecycle_started=time.monotonic()
        self.lifecycle_future.add_done_callback(self._lifecycle_result)

    def _lifecycle_result(self,future):
        if future is not self.lifecycle_future:return
        try:self.navigator_active=future.result().current_state.id==3
        except Exception:self.navigator_active=False

    def _map(self,msg):
        if getattr(getattr(self.node,'mapping',None),'suspended',False):return
        if msg.header.frame_id.lstrip('/')!=self.frame: return
        q=msg.info.origin.orientation
        if abs(q.z)>1e-5: return  # SLAM Toolbox produz grade alinhada; não interpretar grade rotacionada.
        grid=np.asarray(msg.data,dtype=np.int16).reshape(msg.info.height,msg.info.width)
        rgba=np.zeros((*grid.shape,4),dtype=np.uint8)
        rgba[grid==0]=[78,63,37,110]  # BGRA: livre em azul discreto
        rgba[grid>0]=[130,176,202,230]
        ok,png=cv2.imencode('.png',np.flipud(rgba))
        with self.lock:
            self.grid=grid; self.map_time=time.monotonic(); self.version+=1
            self.meta={'frame_id':self.frame,'width':msg.info.width,'height':msg.info.height,
                       'resolution':msg.info.resolution,'origin':[msg.info.origin.position.x,msg.info.origin.position.y],
                       'version':self.version,'known_cells':int(np.count_nonzero(grid>=0))}
            if ok:self.png=png.tobytes()

    def _path(self,msg):
        if msg.header.frame_id.lstrip('/')!=self.frame:return
        with self.lock:self.plan=[[p.pose.position.x,p.pose.position.y] for p in msg.poses[::max(1,len(msg.poses)//300)]]

    def _velocity(self,msg):
        with self.lock:
            self.safe_command=msg; self.safe_time=time.monotonic()

    def command(self):
        with self.lock:
            if self.status=='navigating' and time.monotonic()-self.safe_time<.25:
                linear,angular=self.safe_command.linear.x,self.safe_command.angular.z
                if math.isfinite(linear) and math.isfinite(angular):
                    command=Twist()
                    command.linear.x=max(-.15,min(.25,linear))
                    command.angular.z=max(-.4,min(.4,angular))
                    return command
            return Twist()

    def check_timeout(self):
        with self.lock:
            if self.status=='sending' and time.monotonic()-self.sent_time>5.0:
                self.status='failed';self.detail='Nav2 não confirmou a meta em 5 s'
                self.safe_time=0.0

    def send(self,x,y,yaw):
        if not all(math.isfinite(v) for v in (x,y,yaw)):return False,'Meta inválida'
        # Ordem única de locks: node -> navigation em todas as operações compostas.
        with self.node.lock, self.lock:
            if getattr(self.node, 'reset_in_progress', False):return False,'Reset em andamento'
            if getattr(self.node,'map_backup_in_progress',False):return False,'Aguarde o backup SLAM'
            if self.node.stop_requested:return False,'Parada ativa; libere o controle'
            if self.active:return False,'Já existe uma missão ativa'
            if time.monotonic()-self.node.last_scan_time>.5:return False,'LiDAR sem dados recentes'
            if not self.client.server_is_ready() or not self.navigator_active:return False,'Nav2 ainda não está ativo'
            # RTAB-Map republishes only when geometry changes; a stationary map
            # remains valid. Sensor freshness and controller TF are checked online.
            if self.grid is None:return False,'Mapa SLAM indisponível'
            try:
                tf=self.node.mapping.tf.lookup_transform(self.frame,
                    self.ns.lstrip('/')+'/robot_footprint',rclpy.time.Time())
                stamp=rclpy.time.Time.from_msg(tf.header.stamp)
                if (self.node.get_clock().now()-stamp).nanoseconds>1_000_000_000:
                    return False,'Localização map→robot_footprint desatualizada'
            except Exception:
                return False,'Localização no mapa ainda indisponível'
            if not footprint_is_free(self.grid,self.meta['origin'],self.meta['resolution'],x,y,yaw):
                return False,'A projeção da cadeira não cabe em área livre já observada'
            self.token+=1; token=self.token; epoch=self.node.motion_epoch
            self.status='sending'; self.detail='Enviando meta ao Nav2'; self.feedback={}; self.plan=[]
            self.sent_time=time.monotonic()
            self.goal={'x':x,'y':y,'yaw':yaw,'frame_id':self.frame}
            self.safe_time=0.0
            goal=NavigateToPose.Goal();goal.pose.header.frame_id=self.frame
            goal.pose.header.stamp=self.node.get_clock().now().to_msg()
            goal.pose.pose.position.x=x;goal.pose.pose.position.y=y
            goal.pose.pose.orientation.z=math.sin(yaw/2);goal.pose.pose.orientation.w=math.cos(yaw/2)
            try:
                future=self.client.send_goal_async(goal,feedback_callback=lambda f:self._feedback(f,token))
                future.add_done_callback(lambda f:self._accepted(f,token,epoch))
            except Exception as exc:
                self.status='failed';self.detail=str(exc);return False,self.detail
            return True,'Meta solicitada; aguarde a aceitação do Nav2'

    def _accepted(self,future,token,epoch):
        try: handle=future.result()
        except Exception as exc:
            with self.lock:
                if token==self.token:self.status='failed';self.detail=str(exc)
            return
        with self.node.lock, self.lock:
            stale=(token!=self.token or epoch!=self.node.motion_epoch or self.node.stop_requested or self.status!='sending')
            if not handle.accepted:
                if token==self.token:self.status='rejected';self.detail='Nav2 rejeitou a meta'
                return
            if stale:
                handle.cancel_goal_async()
                if token==self.token:self.status='canceled';self.detail='Meta aceita após parada; cancelada sem liberar motores'
            else:
                self.handle=handle;self.status='navigating';self.detail='Navegando com Nav2'
            handle.get_result_async().add_done_callback(lambda f:self._result(f,token))

    def _feedback(self,msg,token):
        with self.lock:
            if token==self.token:
                self.feedback={'distance_remaining':round(msg.feedback.distance_remaining,3),
                               'recoveries':msg.feedback.number_of_recoveries}

    def _result(self,future,token):
        try: result=future.result();code=result.status
        except Exception as exc:code=GoalStatus.STATUS_ABORTED
        with self.lock:
            if token!=self.token:return
            self.status={GoalStatus.STATUS_SUCCEEDED:'succeeded',GoalStatus.STATUS_CANCELED:'canceled'}.get(code,'failed')
            self.detail={'succeeded':'Destino alcançado','canceled':'Missão cancelada'}.get(self.status,'Nav2 encerrou com falha')
            self.handle=None;self.safe_time=0.0

    def cancel(self):
        with self.lock:
            self.safe_time=0.0
            if self.status not in ACTIVE:return
            self.status='canceling';self.detail='Motores bloqueados; cancelando missão'
            if self.handle is not None:self.handle.cancel_goal_async()
            # Um envio pendente é tratado em _accepted; nunca há espera bloqueante.

    def snapshot(self):
        stopped=self.node.stop_requested
        transform=None
        try:
            tf=self.node.mapping.tf.lookup_transform(f'noblenara/{self.node.robot_codename}/odom',self.frame,rclpy.time.Time())
            q=tf.transform.rotation;t=tf.transform.translation
            transform={'x':t.x,'y':t.y,'yaw':math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))}
        except Exception:pass
        with self.lock:
            detail = self.detail
            ready=self.client.server_is_ready() and self.navigator_active
            if self.status == 'idle' and self.grid is not None and ready:
                detail = 'Mapa recebido; escolha um destino em área livre'
            if stopped:
                detail += ' · Parada ativa: use Liberar controle'
            return {'status':self.status,'detail':detail,'active':self.status in ACTIVE,
                    'stop_latched':stopped,
                    'server_ready':ready,'goal':self.goal,'feedback':dict(self.feedback),
                    'grid':self.meta,'plan':list(self.plan),'map_to_odom':transform}

    def clear_session(self):
        with self.lock:
            self.token += 1
            self.status='idle';self.detail='Novo mapa: aguardando SLAM'
            self.grid=None;self.meta=None;self.png=b'';self.version+=1
            self.goal=None;self.feedback={};self.plan=[];self.handle=None
            self.safe_command=Twist();self.safe_time=0

    def export_map(self):
        """Mapa ROS reutilizável; preserva livre/ocupado/desconhecido sem inventar área."""
        with self.lock:
            if self.grid is None:raise ValueError('Aguardando mapa SLAM')
            grid=self.grid.copy();meta=dict(self.meta)
        pixels=np.full(grid.shape,205,dtype=np.uint8)
        pixels[(grid>=0)&(grid<25)]=254;pixels[grid>=65]=0
        pgm=f'P5\n{grid.shape[1]} {grid.shape[0]}\n255\n'.encode()+np.flipud(pixels).tobytes()
        yaml=(f'image: map.pgm\nmode: trinary\nresolution: {meta["resolution"]}\n'
              f'origin: [{meta["origin"][0]}, {meta["origin"][1]}, 0.0]\n'
              'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('map.pgm',pgm);archive.writestr('map.yaml',yaml)
            archive.writestr('metadata.json',json.dumps(dict(meta,source='ros_slam_occupancy_grid',partial=True),indent=2))
        return stream.getvalue()
