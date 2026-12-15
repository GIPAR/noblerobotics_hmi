"""Exploração contínua por fronteiras observadas; VLM não participa do controle."""
import math
import os
import threading
import time
from collections import deque

import cv2
import numpy as np
from nara_navigation import footprint_is_free

LATCHED_STOP_STATUSES = frozenset({
    'estop',
    'estop_handshake_required',
    'gateway_watchdog_latched',
    'rogue_cmd_vel_publisher',
})
EXPLORATION_SHADOW_BLOCKED = (
    '[MODO SOMBRA] Exploração indisponível: cadeira em modo somente leitura; '
    'nenhuma meta é enviada'
)


def _node_profile(node):
    profile = getattr(node, 'runtime_profile', None)
    if profile is None or not isinstance(getattr(profile, 'mode', None), str):
        return None
    return profile


def _shadow_mode(node) -> bool:
    profile = _node_profile(node)
    if profile is not None:
        return getattr(profile, 'shadow_mode', False) is True
    return os.getenv('NARA_SHADOW_MODE', '').strip().lower() in {'1', 'true', 'yes', 'on'}


def _may_publish_cmd(node) -> bool:
    if _shadow_mode(node):
        return False
    profile = _node_profile(node)
    if profile is None:
        return True
    raw = getattr(profile, 'may_publish_cmd_vel', None)
    if isinstance(raw, bool):
        return raw
    return getattr(profile, 'actuation_owner', None) == 'safety_bridge'


def _bridge_required(node) -> bool:
    """SafetyNavigationBridge ack/heartbeat applies only when it owns actuation."""
    return _may_publish_cmd(node)


def _single_lidar(node) -> bool:
    profile = _node_profile(node)
    if profile is not None:
        return getattr(profile, 'single_lidar_360', False) is True
    return getattr(node, 'single_lidar_360', False) is True


def _required_scan_sides(node) -> tuple[str, ...]:
    return ('front',) if _single_lidar(node) else ('front', 'rear')


def _base_frame(node) -> str:
    nav = getattr(node, 'navigation', None)
    base_frame_fn = getattr(nav, '_base_frame', None)
    if callable(base_frame_fn):
        frame = base_frame_fn()
        if isinstance(frame, str) and frame:
            return frame
    nav_base = getattr(nav, 'base_frame', None)
    if isinstance(nav_base, str) and nav_base:
        return nav_base.lstrip('/')
    profile = _node_profile(node)
    p_base = getattr(profile, 'base_frame', None) if profile is not None else None
    if isinstance(p_base, str) and p_base:
        return p_base.lstrip('/')
    return f'noblenara/{node.robot_codename}/robot_footprint'


def clear_segment(grid, origin, resolution, a, b):
    """Associação espacial conservadora: não atravessar parede nem desconhecido."""
    count=max(2,int(math.dist(a,b)/(resolution*.5))+1)
    points=np.linspace(a,b,count)
    cells=np.floor((points-np.asarray(origin))/resolution).astype(int)
    x,y=cells[:,0],cells[:,1]
    if x.min()<0 or y.min()<0 or x.max()>=grid.shape[1] or y.max()>=grid.shape[0]:return False
    return bool(np.all((grid[y,x]>=0)&(grid[y,x]<25)))


def choose_viewpoint(grid, meta, pose, visited=(), failed=(), room_mask=None,*,view_coverage=None,view_model=None):
    """Fronteiras + conectividade; fallback é patrulha de pontos já conhecidos.

    A erosão e BFS são filtros de candidatos; Nav2 verifica/planeja a trajetória
    real com o footprint. Nunca usa a geometria de referência do Gazebo.
    """
    resolution=meta['resolution'];origin=meta['origin'];x,y,heading=pose
    # Sensores no corpo deixam uma sombra desconhecida sob a própria cadeira.
    # Limpar apenas UNKNOWN na projeção atual, como footprint clearing do Nav2.
    # Nunca apagar ocupação medida nem preencher o caminho desconhecido à frente.
    grid=grid.copy()
    yy,xx=np.mgrid[0:grid.shape[0],0:grid.shape[1]]
    dx=origin[0]+(xx+.5)*resolution-x;dy=origin[1]+(yy+.5)*resolution-y
    c,s=math.cos(heading),math.sin(heading)
    lx,ly=c*dx+s*dy,-s*dx+c*dy
    # Incluir células que intersectam a borda discretizada da projeção.
    own=(lx>=-.25-resolution)&(lx<=1.02+resolution)&(ly>=-.37-resolution)&(ly<=.47+resolution)
    grid[(grid<0)&own]=0
    free=((grid>=0)&(grid<25)).astype(np.uint8)
    if room_mask is not None:free[~room_mask]=0
    clearance=cv2.distanceTransform(free,cv2.DIST_L2,5)*resolution
    radius=max(1,math.ceil(.43/resolution))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    walk=cv2.erode(free,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    sx,sy=np.floor((np.array([x,y])-origin)/resolution).astype(int)
    if not (0<=sx<grid.shape[1] and 0<=sy<grid.shape[0]):return None,0
    seed_radius=math.ceil(1.5/resolution)
    starts=np.argwhere(walk[max(0,sy-seed_radius):sy+seed_radius+1,max(0,sx-seed_radius):sx+seed_radius+1])
    if not len(starts):return None,0
    starts+=np.array([max(0,sy-seed_radius),max(0,sx-seed_radius)])
    starts=starts[np.argsort(np.sum((starts-[sy,sx])**2,axis=1))]
    seed=None
    for cy,cx in starts[:80]:
        tx,ty=np.asarray(origin)+(np.array([cx,cy])+.5)*resolution
        if all(footprint_is_free(grid,origin,resolution,x+t*(tx-x),y+t*(ty-y),heading)
               for t in np.linspace(0,1,10)):
            seed=(cy,cx);break
    if seed is None:return None,0
    sy,sx=seed
    distances=np.full(grid.shape,-1,dtype=np.int32);distances[sy,sx]=0
    queue=deque([(sy,sx)])
    while queue:
        cy,cx=queue.popleft()
        if distances[cy,cx]*resolution>=12:continue
        for dy,dx in ((0,1),(1,0),(0,-1),(-1,0)):
            ny,nx=cy+dy,cx+dx
            if 0<=ny<grid.shape[0] and 0<=nx<grid.shape[1] and walk[ny,nx] and distances[ny,nx]<0:
                distances[ny,nx]=distances[cy,cx]+1;queue.append((ny,nx))
    unknown=(grid<0).astype(np.uint8)
    frontier=(free.astype(bool)&cv2.dilate(unknown,np.ones((3,3),np.uint8)).astype(bool)).astype(np.uint8)
    count,components,stats,centers=cv2.connectedComponentsWithStats(frontier,8)
    candidates=[];clusters=0
    frontier_radius=math.ceil(2.2/resolution)
    frontier_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*frontier_radius+1,)*2)
    heading_cache={}
    def arrival_heading(cy,cx):
        # Tangente dos últimos 0,8 m aproximados de caminho livre. Não exigir
        # um giro final para olhar uma fronteira atrás da cadeira.
        key=(int(cy),int(cx))
        if key in heading_cache:return heading_cache[key]
        py,px=cy,cx
        for _ in range(max(1,int(.8/resolution))):
            options=[(ny,nx) for ny,nx in ((py+1,px),(py-1,px),(py,px+1),(py,px-1))
                     if 0<=ny<grid.shape[0] and 0<=nx<grid.shape[1] and
                     0<=distances[ny,nx]<distances[py,px]]
            if not options:break
            py,px=min(options,key=lambda p:distances[p])
        yaw=math.atan2(cy-py,cx-px) if (py,px)!=(cy,cx) else heading
        heading_cache[key]=yaw
        return yaw
    for label in range(1,count):
        if stats[label,cv2.CC_STAT_AREA]<max(4,int(.25/resolution)):continue
        clusters+=1
        # Dilate only the component's bounding box plus the kernel radius.
        # The full-map dilation has exactly the same support in this ROI;
        # repeating it over hundreds of distant frontiers wasted most CPU time.
        left,top,width,height,area=stats[label]
        x0=max(0,left-frontier_radius);x1=min(grid.shape[1],left+width+frontier_radius)
        y0=max(0,top-frontier_radius);y1=min(grid.shape[0],top+height+frontier_radius)
        reachable=distances[y0:y1,x0:x1]>=0
        if not reachable.any():continue
        border=(components[y0:y1,x0:x1]==label).astype(np.uint8)
        nearby=cv2.dilate(border,frontier_kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        cells=np.argwhere(nearby&reachable)
        cells+=np.array([y0,x0])
        if not len(cells):continue
        cells=cells[::max(1,len(cells)//60)]
        for cy,cx in cells:
            gx,gy=np.asarray(origin)+(np.array([cx,cy])+.5)*resolution
            target=np.asarray(origin)+(centers[label]+.5)*resolution
            distance=math.hypot(gx-x,gy-y)
            # Clearance ranks wide viewpoints, but is not a turning-circle
            # requirement. At a narrow passage validate the directional body
            # at its arrival heading; Nav2 checks the actual feasible path.
            if distance<1.3 or distance>7:continue
            if any(math.hypot(gx-v[0],gy-v[1])<.9 for v in failed):continue
            yaw=arrival_heading(cy,cx)
            if not footprint_is_free(grid,origin,resolution,gx,gy,yaw):continue
            novelty=min((math.hypot(gx-v[0],gy-v[1]) for v in visited),default=5)
            if novelty<.8:continue
            cost=float(distances[cy,cx])*resolution
            turn=abs(math.atan2(math.sin(math.atan2(gy-y,gx-x)-heading),math.cos(math.atan2(gy-y,gx-x)-heading)))
            score=2*min(novelty,4)+.4*math.log1p(int(area))-cost-.7*math.dist((gx,gy),target)+min(float(clearance[cy,cx]),2)-1.2*turn
            candidates.append((score,{'x':float(gx),'y':float(gy),'yaw':yaw,'kind':'frontier','path_estimate_m':round(cost,2)}))
    if candidates and view_model is None:return max(candidates,key=lambda c:c[0])[1],clusters
    # When the visible frontiers are unreachable, keep surveying known safe
    # viewpoints. Prefer unvisited positions; do not endlessly repeat a failed goal.
    cells=np.argwhere((distances>=0)&(distances*resolution>=1.2)&(distances*resolution<=7))
    sample_limit=48 if view_model is not None else 160
    for cy,cx in cells[::max(1,len(cells)//sample_limit)]:
        gx,gy=np.asarray(origin)+(np.array([cx,cy])+.5)*resolution
        distance=math.hypot(gx-x,gy-y)
        if distance<1.2 or any(math.hypot(gx-v[0],gy-v[1])<1 for v in failed):continue
        yaw=arrival_heading(cy,cx)
        if not footprint_is_free(grid,origin,resolution,gx,gy,yaw):continue
        novelty=min((math.hypot(gx-v[0],gy-v[1]) for v in visited),default=5)
        gain=0.
        if view_model is not None and view_coverage is not None:
            from nara_view_coverage import best_heading
            view=best_heading(grid,meta,(float(gx),float(gy)),yaw,view_coverage,view_model,room_mask)
            if view is None or view['gain_m2']<.5:continue
            yaw=view['yaw'];gain=view['gain_m2']
        if novelty<.8 and gain<1.5:continue
        score=2*min(novelty,4)-.3*float(distances[cy,cx])*resolution+min(float(clearance[cy,cx]),2)
        candidates.append((score+1.5*gain,{'x':float(gx),'y':float(gy),'yaw':yaw,'kind':'visual_survey' if gain else 'survey',
            'predicted_new_visible_m2':round(gain,2),'path_estimate_m':round(float(distances[cy,cx])*resolution,2)}))
    if view_model is not None and view_coverage is not None:
        from nara_view_coverage import best_heading
        view=best_heading(grid,meta,(x,y),heading,view_coverage,view_model,room_mask)
        if view and view['gain_m2']>=1.5 and abs(math.atan2(math.sin(view['yaw']-heading),math.cos(view['yaw']-heading)))>.5:
            candidates.append((1.5*view['gain_m2']+.5,{'x':x,'y':y,'yaw':view['yaw'],'kind':'visual_survey',
                'predicted_new_visible_m2':round(view['gain_m2'],2),'path_estimate_m':0.}))
    return (max(candidates,key=lambda c:c[0])[1] if candidates else None),clusters


class ExplorationService:
    def __init__(self,node,model_provider):
        self.node=node;self.model_provider=model_provider
        self.lock=threading.RLock();self.cancel_event=threading.Event();self.thread=None
        self.state={'active':False,'status':'idle','detail':'Exploração ainda não iniciada',
                    'goals_sent':0,'goals_reached':0,'keyframes_requested':0,'failures':0,
                    'frontier_clusters':0,'goal':None,'distance_m':0.0,'recoveries':0}
        self.visited=[];self.failed=[]
        self.object_inspections={};self.object_inspection_wait_until=0.
        self.coverage_cells=set();self.last_cell=None;self.cell_entries=0;self.revisit_entries=0
        from nara_recovery import RecoveryService
        self.recovery=RecoveryService(node,model_provider)
        self.graph=self._build_graph()

    @staticmethod
    def _trace(node, detail=''):
        """Atualiza a página do LangGraph sem acoplar o serviço ao HTTP."""
        try:
            from nara_web_server import notify_state_transition
            notify_state_transition(node, detail)
        except Exception:
            pass

    def _build_graph(self):
        from nara_orchestration import TracedStateGraph
        from langgraph.graph import END
        graph=TracedStateGraph(dict,'exploration')
        for name,fn in [('PlacePolicy',self._place_policy),('SelectViewpoint',self._select_viewpoint),
                        ('InspectDoor',self._inspect_door),('DispatchGuard',self._dispatch_guard),('DispatchNav2',self._dispatch_nav2)]:graph.add_node(name,fn)
        graph.set_entry_point('PlacePolicy');graph.add_edge('PlacePolicy','SelectViewpoint');graph.add_edge('SelectViewpoint','InspectDoor')
        graph.add_edge('InspectDoor','DispatchGuard')
        graph.add_conditional_edges('DispatchGuard',lambda state:'send' if state['can_dispatch'] else 'end',{'send':'DispatchNav2','end':END})
        graph.add_edge('DispatchNav2',END)
        return graph.compile()

    def _place_policy(self,state):
        self._trace('PlacePolicy', 'Definindo se a área atual exige investigação adicional')
        mask,region=self.node.mapping.memory.investigation_mask(state['pose'],state['grid'],state['meta'])
        state.update(mask=mask,region_id=region,policy='inspect_more' if mask is not None and state['budget'] else 'allow_exit')
        return state

    def _select_viewpoint(self,state):
        self._trace('SelectViewpoint', 'Escolhendo uma fronteira ou ponto de inspeção seguro')
        mapping=self.node.mapping;coverage=None;model=None;frames=[]
        if getattr(mapping,'packet',None) is not None:
            from nara_view_coverage import camera_model,analyzed_coverage
            with mapping.lock:packet=mapping.packet;poses=dict(mapping.slam_poses)
            with mapping.memory.lock:frames=list(mapping.memory.keyframes)
            model=camera_model(packet,state['pose'])
            coverage=analyzed_coverage(frames,state['grid'],state['meta'],poses,state['region_id'])
        if model and getattr(mapping,'map',None) is not None and time.monotonic()>=self.object_inspection_wait_until:
            from nara_view_coverage import object_viewpoint
            objects=[o for o in mapping.map.surface_objects() if o.get('region_id')==state['region_id']]
            inspection=object_viewpoint(state['grid'],state['meta'],state['pose'],objects,frames,model,
                self.failed,self.object_inspections,state['mask'] if state['budget'] else None)
            if inspection:
                state.update(goal=inspection,clusters=0,policy='inspect_measured_object');return state
        goal,clusters=choose_viewpoint(state['grid'],state['meta'],state['pose'],self.visited,self.failed,
                                      state['mask'] if state['budget'] else None,view_coverage=coverage,view_model=model)
        if goal is None and state['mask'] is not None:
            goal,clusters=choose_viewpoint(state['grid'],state['meta'],state['pose'],self.visited,self.failed,view_coverage=coverage,view_model=model)
            state['policy']='exit_with_uncertainty'
        if goal and state['policy']=='inspect_more':goal['kind']='room_investigation'
        state.update(goal=goal,clusters=clusters);return state

    def _inspect_door(self,state):
        self._trace('InspectDoor', 'Verificando portas e a região investigada')
        from nara_place_geometry import choose_door_inspection
        memory=self.node.mapping.memory
        with memory.lock:
            labels=memory.partition
            consistent=labels is not None and labels.shape==state['grid'].shape and all(memory.partition_meta.get(k)==state['meta'].get(k) for k in ('origin','resolution','frame_id'))
        useful_room_view=state.get('goal') and (state['goal'].get('kind')=='object_inspection' or
            (state['budget'] and state['goal'].get('predicted_new_visible_m2',0)>=2.))
        if consistent and not useful_room_view and (state['mask'] is None or state['budget']):
            inspection=choose_door_inspection(state['grid'],state['meta'],state['pose'],labels,self.visited+self.failed)
            if inspection:state['goal']=inspection
        self.update(place_policy=state['policy'],place_id=state['region_id'],frontier_clusters=state['clusters'])
        return state

    def _dispatch_guard(self,state):
        self._trace('DispatchGuard', 'Revalidando sensores, parada e época da missão')
        state['can_dispatch']=bool(state['goal']) and not state['event'].is_set() and state['epoch']==self.node.motion_epoch and not self.node.stop_requested
        state.update(accepted=False,reason='Sem destino seguro ou autorização invalidada')
        return state

    def _dispatch_nav2(self,state):
        self._trace('DispatchNav2', 'Enviando a meta validada ao Nav2')
        if state['event'].is_set() or state['epoch']!=self.node.motion_epoch or self.node.stop_requested:return state
        goal=state['goal']
        # A connected 2D cell is not proof that the full chair has a feasible
        # path/orientation around furniture. Query without actuator authority.
        cost,reason=self.node.navigation.path_cost(goal['x'],goal['y'],goal['yaw'],expected_epoch=state['epoch'],timeout=2.5)
        if cost is None:
            state.update(accepted=False,reason=reason);return state
        # Recheck atomically: stopping between graph nodes must invalidate dispatch.
        with self.node.lock:
            if state['event'].is_set() or state['epoch']!=self.node.motion_epoch or self.node.stop_requested:return state
            accepted,reason=self.node.navigation.send(goal['x'],goal['y'],goal['yaw'],expected_epoch=state['epoch'])
        state.update(accepted=accepted,reason=reason);return state

    @property
    def active(self):
        with self.lock:return self.state['active']

    def snapshot(self):
        with self.lock:return {**self.state,'recovery':dict(self.recovery.last)}

    def record_pose(self,pose):
        """Remember traversed viewpoints, not just successful goal endpoints.

        This discourages repeated destinations, never forbids transit through a
        shared corridor on the way to an unobserved room.
        """
        cell=(math.floor(pose[0]/.5),math.floor(pose[1]/.5))
        if cell!=self.last_cell:
            self.cell_entries+=1;self.revisit_entries+=int(cell in self.coverage_cells)
            self.coverage_cells.add(cell);self.last_cell=cell
        if not self.visited or math.dist(pose[:2],self.visited[-1])>=.6:
            self.visited.append(tuple(pose[:2]));self.visited=self.visited[-5000:]
        self.update(unique_trajectory_cells=len(self.coverage_cells),cell_entries=self.cell_entries,
                    revisit_entries=self.revisit_entries,revisit_ratio=round(self.revisit_entries/max(1,self.cell_entries),3))

    def update(self,**values):
        with self.lock:self.state.update(values)

    def start(self,expected_epoch=None):
        if _shadow_mode(self.node):
            self.update(active=False,status='shadow_blocked',detail=EXPLORATION_SHADOW_BLOCKED,goal=None)
            return False,EXPLORATION_SHADOW_BLOCKED
        snapshot_fn = getattr(self.node.navigation, 'snapshot', None)
        nav = snapshot_fn() if callable(snapshot_fn) else None
        with self.node.lock,self.lock:
            if _shadow_mode(self.node):
                self.update(active=False,status='shadow_blocked',detail=EXPLORATION_SHADOW_BLOCKED,goal=None)
                return False,EXPLORATION_SHADOW_BLOCKED
            if getattr(self.node, 'reset_in_progress', False):return False,'Aguarde o reset da simulação'
            if getattr(self.node, 'map_backup_in_progress', False):return False,'Aguarde a conclusão do backup do mapa'
            if getattr(self.node, 'stop_requested', False):
                return False,'Parada ativa; libere o controle explicitamente antes de explorar'
            if expected_epoch is not None and expected_epoch!=self.node.motion_epoch:
                return False,'A parada invalidou o pedido de exploração; envie um novo pedido'
            pull_session=getattr(self.node, 'manual_pull_session', None)
            if pull_session is not None and getattr(pull_session, 'active', False):
                return False,'Encerre e recolha a assistência de porta antes de explorar'
            if self.thread is not None and self.thread.is_alive():
                return (True,'Exploração já está ativa') if self.state['active'] else (False,'Aguarde o encerramento da exploração anterior')
            if self.node.navigation.active:return False,'Cancele a missão atual antes de explorar'
            now=time.monotonic()
            scans=getattr(self.node, 'scan_times', None) or {}
            required_sides=_required_scan_sides(self.node)
            if not scans or any(now-scans.get(side,0.)>.5 for side in required_sides):
                return False,('Aguarde os sensores e suas transformações' if len(required_sides)==1
                              else 'Aguarde os sensores dianteiro/traseiro e suas transformações')
            if _bridge_required(self.node):
                if hasattr(self.node, 'safety_bridge_time') and now-self.node.safety_bridge_time>.5:
                    return False,'Ponte de segurança sem telemetria recente; libere o controle antes de explorar'
                if hasattr(self.node, 'safety_bridge_status') and self.node.safety_bridge_status in LATCHED_STOP_STATUSES:
                    return False,'Ponte de segurança em parada; libere o controle explicitamente antes de explorar'
                if hasattr(self.node, 'bridge_ack_enabled'):
                    ack_epoch=getattr(self.node, 'bridge_ack_epoch', -1)
                    ack_time=getattr(self.node, 'bridge_ack_time', 0.)
                    if (not self.node.bridge_ack_enabled or ack_epoch!=self.node.motion_epoch
                            or now-ack_time>.5):
                        return False,'Aguarde a confirmação da ponte de segurança para o controle liberado'
            if not nav or not nav['server_ready'] or nav['grid'] is None or nav['map_to_odom'] is None:
                return False,'Aguarde mapa SLAM, localização e Nav2 ativo'
            self.cancel_event=threading.Event();epoch=self.node.motion_epoch
            self.update(active=True,status='planning',detail='Exploração contínua: selecionando uma área observada',goal=None)
            self.thread=threading.Thread(target=self._run,args=(epoch,self.cancel_event),name='nara-exploration',daemon=True)
            self.thread.start()
            return True,'Exploração contínua iniciada; Nav2 navega e o VLM registra imagens em paralelo. Use Parar para encerrar.'

    def stop(self):
        with self.lock:self.cancel_event.set();self.update(active=False,status='stopped',detail='Exploração interrompida; parada travada')
        self.node.stop_robot()

    def clear_session(self):
        with self.lock:
            self.visited=[];self.failed=[]
            self.object_inspections={};self.object_inspection_wait_until=0.
            self.coverage_cells=set();self.last_cell=None;self.cell_entries=0;self.revisit_entries=0
            self.state.update(active=False,status='idle',detail='Novo mapa; pronto para explorar',
                goals_sent=0,goals_reached=0,keyframes_requested=0,failures=0,
                frontier_clusters=0,goal=None,distance_m=0.0,recoveries=0)

    def _pose(self):
        import rclpy
        from nara_rgbd_mapping import transform_matrix
        tf=self.node.mapping.tf.lookup_transform(self.node.navigation.frame,
                    _base_frame(self.node),rclpy.time.Time())
        stamp=getattr(getattr(tf,'header',None),'stamp',None)
        if stamp is not None and hasattr(self.node,'get_clock'):
            sec=getattr(stamp,'sec',0);nanosec=getattr(stamp,'nanosec',0)
            if (isinstance(sec,bool) or isinstance(nanosec,bool)
                    or not isinstance(sec,int) or not isinstance(nanosec,int)
                    or sec<0 or not 0<=nanosec<1_000_000_000):
                raise RuntimeError('Carimbo de tempo inválido na transformação de localização')
            stamp_ns=sec*1_000_000_000+nanosec
            now_ns=self.node.get_clock().now().nanoseconds
            # Accommodate 1 Hz RTAB-Map detection interval (up to ~1.35 s) and
            # bounded RTAB-Map postdated TF anticipation (-250 ms), matching
            # NavigationService._lookup_interpolated_tf() tolerance.
            if now_ns>0 and (stamp_ns<=0 or not -250_000_000<=now_ns-stamp_ns<=1_800_000_000):
                raise RuntimeError('Transformação de localização vencida ou futura')
        matrix=transform_matrix(tf)
        pose=(float(matrix[0,3]),float(matrix[1,3]),math.atan2(matrix[1,0],matrix[0,0]))
        if not all(math.isfinite(v) for v in pose):
            raise RuntimeError('Transformação de localização não finita')
        return pose

    def _run(self,epoch,event):
        mission_started=time.monotonic()
        last_capture=None;last_capture_time=0;previous=None;progress_pose=None;progress_time=time.monotonic()
        last_plan=0;deadline=0;current_goal=None;recover=False;consecutive_failures=0
        attempted_recovery=set();recovery_origin=None;no_goal_since=None
        investigation_started=None;investigation_region=None;investigation_goals=0
        cooldown_until=0.;retry_since=time.monotonic()
        sensor_fault_since=None
        localization_fault_since=None
        try:
            while not event.wait(.15):
                if self.node.stop_requested or epoch!=self.node.motion_epoch:break
                if _shadow_mode(self.node):
                    self.update(status='shadow_blocked',detail=EXPLORATION_SHADOW_BLOCKED)
                    break
                if _bridge_required(self.node):
                    if time.monotonic()-mission_started>1 and self.node.safety_bridge_status in LATCHED_STOP_STATUSES:
                        self.update(status='safety_fault',detail='Autorização dos motores interrompida pela ponte de segurança; libere o controle para uma nova missão')
                        break
                    if time.monotonic()-self.node.safety_bridge_time>.5:
                        self.update(status='waiting_control',detail='Ponte de segurança sem telemetria recente; aguardando comunicação')
                        self.node.navigation.cancel();self.node.publish_twist(0.,0.)
                        current_goal=None;recover=False
                        continue
                scans=getattr(self.node,'scan_times',None) or {}
                if any(time.monotonic()-scans.get(side,0.)>.5 for side in _required_scan_sides(self.node)):
                    # Falha transitória de scan não encerra a missão nem deixa
                    # O veto da ponte permanece imediato; só cancelar a meta
                    # após falha persistente evita reiniciar o planejador a cada jitter.
                    self.update(status='sensor_fault',detail='Aguardando sensores/TF de segurança; a missão permanece em espera')
                    if sensor_fault_since is None:sensor_fault_since=time.monotonic()
                    if time.monotonic()-sensor_fault_since>2:
                        self.node.navigation.cancel();current_goal=None;recover=False
                    self.node.publish_twist(0.0,0.0)
                    if event.wait(.5): break
                    continue
                sensor_fault_since=None
                try:pose=self._pose()
                except Exception:
                    self.update(status='localization_fault',detail='Aguardando localização SLAM; a missão permanece em espera')
                    if localization_fault_since is None:localization_fault_since=time.monotonic()
                    if time.monotonic()-localization_fault_since>2:
                        self.node.navigation.cancel();current_goal=None;recover=False
                    self.node.publish_twist(0.0,0.0)
                    if event.wait(.5): break
                    continue
                localization_fault_since=None
                now=time.monotonic()
                self.record_pose(pose)
                if now<cooldown_until:continue
                if now-retry_since>60:
                    # Reconsider failed goals with fresh measured geometry;
                    # every dispatch still validates the complete footprint.
                    self.failed=self.failed[-8:];retry_since=now
                if previous is not None:
                    self.update(distance_m=round(self.state['distance_m']+math.dist(pose[:2],previous[:2]),3))
                previous=pose
                # MappingService tracks capture-time TF at 10 Hz, independently
                # of exploration and occupancy-grid availability.
                # Expensive vision is triggered by MappingService room events and
                # finite inspection budgets; exploration never polls the VLM.
                nav=self.node.navigation.snapshot()
                if nav['active']:
                    self.update(status='navigating',detail='Nav2 explora; visão semântica é acionada por eventos')
                    if progress_pose is None or math.dist(pose[:2],progress_pose[:2])>.25:
                        progress_pose=pose;progress_time=now
                    # Give initial orientation time, but angular oscillation alone
                    # must not reset the translational-progress timeout forever.
                    if nav['status']!='canceling' and (now>deadline or now-progress_time>25):
                        if current_goal:self.failed.append((current_goal['x'],current_goal['y']))
                        self.failed=self.failed[-100:]
                        self.node.navigation.cancel()
                        recover=True
                        self.update(status='replanning',detail='Sem progresso; cancelando esta meta para selecionar outra')
                    continue
                if current_goal:
                    if nav['status']=='succeeded':
                        self.visited.append((current_goal['x'],current_goal['y']))
                        self.visited=self.visited[-5000:]
                        self.update(goals_reached=self.state['goals_reached']+1)
                        if current_goal.get('kind')=='object_inspection':
                            requested=self.node.mapping.request_event('object_inspection',
                                f"{current_goal['object_id']}:{epoch}:{self.state['goals_reached']}")
                            if requested:self.update(keyframes_requested=self.state['keyframes_requested']+1)
                            self.object_inspection_wait_until=time.monotonic()+10.
                        consecutive_failures=0
                        attempted_recovery.clear();recovery_origin=None
                    else:
                        self.failed.append((current_goal['x'],current_goal['y']));self.failed=self.failed[-100:]
                        self.update(failures=self.state['failures']+1)
                        consecutive_failures+=1;recover=True
                    current_goal=None
                if recover:
                    recover=False
                    self.update(status='recovering',detail='Analisando a cena e manobras possíveis em espaço medido')
                    if recovery_origin is None:recovery_origin=pose
                    moved=self.recovery.run(epoch,event,attempted_recovery)
                    selected=self.recovery.last.get('selected')
                    if selected:attempted_recovery.add(selected)
                    if moved:self.update(recoveries=self.state['recoveries']+1)
                    if event.is_set() or epoch!=self.node.motion_epoch:break
                    try:
                        pose=self._pose()  # replanejar a partir da pose após a ré
                    except Exception:
                        self.update(status='localization_fault',detail='Aguardando localização SLAM; a missão permanece em espera')
                        if localization_fault_since is None:localization_fault_since=time.monotonic()
                        if time.monotonic()-localization_fault_since>2:
                            self.node.navigation.cancel();current_goal=None;recover=False
                        self.node.publish_twist(0.0,0.0)
                        if event.wait(.5): break
                        continue
                    localization_fault_since=None
                    previous=pose
                    if consecutive_failures>=8 or (consecutive_failures>=4 and not moved):
                        self.update(status='waiting_for_safe_goal',detail='Sem passagem segura agora; parado, reavaliando o mapa em 10 s',goal=None)
                        cooldown_until=time.monotonic()+10
                        consecutive_failures=0;attempted_recovery.clear()
                        continue
                if now-last_plan<2:continue
                last_plan=now
                with self.node.navigation.lock:
                    if self.node.navigation.grid is None or self.node.navigation.meta is None:
                        grid=None;meta=None
                    else:
                        grid=self.node.navigation.grid.copy();meta=dict(self.node.navigation.meta)
                if grid is None or meta is None:
                    self.update(status='waiting_for_safe_goal',detail='Aguardando mapa SLAM atualizado; exploração permanece em espera',goal=None)
                    continue
                mask,region_id=self.node.mapping.memory.investigation_mask(pose,grid,meta)
                if region_id!=investigation_region:
                    investigation_region=region_id;investigation_started=now;investigation_goals=0
                budget=(investigation_started is not None and now-investigation_started<120 and investigation_goals<8)
                plan=self.graph.invoke(dict(grid=grid,meta=meta,pose=pose,budget=budget,epoch=epoch,event=event))
                goal=plan['goal'];accepted=plan['accepted'];reason=plan['reason']
                if goal is None:
                    # Não transforme ausência momentânea de uma fronteira em
                    # falha da missão. O mapa pode estar entre atualizações ou
                    # o robô pode estar numa área já vistoriada; continue vivo
                    # e tente novamente até o operador pedir Parar.
                    self.update(status='waiting_for_safe_goal',detail='Aguardando uma nova área segura observada; exploração continua',goal=None)
                    if no_goal_since is None:no_goal_since=now
                    elif now-no_goal_since>10:
                        recover=True;no_goal_since=now
                        self.failed=self.failed[-4:]
                    continue
                no_goal_since=None
                if accepted:
                    if goal['kind']=='object_inspection':
                        identifier=goal['object_id'];self.object_inspections[identifier]=self.object_inspections.get(identifier,0)+1
                    if goal['kind'] in {'room_investigation','door_inspection'}:investigation_goals+=1
                    current_goal=goal;deadline=now+max(40,goal['path_estimate_m']/.15+20)
                    progress_pose=pose;progress_time=now
                    self.update(goals_sent=self.state['goals_sent']+1,goal=goal,status='navigating',detail=reason)
                else:
                    self.failed.append((goal['x'],goal['y']));self.failed=self.failed[-100:]
                    self.update(status='replanning',detail=reason,failures=self.state['failures']+1)
        except Exception as exc:
            self.update(status='failed',detail=f'Exploração interrompida: {type(exc).__name__}: {str(exc)[:140]}')
        finally:
            with self.node.lock:
                if epoch==self.node.motion_epoch:self.node.stop_robot()
            with self.lock:
                if self.state['status'] not in {'failed','sensor_fault','localization_fault','safety_fault','blocked','shadow_blocked','stopped'}:
                    self.state.update(status='stopped',detail='Exploração interrompida; envie uma nova missão')
                self.state['active']=False

    def _backoff(self,epoch,event):
        """Recuperação limitada, somente em área medida e com guard ativo."""
        if _single_lidar(self.node) or not _may_publish_cmd(self.node):
            return False
        if self.node.navigation.active:return False
        try:
            x,y,yaw=self._pose()
            with self.node.navigation.lock:
                if self.node.navigation.grid is None or self.node.navigation.meta is None:
                    return False
                grid=self.node.navigation.grid.copy();meta=dict(self.node.navigation.meta)
            if not all(footprint_is_free(grid,meta['origin'],meta['resolution'],
                        x-d*math.cos(yaw),y-d*math.sin(yaw),yaw) for d in np.linspace(0,.4,9)):
                self.update(status='replanning',detail='Ré de recuperação sem área observada suficiente; tentando outro destino')
                return False
            self.update(status='recovering',detail='Recuando até 0,4 m, com LiDAR traseiro e filtro de segurança ativos')
            started=time.monotonic();travel=0;previous=(x,y)
            while not event.wait(.1) and time.monotonic()-started<5 and travel<.4:
                with self.node.lock:
                    if epoch!=self.node.motion_epoch or self.node.stop_requested:return False
                    if not self.node.publish_twist(-.1,0,expected_epoch=epoch):return False
                pose=self._pose();travel+=math.dist(pose[:2],previous);previous=pose[:2]
            if travel>.03:self.update(recoveries=self.state['recoveries']+1)
            return travel>.03
        except Exception:return False
        finally:
            self.node.publish_twist(0,0)
