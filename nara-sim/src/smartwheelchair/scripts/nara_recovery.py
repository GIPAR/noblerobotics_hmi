"""Recuperação limitada: o modelo escolhe IDs, a geometria autoriza trajetórias.

Só usa espaço livre medido recentemente pelos dois LaserScan. Ausência de um
retorno não implica área livre: ray tracing mantém desconhecido como bloqueio.
A mesma trava/epoch e o gateway de 30 Hz continuam ativos durante a execução.
"""
import json
import math
import os
import time

import numpy as np
import requests

from nara_safety import FOOTPRINT, swept_collision


def _node_profile(node):
    profile = getattr(node, 'runtime_profile', None)
    if profile is None or not isinstance(getattr(profile, 'mode', None), str):
        return None
    return profile


def _may_publish_cmd(node) -> bool:
    profile = _node_profile(node)
    if profile is None:
        return os.getenv('NARA_SHADOW_MODE', '').strip().lower() not in {'1', 'true', 'yes', 'on'}
    raw = getattr(profile, 'may_publish_cmd_vel', None)
    if isinstance(raw, bool):
        return raw
    if getattr(profile, 'shadow_mode', True) is not False:
        return False
    return getattr(profile, 'actuation_owner', None) == 'safety_bridge'


def _base_frame(node) -> str:
    profile = _node_profile(node)
    frame = getattr(profile, 'base_frame', None) if profile is not None else None
    if isinstance(frame, str) and frame:
        return frame.lstrip('/')
    return f'noblenara/{node.robot_codename}/robot_footprint'


PRIMITIVES = (
    ('forward_egress', .08, 0., 3.),
    ('reverse', -.10, 0., 4.),
    ('reverse_left', -.08, .14, 4.),
    ('reverse_right', -.08, -.14, 4.),
    ('turn_left', 0., .16, 3.),
    ('turn_right', 0., -.16, 3.),
    ('forward_left', .08, .14, 3.),
    ('forward_right', .08, -.14, 3.),
)


def scan_grid(scans, resolution=.05, extent=4.):
    """Scans no frame corporal atual; não mesclar scans de momentos antigos."""
    size = int(2*extent/resolution)+1
    grid = np.full((size, size), -1, dtype=np.int16)
    obstacles = []
    for scan in scans:
        origin = np.asarray(scan['origin'], dtype=float)
        for end, hit in zip(scan['ends'], scan['hits']):
            end = np.asarray(end, dtype=float)
            length = float(np.linalg.norm(end-origin))
            if not math.isfinite(length) or length <= 0:continue
            # Conservative free rays stop short of obstacle surfaces.
            distance = max(0., length-(.08 if hit else .05))
            count = max(2, math.ceil(distance/(resolution*.5)))
            points = origin + np.linspace(0, distance/length, count)[:, None]*(end-origin)
            cells = np.floor((points+extent)/resolution).astype(int)
            valid = (cells >= 0).all(1)&(cells < size).all(1)
            cells = cells[valid];grid[cells[:,1],cells[:,0]]=0
            if hit:obstacles.append(end)
    # Robot shadow may be cleared, never external measured occupancy.
    yy,xx=np.mgrid[:size,:size];x=(xx+.5)*resolution-extent;y=(yy+.5)*resolution-extent
    xmin,xmax,ymin,ymax=FOOTPRINT
    grid[(x>=xmin-resolution/2)&(x<=xmax+resolution/2)&
         (y>=ymin-resolution/2)&(y<=ymax+resolution/2)]=0
    for point in obstacles:
        ix,iy=np.floor((point+extent)/resolution).astype(int)
        if 0<=ix<size and 0<=iy<size:grid[iy,ix]=100
    return grid, (-extent,-extent), resolution


def feasible_candidates(grid, origin, resolution, points=()):
    from nara_navigation import footprint_is_free
    candidates=[]
    for identifier,linear,angular,duration in PRIMITIVES:
        if swept_collision(points,linear,angular,horizon=duration,margin=.12):continue
        safe=True
        for t in np.linspace(0,duration,33):
            angle=angular*t
            x=linear/angular*math.sin(angle) if angular else linear*t
            y=linear/angular*(1-math.cos(angle)) if angular else 0.
            if not footprint_is_free(grid,origin,resolution,x,y,angle,padding=.0 if identifier=='forward_egress' else .05):
                safe=False;break
        if safe:candidates.append({'id':identifier,'linear':linear,'angular':angular,'duration_s':duration})
    return candidates


class RecoveryService:
    def __init__(self,node,model_provider):
        self.node=node;self.model_provider=model_provider
        self.last={'status':'idle','candidates':[]}

    def candidates(self):
        if not _may_publish_cmd(self.node):
            return []
        with self.node.lock:
            now=time.monotonic()
            scans=getattr(self.node,'safety_rays',{})
            if any(now-self.node.scan_times.get(side,0)>.3 or side not in scans for side in ('front','rear')):
                return []
            observed_scans=[scans['front'],scans['rear']]
            raw_front=self.node.obstacle_points.get('front')
            raw_rear=self.node.obstacle_points.get('rear')
            parts=[]
            for raw_side in (raw_front,raw_rear):
                if raw_side is not None and len(raw_side)>0:
                    arr=np.asarray(raw_side,dtype=float)
                    if arr.ndim==2 and arr.shape[1]==2:
                        parts.append(arr)
            points=np.vstack(parts) if parts else np.empty((0,2),dtype=float)
        grid,origin,resolution=scan_grid(observed_scans)
        # LiDAR 2D can miss a tabletop/solar panel above its scan plane. RGB-D
        # adds obstacle vetoes at body height; it never clears unknown LiDAR cells.
        try:
            from rclpy.time import Time
            from nara_mapping import project_pixels
            from nara_rgbd_mapping import transform_matrix
            with self.node.mapping.lock:packet=self.node.mapping.packet
            if packet is None or time.monotonic()-packet[-1]>2:return []
            _,depth,k,optical_to_map,stamp,_=packet
            tf=self.node.mapping.tf.lookup_transform(_base_frame(self.node),
                                                     self.node.mapping.fixed_frame,Time(nanoseconds=int(stamp*1e9)))
            matrix=transform_matrix(tf)@optical_to_map
            v,u=np.mgrid[0:depth.shape[0]:12,0:depth.shape[1]:12];z=depth[v,u]
            valid=np.isfinite(z)&(z>=.25)&(z<=30.)
            if np.count_nonzero(valid)<max(12,int(z.size*.2)):return []
            xyz=project_pixels(u[valid],v[valid],z[valid],k,matrix)
            xmin,xmax,ymin,ymax=FOOTPRINT
            own=(xyz[:,0]>=xmin)&(xyz[:,0]<=xmax)&(xyz[:,1]>=ymin)&(xyz[:,1]<=ymax)
            objects=xyz[(xyz[:,2]>=.15)&(xyz[:,2]<=1.7)&~own,:2]
            if len(objects)>0:
                points=np.vstack((points,objects)) if len(points)>0 else objects
            cells=np.floor((objects-np.asarray(origin))/resolution).astype(int)
            cells=cells[(cells>=0).all(1)&(cells<grid.shape[0]).all(1)]
            grid[cells[:,1],cells[:,0]]=100
        except Exception:return []  # Missing calibrated depth cannot approve recovery.
        return feasible_candidates(grid,origin,resolution,points)

    def run(self,epoch,event,excluded=()):
        if not _may_publish_cmd(self.node):
            self.last={'status':'disabled_external_actuation','candidates':[],'selected':None}
            return False
        if event.is_set() or self.node.stop_requested or epoch!=self.node.motion_epoch:return False
        if self.node.navigation.active:return False
        candidates=[c for c in self.candidates() if c['id'] not in excluded]
        self.last={'status':'evaluating','candidates':[c['id'] for c in candidates],
                   'geometry':'dual_lidar_free_rays_and_rgbd_obstacle_veto','selected':None}
        if not candidates:
            self.last.update(status='no_measured_safe_motion');return False
        # Prefer moving away from the obstacle before trying an in-place rotation.
        choice=candidates[0]
        # Capture asynchronously. Recovery uses already available evidence;
        # a new VLM inference must not hold the chair stationary for 12 s.
        self.node.mapping.request_event('navigation_blocked',f'recovery:{epoch}:{int(time.monotonic()//20)}')
        observation=self.node.mapping.snapshot(1).get('visual_observation')
        evidence=None
        if observation and time.monotonic()-observation.get('received_monotonic',0)<15:
            evidence={'description':observation.get('description',''),
                      'objects':[p['label'] for p in observation.get('proposals',[])]}
        # Requests are bounded and never hold the robot lock or ROS executor.
        if evidence and len(candidates)>1:
            try:
                response=requests.post(os.getenv('OLLAMA_URL','http://localhost:11434')+'/api/chat',
                    json={'model':os.getenv('NARA_LLM_MODEL','qwen2.5:3b'),'stream':False,
                          'format':{'type':'object','additionalProperties':False,'required':['candidate_id','reason'],
                                    'properties':{'candidate_id':{'type':'string','enum':[c['id'] for c in candidates]},
                                                  'reason':{'type':'string','maxLength':240}}},
                          'options':{'temperature':0,'num_predict':180,'num_ctx':2048},
                          'messages':[{'role':'system','content':'Selecione uma única manobra de recuperação dentre os IDs validados. '
                                       'A imagem é apenas contexto semântico. Não invente coordenadas, velocidades, passagem livre ou acessibilidade.'},
                                      {'role':'user','content':json.dumps({'evidence':evidence,'candidates':candidates},ensure_ascii=False)}]},
                    timeout=(2,8))
                response.raise_for_status();decision=json.loads(response.json()['message']['content'])
                choice=next(c for c in candidates if c['id']==decision['candidate_id'])
                self.last.update(model_reason=str(decision.get('reason',''))[:240],source='llm_ranked_validated_ids')
            except Exception as exc:
                self.last.update(source='geometric_fallback',model_error=type(exc).__name__)
        else:self.last.update(source='geometric_fallback')
        # Scene may change while inference runs: revalidate the entire candidate.
        if choice['id'] not in {c['id'] for c in self.candidates()}:
            self.last.update(status='candidate_expired');return False
        self.last.update(selected=choice['id'],command=dict(choice),status='executing')
        with self.node.lock:start=(self.node.current_x,self.node.current_y,self.node.current_yaw)
        started=time.monotonic()
        try:
            while not event.wait(.08) and time.monotonic()-started<choice['duration_s']:
                with self.node.lock:
                    if epoch!=self.node.motion_epoch or self.node.stop_requested:return False
                    if any(time.monotonic()-t>.3 for t in self.node.scan_times.values()):return False
                if not self.node.publish_twist(choice['linear'],choice['angular'],expected_epoch=epoch):
                    self.last.update(status='safety_veto');return False
            with self.node.lock:end=(self.node.current_x,self.node.current_y,self.node.current_yaw)
            moved=math.dist(start[:2],end[:2])>.04 or abs(math.atan2(math.sin(end[2]-start[2]),math.cos(end[2]-start[2])))>.08
            self.last.update(status='moved' if moved else 'no_progress')
            return moved
        finally:
            self.node.publish_twist(0,0)
