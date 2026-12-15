"""Sensor-grounded straight-corridor missions; no model runs in the control loop.

An ordinal is along the route, not the left-to-right order of current image boxes.
Only confirmed doorway tracks count. This cannot prove that a detector missed no
opening: ambiguous pairs, unknown space, localization changes and timeouts stop
without claiming the requested doorway was reached.
"""
import math
import time
from dataclasses import dataclass, field
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

# 30 m at a conservative 0.10 m/s plus 90 s for the final crossing.
# Nav2 has its own no-progress watchdog; this is not a license to wait stalled.
CORRIDOR_TIMEOUT_S = 390


class CorridorRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    ordinal:int=Field(ge=1,le=10,description='Door number counted along forward corridor travel, starting at the current pose. Not a displayed option number.')
    side:Literal['left','right','either','unspecified']='unspecified'


@dataclass
class DoorSequence:
    origin:tuple
    side:str
    tracks:dict=field(default_factory=dict)

    def coordinates(self,x,y):
        dx,dy=x-self.origin[0],y-self.origin[1];c,s=math.cos(self.origin[2]),math.sin(self.origin[2])
        return c*dx+s*dy,-s*dx+c*dy

    def observe(self,portals,frame,stamp,progress):
        for door in portals:
            if door.get('frame_id')!=frame or door.get('tracking_status')!='confirmed':continue
            observations=door.get('observation_stamps',[])
            if not observations or not 0<=stamp-max(observations)<=3:continue
            if not all(math.isfinite(door.get(k,float('nan'))) for k in ('x','y','yaw','width_m')):continue
            along,lateral=self.coordinates(door['x'],door['y'])
            if not .4<along<=30 or along>progress+6 or abs(lateral)>4 or abs(lateral)<.4:continue
            if abs(math.cos(door['yaw']-self.origin[2]))>.55:continue  # side opening, not corridor end
            if self.side=='left' and lateral<0 or self.side=='right' and lateral>0:continue
            # Track aliases must not count the same physical frame twice.
            match=next((key for key,p in self.tracks.items() if
                math.hypot(p['x']-door['x'],p['y']-door['y'])<.65 and
                abs(math.cos(p['yaw']-door['yaw']))>.9),door['id'])
            self.tracks[match]={**door,'along':along,'lateral':lateral}

    def target(self,ordinal):
        ordered=sorted(self.tracks.values(),key=lambda p:p['along'])
        if len(ordered)<ordinal:return None
        chosen=ordered[ordinal-1]
        # Opposite frames at the same longitudinal position have no unique order.
        if any(abs(p['along']-chosen['along'])<.6 and p['id']!=chosen['id'] for p in ordered):
            raise ValueError('Há portas dos dois lados na mesma altura. Especifique esquerda ou direita para contar sem ambiguidade.')
        return chosen


def corridor_step(nav,origin,pose,max_along):
    """Short goal in known free corridor; validate the entire swept straight path."""
    from nara_navigation import footprint_is_free
    c,s=math.cos(origin[2]),math.sin(origin[2])
    along=(pose[0]-origin[0])*c+(pose[1]-origin[1])*s
    end=min(along+1.2,max_along)
    if end-along<.15:return None
    with nav.lock:
        if nav.grid is None or nav.meta is None:return None
        for delta in (0.,.2,-.2):
            goal=(origin[0]+end*c-delta*s,origin[1]+end*s+delta*c,origin[2])
            safe=True
            for i in range(1,13):
                x=pose[0]+(goal[0]-pose[0])*i/12;y=pose[1]+(goal[1]-pose[1])*i/12
                if not footprint_is_free(nav.grid,nav.meta['origin'],nav.meta['resolution'],x,y,goal[2]):safe=False;break
            if safe:return goal
    return None


def run_corridor(agent,state):
    from backend.agent.state import RobotAction
    node=agent.ros_node;nav=node.navigation;action=state['action_plan'];epoch=state['motion_epoch']
    if node.stop_requested or epoch!=node.motion_epoch:return 'Parada ativa; nenhuma missão iniciada.'
    if nav.active or agent.exploration.active:return 'Já há uma missão ativa. Pare ou conclua essa missão primeiro.'
    initial=node.mapping.snapshot(1);memory=initial.get('semantic_memory',{});origin=memory.get('last_visit_pose')
    if not origin or initial.get('sensor_age_s',99)>2 or initial.get('persistence',{}).get('localization')=='awaiting_slam_relocalization':
        return 'Aguarde localização e RGB-D recentes antes de seguir pelo corredor.'
    if initial.get('frame_id')!=nav.frame:return 'O corredor não está alinhado ao mapa de navegação.'
    tracker=DoorSequence(tuple(origin),action.door_side);generation=getattr(node.mapping,'generation',None)
    map_id=initial.get('persistence',{}).get('map_id');deadline=time.monotonic()+CORRIDOR_TIMEOUT_S
    node.route_mission={'status':'running','ordinal':action.door_ordinal,'side':action.door_side,'observed':0,'stage':'observing'}
    def observe():
        if node.stop_requested or epoch!=node.motion_epoch:raise ValueError('Missão do corredor cancelada pela parada.')
        snap=node.mapping.snapshot(1);memory=snap.get('semantic_memory',{});pose=memory.get('last_visit_pose')
        if (getattr(node.mapping,'generation',None)!=generation or snap.get('persistence',{}).get('map_id')!=map_id
            or snap.get('frame_id')!=nav.frame or snap.get('sensor_age_s',99)>2 or not pose):
            raise ValueError('Localização ou percepção do corredor mudou. Missão interrompida sem escolher outra porta.')
        progress,lateral=tracker.coordinates(*pose[:2])
        if abs(lateral)>1.0 or progress<-.5:raise ValueError('Saí do eixo observado do corredor. Preciso reavaliar a rota.')
        tracker.observe(memory.get('portals',[]),nav.frame,memory.get('last_visit_stamp',0),progress)
        node.route_mission={**node.route_mission,'observed':len(tracker.tracks),'progress_m':round(progress,2)}
        return snap,pose,progress,tracker.target(action.door_ordinal)
    try:
        while time.monotonic()<deadline:
            snap,pose,progress,target=observe()
            if target and target['along']-progress<=2.:
                from backend.agent.context import visible_portals
                fresh=next((p for p in visible_portals(snap) if math.hypot(p['x']-target['x'],p['y']-target['y'])<.65),None)
                if not fresh:return 'A porta selecionada saiu da observação recente. Parei para não atravessar um alvo desatualizado.'
                node.route_mission={**node.route_mission,'stage':'crossing','target_id':fresh['id']}
                reply=agent.node_cross_door({**state,'deadline':deadline,'reference_scene':None,
                    'action_plan':RobotAction(action_type='cross_door',target_id=fresh['id'],explanation='Atravessar a porta contada no corredor.')})['execution_result']
                node.route_mission['status']='succeeded' if reply.startswith('Porta atravessada e') else 'unconfirmed'
                return reply
            goal=corridor_step(nav,origin,pose,min(30.,target['along']-1.6) if target else 30.)
            if goal is None:return 'O mapa não confirma espaço para continuar pelo corredor. Parei antes de arriscar a passagem.'
            node.route_mission={**node.route_mission,'stage':'advancing','goal':list(goal)}
            accepted,reason=nav.send_nav2_goal(*goal,expected_epoch=epoch)
            if not accepted:return 'Não consegui iniciar a próxima etapa: '+reason
            while nav.active and time.monotonic()<deadline:
                # Consume camera observations during travel, before their TTL
                # expires. Never wait for the VLM or change the active goal here.
                observe()
                time.sleep(.2)
            result=nav.snapshot()
            if result['status']!='succeeded':return 'A etapa de navegação não terminou: '+result.get('detail',result['status'])
        return 'Não localizei e atravessei a porta solicitada dentro do prazo da missão. Parei; não considero o destino alcançado.'
    except ValueError as exc:
        return str(exc)
    finally:
        if nav.active:nav.cancel()
        if node.route_mission['status']=='running':node.route_mission['status']='interrupted'
