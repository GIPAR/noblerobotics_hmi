"""Per-conversation consent for a closed door. No actuator or world knowledge."""
import copy
import math
import threading
import time
import os
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from backend.agent.door_dialogue import same_scene
from backend.agent.locale import tr


class AssistanceTurn(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    choice: Literal['request_help','approach_handle','inspect_viewpoint','status','cancel','clarify','supersede','query_sensors','query_map','describe_scene','query_visible_doors']


class AssistanceProgressTurn(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    choice: Literal['status','cancel','query_sensors','query_map','describe_scene','query_visible_doors']


class AtHandleTurn(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    choice: Literal['verify_grip','status','cancel','clarify','query_sensors','query_map','describe_scene','query_visible_doors']


class GripConfirmationTurn(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    choice: Literal['confirm_grip','status','cancel','clarify','query_sensors','query_map','describe_scene','query_visible_doors']


class PullAuthorizationTurn(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    choice: Literal['authorize_pull','status','cancel','clarify','query_sensors','query_map','describe_scene','query_visible_doors'] = Field(
        description='Speech act of CURRENT reply: authorize_pull is explicit permission; clarify is capability question or hypothetical; status asks progress; query_sensors asks actual measured sensor readings, never whether the robot can do something.')


class PullCompleteTurn(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    choice: Literal['continue_pull','release_arm','status','cancel','clarify','query_sensors','query_map','describe_scene','query_visible_doors'] = Field(
        description='After a pull segment finishes or is interrupted: continue_pull requests preparing another bounded pull segment (requires fresh confirmation); release_arm requests releasing and retracting the arm safely; status/cancel/read-only queries.')


def pull_scene(node, scene):
    nav=node.navigation.snapshot()
    return {**scene,'navigation_token':nav.get('token'),'navigation_active':nav.get('active'),
            'stop_latched':node.stop_requested}


def pull_context(node,key,scene):
    session=getattr(node,'manual_pull_session',None)
    if session is None:return None
    return session.context(key,pull_scene(node,scene))


class ManualDoorDialogues:
    def __init__(self, *, clock=time.monotonic, ttl=120., capacity=64):
        self.clock=clock;self.ttl=ttl;self.capacity=capacity
        self.lock=threading.RLock();self.entries={}
        self.operator_help = None
        self.operator_receipts = {}

    def current_operator_help(self, scene, navigation):
        with self.lock:
            item = self.operator_help
            if item is None:
                return None
            if (self.clock() - item['at'] > self.ttl or not same_scene(item['scene'], scene)
                    or navigation.get('active') or navigation.get('token') != item['nav_token']):
                self.operator_help = None
                return None
            return dict(item['request'])

    def request_operator_help(self, key, door_id, scene, navigation, robot):
        with self.lock:
            pending = self.context(key, scene, navigation)
            if (not pending or pending['invalidated'] or pending['door_id'] != door_id
                    or pending['stage'] != 'choice' or navigation.get('active')):
                return False
            if self.current_operator_help(scene, navigation) is None:
                self.operator_help = {'at':self.clock(), 'scene':copy.deepcopy(scene),
                    'door_id':door_id, 'owner':key, 'nav_token':navigation.get('token'),
                    'request':{'id':uuid.uuid4().hex, 'robot':robot, 'door_kind':pending['kind']}}
            elif self.operator_help['door_id'] != door_id or self.operator_help['owner'] != key:
                return False
            self.clear(key)
            return True

    def acknowledge_operator_help(self, request_id, scene, navigation):
        with self.lock:
            current = self.current_operator_help(scene, navigation)
            if current is None or current['id'] != request_id:
                return False
            owner = self.operator_help['owner']
            self.operator_receipts.pop(owner, None)
            if len(self.operator_receipts) >= self.capacity:
                self.operator_receipts.pop(next(iter(self.operator_receipts)))
            self.operator_receipts[owner] = (self.clock(), {
                'id': request_id + ':door_help_received',
                'stage': 'door_help_received',
                'text': 'O operador confirmou o recebimento do seu pedido de ajuda para abrir a porta.',
                'navigation_token': navigation.get('token'),
                'motion_epoch': scene.get('epoch'),
            })
            self.operator_help = None
            return True

    def operator_receipt(self, key):
        with self.lock:
            item = self.operator_receipts.get(key)
            if item is None:
                return None
            at, notice = item
            if self.clock() - at > self.ttl:
                self.operator_receipts.pop(key)
                return None
            return dict(notice)

    def offer(self,key,door_id,kind,scene,navigation=None,*,observed_portal_id=None):
        if not key:return
        safe_kind = kind or 'unknown'
        with self.lock:
            if key not in self.entries and len(self.entries)>=self.capacity:
                self.entries.pop(next(iter(self.entries)))
            self.entries[key]={'door_id':door_id,'observed_portal_id':observed_portal_id,'kind':safe_kind,
                               'scene':copy.deepcopy(scene),'at':self.clock(),'stage':'choice',
                               'offer_nav_token':(navigation or {}).get('token')}

    @staticmethod
    def _released_at_offer(item,scene,navigation):
        original=item['scene']
        if (original.get('stop_latched') is not True or scene.get('stop_latched') is not False
                or scene.get('control_release')!=(original.get('epoch'),scene.get('epoch'))
                or not navigation or navigation.get('active') is not False
                or item.get('offer_nav_token') is None or item['offer_nav_token']!=navigation.get('token')):
            return False
        previous,current=original.get('pose'),scene.get('pose')
        return (same_scene({**original,'epoch':scene.get('epoch')},scene)
                and math.dist(previous[:2],current[:2])<.10
                and abs(math.remainder(previous[2]-current[2],math.tau))<.10)

    def approach(self,key,scene,goal,token,*,inspection=False):
        with self.lock:
            item=self.entries.get(key)
            if item is None:return
            item.pop('notice',None)
            item.update(stage='inspecting' if inspection else 'approaching',inspection_arrived=False,
                        scene=copy.deepcopy(scene),goal=copy.deepcopy(goal),
                        navigation_token=token,at=self.clock(),operation_id=uuid.uuid4().hex)

    @staticmethod
    def _inside_goal(pose, goal):
        return bool(pose and
                    math.hypot(pose[0] - goal['x'], pose[1] - goal['y']) < goal.get('position_margin_m', .20) and
                    abs(math.remainder(pose[2] - goal['yaw'], math.tau)) < goal.get('yaw_margin_rad', .20))

    def context(self,key,scene,navigation=None):
        with self.lock:
            item=self.entries.get(key)
            if item is None:return None
            stage=item['stage'];invalid=bool(item.get('invalidated')) or self.clock()-item['at']>self.ttl
            if stage in {'approaching','inspecting'}:
                # The intended navigation changes pose. Only THIS goal token
                # can turn that movement into a successful handle arrival.
                invalid|=any(item['scene'].get(k)!=scene.get(k) for k in ('epoch','generation','map_id','frame_id'))
                invalid|=navigation is None or navigation.get('token')!=item.get('navigation_token')
                if not invalid and not navigation.get('active'):
                    result_at = next((event.get('received_monotonic_s') for event in reversed(navigation.get('events', []))
                                      if event.get('event') == 'EVENT_NAVIGATION_RESULT'
                                      and event.get('token') == item['navigation_token']), None)
                    now = self.clock()
                    pose_at = scene.get('pose_received_monotonic_s')
                    pose_after_result = result_at is None or (pose_at is not None and result_at <= pose_at <= now)
                    pose_is_current = pose_after_result and (result_at is None or now - pose_at <= .5)
                    settled = pose_is_current and scene.get('base_stationary') is not False
                    at_goal=self._inside_goal(scene.get('pose'), item['goal'])
                    if navigation.get('status') != 'succeeded':
                        invalid = True
                    elif settled and at_goal:
                        inspected=stage=='inspecting'
                        item.update(stage='choice' if inspected else 'at_handle',inspection_arrived=inspected,
                                    scene=copy.deepcopy(scene),at=self.clock())
                    elif settled:
                        invalid=True
                    elif result_at is not None and now - result_at > 2.:
                        # Missing post-result localization still expires. A
                        # valid sample received after the result can momentarily
                        # age out; a later poll must see a fresh, settled base.
                        invalid = not pose_after_result or scene.get('base_stationary') is not True
            else:
                if stage=='choice' and not invalid and self._released_at_offer(item,scene,navigation):
                    item['scene']=copy.deepcopy(scene)
                invalid|=not same_scene(item['scene'],scene)
                if stage=='at_handle':
                    invalid|=navigation is None or navigation.get('active') is True or navigation.get('token')!=item.get('navigation_token')
                    invalid |= scene.get('stop_latched') is True
                    invalid |= scene.get('base_motion_detected', scene.get('base_stationary') is False) is True
                    invalid |= not self._inside_goal(scene.get('pose'), item['goal'])
            if invalid:item['invalidated']=True
            choices = (
                ['request_help','approach_handle','inspect_viewpoint','cancel'] if item['stage']=='choice' else
                ['verify_grip','status','cancel'] if item['stage']=='at_handle' else
                ['status','cancel']
            )
            return {'door_id':item['door_id'],'observed_portal_id':item.get('observed_portal_id'),
                'kind':item['kind'],'stage':item['stage'],
                'navigation_token':item.get('navigation_token'),
                'choices':choices,
                'invalidated':bool(invalid)}

    def completion_notice(self,key,scene,navigation):
        """Owner-scoped factual notification, never a transition into grip.

        Fetch is idempotent: a browser can reconnect/retry using the same ID.
        Invalid arrival cannot recover into success without a new operation.
        """
        with self.lock:
            item=self.entries.get(key)
            if not item or not item.get('operation_id'):return None
            pending=self.context(key,scene,navigation)
            if item.get('notice') and (not pending['invalidated'] or item['notice']['stage']=='approach_interrupted'):
                return copy.deepcopy(item['notice'])
            if pending['invalidated']:
                text=('A aproximação ao puxador foi interrompida ou não passou pela verificação de chegada. '
                    'Não confirmei pegada nem autorizei puxar a porta. Indique novamente a porta para outra tentativa.')
                stage='approach_interrupted'
                if (navigation.get('status') == 'failed' and navigation.get('token') == item['navigation_token']
                        and scene.get('stop_latched') is False
                        and all(scene.get(field) == item['scene'].get(field)
                                for field in ('epoch', 'map_id', 'frame_id', 'generation'))
                        and any(event.get('event') == 'EVENT_NAVIGATION_RESULT'
                                and event.get('token') == item['navigation_token']
                                and event.get('status') == 'failed' and event.get('failure_reason') == 'no_valid_control'
                                for event in navigation.get('events', []))):
                    text = ('O controlador não encontrou um comando de movimento válido para alcançar a posição solicitada. '
                            'A aproximação foi interrompida antes da confirmação da chegada e da pegada.')
            elif pending['stage']=='at_handle':
                text=('Cheguei à posição de aproximação do puxador, confirmada pelo Nav2 e pela localização atual. '
                    'A cadeira permanece parada. Ainda falta confirmar o alcance e a pegada pelos sensores; '
                    'não autorizei deslocamento segurando a porta.')
                stage='at_handle'
            elif item.get('inspection_arrived'):
                text=('Cheguei a uma nova vista para medir o puxador. Aguarde a observação e peça a aproximação novamente. '
                      'Esta posição ainda não confirma alcance nem pegada.')
                stage='inspection_arrived'
            else:return None
            item['notice']={'id':item['operation_id']+':'+stage,'text':text,'stage':stage,
                'navigation_token':item['navigation_token'],'motion_epoch':item['scene']['epoch']}
            return copy.deepcopy(item['notice'])

    def clear(self,key):
        with self.lock:self.entries.pop(key,None)


def offer(agent,state,door,snapshot):
    from backend.agent.context import scene_identity
    if not hasattr(agent,'manual_door_dialogues'):agent.manual_door_dialogues=ManualDoorDialogues()
    door_kind = (
        door.get('kind')
        or ('glass_sliding' if (door.get('glass_barrier_detected') or door.get('glass_hypothesis')) else 'unknown')
    )
    agent.manual_door_dialogues.offer(state.get('conversation_id'),door['id'],door_kind,
                                     scene_identity(agent.ros_node,snapshot),agent.ros_node.navigation.snapshot(),
                                     observed_portal_id=door.get('observed_portal_id'))
    lang = state.get('resolved_language') or 'pt-BR'
    if lang == 'en-US':
        if door.get('source') == 'rgbd_blocking_surface':
            state_description = 'I measured a blocking surface in the doorway'
        elif door.get('state', 'closed_hypothesis') == 'closed_hypothesis':
            state_description = 'The observed door appears closed'
        else:
            state_description = 'I still need to confirm whether this doorway is open'
        return (
            state_description + '; I did not start crossing. '
            'If a smart lock is registered, use Authorize Door outside chat. '
            'For manual opening, would you like to request human assistance or have me check a handle approach?'
        )
    if door.get('source') == 'rgbd_blocking_surface':
        state_description = 'Medi uma superfície no vão da porta'
    elif door.get('state','closed_hypothesis') == 'closed_hypothesis':
        state_description = 'A porta observada parece fechada'
    else:
        state_description = 'Ainda preciso confirmar a abertura da porta'
    return (state_description+'; não iniciei a travessia. '
        'Se houver um dispositivo cadastrado, use Autorizar porta para informar a senha fora da conversa. '
        'Para a abertura manual, prefere solicitar auxílio ou que eu verifique uma aproximação ao puxador? '
        'Só me aproximarei se conseguir medir o puxador e confirmar uma rota livre para a cadeira.')


def _send_inspection_view(agent,state,door,scene,dialogues,*,allow_surface=False,reobserve=None):
    """On explicit request, seek one camera view before the final approach."""
    import numpy as np
    from backend.agent.context import scene_identity
    from nara_handle_approach import inspection_candidates
    node=agent.ros_node;mapping=node.mapping;nav=node.navigation
    if not door:return None
    handle=door.get('handle')
    target=handle if handle and handle.get('source')=='visual_rgbd_foreground' else None
    if target is None and allow_surface:
        target=door
    if target is None:return None
    prepare=getattr(mapping,'_prepare_capture',None)
    follow=getattr(mapping,'start_handle_observation',None)
    if not callable(prepare) or not callable(follow):return None
    with getattr(mapping,'lock',nullcontext()):
        prepared=prepare()
    if prepared is None:return None
    packet,capture=prepared
    pose=[capture['x'],capture['y'],capture['yaw']]
    if capture['frame_id']!=scene['frame_id'] or not same_scene(scene,{**scene,'pose':pose}):return None
    x,y,yaw=pose;c,s=math.cos(yaw),math.sin(yaw)
    inverse_body=np.array([[c,s,0.,-c*x-s*y],[-s,c,0.,s*x-c*y],[0.,0.,1.,0.],[0.,0.,0.,1.]])
    with nav.lock:
        grid = None if nav.grid is None else nav.grid.copy()
        meta = None if nav.meta is None else dict(nav.meta)
    views=inspection_candidates(target,door.get('normal'),grid,meta,pose,
        inverse_body@packet[3],packet[2],(packet[0].shape[1],packet[0].shape[0]),
        visited=[v['camera_origin'] for v in door.get('handle_views', [])
                 if v.get('metric_consistent') is True and 'camera_origin' in v],
        context_points=door.get('surface_outline_3d'))
    for view in views[:6]:
        xyz=(view['x'],view['y'],view['yaw'])
        if node.stop_requested or node.motion_epoch!=state['motion_epoch']:return None
        cost,_=nav.path_cost(*xyz,expected_epoch=state['motion_epoch'],timeout=.8)
        if cost is None:continue
        if reobserve is not None and not reobserve(door['id']):
            return None
        current=scene_identity(node,mapping.snapshot(1))
        with node.lock:
            if node.stop_requested or nav.active or agent.exploration.active or not same_scene(scene,current):return None
            accepted,_=nav.send_nav2_goal(*xyz,expected_epoch=state['motion_epoch'])
            if not accepted:return None
            token=nav.token
            # This is a camera viewpoint using Nav2's ordinary goal checker.
            # The measurement worker validates visibility at the achieved pose.
            dialogues.approach(state.get('conversation_id'),current,
                {**view,'position_margin_m':.35,'yaw_margin_rad':.40},token,inspection=True)
        if not follow(door['id'],navigation_token=token,motion_epoch=state['motion_epoch'],at_viewpoint=True):
            with node.lock,nav.lock:
                if nav.token==token and nav.active:
                    nav.cancel(reason='Observação do puxador indisponível para a meta de inspeção')
            return 'Não consegui vincular a observação do puxador à nova meta. Interrompi a etapa de inspeção.'
        return ('Solicitei ao Nav2 uma nova vista do puxador. Vou medir a partir de outro ângulo antes da aproximação final. '
                'Ainda não confirmei a pegada.')
    return None


def execute(agent,state):
    from backend.agent.context import scene_identity,current_door_observations
    node=agent.ros_node;mapping=node.mapping;nav=node.navigation
    snapshot=mapping.snapshot(1);scene=scene_identity(node,snapshot)
    operation=pull_context(node,state.get('conversation_id'),scene)
    decision=state.get('manual_assistance_turn')
    dialogues=getattr(agent,'manual_door_dialogues',None)
    plan=state['action_plan']
    if operation or plan.door_assistance in {'confirm_grip','authorize_pull','continue_pull','release_arm'}:
        if not operation or not decision:
            return {'execution_result':'Não há uma operação de tração medida e configurada vinculada a esta resposta. Nenhuma tração foi autorizada.'}
        if operation['door_id']!=plan.target_id:
            return {'execution_result':'A resposta pertence a outra porta. Nenhuma tração foi autorizada.'}
        if dialogues is not None:
            dialogues.clear(state.get('conversation_id'))
        current = pull_scene(node, scene)
        if plan.door_assistance == 'status':
            return {'execution_result': operation['prompt']}
        try:
            result=node.manual_pull_session.apply(state.get('conversation_id'),current,
                decision['operation_id'],decision['revision'],plan.door_assistance)
            if plan.door_assistance == 'release_arm':
                release_hook = getattr(node, 'request_manual_pull_release', None)
                if callable(release_hook):
                    detail = release_hook(state.get('conversation_id'), decision['operation_id'], current)
                    if isinstance(detail, str) and detail.strip():
                        return {'execution_result': detail}
            return {'execution_result':result['prompt']}
        except (ValueError,KeyError) as exc:
            return {'execution_result':str(exc)+'. Nenhuma nova tração foi autorizada.'}
    lang = state.get('resolved_language') or 'pt-BR'
    pending=dialogues.context(state.get('conversation_id'),scene,nav.snapshot()) if dialogues else None
    if not pending or pending['door_id']!=plan.target_id:
        return {'execution_result':tr(lang,'Não há escolha pendente para essa porta. Indique novamente a porta observada.','There is no pending choice for that door. Please indicate the observed door again.')}
    if pending['invalidated']:
        dialogues.clear(state.get('conversation_id'))
        return {'execution_result':tr(lang,'A posição, o mapa ou a missão mudou desde a pergunta. Indique novamente a porta; nenhum movimento foi enviado.','Wheelchair position, map, or mission changed since my question. Please indicate the door again; no motion was sent.')}
    if plan.door_assistance=='cancel':
        if pending.get('stage') in {'approaching','inspecting'}:
            with node.lock,nav.lock:
                if nav.token!=pending.get('navigation_token'):
                    return {'execution_result':tr(lang,'A missão mudou antes do cancelamento; não cancelei outra navegação.','The mission changed before cancellation; I did not cancel another navigation.')}
                nav.cancel(reason='Aproximação ao puxador cancelada pela pessoa')
        dialogues.clear(state.get('conversation_id'))
        return {'execution_result':tr(lang,'Assistência à porta cancelada; não iniciarei outra etapa.','Door assistance canceled; I will not start another step.')}
    if pending.get('stage')=='approaching':
        return {'execution_result':tr(lang,'O Nav2 ainda está aproximando a cadeira do puxador da porta escolhida. Não confirmei chegada nem pegada.','Nav2 is still approaching the handle of the selected door. Arrival and grip are not yet confirmed.')}
    if pending.get('stage')=='inspecting':
        return {'execution_result':tr(lang,'O Nav2 está levando a cadeira a uma nova vista para medir o puxador. Aguarde a observação.','Nav2 is moving the wheelchair to a new viewpoint to measure the handle. Please wait for the observation.')}
    if pending.get('stage')=='at_handle':
        if scene.get('base_stationary') is not True:
            return {'execution_result':'Aguardo uma leitura recente da odometria para confirmar que a cadeira continua parada junto ao puxador.'}
        check = getattr(node, 'handle_preflight', None)
        if plan.door_assistance == 'status' and check is not None:
            return {'execution_result':check(plan.target_id, scene, pending['navigation_token'])}
        if plan.door_assistance == 'verify_grip':
            begin_grip = getattr(node, 'begin_manual_grip', None)
            if callable(begin_grip):
                reply = begin_grip(
                    state.get('conversation_id'), plan.target_id, scene, pending['navigation_token'],
                    observed_portal_id=pending.get('observed_portal_id'),
                )
                started_pull = pull_context(node, state.get('conversation_id'), scene)
                if started_pull is not None:
                    dialogues.clear(state.get('conversation_id'))
                    return {'execution_result': reply if isinstance(reply, str) and reply.strip() else started_pull['prompt']}
                if isinstance(reply, str) and reply.strip():
                    return {'execution_result': reply}
            if check is not None:
                return {'execution_result': check(plan.target_id, scene, pending['navigation_token'])}
            return {'execution_result':'A chegada junto ao puxador está confirmada com a cadeira parada, mas falta um adaptador de sensores de pegada configurado para iniciar a supervisão da tração. Nenhum movimento foi autorizado.'}
        return {'execution_result':'A chegada junto ao puxador foi confirmada pelo Nav2 e pela pose atual. Ainda não confirmei pegada nem autorizei deslocamento segurando a porta; essa etapa depende dos sensores e do adaptador de assistência.'}
    if plan.door_assistance=='status':
        return {'execution_result':tr(lang,'A porta continua aguardando sua escolha: auxílio ou verificação da aproximação ao puxador.','The door is still awaiting your choice: request assistance or check a handle approach.')}
    if plan.door_assistance=='request_help':
        if state.get('can_request_operator_help'):
            snapshot = mapping.snapshot(1)
            nav_snap = nav.snapshot()
            with node.lock:
                current = scene_identity(node, snapshot)
                registered = dialogues.request_operator_help(state.get('conversation_id'), plan.target_id,
                    current, nav_snap, node.robot_codename)
            if registered:
                return {'execution_result':tr(lang,'Registrei o pedido de ajuda para abrir a porta no painel do operador. Aguardo atendimento.','I logged the door-opening help request on the operator panel. Waiting for assistance.')}
            return {'execution_result':tr(lang,'Não consegui registrar este pedido. Confira a porta e o estado do operador antes de tentar novamente.','I could not register this request. Please check the door and operator status before trying again.')}
        dialogues.clear(state.get('conversation_id'))
        return {'execution_result':tr(lang,'Precisamos de auxílio para abrir a porta. Não há um canal de chamada configurado; não enviei uma mensagem a ninguém. Peça ajuda a alguém próximo. A cadeira permanece parada.','We need help to open the door. No call channel is configured, so no remote alert was sent. Please ask someone nearby; the wheelchair remains stopped.')}
    if node.stop_requested or node.motion_epoch!=state['motion_epoch']:
        return {'execution_result':'A parada está ativa; libere o controle antes de solicitar a aproximação ao puxador.'}
    if nav.active or agent.exploration.active:
        return {'execution_result':'Há outra missão ativa. Pare ou conclua essa missão antes da aproximação.'}
    observation = snapshot.get('status', {}).get('handle_observation', {})
    if (observation.get('door_id') == plan.target_id and observation.get('stage') == 'viewpoint'
            and observation.get('navigation_token') == pending.get('navigation_token') == nav.token
            and observation.get('state') in {'following_approach', 'capture_queued', 'analyzing', 'awaiting_retry'}):
        return {'execution_result':'Estou medindo o puxador neste ângulo. A cadeira permanece parada durante a análise.'}
    visible={d['id'] for d in current_door_observations(mapping,snapshot)
             if d.get('state') in {'closed_hypothesis','unknown_hypothesis'}}
    from nara_handle_approach import resolve_handle_reference
    with getattr(mapping,'lock',nullcontext()):
        snapshot=mapping.snapshot(1)
        handle=resolve_handle_reference(snapshot,plan.target_id,nav.frame,
            anchor_poses=getattr(mapping,'slam_poses',None))
        door=next((d for d in snapshot.get('closed_doors',[]) if d['id']==plan.target_id),None)
    current_door = door if plan.target_id in visible else None
    corroborates = getattr(mapping, 'corroborates_handle_door', None)
    if plan.door_assistance == 'inspect_viewpoint':
        reobserve = None
        if (current_door is None and door and door.get('handle')
                and door.get('handle_conflict_stamp_s') is None
                and callable(corroborates) and corroborates(plan.target_id)):
            current_door = door
            reobserve = corroborates
        inspection = _send_inspection_view(agent, state, current_door, scene, dialogues,
                                           allow_surface=reobserve is None,reobserve=reobserve)
        return {'execution_result':inspection or
            'Ainda não confirmei uma posição diferente com visão do batente e espaço para a cadeira. A cadeira permanece parada.'}
    needs_corroboration = plan.target_id not in visible
    if needs_corroboration and handle and (not callable(corroborates) or not corroborates(plan.target_id)):
        handle = None
    if not handle or handle.get('multi_view_count',0)<3:
        inspection=_send_inspection_view(agent,state,current_door,scene,dialogues)
        if inspection:return {'execution_result':inspection}
        queued=mapping.request_event('requested_door_handle',f'{plan.target_id}:handle:{time.monotonic():.3f}',target_id=plan.target_id)
        observation='Solicitei uma observação' if queued else 'Não consegui agendar outra observação agora; aguarde a análise ou a disponibilidade dos sensores'
        return {'execution_result':'Ainda não tenho o puxador medido em vistas independentes. '+observation+
            '; a profundidade atrás do vidro não serve como posição do puxador. Nenhum movimento foi enviado.'}
    from nara_handle_approach import candidates,preapproach_pose,reach_profile
    profile=reach_profile()
    if profile is None:
        return {'execution_result':'O puxador foi observado, mas falta configurar o alcance da ocupante para uma aproximação. Não vou presumir o alcance do braço.'}
    if snapshot.get('frame_id')!=nav.frame or snapshot.get('persistence',{}).get('localization')=='awaiting_slam_relocalization':
        return {'execution_result':'Aguarde a localização do puxador no mesmo mapa usado pelo Nav2.'}
    with nav.lock:
        options=candidates(handle,nav.grid,nav.meta,scene['pose'],profile,normal=door.get('normal'))
    goal=None;deadline=time.monotonic()+5.
    for option in options:
        if node.stop_requested or node.motion_epoch!=state['motion_epoch']:break
        remaining=deadline-time.monotonic()
        if remaining<=.05:break
        final = (option['x'], option['y'], option['yaw'])
        stage_pose = option.get('preapproach_pose')
        limits = ({'arrival_tolerance': (option['position_margin_m'], option['yaw_margin_rad'])}
                  if option.get('arm_path_checked') else {})
        if stage_pose:
            limits.setdefault('arrival_tolerance', (.02, .02))
            staging_checks = {'require_local_clearance': True} if option.get('arm_path_checked') else {}
            cost, _ = nav.path_cost(*stage_pose, expected_epoch=state['motion_epoch'],
                                    timeout=min(.8, remaining), **limits, **staging_checks)
            remaining = deadline - time.monotonic()
            if cost is None or remaining <= .05:
                continue
            limits['start_pose'] = stage_pose
        cost, _ = nav.path_cost(*final, expected_epoch=state['motion_epoch'], timeout=min(.8,remaining), **limits)
        if cost is not None:goal=option;break
    if goal is None:
        return {'execution_result':'Não confirmei uma posição alcançável junto ao puxador com espaço observado para toda a cadeira. Nenhum movimento foi enviado.'}
    with getattr(mapping,'lock',nullcontext()):
        latest = mapping.snapshot(1)
        refreshed = resolve_handle_reference(latest, plan.target_id, nav.frame,
                                             anchor_poses=getattr(mapping, 'slam_poses', None))
        reobserved = not needs_corroboration or (refreshed is not None and corroborates(plan.target_id))
    current=scene_identity(node,latest)
    with node.lock:
        if node.stop_requested or nav.active or agent.exploration.active or not same_scene(scene,current):
            return {'execution_result':'A aproximação foi interrompida porque a missão, a posição ou o mapa mudou.'}
        if latest.get('sensor_age_s') is None or latest['sensor_age_s'] > 2. or refreshed is None or not reobserved:
            return {'execution_result':'A observação do puxador deixou de ser atual durante o planejamento.'}
        if math.dist(handle['position'], refreshed['position']) > .01:
            return {'execution_result':'A posição medida do puxador mudou durante o planejamento. Preciso reavaliar a aproximação.'}
        with nav.lock:
            distance = goal.get('preapproach_distance_m', profile.get('staging_distance_m', .4))
            if preapproach_pose(goal, nav.grid, nav.meta, distance_m=distance) is None:
                return {'execution_result':'O espaço observado mudou durante o planejamento. Preciso reavaliar a chegada ao puxador.'}
        if goal.get('preapproach_pose') and goal.get('arm_path_checked'):
            accepted, reason = nav.send_handle_approach(
                tuple(goal['preapproach_pose']), (goal['x'],goal['y'],goal['yaw']),
                expected_epoch=state['motion_epoch'])
        elif goal.get('preapproach_pose'):
            tree=os.getenv('NARA_HANDLE_NAV_ROUTE_BT')
            if not tree or not callable(getattr(nav,'send_nav2_route',None)):
                return {'execution_result':'Falta configurar a missão Nav2 por poses para essa aproximação. Nenhum movimento foi enviado.'}
            accepted,reason=nav.send_nav2_route([tuple(goal['preapproach_pose']),
                (goal['x'],goal['y'],goal['yaw'])],expected_epoch=state['motion_epoch'],behavior_tree=tree)
        else:
            tree = os.getenv('NARA_HANDLE_NAV_BT')
            if not tree and goal.get('arm_path_checked'):
                tree = str(Path(__file__).resolve().parents[2] /
                           'nara-sim/src/smartwheelchair/config/handle_approach.xml')
            extra = {'behavior_tree': tree} if tree else {}
            accepted,reason=nav.send_nav2_goal(goal['x'],goal['y'],goal['yaw'],expected_epoch=state['motion_epoch'],**extra)
        token = None
        if accepted:
            with nav.lock:
                token = getattr(nav, 'token', None)
                dialogues.approach(state.get('conversation_id'), scene, goal, token)
    if accepted:
        # Call mapping outside node.lock and nav.lock to prevent nav.lock <-> mapping.lock deadlock.
        follow = getattr(mapping, 'start_handle_observation', None)
        if callable(follow):
            follow(plan.target_id, navigation_token=token, motion_epoch=state['motion_epoch'])
    if not accepted:return {'execution_result':'Não iniciei a aproximação ao puxador: '+reason}
    # Arrival and gripping are separate operations; this cannot open a leaf or
    # authorize travel with an outstretched arm merely by sending a Nav2 goal.
    return {'execution_result':'Enviei ao Nav2 uma aproximação ao puxador medido, conforme o perfil de alcance configurado. Aguarde a confirmação da chegada. A abertura ainda não foi confirmada; ainda não autorizei movimento com a mão na porta.'}
