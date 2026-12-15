"""Conversation-bound consent for measured, supervised pull segments.

No ROS publishers, model calls, simulator poses or actuator bypasses. The robot
adapter feeds measured grip/force and consumes tick() only through its separately
verified final writer. Missing adapter/configuration never grants movement.
"""
import copy
import math
import threading
import time
import uuid

from core.manual_pull import ManualPull


class ManualPullSession:
    def __init__(self,limits,*,clock=time.monotonic,consent_ttl_s=120.):
        if not math.isfinite(consent_ttl_s) or not 0<consent_ttl_s<=120:raise ValueError('Invalid consent lifetime')
        self.clock=clock;self.ttl=consent_ttl_s;self.lock=threading.RLock()
        self.pull=ManualPull(limits,clock=clock);self.operation=None;self.consent_token=None
        self.released_receipts={}

    @property
    def active(self):
        """Reserve base motion until measured release, including fault/finish."""
        with self.lock:return self.operation is not None

    def interrupt(self,reason):
        """Independent robot/final-writer veto, never a model permission."""
        with self.lock:
            self.pull.interrupt(reason);self._sync()

    def begin(self,owner,scene,door_id,distance_m,*,observed_portal_id=None):
        if not isinstance(door_id,str) or not door_id:raise ValueError('Observed door id required')
        pose=scene.get('pose')
        if not isinstance(pose,(list,tuple)) or len(pose)!=3 or not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in pose):raise ValueError('Localized base pose required')
        with self.lock:
            if self.operation is not None:raise ValueError('Release the previous assisted operation first')
            self.pull.begin(owner,scene,distance_m)
            self.released_receipts.pop(owner,None)
            self.operation={'id':uuid.uuid4().hex,'owner':owner,'door_id':door_id,
                'observed_portal_id':observed_portal_id,'segment_index':1,'release_requested':False,
                'scene':copy.deepcopy(scene),'created_at':self.clock(),'revision':1,'state':self.pull.state}
            self.consent_token=None
            return self.context(owner,scene)

    def _sync(self):
        if self.operation and self.operation['state']!=self.pull.state:
            self.operation['state']=self.pull.state;self.operation['revision']+=1
            if self.pull.state!='awaiting_consent':self.consent_token=None

    def prepare_next_segment(self,owner,scene,operation_id,distance_m,*,base_stopped):
        """The robot adapter may prepare another segment after a measured stop."""
        with self.lock:
            item = self.operation
            if (item is None or item['id'] != operation_id or not self._current(owner,scene)
                    or self.pull.state != 'complete' or base_stopped is not True
                    or not self.pull.snapshot(owner)['grip_confirmed']):
                raise ValueError('New segment requires the completed operation, recent grip and stopped base')
            self.pull.begin(owner,scene,distance_m)
            item.update(scene=copy.deepcopy(scene),created_at=self.clock(),
                        segment_index=item.get('segment_index',1)+1,release_requested=False)
            self._sync()
            return self.context(owner,scene)

    def _current(self,owner,scene):
        item=self.operation
        if item is None or item['owner']!=owner:return False
        invalid=self.pull.identity(scene)!=self.pull.scene
        invalid|=scene.get('stop_latched') is True or scene.get('navigation_active') is True
        if 'navigation_token' in item['scene']:
            invalid|=scene.get('navigation_token')!=item['scene']['navigation_token']
        pose=scene.get('pose')
        invalid|=not isinstance(pose,(list,tuple)) or len(pose)!=3
        if not invalid:invalid|=not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in pose)
        # Expected displacement is allowed only while/after this authorized
        # segment. Moving elsewhere while answering a question invalidates it.
        if self.pull.state in {'awaiting_grip','awaiting_consent'}:
            a=item['scene'].get('pose');b=scene.get('pose')
            if not invalid:
                invalid|=math.dist(a[:2],b[:2])>.1 or abs(math.atan2(math.sin(a[2]-b[2]),math.cos(a[2]-b[2])))>.1
            invalid|=self.clock()-item['created_at']>self.ttl
        if invalid:
            self.pull.cancel(owner);self._sync();return False
        return True

    def context(self,owner,scene):
        with self.lock:
            if self.operation is None or self.operation['owner']!=owner:return None
            valid=self._current(owner,scene);self._sync();item=self.operation
            data=self.pull.snapshot(owner)
            if data['state']=='awaiting_consent' and not data['grip_confirmed']:
                self.pull.interrupt('O retorno da pegada ficou indisponível; a autorização anterior foi invalidada')
                self._sync();data=self.pull.snapshot(owner)
            state=data['state'];choices=['status','cancel']
            if valid and state=='awaiting_grip':choices.insert(0,'confirm_grip')
            if valid and state=='awaiting_consent' and data['grip_confirmed']:choices.insert(0,'authorize_pull')
            if valid and state=='complete':
                if not item.get('release_requested'):
                    choices.insert(0,'release_arm')
                    if data['grip_confirmed'] and scene.get('base_stationary') is not False:
                        choices.insert(0,'continue_pull')
            elif state=='interrupted' and not item.get('release_requested') and scene.get('navigation_active') is not True:
                choices.insert(0,'release_arm')
            if item.get('release_requested') and state in {'complete','interrupted'}:
                prompt=('Pedido de soltura e recolhimento registrado. A cadeira permanece parada aguardando '
                        'a confirmação pelos sensores da separação e do recolhimento do braço para liberar a condução normal.')
            else:
                prompt={
                    'awaiting_grip':'Segure o puxador e confirme quando estiver segurando com firmeza. A cadeira permanece parada.',
                    'awaiting_consent':f'Pegada medida e confirmada. Posso puxar a porta deslocando a cadeira devagar por até {self.pull.distance:.2f} m?',
                    'pulling':'O trecho autorizado está em andamento, sob supervisão de pegada e força.',
                    'complete':'O trecho autorizado terminou. Você pode solicitar mais um trecho (com nova confirmação) ou pedir a soltura e o recolhimento do braço para voltar à condução normal.',
                    'interrupted':'A assistência foi interrompida: '+data['detail'],
                }.get(state,data['detail'])
            return {**data,'operation_id':item['id'],'revision':item['revision'],'door_id':item['door_id'],
                'observed_portal_id':item.get('observed_portal_id'),'segment_index':item.get('segment_index',1),
                'release_requested':bool(item.get('release_requested')),
                'stage':state,'choices':choices,'invalidated':not valid,'prompt':prompt}

    def apply(self,owner,scene,operation_id,revision,choice,*,next_distance_m=None):
        with self.lock:
            context=self.context(owner,scene)
            allow_interrupted_release=(choice=='release_arm' and context and context['stage']=='interrupted'
                                       and scene.get('navigation_active') is not True)
            if (not context or (context['invalidated'] and not allow_interrupted_release)
                    or operation_id!=context['operation_id'] or revision!=context['revision']):
                raise ValueError('A operação mudou durante a resposta; nenhuma nova tração foi autorizada')
            if choice not in context['choices']:raise ValueError('Essa etapa não aceita a escolha solicitada')
            if choice=='cancel':self.pull.cancel(owner)
            elif choice=='confirm_grip':
                self.consent_token=self.pull.confirm_grip(owner,scene)
            elif choice=='authorize_pull':
                self.pull.authorize(owner,scene,self.consent_token,confirmed=True)
                self.consent_token=None
            elif choice=='continue_pull':
                if scene.get('base_stationary') is not True:
                    raise ValueError('A cadeira precisa estar parada com odometria recente antes de preparar outro trecho')
                distance = self.pull.distance if next_distance_m is None else next_distance_m
                return self.prepare_next_segment(owner,scene,operation_id,distance,base_stopped=True)
            elif choice=='release_arm':
                # Language can request arm release; only measured separation,
                # retraction and stopped base via confirm_release() unlock the base.
                self.operation['release_requested']=True
                self.operation['revision']+=1
            self._sync()
            return self.context(owner,scene)

    def released_receipt(self, owner):
        """Return recent sensor-verified release receipt for this owner, if any."""
        if not owner:
            return None
        with self.lock:
            item = self.released_receipts.get(owner)
            if item is None:
                return None
            at, notice = item
            if self.clock() - at > self.ttl:
                self.released_receipts.pop(owner, None)
                return None
            return copy.deepcopy(notice)

    def assistance_notice(self, owner, scene):
        """Return ownership and the current sensor-backed notice, if one exists."""
        with self.lock:
            data = self.context(owner, scene)
            if data is None:
                receipt = self.released_receipt(owner)
                if receipt is not None:
                    return True, receipt
                return False, None
            if data['stage'] == 'interrupted':
                stage, text = 'pull_interrupted', data['prompt']
            elif (data['stage'] == 'awaiting_grip' and not data['invalidated']
                  and data['grip_confirmed'] and scene.get('base_stationary') is True):
                stage = 'grip_ready'
                text = ('Os sensores indicam uma pegada firme no puxador. A cadeira permanece parada. '
                        'Confirme se você está segurando com firmeza.')
            elif (data['stage'] == 'complete' and not data['invalidated']
                  and not data.get('release_requested') and scene.get('base_stationary') is True):
                stage = 'pull_segment_complete'
                text = ('O trecho autorizado de tração terminou e a cadeira está parada. '
                        'Deseja puxar mais um trecho (com nova confirmação) ou soltar e recolher o braço?')
            else:
                return True, None
            origin = self.operation['scene']
            notice = {'id':f"{data['operation_id']}:{data['revision']}:{stage}", 'stage':stage, 'text':text,
                      'navigation_token':origin.get('navigation_token'), 'motion_epoch':origin['epoch']}
            return True, notice

    def telemetry_snapshot(self):
        """Read-only scalar telemetry for sensors query and explainability."""
        with self.lock:
            item = self.operation
            fb = self.pull.feedback
            age = max(0., self.clock() - fb['at']) if fb else None
            valid_fb = bool(fb and fb.get('valid'))
            fault = None
            if self.pull.feedback_fault:
                fault = {**self.pull.feedback_fault, 'violations': list(self.pull.feedback_fault['violations'])}
            return {
                'active': item is not None,
                'stage': self.pull.state if item is not None else 'idle',
                'door_id': item['door_id'] if item is not None else None,
                'observed_portal_id': item.get('observed_portal_id') if item is not None else None,
                'segment_index': item.get('segment_index', 0) if item is not None else 0,
                'release_requested': bool(item.get('release_requested')) if item is not None else False,
                'distance_m': self.pull.distance,
                'grip_confirmed': self.pull._sensors_ready(),
                'force_n': round(float(fb['force_n']), 3) if valid_fb else None,
                'torque_nm': round(float(fb['torque_nm']), 3) if valid_fb else None,
                'hand_error_m': round(float(fb['hand_error_m']), 4) if valid_fb else None,
                'feedback_age_s': round(age, 3) if age is not None else None,
                'feedback_fault': fault,
                'detail': self.pull.detail,
            }

    def observe(self,**feedback):
        with self.lock:self.pull.observe(**feedback);self._sync()

    def tick(self,scene,**measured_motion):
        with self.lock:
            if self.operation is None:return 0.
            if not self._current(self.operation['owner'],scene):return 0.
            speed=self.pull.tick(scene,**measured_motion);self._sync();return speed

    def confirm_release(self,owner,scene,operation_id,*,separated,retracted,base_stopped):
        """Robot-adapter feedback, never an LLM-selectable release/unlock tool."""
        with self.lock:
            data=self.context(owner,scene)
            if not data or data['operation_id']!=operation_id:raise ValueError('Release belongs to another operation')
            if data['stage'] not in {'complete','interrupted'}:raise ValueError('Stop traction before releasing')
            if separated is not True or retracted is not True or base_stopped is not True:raise ValueError('Measured separation, retraction and stopped base are required')
            origin = copy.deepcopy(self.operation['scene'])
            door_id = self.operation['door_id']
            observed_portal_id = self.operation.get('observed_portal_id')
            self.operation=None;self.consent_token=None
            if len(self.released_receipts) >= 64:
                self.released_receipts.pop(next(iter(self.released_receipts)))
            self.released_receipts[owner] = (self.clock(), {
                'id': f'{operation_id}:pull_released',
                'stage': 'pull_released',
                'door_id': door_id,
                'observed_portal_id': observed_portal_id,
                'text': ('A soltura e o recolhimento do braço foram confirmados pelos sensores com a cadeira parada. '
                         'Quando quiser, peça para verificar e atravessar a porta.'),
                'navigation_token': origin.get('navigation_token'),
                'motion_epoch': origin.get('epoch'),
            })
