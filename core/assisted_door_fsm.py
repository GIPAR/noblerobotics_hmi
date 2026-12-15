"""Deterministic, single-token Assisted-Door State Machine.

Coordinates the end-to-end assisted door lifecycle without granting any
velocity, Nav2, or actuator authority to LLM/VLM components. Safety invariants
(separate grip vs. traction consent, single-use cryptographic consent tokens,
scene/epoch/map invalidation, arm retraction interlock, independent aperture
confirmation, and fail-closed zero-motion transitions) are enforced purely
deterministically.
"""
from dataclasses import dataclass
from enum import Enum
import math
import secrets
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple


class AssistedDoorState(str, Enum):
    IDLE = 'IDLE'
    DOOR_BLOCKED = 'DOOR_BLOCKED'
    AWAITING_USER_CHOICE = 'AWAITING_USER_CHOICE'
    HELP_REQUESTED = 'HELP_REQUESTED'
    OBSERVING_HANDLE = 'OBSERVING_HANDLE'
    APPROACHING_HANDLE = 'APPROACHING_HANDLE'
    AT_HANDLE = 'AT_HANDLE'
    GRIP_PREFLIGHT = 'GRIP_PREFLIGHT'
    GRIP_CONFIRMED = 'GRIP_CONFIRMED'
    AWAITING_PULL_CONSENT = 'AWAITING_PULL_CONSENT'
    PULLING_SEGMENT = 'PULLING_SEGMENT'
    RELEASING_ARM = 'RELEASING_ARM'
    CONFIRMING_OPENING = 'CONFIRMING_OPENING'
    CROSSING = 'CROSSING'
    COMPLETED = 'COMPLETED'
    VETOED = 'VETOED'
    CANCELLED = 'CANCELLED'


TERMINAL_STATES = frozenset({
    AssistedDoorState.COMPLETED,
    AssistedDoorState.VETOED,
    AssistedDoorState.CANCELLED,
})

ALLOWED_TRANSITIONS: Dict[AssistedDoorState, frozenset] = {
    AssistedDoorState.IDLE: frozenset({AssistedDoorState.DOOR_BLOCKED}),
    AssistedDoorState.DOOR_BLOCKED: frozenset({
        AssistedDoorState.AWAITING_USER_CHOICE,
        AssistedDoorState.VETOED,
        AssistedDoorState.CANCELLED,
    }),
    AssistedDoorState.AWAITING_USER_CHOICE: frozenset({
        AssistedDoorState.HELP_REQUESTED,
        AssistedDoorState.OBSERVING_HANDLE,
        AssistedDoorState.APPROACHING_HANDLE,
        AssistedDoorState.VETOED,
        AssistedDoorState.CANCELLED,
    }),
    AssistedDoorState.HELP_REQUESTED: frozenset({
        AssistedDoorState.CONFIRMING_OPENING,
        AssistedDoorState.VETOED,
        AssistedDoorState.CANCELLED,
    }),
    AssistedDoorState.OBSERVING_HANDLE: frozenset({
        AssistedDoorState.APPROACHING_HANDLE,
        AssistedDoorState.AWAITING_USER_CHOICE,
        AssistedDoorState.VETOED,
        AssistedDoorState.CANCELLED,
    }),
    AssistedDoorState.APPROACHING_HANDLE: frozenset({
        AssistedDoorState.AT_HANDLE,
        AssistedDoorState.AWAITING_USER_CHOICE,
        AssistedDoorState.VETOED,
        AssistedDoorState.CANCELLED,
    }),
    AssistedDoorState.AT_HANDLE: frozenset({
        AssistedDoorState.GRIP_PREFLIGHT,
        AssistedDoorState.AWAITING_USER_CHOICE,
        AssistedDoorState.VETOED,
        AssistedDoorState.CANCELLED,
    }),
    AssistedDoorState.GRIP_PREFLIGHT: frozenset({
        AssistedDoorState.GRIP_CONFIRMED,
        AssistedDoorState.RELEASING_ARM,
        AssistedDoorState.AWAITING_USER_CHOICE,
        AssistedDoorState.VETOED,
        AssistedDoorState.CANCELLED,
    }),
    AssistedDoorState.GRIP_CONFIRMED: frozenset({
        AssistedDoorState.AWAITING_PULL_CONSENT,
        AssistedDoorState.RELEASING_ARM,
        AssistedDoorState.VETOED,
    }),
    AssistedDoorState.AWAITING_PULL_CONSENT: frozenset({
        AssistedDoorState.PULLING_SEGMENT,
        AssistedDoorState.RELEASING_ARM,
        AssistedDoorState.VETOED,
    }),
    AssistedDoorState.PULLING_SEGMENT: frozenset({
        AssistedDoorState.GRIP_CONFIRMED,
        AssistedDoorState.RELEASING_ARM,
        AssistedDoorState.VETOED,
    }),
    AssistedDoorState.RELEASING_ARM: frozenset({
        AssistedDoorState.CONFIRMING_OPENING,
        AssistedDoorState.VETOED,
        AssistedDoorState.CANCELLED,
    }),
    AssistedDoorState.CONFIRMING_OPENING: frozenset({
        AssistedDoorState.CROSSING,
        AssistedDoorState.AWAITING_USER_CHOICE,
        AssistedDoorState.VETOED,
        AssistedDoorState.CANCELLED,
    }),
    AssistedDoorState.CROSSING: frozenset({
        AssistedDoorState.COMPLETED,
        AssistedDoorState.VETOED,
        AssistedDoorState.CANCELLED,
    }),
    AssistedDoorState.COMPLETED: frozenset({AssistedDoorState.IDLE}),
    AssistedDoorState.VETOED: frozenset({AssistedDoorState.IDLE}),
    AssistedDoorState.CANCELLED: frozenset({AssistedDoorState.IDLE}),
}


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_pose(pose: Any) -> bool:
    return (isinstance(pose, (list, tuple)) and len(pose) == 3
            and all(_finite_number(v) for v in pose))


@dataclass(frozen=True)
class SceneContext:
    map_id: str
    frame_id: str
    generation: int
    motion_epoch: int
    navigation_token: Optional[int] = None
    stop_latched: bool = False
    navigation_active: bool = False
    localized: bool = True
    pose: Optional[Tuple[float, float, float]] = None

    @classmethod
    def coerce(cls, scene: Any) -> 'SceneContext':
        if isinstance(scene, cls):
            return scene
        if not isinstance(scene, dict):
            raise ValueError('Scene context must be a SceneContext or dict')
        map_id = scene.get('map_id')
        frame_id = scene.get('frame_id')
        generation = scene.get('generation')
        epoch = scene.get('motion_epoch', scene.get('epoch'))
        if (not isinstance(map_id, str) or not map_id
                or not isinstance(frame_id, str) or not frame_id
                or isinstance(generation, bool) or not isinstance(generation, int)
                or isinstance(epoch, bool) or not isinstance(epoch, int)):
            raise ValueError('Localized scene requires map_id, frame_id, generation, and motion_epoch')
        pose = scene.get('pose')
        parsed_pose = None
        if pose is not None:
            if not _valid_pose(pose):
                raise ValueError('Scene pose must be a finite 3-tuple (x, y, yaw)')
            parsed_pose = (float(pose[0]), float(pose[1]), float(pose[2]))
        nav_token = scene.get('navigation_token')
        if nav_token is not None and (isinstance(nav_token, bool) or not isinstance(nav_token, int)):
            raise ValueError('navigation_token must be an integer or None')
        return cls(
            map_id=map_id,
            frame_id=frame_id,
            generation=generation,
            motion_epoch=epoch,
            navigation_token=nav_token,
            stop_latched=bool(scene.get('stop_latched', False)),
            navigation_active=bool(scene.get('navigation_active', False)),
            localized=bool(scene.get('localized', True)),
            pose=parsed_pose,
        )


@dataclass(frozen=True)
class AssistedDoorConfig:
    required_handle_views: int = 3
    max_arrival_pos_error_m: float = 0.05
    max_arrival_yaw_error_rad: float = 0.08
    min_grip_stable_s: float = 0.30
    max_segment_distance_m: float = 0.60
    max_speed_mps: float = 0.08
    max_slip_m: float = 0.08
    min_passage_width_m: float = 1.03
    consent_ttl_s: float = 120.0
    help_ttl_s: float = 120.0
    max_sensor_hold_s: float = 2.0
    max_approach_replans: int = 1
    max_preflight_reobservations: int = 1

    def __post_init__(self):
        if (isinstance(self.required_handle_views, bool)
                or not isinstance(self.required_handle_views, int)
                or self.required_handle_views < 1):
            raise ValueError('required_handle_views must be >= 1')
        if not (_finite_number(self.max_arrival_pos_error_m) and self.max_arrival_pos_error_m > 0):
            raise ValueError('max_arrival_pos_error_m must be > 0')
        if not (_finite_number(self.max_arrival_yaw_error_rad) and self.max_arrival_yaw_error_rad > 0):
            raise ValueError('max_arrival_yaw_error_rad must be > 0')
        if not (_finite_number(self.max_speed_mps) and 0 < self.max_speed_mps <= 0.08):
            raise ValueError('max_speed_mps must be in (0, 0.08]')
        if not (_finite_number(self.max_segment_distance_m) and 0 < self.max_segment_distance_m <= 0.60):
            raise ValueError('max_segment_distance_m must be in (0, 0.60]')
        if not (_finite_number(self.min_grip_stable_s) and self.min_grip_stable_s >= 0.30):
            raise ValueError('min_grip_stable_s must be >= 0.30 s')
        if not (_finite_number(self.max_slip_m) and self.max_slip_m > 0):
            raise ValueError('max_slip_m must be > 0')
        if not (_finite_number(self.min_passage_width_m) and self.min_passage_width_m > 0):
            raise ValueError('min_passage_width_m must be > 0')
        if not (_finite_number(self.consent_ttl_s) and 0 < self.consent_ttl_s <= 120.0):
            raise ValueError('consent_ttl_s must be in (0, 120.0]')
        if not (_finite_number(self.help_ttl_s) and self.help_ttl_s > 0):
            raise ValueError('help_ttl_s must be > 0')
        if not (_finite_number(self.max_sensor_hold_s) and self.max_sensor_hold_s > 0):
            raise ValueError('max_sensor_hold_s must be > 0')
        if (isinstance(self.max_approach_replans, bool)
                or not isinstance(self.max_approach_replans, int)
                or self.max_approach_replans < 0):
            raise ValueError('max_approach_replans must be >= 0')
        if (isinstance(self.max_preflight_reobservations, bool)
                or not isinstance(self.max_preflight_reobservations, int)
                or self.max_preflight_reobservations < 0):
            raise ValueError('max_preflight_reobservations must be >= 0')


class AssistedDoorFSM:
    """Single-token deterministic state machine for assisted door opening & crossing."""

    def __init__(self, config: Optional[AssistedDoorConfig] = None, *, clock=time.monotonic):
        self.config = config or AssistedDoorConfig()
        self.clock = clock
        self.lock = threading.RLock()
        self._init_idle()

    def _init_idle(self):
        self.state = AssistedDoorState.IDLE
        self.mission_id: Optional[str] = None
        self._mission_token: Optional[str] = None
        self.revision: int = 0
        self.owner: Optional[str] = None
        self.door_id: Optional[str] = None
        self.door_kind: str = 'unknown'
        self.observed_portal_id: Optional[str] = None
        self.bound_scene: Optional[SceneContext] = None
        self.created_at: Optional[float] = None
        self.state_entered_at: Optional[float] = None
        self.handle_view_count: int = 0
        self.views_ready: bool = False
        self.approach_replans: int = 0
        self.preflight_reobservations: int = 0
        self.preflight_passed: bool = False
        self.arm_deployed: bool = False
        self.grip_confirmed: bool = False
        self.grip_stable: bool = False
        self._pull_consent_token: Optional[str] = None
        self._consent_requested_at: Optional[float] = None
        self.pull_consent_granted: bool = False
        self.pull_direction: int = 1
        self.planned_distance_m: Optional[float] = None
        self.planned_speed_mps: float = 0.0
        self.commanded_speed_mps: float = 0.0
        self.segment_index: int = 0
        self.segment_complete: bool = False
        self.cumulative_travel_m: float = 0.0
        self.cumulative_opening_m: float = 0.0
        self.help_request_id: Optional[str] = None
        self.help_acknowledged: bool = False
        self.help_acknowledged_by: Optional[str] = None
        self.opening_confirmed: bool = False
        self.measured_clear_width_m: Optional[float] = None
        self.sensor_hold: bool = False
        self.sensor_hold_reason: Optional[str] = None
        self.sensor_hold_since: Optional[float] = None
        self.interrupted_fault: Optional[str] = None
        self.cancel_pending_release: bool = False
        self.last_veto: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self.notices: List[Dict[str, Any]] = []

    @property
    def active(self) -> bool:
        with self.lock:
            return self.state not in TERMINAL_STATES and self.state != AssistedDoorState.IDLE

    @property
    def traction_allowed(self) -> bool:
        with self.lock:
            return (
                self.state == AssistedDoorState.PULLING_SEGMENT
                and self.grip_confirmed
                and self.grip_stable
                and self.pull_consent_granted
                and not self.segment_complete
                and not self.sensor_hold
                and self.interrupted_fault is None
                and self.bound_scene is not None
                and not self.bound_scene.stop_latched
            )

    @property
    def navigation_allowed(self) -> bool:
        with self.lock:
            return (
                self.state in {AssistedDoorState.APPROACHING_HANDLE, AssistedDoorState.CROSSING}
                and not self.arm_deployed
                and not self.sensor_hold
                and self.interrupted_fault is None
                and (self.state != AssistedDoorState.CROSSING or self.opening_confirmed)
            )

    def _transition(self, target: AssistedDoorState, *, detail: str = '', emit_notice: Optional[str] = None):
        if target not in ALLOWED_TRANSITIONS[self.state]:
            raise ValueError(f'Invalid transition: {self.state.value} -> {target.value}')
        prev = self.state
        now = self.clock()
        self.state = target
        self.revision += 1
        self.state_entered_at = now
        # Fail-closed zero-motion invariant on every transition out of active pull.
        if target != AssistedDoorState.PULLING_SEGMENT:
            self.commanded_speed_mps = 0.0
            self.pull_consent_granted = False
            self.segment_complete = False
        if target != AssistedDoorState.AWAITING_PULL_CONSENT:
            self._pull_consent_token = None
            self._consent_requested_at = None
        if target in {AssistedDoorState.CONFIRMING_OPENING, AssistedDoorState.COMPLETED, AssistedDoorState.CANCELLED}:
            self.arm_deployed = False
        self.history.append({
            'from': prev.value,
            'to': target.value,
            'revision': self.revision,
            'detail': detail,
            'monotonic_s': round(now, 6),
        })
        if len(self.history) > 128:
            self.history = self.history[-128:]
        if emit_notice:
            self._add_notice(emit_notice, detail)

    def _add_notice(self, stage: str, text: str):
        notice = {
            'id': f'{self.mission_id}:{self.revision}:{stage}',
            'mission_id': self.mission_id,
            'revision': self.revision,
            'stage': stage,
            'text': text,
            'motion_epoch': self.bound_scene.motion_epoch if self.bound_scene else None,
            'navigation_token': self.bound_scene.navigation_token if self.bound_scene else None,
            'monotonic_s': round(self.clock(), 6),
        }
        self.notices.append(notice)
        if len(self.notices) > 64:
            self.notices = self.notices[-64:]

    def _record_veto(self, code: str, reason: str, *, from_state: Optional[AssistedDoorState] = None):
        self.last_veto = {
            'code': code,
            'reason': reason,
            'from_state': (from_state or self.state).value,
            'mission_id': self.mission_id,
            'revision': self.revision,
            'monotonic_s': round(self.clock(), 6),
            'timestamp_s': round(time.time(), 6),
        }

    def _fail_closed(self, code: str, reason: str):
        """Enforce zero velocity and transition safely to RELEASING_ARM or VETOED."""
        self.commanded_speed_mps = 0.0
        self._pull_consent_token = None
        self.pull_consent_granted = False
        self.interrupted_fault = code
        origin_state = self.state
        self._record_veto(code, reason, from_state=origin_state)
        if self.state in TERMINAL_STATES or self.state == AssistedDoorState.IDLE:
            return
        if self.arm_deployed:
            if self.state != AssistedDoorState.RELEASING_ARM:
                self._transition(AssistedDoorState.RELEASING_ARM, detail=reason, emit_notice='arm_release_required')
        else:
            self._transition(AssistedDoorState.VETOED, detail=reason, emit_notice='mission_vetoed')

    def _check_owner_and_revision(self, owner: str, revision: Optional[int] = None,
                                  mission_token: Optional[str] = None):
        if not owner or owner != self.owner:
            raise ValueError('Operation belongs to another conversation owner')
        if revision is not None and revision != self.revision:
            raise ValueError('Stale mission revision; re-read state before acting')
        if mission_token is not None:
            if not isinstance(mission_token, str) or not self._mission_token or not secrets.compare_digest(
                mission_token, self._mission_token
            ):
                raise ValueError('Invalid mission token')

    def _validate_scene(self, scene: SceneContext, *, allow_nav_active: bool = False,
                        allow_nav_token_change: bool = False,
                        allow_stop_latched: bool = False,
                        allow_pose_drift: bool = False) -> Optional[Tuple[str, str]]:
        if self.bound_scene is None:
            return 'no_active_mission', 'Nenhuma missão ativa vinculada'
        b = self.bound_scene
        if not scene.localized:
            return 'relocalizing', 'Localização SLAM indisponível'
        if scene.map_id != b.map_id:
            return 'map_changed', 'O mapa mudou durante a assistência'
        if scene.frame_id != b.frame_id:
            return 'frame_changed', 'O referencial do mapa mudou'
        if scene.generation != b.generation:
            return 'generation_changed', 'A geração da sessão de mapa mudou'
        if self.state == AssistedDoorState.HELP_REQUESTED and allow_stop_latched:
            # Stationary e-stop / control release does not destroy pending operator help.
            if scene.navigation_active:
                return 'navigation_started', 'Navegação iniciada durante pedido de ajuda'
            if b.pose is not None and scene.pose is not None:
                if math.hypot(scene.pose[0] - b.pose[0], scene.pose[1] - b.pose[1]) > 0.10:
                    return 'base_moved', 'A cadeira se deslocou durante pedido de ajuda'
            if self.state_entered_at is not None and self.clock() - self.state_entered_at > self.config.help_ttl_s:
                return 'door_help_expired', 'Pedido de ajuda para abrir a porta expirou'
            return None
        if scene.motion_epoch != b.motion_epoch:
            return 'epoch_changed', 'Época de controle alterada (parada ou nova liberação)'
        if not allow_stop_latched and scene.stop_latched:
            return 'estop', 'Parada de emergência ativa'
        if not allow_nav_active and scene.navigation_active:
            return 'navigation_conflict', 'Navegação concorrente ativa'
        if (not allow_nav_token_change and b.navigation_token is not None
                and scene.navigation_token != b.navigation_token):
            return 'navigation_token_changed', 'Token de navegação mudou'
        if (not allow_pose_drift
                and self.state in {
                    AssistedDoorState.GRIP_PREFLIGHT,
                    AssistedDoorState.GRIP_CONFIRMED,
                    AssistedDoorState.AWAITING_PULL_CONSENT,
                }
                and b.pose is not None and scene.pose is not None):
            if (math.hypot(scene.pose[0] - b.pose[0], scene.pose[1] - b.pose[1]) > 0.10
                    or abs(math.remainder(scene.pose[2] - b.pose[2], math.tau)) > 0.10):
                return 'base_moved', 'A cadeira se deslocou além de 0,10 m antes da autorização da tração'
        return None

    def _enforce_scene_or_fail(self, raw_scene: Any, *, allow_nav_active: bool = False,
                               allow_nav_token_change: bool = False,
                               allow_stop_latched: bool = False,
                               allow_pose_drift: bool = False) -> SceneContext:
        try:
            scene = SceneContext.coerce(raw_scene)
        except ValueError as exc:
            self._fail_closed('invalid_scene', str(exc))
            raise ValueError(str(exc)) from exc
        violation = self._validate_scene(
            scene,
            allow_nav_active=allow_nav_active,
            allow_nav_token_change=allow_nav_token_change,
            allow_stop_latched=allow_stop_latched,
            allow_pose_drift=allow_pose_drift,
        )
        if violation is not None:
            code, reason = violation
            self._fail_closed(code, reason)
            raise ValueError(f'{code}: {reason}')
        return scene

    # --- Lifecycle transitions ---

    def detect_blocked_door(self, owner: str, door_id: str, scene: Any, *,
                            door_kind: str = 'unknown',
                            observed_portal_id: Optional[str] = None) -> Dict[str, Any]:
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError('Owner conversation id is required')
        if not isinstance(door_id, str) or not door_id.strip():
            raise ValueError('Observed door_id is required')
        ctx = SceneContext.coerce(scene)
        if not ctx.localized:
            raise ValueError('Cannot start door mission while relocalizing')
        with self.lock:
            if self.state != AssistedDoorState.IDLE:
                raise ValueError(f'Mission already in state {self.state.value}; reset after termination first')
            self._init_idle()
            self.mission_id = uuid.uuid4().hex
            self._mission_token = secrets.token_hex(16)
            self.owner = owner
            self.door_id = door_id
            self.door_kind = str(door_kind or 'unknown')
            self.observed_portal_id = observed_portal_id
            self.bound_scene = ctx
            self.created_at = self.clock()
            self._transition(AssistedDoorState.DOOR_BLOCKED, detail=f'Porta bloqueada detectada ({door_id})')
            return {**self.snapshot(owner), 'mission_token': self._mission_token}

    def offer_user_choice(self, scene: Any) -> Dict[str, Any]:
        with self.lock:
            if self.state not in {
                AssistedDoorState.DOOR_BLOCKED,
                AssistedDoorState.OBSERVING_HANDLE,
                AssistedDoorState.APPROACHING_HANDLE,
                AssistedDoorState.AT_HANDLE,
                AssistedDoorState.GRIP_PREFLIGHT,
                AssistedDoorState.CONFIRMING_OPENING,
            }:
                raise ValueError(f'Cannot offer user choice from state {self.state.value}')
            if self.arm_deployed:
                raise ValueError('Cannot offer user choice while arm is deployed')
            self._enforce_scene_or_fail(scene, allow_stop_latched=True)
            self._transition(
                AssistedDoorState.AWAITING_USER_CHOICE,
                detail='Aguardando escolha da pessoa: solicitar ajuda ou aproximar do puxador',
                emit_notice='door_choice_offered',
            )
            return self.snapshot(self.owner)

    def choose_help(self, owner: str, revision: int, scene: Any, *,
                    mission_token: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            if self.state != AssistedDoorState.AWAITING_USER_CHOICE:
                raise ValueError(f'Cannot request help from state {self.state.value}')
            self._check_owner_and_revision(owner, revision, mission_token)
            self._enforce_scene_or_fail(scene, allow_stop_latched=True)
            self.help_request_id = uuid.uuid4().hex
            self.help_acknowledged = False
            self.help_acknowledged_by = None
            self._transition(
                AssistedDoorState.HELP_REQUESTED,
                detail='Pedido de ajuda enviado ao operador; cadeira permanece parada',
                emit_notice='door_help_requested',
            )
            return self.snapshot(owner)

    def acknowledge_help(self, request_id: str, scene: Any, *,
                         acknowledged_by: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            if self.state != AssistedDoorState.HELP_REQUESTED:
                raise ValueError(f'No pending help request in state {self.state.value}')
            if not request_id or request_id != self.help_request_id:
                raise ValueError('Help request id does not match active mission')
            self._enforce_scene_or_fail(scene, allow_stop_latched=True)
            self.help_acknowledged = True
            self.help_acknowledged_by = acknowledged_by
            self.revision += 1
            self._add_notice(
                'door_help_received',
                'O operador confirmou o recebimento do seu pedido de ajuda para abrir a porta.',
            )
            return self.snapshot(self.owner)

    def proceed_from_help_to_confirm_opening(self, scene: Any) -> Dict[str, Any]:
        """After human help, still independently verify open aperture before crossing."""
        with self.lock:
            if self.state != AssistedDoorState.HELP_REQUESTED:
                raise ValueError(f'Cannot confirm opening from state {self.state.value}')
            ctx = self._enforce_scene_or_fail(scene, allow_stop_latched=True)
            # Update bound epoch if operator released control while stationary after help.
            self.bound_scene = ctx
            self._transition(
                AssistedDoorState.CONFIRMING_OPENING,
                detail='Verificando abertura da porta com sensores antes de atravessar',
            )
            return self.snapshot(self.owner)

    def choose_assist_handle(self, owner: str, revision: int, scene: Any, *,
                             views_ready: bool = False,
                             handle_view_count: int = 0,
                             mission_token: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            if self.state != AssistedDoorState.AWAITING_USER_CHOICE:
                raise ValueError(f'Cannot choose handle assistance from state {self.state.value}')
            self._check_owner_and_revision(owner, revision, mission_token)
            ctx = self._enforce_scene_or_fail(scene)
            self.handle_view_count = max(0, int(handle_view_count))
            if views_ready and self.handle_view_count >= self.config.required_handle_views:
                self.views_ready = True
                self.bound_scene = ctx
                self._transition(
                    AssistedDoorState.APPROACHING_HANDLE,
                    detail='Aproximando do puxador com vistas consistentes',
                )
            else:
                self.views_ready = False
                self._transition(
                    AssistedDoorState.OBSERVING_HANDLE,
                    detail='Coletando vistas métricas do puxador antes de aproximar',
                )
            return self.snapshot(owner)

    def record_handle_view(self, scene: Any, *, view_count: int,
                           all_consistent: bool = True,
                           max_anchor_drift_m: float = 0.0) -> Dict[str, Any]:
        with self.lock:
            if self.state != AssistedDoorState.OBSERVING_HANDLE:
                raise ValueError(f'Not observing handle in state {self.state.value}')
            self._enforce_scene_or_fail(scene, allow_nav_active=True, allow_nav_token_change=True)
            if not _finite_number(max_anchor_drift_m) or max_anchor_drift_m < 0:
                self._fail_closed('invalid_anchor_drift', 'Deriva de âncora inválida na observação do puxador')
                raise ValueError('Invalid anchor drift')
            if max_anchor_drift_m > 0.05:
                self._fail_closed('anchor_drift_exceeded', 'Deriva de âncora SLAM excedeu 0,05 m')
                raise ValueError('SLAM anchor drift exceeded 0.05 m')
            self.handle_view_count = max(0, int(view_count))
            self.views_ready = bool(all_consistent and self.handle_view_count >= self.config.required_handle_views)
            if self.views_ready:
                self._add_notice('views_ready', 'Vistas suficientes do puxador confirmadas')
            return self.snapshot(self.owner)

    def start_handle_approach(self, scene: Any, *, nav_token: Optional[int] = None) -> Dict[str, Any]:
        with self.lock:
            if self.state != AssistedDoorState.OBSERVING_HANDLE:
                raise ValueError(f'Cannot start approach from state {self.state.value}')
            if not self.views_ready or self.handle_view_count < self.config.required_handle_views:
                raise ValueError('Multi-view handle localization not ready')
            ctx = self._enforce_scene_or_fail(scene, allow_nav_token_change=True)
            if nav_token is not None:
                ctx = SceneContext(
                    map_id=ctx.map_id, frame_id=ctx.frame_id, generation=ctx.generation,
                    motion_epoch=ctx.motion_epoch, navigation_token=nav_token,
                    stop_latched=ctx.stop_latched, navigation_active=ctx.navigation_active,
                    localized=ctx.localized, pose=ctx.pose,
                )
            self.bound_scene = ctx
            self._transition(
                AssistedDoorState.APPROACHING_HANDLE,
                detail='Aproximando do puxador via Nav2',
                emit_notice='approaching_handle',
            )
            return self.snapshot(self.owner)

    def replan_approach(self, scene: Any, *, reason: str = 'no_valid_control') -> Dict[str, Any]:
        """Bounded automatic recovery during approach (at most max_approach_replans)."""
        with self.lock:
            if self.state != AssistedDoorState.APPROACHING_HANDLE:
                raise ValueError(f'Cannot replan approach from state {self.state.value}')
            self._enforce_scene_or_fail(scene, allow_nav_active=True, allow_nav_token_change=True)
            if self.approach_replans < self.config.max_approach_replans:
                self.approach_replans += 1
                self.revision += 1
                self._add_notice('approach_replan', f'Replanejando aproximação do puxador ({reason})')
                return self.snapshot(self.owner)
            self._transition(
                AssistedDoorState.AWAITING_USER_CHOICE,
                detail=f'Aproximação falhou após replanejamento ({reason}); oferecendo ajuda',
                emit_notice='approach_fallback_choice',
            )
            return self.snapshot(self.owner)

    def confirm_handle_arrival(self, scene: Any, *, position_error_m: float,
                               yaw_error_rad: float) -> Dict[str, Any]:
        with self.lock:
            if self.state != AssistedDoorState.APPROACHING_HANDLE:
                raise ValueError(f'Cannot confirm arrival from state {self.state.value}')
            ctx = self._enforce_scene_or_fail(scene, allow_nav_token_change=True)
            if not (_finite_number(position_error_m) and position_error_m >= 0
                    and _finite_number(yaw_error_rad) and yaw_error_rad >= 0):
                self._fail_closed('invalid_arrival_metrics', 'Métricas de chegada inválidas')
                raise ValueError('Finite non-negative arrival errors required')
            if (position_error_m > self.config.max_arrival_pos_error_m
                    or yaw_error_rad > self.config.max_arrival_yaw_error_rad):
                self._fail_closed(
                    'arrival_tolerance_exceeded',
                    f'Erro de chegada fora da tolerância ({position_error_m:.3f} m / {yaw_error_rad:.3f} rad)',
                )
                raise ValueError('Arrival pose outside calibrated reach envelope')
            self.bound_scene = ctx
            self._transition(
                AssistedDoorState.AT_HANDLE,
                detail='Chegada ao puxador confirmada; cadeira parada',
                emit_notice='at_handle',
            )
            return self.snapshot(self.owner)

    def start_grip_preflight(self, scene: Any, *, adapter_configured: bool) -> Dict[str, Any]:
        with self.lock:
            if self.state != AssistedDoorState.AT_HANDLE:
                raise ValueError(f'Cannot start grip preflight from state {self.state.value}')
            self._enforce_scene_or_fail(scene)
            if adapter_configured is not True:
                self._record_veto(
                    'assistance_adapter_unavailable',
                    'Nenhum adaptador calibrado de assistência configurado; pegada não iniciada',
                )
                self._add_notice(
                    'adapter_unavailable',
                    'A cadeira está posicionada no puxador, mas nenhum adaptador calibrado está ativo.',
                )
                return self.snapshot(self.owner)
            self.preflight_passed = False
            self._transition(
                AssistedDoorState.GRIP_PREFLIGHT,
                detail='Verificando espaço livre por RGB-D antes de confirmar pegada',
            )
            return self.snapshot(self.owner)

    def record_preflight_result(self, scene: Any, *, clearance_ok: bool,
                                unknown_samples: int = 0, surface_samples: int = 0,
                                detail: str = '') -> Dict[str, Any]:
        with self.lock:
            if self.state != AssistedDoorState.GRIP_PREFLIGHT:
                raise ValueError(f'Not in GRIP_PREFLIGHT (state={self.state.value})')
            self._enforce_scene_or_fail(scene)
            if surface_samples > 0:
                self._fail_closed(
                    'grip_preflight_surface_obstacle',
                    detail or 'Obstáculo detectado no volume de aproximação da mão',
                )
                return self.snapshot(self.owner)
            if clearance_ok is True and unknown_samples == 0 and surface_samples == 0:
                self.preflight_passed = True
                self.arm_deployed = True
                self.revision += 1
                self._add_notice('grip_preflight_clear', 'Volume de aproximação validado livre')
                return self.snapshot(self.owner)
            # Inconclusive depth: allow at most max_preflight_reobservations retries.
            if self.preflight_reobservations < self.config.max_preflight_reobservations:
                self.preflight_reobservations += 1
                self.revision += 1
                self._add_notice('preflight_reobserve', 'Profundidade inconclusiva; reobservação solicitada')
                return self.snapshot(self.owner)
            self._fail_closed(
                'grip_preflight_inconclusive',
                detail or 'Espaço de alcance permaneceu inconclusivo após reobservação',
            )
            return self.snapshot(self.owner)

    def confirm_grip(self, owner: str, revision: int, scene: Any, *,
                     grip_stable: bool, grip_stable_s: float,
                     force_n: float = 0.0, torque_nm: float = 0.0,
                     hand_error_m: float = 0.0,
                     mission_token: Optional[str] = None) -> Dict[str, Any]:
        """Step 1 of two-step consent: confirm stable measured grip (NEVER authorizes traction)."""
        with self.lock:
            if self.state != AssistedDoorState.GRIP_PREFLIGHT:
                raise ValueError(f'Cannot confirm grip from state {self.state.value}')
            self._check_owner_and_revision(owner, revision, mission_token)
            self._enforce_scene_or_fail(scene)
            if not self.preflight_passed:
                raise ValueError('Grip preflight clearance has not passed')
            if grip_stable is not True or not _finite_number(grip_stable_s) or grip_stable_s < self.config.min_grip_stable_s:
                raise ValueError('Stable measured grip >= 0.30 s is required before confirmation')
            if not all(_finite_number(v) and v >= 0.0 for v in (force_n, torque_nm, hand_error_m)):
                raise ValueError('Finite non-negative wrist telemetry is required')
            self.grip_confirmed = True
            self.grip_stable = True
            self.arm_deployed = True
            self._transition(
                AssistedDoorState.GRIP_CONFIRMED,
                detail='Pegada estável confirmada; aguardando solicitação explícita de consentimento para tração',
                emit_notice='grip_confirmed',
            )
            return self.snapshot(owner)

    def request_pull_consent(self, scene: Any, *, distance_m: float,
                             direction: int = 1, speed_mps: float = 0.04) -> Tuple[str, Dict[str, Any]]:
        """Issue a single-use cryptographic token for separate traction authorization."""
        with self.lock:
            if self.state != AssistedDoorState.GRIP_CONFIRMED:
                raise ValueError(f'Cannot request pull consent from state {self.state.value}')
            self._enforce_scene_or_fail(scene)
            if not self.grip_confirmed or not self.grip_stable:
                raise ValueError('Confirmed stable grip is required before requesting pull consent')
            if not _finite_number(distance_m) or not 0 < distance_m <= self.config.max_segment_distance_m:
                raise ValueError('Requested pull distance exceeds operational bound')
            if isinstance(direction, bool) or direction not in (1, -1):
                raise ValueError('Pull direction must be +1 (forward) or -1 (reverse)')
            if not _finite_number(speed_mps) or not 0 < speed_mps <= self.config.max_speed_mps:
                raise ValueError('Requested speed exceeds operational bound')
            self.planned_distance_m = float(distance_m)
            self.pull_direction = direction
            self.planned_speed_mps = float(speed_mps)
            self._transition(
                AssistedDoorState.AWAITING_PULL_CONSENT,
                detail=(
                    f'Aguardando consentimento explícito para puxar {distance_m:.2f} m '
                    f'({"para frente" if direction == 1 else "para trás"})'
                ),
                emit_notice='awaiting_pull_consent',
            )
            # Token is created AFTER transition so transition cleanup does not wipe it.
            token = secrets.token_hex(16)
            self._pull_consent_token = token
            self._consent_requested_at = self.clock()
            return token, self.snapshot(self.owner)

    def authorize_pull(self, owner: str, revision: int, scene: Any, *,
                       consent_token: str, confirmed: bool,
                       mission_token: Optional[str] = None) -> Dict[str, Any]:
        """Step 2 of two-step consent: consume single-use token to permit bounded traction."""
        with self.lock:
            if self.state != AssistedDoorState.AWAITING_PULL_CONSENT:
                raise ValueError(f'Cannot authorize pull from state {self.state.value}')
            self._check_owner_and_revision(owner, revision, mission_token)
            self._enforce_scene_or_fail(scene)
            if confirmed is not True:
                raise ValueError('Explicit separate consent (confirmed=True) is required')
            if (not isinstance(consent_token, str) or not self._pull_consent_token
                    or not secrets.compare_digest(consent_token, self._pull_consent_token)):
                raise ValueError('Invalid or already-consumed pull consent token')
            if (self._consent_requested_at is None
                    or self.clock() - self._consent_requested_at > self.config.consent_ttl_s):
                self._fail_closed('consent_expired', 'Consentimento de tração expirou antes da autorização')
                raise ValueError('Pull consent expired')
            if not self.grip_confirmed or not self.grip_stable or self.sensor_hold:
                self._fail_closed('grip_unstable', 'Pegada instável ou sensores indisponíveis antes da tração')
                raise ValueError('Stable grip and healthy sensors required')
            self._pull_consent_token = None
            self._consent_requested_at = None
            self.pull_consent_granted = True
            self.segment_index += 1
            self.segment_complete = False
            self._transition(
                AssistedDoorState.PULLING_SEGMENT,
                detail=f'Trecho {self.segment_index} autorizado sob supervisão de contato e força',
                emit_notice='pulling_segment',
            )
            # Re-set pull_consent_granted after _transition (which zeroes for non-pull targets).
            self.pull_consent_granted = True
            self.commanded_speed_mps = float(self.pull_direction * self.planned_speed_mps)
            return self.snapshot(owner)

    def step_pull(self, scene: Any, *, travel_m: float, opening_m: float,
                  clearance_ok: bool, direction_ok: bool,
                  grip_stable: bool = True, force_ok: bool = True,
                  estop: bool = False) -> float:
        """Evaluate one supervised pull cycle; returns bounded signed linear speed or 0.0."""
        with self.lock:
            if self.state != AssistedDoorState.PULLING_SEGMENT or self.segment_complete:
                self.commanded_speed_mps = 0.0
                return 0.0
            if self.sensor_hold:
                self.commanded_speed_mps = 0.0
                return 0.0
            if estop:
                self._fail_closed('estop', 'Parada de emergência durante tração')
                return 0.0
            try:
                self._enforce_scene_or_fail(scene)
            except ValueError:
                return 0.0
            if grip_stable is not True:
                self.grip_stable = False
                self._fail_closed('contact_lost', 'Perda de contato/pegada durante a tração')
                return 0.0
            if force_ok is not True:
                self._fail_closed('force_limit', 'Força ou torque excedeu o limite durante a tração')
                return 0.0
            if clearance_ok is not True or direction_ok is not True:
                self._fail_closed('clearance_or_alignment', 'Sem trajeto livre ou alinhamento com o trilho')
                return 0.0
            if not (_finite_number(travel_m) and _finite_number(opening_m)):
                self._fail_closed('invalid_pull_telemetry', 'Deslocamento ou abertura não finitos')
                return 0.0
            if travel_m < -0.02 or opening_m < -0.02 or abs(travel_m - opening_m) > self.config.max_slip_m:
                self._fail_closed('slip_limit', 'Deslizamento entre cadeira e folha excedeu o limite')
                return 0.0
            if self.planned_distance_m is not None and (
                travel_m >= self.planned_distance_m or opening_m >= self.planned_distance_m
            ):
                self.cumulative_travel_m += max(0.0, float(travel_m))
                self.cumulative_opening_m += max(0.0, float(opening_m))
                self.segment_complete = True
                self.pull_consent_granted = False
                self.commanded_speed_mps = 0.0
                self.revision += 1
                self._add_notice(
                    'pull_segment_complete',
                    f'Trecho {self.segment_index} concluído; cadeira parada aguardando decisão (continuar ou soltar).',
                )
                return 0.0
            speed = float(self.pull_direction * self.planned_speed_mps)
            self.commanded_speed_mps = speed
            return speed

    def prepare_next_segment(self, owner: str, revision: int, scene: Any, *,
                             base_stopped: bool, grip_stable: bool,
                             mission_token: Optional[str] = None) -> Dict[str, Any]:
        """Return to GRIP_CONFIRMED for another segment (requires fresh consent token)."""
        with self.lock:
            if self.state != AssistedDoorState.PULLING_SEGMENT or not self.segment_complete:
                raise ValueError('Next segment requires a completed pull segment')
            self._check_owner_and_revision(owner, revision, mission_token)
            ctx = self._enforce_scene_or_fail(scene)
            if base_stopped is not True or grip_stable is not True:
                raise ValueError('Stopped base and stable grip are required for next segment')
            self.bound_scene = ctx
            self.grip_confirmed = True
            self.grip_stable = True
            self._transition(
                AssistedDoorState.GRIP_CONFIRMED,
                detail='Base parada; novo consentimento explícito exigido para o próximo trecho',
            )
            return self.snapshot(owner)

    def begin_release(self, scene: Any, *, base_stopped: bool) -> Dict[str, Any]:
        with self.lock:
            if self.state not in {
                AssistedDoorState.GRIP_PREFLIGHT,
                AssistedDoorState.GRIP_CONFIRMED,
                AssistedDoorState.AWAITING_PULL_CONSENT,
                AssistedDoorState.PULLING_SEGMENT,
            }:
                raise ValueError(f'Cannot begin release from state {self.state.value}')
            if base_stopped is not True:
                raise ValueError('Base must be confirmed stopped before releasing arm')
            self._enforce_scene_or_fail(scene, allow_stop_latched=True, allow_pose_drift=True)
            self._transition(
                AssistedDoorState.RELEASING_ARM,
                detail='Soltando puxador e recolhendo o braço com a base parada',
                emit_notice='releasing_arm',
            )
            return self.snapshot(self.owner)

    def confirm_arm_released(self, scene: Any, *, separated: bool, retracted: bool,
                             base_stopped: bool, arm_interlock_clear: bool = True) -> Dict[str, Any]:
        with self.lock:
            if self.state != AssistedDoorState.RELEASING_ARM:
                raise ValueError(f'Cannot confirm release from state {self.state.value}')
            if (separated is not True or retracted is not True
                    or base_stopped is not True or arm_interlock_clear is not True):
                raise ValueError('Measured separation, retraction, stopped base, and clear interlock are required')
            self.arm_deployed = False
            self.grip_confirmed = False
            self.grip_stable = False
            if self.cancel_pending_release:
                self._transition(
                    AssistedDoorState.CANCELLED,
                    detail='Braço recolhido após cancelamento pela pessoa',
                    emit_notice='pull_released',
                )
                return self.snapshot(self.owner)
            if self.interrupted_fault is not None:
                self._transition(
                    AssistedDoorState.VETOED,
                    detail=f'Braço recolhido após interrupção de segurança ({self.interrupted_fault})',
                    emit_notice='pull_released',
                )
                return self.snapshot(self.owner)
            self._enforce_scene_or_fail(scene, allow_stop_latched=True)
            self._transition(
                AssistedDoorState.CONFIRMING_OPENING,
                detail='Braço recolhido; aguardando medição independente de abertura antes de atravessar',
                emit_notice='pull_released',
            )
            return self.snapshot(self.owner)

    def confirm_opening(self, scene: Any, *, opening_confirmed: bool, clear_width_m: float,
                        costmap_clear: bool = True, veto_on_failure: bool = False) -> Tuple[bool, Dict[str, Any]]:
        """Independent stationary RGB-D + SLAM aperture check; traction never implies traversability."""
        with self.lock:
            if self.state != AssistedDoorState.CONFIRMING_OPENING:
                raise ValueError(f'Cannot confirm opening from state {self.state.value}')
            if self.arm_deployed:
                self._fail_closed('arm_deployed', 'Braço ainda estendido bloqueia travessia')
                return False, self.snapshot(self.owner)
            ctx = self._enforce_scene_or_fail(scene, allow_nav_token_change=True)
            valid_width = _finite_number(clear_width_m) and clear_width_m >= self.config.min_passage_width_m
            if opening_confirmed is not True or not valid_width or costmap_clear is not True:
                code = 'costmap_not_clear' if costmap_clear is not True else 'aperture_not_confirmed'
                reason = (
                    'Costmap ainda indica ocupação na passagem'
                    if costmap_clear is not True
                    else f'Abertura livre insuficiente ({clear_width_m if _finite_number(clear_width_m) else "N/A"} m < {self.config.min_passage_width_m:.2f} m)'
                )
                self.opening_confirmed = False
                self.measured_clear_width_m = float(clear_width_m) if _finite_number(clear_width_m) else None
                self._record_veto(code, reason)
                if veto_on_failure:
                    self._transition(AssistedDoorState.VETOED, detail=reason, emit_notice='crossing_vetoed')
                return False, self.snapshot(self.owner)
            self.opening_confirmed = True
            self.measured_clear_width_m = float(clear_width_m)
            self.bound_scene = ctx
            self._transition(
                AssistedDoorState.CROSSING,
                detail=f'Abertura confirmada ({clear_width_m:.2f} m); iniciando travessia via Nav2',
                emit_notice='crossing_started',
            )
            return True, self.snapshot(self.owner)

    def complete_crossing(self, scene: Any, *, room_transition_confirmed: bool) -> Dict[str, Any]:
        with self.lock:
            if self.state != AssistedDoorState.CROSSING:
                raise ValueError(f'Cannot complete crossing from state {self.state.value}')
            self._enforce_scene_or_fail(scene, allow_nav_active=True, allow_nav_token_change=True)
            if room_transition_confirmed is not True:
                self._fail_closed('room_transition_unconfirmed', 'Transição de ambiente não confirmada')
                return self.snapshot(self.owner)
            self._transition(
                AssistedDoorState.COMPLETED,
                detail='Travessia da porta concluída e confirmada',
                emit_notice='crossing_completed',
            )
            return self.snapshot(self.owner)

    # --- Sensor hold, veto, cancel, reset ---

    def set_sensor_hold(self, active: bool, *, reason: str = 'odom_pause',
                        base_motion_detected: bool = False) -> Dict[str, Any]:
        """Transient sensor hold (< max_sensor_hold_s) preserves mission_id at 0 velocity."""
        with self.lock:
            if not self.active:
                return self.snapshot(self.owner)
            now = self.clock()
            if not active:
                self.sensor_hold = False
                self.sensor_hold_reason = None
                self.sensor_hold_since = None
                return self.snapshot(self.owner)
            self.commanded_speed_mps = 0.0
            if base_motion_detected:
                self._fail_closed('motion_during_sensor_hold', f'Movimento detectado durante pausa de sensor ({reason})')
                return self.snapshot(self.owner)
            if not self.sensor_hold:
                self.sensor_hold = True
                self.sensor_hold_reason = reason
                self.sensor_hold_since = now
            elif self.sensor_hold_since is not None and now - self.sensor_hold_since >= self.config.max_sensor_hold_s:
                self._fail_closed('sensor_hold_timeout', f'Sensor indisponível além do limite ({reason})')
            return self.snapshot(self.owner)

    def veto(self, code: str, reason: str = '') -> Dict[str, Any]:
        """Independent safety-layer veto (callable regardless of conversation owner)."""
        with self.lock:
            self._fail_closed(str(code or 'safety_veto'), str(reason or code or 'Veto de segurança'))
            return self.snapshot(self.owner)

    def cancel(self, owner: str, revision: Optional[int] = None, *,
               mission_token: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            if self.state in TERMINAL_STATES or self.state == AssistedDoorState.IDLE:
                raise ValueError(f'No active mission to cancel in state {self.state.value}')
            self._check_owner_and_revision(owner, revision, mission_token)
            self.commanded_speed_mps = 0.0
            self._pull_consent_token = None
            self.pull_consent_granted = False
            if self.arm_deployed and self.state != AssistedDoorState.RELEASING_ARM:
                self.cancel_pending_release = True
                self._transition(
                    AssistedDoorState.RELEASING_ARM,
                    detail='Cancelamento solicitado; recolhendo o braço com a base parada antes de encerrar',
                    emit_notice='cancel_releasing_arm',
                )
            elif self.state == AssistedDoorState.RELEASING_ARM:
                self.cancel_pending_release = True
            else:
                self._transition(
                    AssistedDoorState.CANCELLED,
                    detail='Assistência cancelada pela pessoa',
                    emit_notice='mission_cancelled',
                )
            return self.snapshot(owner)

    def reset(self) -> Dict[str, Any]:
        """Reset back to IDLE from terminal states only (never aborts a deployed arm silently)."""
        with self.lock:
            if self.state == AssistedDoorState.IDLE:
                return self.snapshot()
            if self.state not in TERMINAL_STATES:
                raise ValueError(f'Cannot reset active mission in state {self.state.value}')
            self._transition(AssistedDoorState.IDLE, detail='Máquina de estados reiniciada')
            self._init_idle()
            return self.snapshot()

    def snapshot(self, owner: Optional[str] = None) -> Dict[str, Any]:
        """Return clean JSON-serializable state without leaking single-use consent tokens."""
        with self.lock:
            if owner is not None and self.owner is not None and owner != self.owner:
                return {'state': 'UNAVAILABLE', 'active': self.active}
            return {
                'state': self.state.value,
                'active': self.active,
                'mission_id': self.mission_id,
                'revision': self.revision,
                'owner': self.owner,
                'door_id': self.door_id,
                'door_kind': self.door_kind,
                'observed_portal_id': self.observed_portal_id,
                'handle_view_count': self.handle_view_count,
                'views_ready': self.views_ready,
                'preflight_passed': self.preflight_passed,
                'arm_deployed': self.arm_deployed,
                'grip_confirmed': self.grip_confirmed,
                'grip_stable': self.grip_stable,
                'pull_consent_granted': self.pull_consent_granted,
                'pull_direction': self.pull_direction,
                'planned_distance_m': self.planned_distance_m,
                'commanded_speed_mps': round(self.commanded_speed_mps, 4),
                'traction_allowed': self.traction_allowed,
                'navigation_allowed': self.navigation_allowed,
                'segment_index': self.segment_index,
                'segment_complete': self.segment_complete,
                'cumulative_travel_m': round(self.cumulative_travel_m, 4),
                'cumulative_opening_m': round(self.cumulative_opening_m, 4),
                'help_request_id': self.help_request_id,
                'help_acknowledged': self.help_acknowledged,
                'help_acknowledged_by': self.help_acknowledged_by,
                'opening_confirmed': self.opening_confirmed,
                'measured_clear_width_m': (
                    round(self.measured_clear_width_m, 4) if self.measured_clear_width_m is not None else None
                ),
                'sensor_hold': self.sensor_hold,
                'sensor_hold_reason': self.sensor_hold_reason,
                'interrupted_fault': self.interrupted_fault,
                'last_veto': dict(self.last_veto) if self.last_veto else None,
                'notices': [dict(n) for n in self.notices[-8:]],
                'history_len': len(self.history),
            }
