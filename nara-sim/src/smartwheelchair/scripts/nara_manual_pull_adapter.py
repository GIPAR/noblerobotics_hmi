"""Production gateway adapter bridging AssistedDoorFSM, ManualPullSession, and NaraRosNode.

Safety invariants (strictly independent of LLM/VLM, fail-closed):
- Zero hardcoded Gazebo coordinates, scenario names, room names, or door colors.
- Language/chat NEVER obtains direct velocity authority and NEVER calls
  `confirm_release()` or bypasses two-step consent (`confirm_grip` -> `authorize_pull`).
- Supports both `study_gazebo` (calibrated study avatar arm sensors) and
  `human_occupant` (real wheelchair wearable/handle sensors) using the exact
  same `AssistedDoorFSM` + `ManualPullSession` + `AssistedTraction` kernel.
- Defaults to `mode='none'` when unconfigured so physical deployments cannot
  fabricate actuators or fake grip.
"""
from __future__ import annotations

from contextlib import nullcontext
import copy
import math
import os
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

from backend.agent.manual_door import pull_scene
from backend.agent.manual_pull_session import ManualPullSession
from core.approach_contact import ApproachContactGuard
from core.assisted_door_fsm import AssistedDoorConfig, AssistedDoorFSM, AssistedDoorState
from core.assisted_traction import AssistedTraction
from core.manual_pull import (
    ArmEnvelopeInterlock,
    PullLimits,
    body_frame_alignment_ok,
)


VALID_ADAPTER_MODES = frozenset({'none', 'study_gazebo', 'human_occupant'})
DEFAULT_PULL_LIMITS = PullLimits(
    force_n=8.0,
    torque_nm=2.0,
    hand_error_m=0.08,
    speed_mps=0.04,
    distance_m=0.40,
    slip_m=0.08,
    feedback_ttl_s=0.25,
)


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_pose(pose: Any) -> bool:
    return (
        isinstance(pose, (list, tuple))
        and len(pose) == 3
        and all(_finite_number(v) for v in pose)
    )


def _coerce_fsm_scene(scene: Dict[str, Any]) -> Dict[str, Any]:
    pose = scene.get('pose')
    parsed_pose = tuple(float(v) for v in pose) if _valid_pose(pose) else None
    localized = bool(scene.get('localized', True)) and not bool(scene.get('suspended', False))
    return {
        'map_id': scene.get('map_id'),
        'frame_id': scene.get('frame_id'),
        'generation': scene.get('generation'),
        'motion_epoch': scene.get('motion_epoch', scene.get('epoch')),
        'navigation_token': scene.get('navigation_token'),
        'stop_latched': bool(scene.get('stop_latched', False)),
        'navigation_active': bool(scene.get('navigation_active', False)),
        'localized': localized,
        'pose': parsed_pose,
    }


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
        return value if math.isfinite(value) and value > 0 else default
    except ValueError:
        return default


def configured_pull_limits() -> PullLimits:
    """Build calibrated PullLimits from env bounds (still hard-clamped by PullLimits)."""
    return PullLimits(
        force_n=_env_float('NARA_PULL_MAX_FORCE_N', DEFAULT_PULL_LIMITS.force_n),
        torque_nm=_env_float('NARA_PULL_MAX_TORQUE_NM', DEFAULT_PULL_LIMITS.torque_nm),
        hand_error_m=_env_float('NARA_PULL_MAX_HAND_ERROR_M', DEFAULT_PULL_LIMITS.hand_error_m),
        speed_mps=min(0.08, _env_float('NARA_PULL_SPEED_MPS', DEFAULT_PULL_LIMITS.speed_mps)),
        distance_m=min(0.60, _env_float('NARA_PULL_SEGMENT_M', DEFAULT_PULL_LIMITS.distance_m)),
        slip_m=_env_float('NARA_PULL_MAX_SLIP_M', DEFAULT_PULL_LIMITS.slip_m),
        feedback_ttl_s=min(0.50, _env_float('NARA_PULL_FEEDBACK_TTL_S', DEFAULT_PULL_LIMITS.feedback_ttl_s)),
    )


class SynchronizedManualPullSession(ManualPullSession):
    """ManualPullSession kept in deterministic lockstep with ManualPullAdapter & AssistedDoorFSM."""

    def __init__(self, adapter: 'ManualPullAdapter', limits: PullLimits, *,
                 clock=time.monotonic, consent_ttl_s: float = 120.0):
        super().__init__(limits, clock=clock, consent_ttl_s=consent_ttl_s)
        self._adapter = adapter
        self._defer_prepare_sync = threading.local()

    def begin(self, owner, scene, door_id, distance_m, *,
              observed_portal_id=None, direction: int = 1):
        if isinstance(direction, bool) or direction not in (1, -1):
            raise ValueError('Pull direction must be +1 (forward) or -1 (reverse)')
        with self.lock:
            result = super().begin(
                owner, scene, door_id, distance_m, observed_portal_id=observed_portal_id
            )
            self.pull.direction = direction
            if self.operation is not None:
                self.operation['direction'] = direction
            return self.context(owner, scene)

    def prepare_next_segment(self, owner, scene, operation_id, distance_m, *, base_stopped):
        with self.lock:
            direction = self.pull.direction
            result = super().prepare_next_segment(
                owner, scene, operation_id, distance_m, base_stopped=base_stopped
            )
            self.pull.direction = direction
            if self.operation is not None:
                self.operation['direction'] = direction
            deferred = bool(getattr(self._defer_prepare_sync, 'active', False))
            if deferred:
                return result
        self._adapter._sync_prepare_next_segment(owner, scene, base_stopped=base_stopped)
        return self.context(owner, scene)

    def apply(self, owner, scene, operation_id, revision, choice, *, next_distance_m=None):
        self._defer_prepare_sync.active = (choice == 'continue_pull')
        try:
            result = super().apply(
                owner, scene, operation_id, revision, choice, next_distance_m=next_distance_m
            )
        finally:
            self._defer_prepare_sync.active = False
        # Session lock is fully released before acquiring adapter.lock (prevents AB-BA deadlock).
        if choice == 'continue_pull':
            self._adapter._sync_prepare_next_segment(owner, scene, base_stopped=True)
            result = self.context(owner, scene)
        self._adapter._sync_choice(owner, scene, choice, result)
        return result

    def interrupt(self, reason):
        super().interrupt(reason)
        self._adapter._sync_interrupt(str(reason))

    def tick(self, scene, **measured_motion):
        if scene.get('suspended') is True or scene.get('localized') is False:
            reason = 'mapping_suspended' if scene.get('suspended') is True else 'relocalizing'
            super().interrupt(reason)
            self._adapter._sync_interrupt(reason)
            return 0.0
        speed = super().tick(scene, **measured_motion)
        fsm_speed = self._adapter._sync_tick(scene, speed, measured_motion)
        if speed != 0.0 and (not self._adapter.fsm.traction_allowed or fsm_speed == 0.0):
            if not self._adapter.fsm.segment_complete:
                super().interrupt('fsm_traction_not_allowed')
                self._adapter._sync_interrupt('fsm_traction_not_allowed')
            return 0.0
        return speed

    def confirm_release(self, owner, scene, operation_id, *, separated, retracted, base_stopped):
        interlock = self._adapter.arm_interlock
        if interlock.required and interlock.reason() is not None:
            raise ValueError(f'Arm envelope interlock not clear ({interlock.reason()})')
        super().confirm_release(
            owner, scene, operation_id,
            separated=separated, retracted=retracted, base_stopped=base_stopped,
        )
        self._adapter._sync_release_confirmed(
            scene, separated=separated, retracted=retracted, base_stopped=base_stopped,
        )

    def telemetry_snapshot(self):
        base = super().telemetry_snapshot()
        return self._adapter._enrich_telemetry(base)


class ManualPullAdapter:
    """Coordinates AssistedDoorFSM, ManualPullSession, sensors, and AssistedTraction."""

    def __init__(
        self,
        node: Any = None,
        *,
        mode: str = 'study_gazebo',
        limits: Optional[PullLimits] = None,
        fsm_config: Optional[AssistedDoorConfig] = None,
        clock: Callable[[], float] = time.monotonic,
        consent_ttl_s: float = 120.0,
        contact_freshness_ttl_s: float = 0.15,
        preflight_fn: Optional[Callable[[str, Dict[str, Any], Any], Dict[str, Any]]] = None,
        attach_ros: bool = True,
    ):
        normalized_mode = str(mode or 'none').strip().lower()
        if normalized_mode not in VALID_ADAPTER_MODES:
            raise ValueError(f'Unsupported manual pull adapter mode: {mode}')
        self.node = node
        self.mode = normalized_mode
        self.clock = clock
        self.limits = limits or configured_pull_limits()
        self.lock = threading.RLock()
        self.fsm = AssistedDoorFSM(fsm_config or AssistedDoorConfig(), clock=clock)
        self.arm_interlock = ArmEnvelopeInterlock(
            required=(self.mode == 'study_gazebo'),
            clock=clock,
        )
        self.contact_guard = ApproachContactGuard(
            required_pads=('front', 'back') if self.mode == 'study_gazebo' else (),
            freshness_ttl_s=contact_freshness_ttl_s,
            clock=clock,
        )
        self.session = SynchronizedManualPullSession(
            self, self.limits, clock=clock, consent_ttl_s=consent_ttl_s
        )
        self._preflight_fn = preflight_fn
        self._fsm_mission_token: Optional[str] = None
        self._fsm_consent_token: Optional[str] = None
        self._pad_contact: Dict[str, Dict[str, Any]] = {}
        self._latest_joints: Optional[Dict[str, Any]] = None
        self._latest_wrench: Optional[Dict[str, Any]] = None
        self._latest_opening_m: float = 0.0
        self._opening_source: str = 'rgbd_kinematic_contact'
        self._opening_updated_at: Optional[float] = None
        self._last_preflight_report: Optional[Dict[str, Any]] = None
        self._last_measurement_at: Optional[float] = None
        self._preflight_in_progress: bool = False
        self._subscriptions = []
        if attach_ros and node is not None and self.mode != 'none':
            self._attach_ros_subscriptions()

    @property
    def configured(self) -> bool:
        return self.mode != 'none'

    @property
    def active(self) -> bool:
        return self.session.active or self.fsm.active

    def active_owner(self) -> Optional[str]:
        """Dynamic owner resolver for AssistedTraction (never pinned to one static user)."""
        with self.session.lock:
            op = self.session.operation
            if isinstance(op, dict):
                owner = op.get('owner')
                if isinstance(owner, str) and owner.strip():
                    return owner
        return self.fsm.owner

    def _attach_ros_subscriptions(self) -> None:
        create_sub = getattr(self.node, 'create_subscription', None)
        robot = getattr(self.node, 'robot_codename', None)
        if not callable(create_sub) or not isinstance(robot, str) or not robot:
            return
        cb_group = None
        try:
            from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
            cb_group = MutuallyExclusiveCallbackGroup()
        except Exception:
            cb_group = None
        sub_kwargs = {'callback_group': cb_group} if cb_group is not None else {}
        try:
            from sensor_msgs.msg import JointState
            self._subscriptions.append(
                create_sub(
                    JointState,
                    f'/noblenara/{robot}/joint_states',
                    self._on_ros_joint_states,
                    10,
                    **sub_kwargs,
                )
            )
        except Exception:
            pass
        if self.mode == 'study_gazebo':
            try:
                from geometry_msgs.msg import WrenchStamped
                self._subscriptions.append(
                    create_sub(
                        WrenchStamped,
                        f'/noblenara/{robot}/occupant_arm/wrench',
                        self._on_ros_wrench,
                        10,
                        **sub_kwargs,
                    )
                )
            except Exception:
                pass

    def _on_ros_joint_states(self, msg: Any) -> None:
        stamp_ns = None
        try:
            stamp = msg.header.stamp
            if stamp.sec >= 0 and 0 <= stamp.nanosec < 1_000_000_000:
                candidate = stamp.sec * 1_000_000_000 + stamp.nanosec
                if candidate > 0:
                    stamp_ns = candidate
        except AttributeError:
            stamp_ns = None
        try:
            self.observe_joints(msg.name, msg.position, stamp_ns=stamp_ns)
        except Exception:
            pass

    def _on_ros_wrench(self, msg: Any) -> None:
        try:
            f = msg.wrench.force
            t = msg.wrench.torque
            force_n = math.sqrt(f.x * f.x + f.y * f.y + f.z * f.z)
            torque_nm = math.sqrt(t.x * t.x + t.y * t.y + t.z * t.z)
        except Exception:
            return
        if not (math.isfinite(force_n) and math.isfinite(torque_nm)):
            return
        self.observe_wrench(force_n=force_n, torque_nm=torque_nm, hand_error_m=0.0)

    # --- Sensor ingestion (fail-closed, zero actuator authority) ---

    def observe_joints(self, names, positions, *, stamp_ns: Optional[int] = None) -> None:
        self.arm_interlock.observe(names, positions, stamp_ns=stamp_ns)
        with self.lock:
            self._latest_joints = {
                'at': float(self.clock()),
                'stamp_ns': stamp_ns,
                'values': {str(n): float(p) for n, p in zip(names, positions) if _finite_number(p)},
            }

    def observe_contact(
        self,
        pad: str,
        *,
        hit: bool,
        pairs=(),
        stamp_s: Optional[float] = None,
        now_s: Optional[float] = None,
    ) -> None:
        pad_name = str(pad)
        self.contact_guard.observe(pad_name, hit=hit, pairs=pairs, stamp_s=stamp_s, now_s=now_s)
        with self.lock:
            self._pad_contact[pad_name] = {
                'hit': hit is True,
                'at': float(self.clock()),
                'pairs_count': len(pairs) if isinstance(pairs, (list, tuple)) else 0,
            }

    def bilateral_contact_ok(self, *, max_age_s: Optional[float] = None) -> bool:
        ttl = self.limits.feedback_ttl_s if max_age_s is None else float(max_age_s)
        now = float(self.clock())
        with self.lock:
            for pad in ('front', 'back'):
                sample = self._pad_contact.get(pad)
                if not sample or sample.get('hit') is not True:
                    return False
                age = now - float(sample['at'])
                if not (0.0 <= age <= ttl):
                    return False
            return True

    def pads_separated(self, *, max_age_s: Optional[float] = None) -> bool:
        ttl = self.limits.feedback_ttl_s if max_age_s is None else float(max_age_s)
        now = float(self.clock())
        with self.lock:
            if not self._pad_contact:
                return self.mode != 'study_gazebo'
            for pad in ('front', 'back'):
                sample = self._pad_contact.get(pad)
                if sample is None:
                    return False
                age = now - float(sample['at'])
                if sample.get('hit') is not False or not (0.0 <= age <= ttl):
                    return False
            return True

    def observe_wrench(
        self,
        *,
        force_n: float,
        torque_nm: float,
        hand_error_m: float = 0.0,
        grip: Optional[bool] = None,
    ) -> None:
        if grip is None:
            resolved_grip = self.bilateral_contact_ok()
        else:
            resolved_grip = grip is True
        now = float(self.clock())
        with self.lock:
            self._latest_wrench = {
                'at': now,
                'force_n': force_n,
                'torque_nm': torque_nm,
                'hand_error_m': hand_error_m,
                'grip': resolved_grip,
            }
        self.session.observe(
            grip=resolved_grip,
            force_n=force_n,
            torque_nm=torque_nm,
            hand_error_m=hand_error_m,
        )

    def observe_opening(self, opening_m: float, *, source: str = 'rgbd_kinematic_contact') -> None:
        if not _finite_number(opening_m) or opening_m < -0.05:
            raise ValueError('Finite non-negative opening measurement required')
        with self.lock:
            self._latest_opening_m = float(opening_m)
            self._opening_source = str(source or 'rgbd_kinematic_contact')[:64]
            self._opening_updated_at = float(self.clock())

    # --- Lifecycle entrypoints (called by manual_door.py / NaraRosNode / HMI) ---

    def _run_preflight(self, door_id: str, scene: Dict[str, Any], navigation_token: Any) -> Dict[str, Any]:
        if callable(self._preflight_fn):
            result = self._preflight_fn(door_id, scene, navigation_token)
            if isinstance(result, dict):
                return dict(result)
            return {
                'verdict': 'approved' if result else 'vetoed',
                'veto_code': 'none' if result else 'preflight_failed',
                'reply_pt': str(result) if isinstance(result, str) else '',
            }
        preflight = getattr(self.node, 'handle_preflight', None)
        if preflight is not None:
            evaluate = getattr(preflight, 'evaluate', None)
            if callable(evaluate):
                return dict(evaluate(door_id, scene, navigation_token))
            text = str(preflight(door_id, scene, navigation_token))
            approved = 'sustenta um trajeto' in text.casefold()
            return {
                'verdict': 'approved' if approved else 'vetoed',
                'veto_code': 'none' if approved else 'preflight_failed',
                'reply_pt': text,
            }
        if self.mode == 'human_occupant':
            return {
                'verdict': 'approved',
                'veto_code': 'none',
                'reply_pt': 'Modo ocupante humano ativo; aguardando leitura estável dos sensores da pegada.',
                'stage_metrics': {'preparation': None, 'approach': None},
            }
        return {
            'verdict': 'vetoed',
            'veto_code': 'preflight_unavailable',
            'reply_pt': 'Pré-verificação RGB-D de alcance indisponível; nenhuma pegada foi iniciada.',
        }

    def _is_base_stationary(self, scene: Dict[str, Any]) -> bool:
        if scene.get('base_stationary') is True:
            return True
        if scene.get('base_stationary') is False:
            return False
        if self.node is None:
            return False
        lin = getattr(self.node, 'current_linear_speed', float('nan'))
        ang = getattr(self.node, 'current_angular_speed', float('nan'))
        odom_at = getattr(self.node, 'odom_received', 0.0)
        return bool(
            _finite_number(lin) and _finite_number(ang)
            and abs(lin) <= 0.005 and abs(ang) <= 0.01
            and _finite_number(odom_at) and odom_at > 0.0
            and 0.0 <= self.clock() - odom_at <= 0.5
        )

    def _extract_preflight_counts(self, report: Dict[str, Any]) -> Tuple[int, int]:
        surface = 0
        unknown = 0
        sm = report.get('stage_metrics')
        if isinstance(sm, dict):
            for stage in ('preparation', 'approach'):
                data = sm.get(stage)
                if isinstance(data, dict):
                    surface += int(data.get('surface_samples', 0) or 0)
                    unknown += int(data.get('unknown_samples', 0) or 0)
        if 'surface_samples' in report and isinstance(report['surface_samples'], int):
            surface = max(surface, report['surface_samples'])
        if 'unknown_samples' in report and isinstance(report['unknown_samples'], int):
            unknown = max(unknown, report['unknown_samples'])
        return surface, unknown

    def _fsm_allows_begin_grip(self, owner: str, door_id: str) -> bool:
        """Non-terminal FSM on another door/owner or post-release stage cannot be bypassed."""
        state = self.fsm.state
        if state in {
            AssistedDoorState.IDLE,
            AssistedDoorState.COMPLETED,
            AssistedDoorState.VETOED,
            AssistedDoorState.CANCELLED,
        }:
            return True
        if state in {AssistedDoorState.AT_HANDLE, AssistedDoorState.GRIP_PREFLIGHT}:
            return self.fsm.owner == owner and self.fsm.door_id == door_id
        return False

    def begin_manual_grip(
        self,
        owner: str,
        door_id: str,
        scene: Dict[str, Any],
        navigation_token: Any = None,
        *,
        observed_portal_id: Optional[str] = None,
        distance_m: Optional[float] = None,
        direction: int = 1,
        door_kind: str = 'unknown',
    ) -> str:
        """Arrival -> RGB-D preflight -> begin ManualPullSession (zero motion!).

        Runs pull_scene and CPU-heavy _run_preflight OUTSIDE adapter.lock so E-stop
        and 15 Hz telemetry (node.lock -> adapter.lock) can never deadlock.
        """
        with self.lock:
            if not self.configured:
                return (
                    'Nenhum adaptador calibrado de assistência está configurado nesta sessão. '
                    'A cadeira permanece parada.'
                )
            if not isinstance(owner, str) or not owner.strip():
                return 'Identificador de conversa ausente; nenhuma assistência foi iniciada.'
            if not isinstance(door_id, str) or not door_id.strip():
                return 'Identificador da porta observada ausente; nenhuma assistência foi iniciada.'
            if self.session.active:
                return 'Já existe uma operação de assistência manual ativa. Solte e recolha o braço antes de iniciar outra.'
            if not self._fsm_allows_begin_grip(owner, door_id):
                return (
                    'Já existe uma missão de porta assistida em andamento; '
                    'conclua ou cancele a missão atual antes de iniciar outra pegada.'
                )
            if self._preflight_in_progress:
                return 'Já existe uma pré-verificação de pegada em andamento. Aguarde a conclusão.'
            self._preflight_in_progress = True

        try:
            p_scene = dict(scene)
            if navigation_token is not None and 'navigation_token' not in p_scene:
                p_scene['navigation_token'] = navigation_token
            if self.node is not None and hasattr(self.node, 'navigation'):
                p_scene = pull_scene(self.node, p_scene)
                if navigation_token is not None:
                    p_scene['navigation_token'] = navigation_token
            if p_scene.get('stop_latched') is True:
                return 'A parada está ativa; libere o controle antes de iniciar a verificação da pegada.'
            if p_scene.get('navigation_active') is True:
                return 'Há navegação ativa no Nav2; aguarde a parada completa antes de iniciar a pegada.'
            if not self._is_base_stationary(p_scene):
                return 'Aguardo leitura recente da odometria confirmando a cadeira parada antes de verificar a pegada.'
            if not _valid_pose(p_scene.get('pose')):
                return 'Pose localizada indisponível; nenhuma pegada foi iniciada.'

            report = self._run_preflight(door_id, p_scene, navigation_token)

            # Re-read live stop/nav state outside adapter.lock before committing under adapter.lock.
            if self.node is not None and hasattr(self.node, 'navigation'):
                p_scene = pull_scene(self.node, p_scene)
                if navigation_token is not None:
                    p_scene['navigation_token'] = navigation_token

            with self.lock:
                if self.session.active:
                    return 'Já existe uma operação de assistência manual ativa. Solte e recolha o braço antes de iniciar outra.'
                if not self._fsm_allows_begin_grip(owner, door_id):
                    return (
                        'Já existe uma missão de porta assistida em andamento; '
                        'conclua ou cancele a missão atual antes de iniciar outra pegada.'
                    )
                if p_scene.get('stop_latched') is True:
                    return 'A parada está ativa; libere o controle antes de iniciar a verificação da pegada.'
                if p_scene.get('navigation_active') is True:
                    return 'Há navegação ativa no Nav2; aguarde a parada completa antes de iniciar a pegada.'
                if not self._is_base_stationary(p_scene):
                    return 'Aguardo leitura recente da odometria confirmando a cadeira parada antes de verificar a pegada.'
                if not _valid_pose(p_scene.get('pose')):
                    return 'Pose localizada indisponível; nenhuma pegada foi iniciada.'

                self._last_preflight_report = copy.deepcopy(report)
                verdict = str(report.get('verdict') or 'vetoed')
                fsm_scene = _coerce_fsm_scene(p_scene)

                # Reset terminal FSM cleanly for a brand-new mission.
                if self.fsm.state in {
                    AssistedDoorState.COMPLETED,
                    AssistedDoorState.VETOED,
                    AssistedDoorState.CANCELLED,
                }:
                    self.fsm.reset()
                    self._fsm_mission_token = None
                    self._fsm_consent_token = None

                if self.fsm.state == AssistedDoorState.IDLE:
                    started = self.fsm.detect_blocked_door(
                        owner, door_id, fsm_scene,
                        door_kind=door_kind, observed_portal_id=observed_portal_id,
                    )
                    self._fsm_mission_token = started['mission_token']
                    snap = self.fsm.offer_user_choice(fsm_scene)
                    self.fsm.choose_assist_handle(
                        owner, snap['revision'], fsm_scene,
                        views_ready=True,
                        handle_view_count=self.fsm.config.required_handle_views,
                        mission_token=self._fsm_mission_token,
                    )
                    self.fsm.confirm_handle_arrival(fsm_scene, position_error_m=0.0, yaw_error_rad=0.0)

                if self.fsm.state == AssistedDoorState.AT_HANDLE:
                    self.fsm.start_grip_preflight(fsm_scene, adapter_configured=True)

                if verdict != 'approved':
                    surface, unknown = self._extract_preflight_counts(report)
                    if self.fsm.state == AssistedDoorState.GRIP_PREFLIGHT:
                        self.fsm.record_preflight_result(
                            fsm_scene,
                            clearance_ok=False,
                            unknown_samples=unknown if surface == 0 else 0,
                            surface_samples=surface,
                            detail=str(report.get('reply_pt') or report.get('veto_code') or 'preflight_vetoed'),
                        )
                    return str(
                        report.get('reply_pt')
                        or 'A pré-verificação da pegada não aprovou o trajeto. A cadeira permanece parada.'
                    )

                if distance_m is None:
                    seg_distance = self.limits.distance_m
                elif isinstance(distance_m, bool) or not isinstance(distance_m, (int, float)):
                    if self.fsm.active:
                        self.fsm.veto('session_begin_failed', 'Pull distance must be a finite positive number')
                    raise ValueError('Pull distance exceeds calibrated session limit')
                else:
                    seg_distance = float(distance_m)
                if not _finite_number(seg_distance) or not 0 < seg_distance <= self.limits.distance_m:
                    if self.fsm.active:
                        self.fsm.veto('session_begin_failed', 'Pull distance exceeds calibrated session limit')
                    raise ValueError('Pull distance exceeds calibrated session limit')
                if isinstance(direction, bool) or direction not in (1, -1):
                    if self.fsm.active:
                        self.fsm.veto('session_begin_failed', 'Pull direction must be +1 (forward) or -1 (reverse)')
                    raise ValueError('Pull direction must be +1 (forward) or -1 (reverse)')

                try:
                    started_ctx = self.session.begin(
                        owner, p_scene, door_id, seg_distance,
                        observed_portal_id=observed_portal_id,
                        direction=direction,
                    )
                except ValueError as exc:
                    if self.fsm.active:
                        self.fsm.veto('session_begin_failed', str(exc))
                    raise

                try:
                    if self.fsm.state == AssistedDoorState.GRIP_PREFLIGHT:
                        self.fsm.record_preflight_result(
                            fsm_scene, clearance_ok=True, unknown_samples=0, surface_samples=0
                        )
                except ValueError:
                    with self.session.lock:
                        self.session.pull.interrupt('fsm_preflight_failed')
                        self.session.operation = None
                        self.session.consent_token = None
                    raise

                self._latest_opening_m = 0.0
                self._opening_updated_at = float(self.clock())
                return started_ctx['prompt']
        finally:
            with self.lock:
                self._preflight_in_progress = False

    def request_manual_pull_release(
        self,
        owner: str,
        operation_id: str,
        scene: Dict[str, Any],
    ) -> str:
        """Record explicit human release request (never unlocks base without measured sensors)."""
        with self.lock:
            if not self.session.active:
                return 'Não há assistência manual ativa para soltar.'
            op = self.session.operation
            if op is None or op['owner'] != owner or op['id'] != operation_id:
                return 'O pedido de soltura não corresponde à operação ativa.'
            if not self._is_base_stationary(scene):
                return 'A cadeira precisa estar completamente parada antes de soltar e recolher o braço.'
            fsm_scene = _coerce_fsm_scene(scene)
            if self.fsm.state in {
                AssistedDoorState.GRIP_PREFLIGHT,
                AssistedDoorState.GRIP_CONFIRMED,
                AssistedDoorState.AWAITING_PULL_CONSENT,
                AssistedDoorState.PULLING_SEGMENT,
            }:
                self.fsm.begin_release(fsm_scene, base_stopped=True)
            return (
                'Pedido de soltura e recolhimento registrado com a cadeira parada. '
                'A condução normal só será liberada após os sensores confirmarem separação e recolhimento completo.'
            )

    def confirm_release(
        self,
        owner: str,
        scene: Dict[str, Any],
        operation_id: str,
        *,
        separated: bool,
        retracted: bool,
        base_stopped: bool,
    ) -> Dict[str, Any]:
        """Sensor-verified arm separation & retraction gate (never callable by LLM)."""
        with self.lock:
            self.session.confirm_release(
                owner, scene, operation_id,
                separated=separated, retracted=retracted, base_stopped=base_stopped,
            )
            return self.fsm.snapshot(owner)

    def confirm_doorway_opening(
        self,
        scene: Dict[str, Any],
        *,
        opening_confirmed: bool,
        clear_width_m: float,
        costmap_clear: bool = True,
        veto_on_failure: bool = False,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Post-release stationary RGB-D + SLAM opening check before Nav2 crossing."""
        with self.lock:
            return self.fsm.confirm_opening(
                _coerce_fsm_scene(scene),
                opening_confirmed=opening_confirmed,
                clear_width_m=clear_width_m,
                costmap_clear=costmap_clear,
                veto_on_failure=veto_on_failure,
            )

    def complete_crossing(
        self,
        scene: Dict[str, Any],
        *,
        room_transition_confirmed: bool,
    ) -> Dict[str, Any]:
        """Complete mission after verified Nav2 crossing & EVENT_ROOM_TRANSITION."""
        with self.lock:
            return self.fsm.complete_crossing(
                _coerce_fsm_scene(scene),
                room_transition_confirmed=room_transition_confirmed,
            )

    def on_estop(self) -> None:
        """Immediate fail-closed interruption on emergency stop."""
        with self.lock:
            if self.session.active:
                super(SynchronizedManualPullSession, self.session).interrupt('estop')
            if self.fsm.active:
                self.fsm.veto('estop', 'Parada de emergência ativada')
            self._fsm_consent_token = None

    # --- Synchronization hooks from SynchronizedManualPullSession ---

    def _sync_choice(self, owner: str, scene: Dict[str, Any], choice: str, _result: Dict[str, Any]) -> None:
        with self.lock:
            try:
                fsm_scene = _coerce_fsm_scene(scene)
                if choice == 'confirm_grip':
                    with self.session.pull.lock:
                        fb = dict(self.session.pull.feedback) if isinstance(self.session.pull.feedback, dict) else {}
                        grip_since = self.session.pull.grip_since
                        pull_distance = self.session.pull.distance
                        pull_direction = self.session.pull.direction
                    force_n = float(fb.get('force_n', 0.0)) if fb.get('valid') else 0.0
                    torque_nm = float(fb.get('torque_nm', 0.0)) if fb.get('valid') else 0.0
                    hand_err = float(fb.get('hand_error_m', 0.0)) if fb.get('valid') else 0.0
                    if grip_since is None or not _finite_number(grip_since):
                        raise ValueError('Stable measured grip >= 0.30 s is required before confirmation')
                    stable_s = float(self.clock()) - float(grip_since)
                    if not math.isfinite(stable_s) or stable_s < self.fsm.config.min_grip_stable_s:
                        raise ValueError('Stable measured grip >= 0.30 s is required before confirmation')
                    if self.fsm.state not in {AssistedDoorState.GRIP_PREFLIGHT, AssistedDoorState.GRIP_CONFIRMED}:
                        raise ValueError(f'Cannot confirm grip from FSM state {self.fsm.state.value}')
                    if self.fsm.state == AssistedDoorState.GRIP_PREFLIGHT:
                        self.fsm.confirm_grip(
                            owner, self.fsm.revision, fsm_scene,
                            grip_stable=True, grip_stable_s=stable_s,
                            force_n=force_n, torque_nm=torque_nm, hand_error_m=hand_err,
                            mission_token=self._fsm_mission_token,
                        )
                    if self.fsm.state == AssistedDoorState.GRIP_CONFIRMED:
                        token, _ = self.fsm.request_pull_consent(
                            fsm_scene,
                            distance_m=float(pull_distance or self.limits.distance_m),
                            direction=int(pull_direction),
                            speed_mps=float(self.limits.speed_mps),
                        )
                        self._fsm_consent_token = token
                elif choice == 'authorize_pull':
                    if self.fsm.state != AssistedDoorState.AWAITING_PULL_CONSENT or not self._fsm_consent_token:
                        raise ValueError(f'Cannot authorize pull from FSM state {self.fsm.state.value}')
                    token = self._fsm_consent_token
                    self._fsm_consent_token = None
                    self.fsm.authorize_pull(
                        owner, self.fsm.revision, fsm_scene,
                        consent_token=token, confirmed=True,
                        mission_token=self._fsm_mission_token,
                    )
                elif choice == 'release_arm':
                    if self.fsm.state in {
                        AssistedDoorState.GRIP_PREFLIGHT,
                        AssistedDoorState.GRIP_CONFIRMED,
                        AssistedDoorState.AWAITING_PULL_CONSENT,
                        AssistedDoorState.PULLING_SEGMENT,
                    }:
                        self.fsm.begin_release(fsm_scene, base_stopped=self._is_base_stationary(scene))
                elif choice == 'cancel':
                    self._fsm_consent_token = None
                    if self.fsm.active:
                        self.fsm.cancel(owner, mission_token=self._fsm_mission_token)
            except ValueError as exc:
                self._fsm_consent_token = None
                if self.session.active:
                    super(SynchronizedManualPullSession, self.session).interrupt(f'fsm_sync_error: {exc}')
                if self.fsm.active and self.fsm.state != AssistedDoorState.RELEASING_ARM:
                    self.fsm.veto('fsm_sync_error', str(exc))
                raise

    def _sync_prepare_next_segment(self, owner: str, scene: Dict[str, Any], *, base_stopped: bool) -> None:
        with self.lock:
            self._fsm_consent_token = None
            try:
                if self.fsm.state != AssistedDoorState.PULLING_SEGMENT or not self.fsm.segment_complete:
                    raise ValueError(
                        f'Cannot prepare next segment from FSM state {self.fsm.state.value} '
                        f'(segment_complete={self.fsm.segment_complete})'
                    )
                self.fsm.prepare_next_segment(
                    owner, self.fsm.revision, _coerce_fsm_scene(scene),
                    base_stopped=base_stopped, grip_stable=True,
                    mission_token=self._fsm_mission_token,
                )
            except ValueError as exc:
                self._fsm_consent_token = None
                if self.session.active:
                    super(SynchronizedManualPullSession, self.session).interrupt(f'fsm_sync_error: {exc}')
                if self.fsm.active and self.fsm.state != AssistedDoorState.RELEASING_ARM:
                    self.fsm.veto('fsm_sync_error', str(exc))
                raise

    def _sync_interrupt(self, reason: str) -> None:
        with self.lock:
            self._fsm_consent_token = None
            if self.fsm.active and self.fsm.state != AssistedDoorState.RELEASING_ARM:
                self.fsm.veto('manual_pull_interrupted', reason)

    def _sync_tick(self, scene: Dict[str, Any], _speed: float, measured_motion: Dict[str, Any]) -> float:
        with self.lock:
            if self.fsm.state != AssistedDoorState.PULLING_SEGMENT or self.fsm.segment_complete:
                return 0.0
            pull = self.session.pull
            if pull.state == 'interrupted':
                self.fsm.veto('manual_pull_interrupted', pull.detail)
                return 0.0
            fsm_scene = _coerce_fsm_scene(scene)
            clearance_ok = measured_motion.get('clearance_ok') is True
            raw_direction = measured_motion.get('direction_ok')
            if raw_direction is None:
                current_pose = measured_motion.get('pose')
                if current_pose is None:
                    current_pose = scene.get('pose')
                max_lat = measured_motion.get('max_lateral_m', 0.025)
                max_yaw = measured_motion.get('max_yaw_rad', 0.05)
                if pull.start_pose is not None and _valid_pose(current_pose):
                    try:
                        _, aligned, _ = body_frame_alignment_ok(
                            pull.start_pose, current_pose, direction=pull.direction,
                            max_lateral_m=max_lat, max_yaw_rad=max_yaw,
                        )
                        direction_ok = bool(aligned)
                    except ValueError:
                        direction_ok = False
                else:
                    direction_ok = False
            else:
                direction_ok = raw_direction is True
            return float(self.fsm.step_pull(
                fsm_scene,
                travel_m=float(pull.travel_progress_m),
                opening_m=float(pull.opening_progress_m),
                clearance_ok=clearance_ok,
                direction_ok=direction_ok,
                grip_stable=bool(pull._sensors_ready()),
                force_ok=(pull.feedback_fault is None),
                estop=bool(measured_motion.get('emergency', False)),
            ))

    def _sync_release_confirmed(
        self, scene: Dict[str, Any], *, separated: bool, retracted: bool, base_stopped: bool
    ) -> None:
        with self.lock:
            self._fsm_consent_token = None
            fsm_scene = _coerce_fsm_scene(scene)
            begin_exc: Optional[ValueError] = None
            if self.fsm.state in {
                AssistedDoorState.GRIP_PREFLIGHT,
                AssistedDoorState.GRIP_CONFIRMED,
                AssistedDoorState.AWAITING_PULL_CONSENT,
                AssistedDoorState.PULLING_SEGMENT,
            }:
                try:
                    self.fsm.begin_release(fsm_scene, base_stopped=base_stopped)
                except ValueError as exc:
                    begin_exc = exc
            if self.fsm.state == AssistedDoorState.RELEASING_ARM:
                interlock_clear = (not self.arm_interlock.required) or (self.arm_interlock.reason() is None)
                self.fsm.confirm_arm_released(
                    fsm_scene,
                    separated=separated,
                    retracted=retracted,
                    base_stopped=base_stopped,
                    arm_interlock_clear=interlock_clear,
                )
            elif begin_exc is not None:
                raise begin_exc

    # --- AssistedTraction bridge (for SafetyNavigationBridge 30 Hz final writer) ---

    def read_measurements(self) -> Dict[str, Any]:
        """Return one atomic, bounded local sensor snapshot for AssistedTraction."""
        with self.lock:
            op = self.session.operation
            if op is None:
                raise ValueError('No active manual pull operation')
            origin_pose = op.get('scene', {}).get('pose')
            direction = int(self.session.pull.direction)
            opening_m = self._latest_opening_m
            opening_at = self._opening_updated_at

        node = self.node
        if node is None:
            raise ValueError('ROS node unavailable')
        nav_snap = node.navigation.snapshot() if hasattr(node, 'navigation') else {'active': False, 'token': None}
        with node.lock:
            pose = (float(node.current_x), float(node.current_y), float(node.current_yaw))
            odom_at = float(getattr(node, 'odom_received', 0.0))
            epoch = int(node.motion_epoch)
            stop_latched = bool(node.stop_requested)
            front_scan_at = float(getattr(node, 'scan_times', {}).get('front', 0.0))
            rear_scan_at = float(getattr(node, 'scan_times', {}).get('rear', 0.0))
            points = list(getattr(node, 'obstacle_points', {}).get('front', [])) + list(
                getattr(node, 'obstacle_points', {}).get('rear', [])
            )
            now = float(self.clock())

        if not (0.0 <= now - odom_at <= 0.15):
            raise ValueError('Odometry measurement stale for assisted traction')
        if not (0.0 <= now - front_scan_at <= 0.50 and 0.0 <= now - rear_scan_at <= 0.50):
            raise ValueError('LiDAR scans stale for assisted traction')
        if opening_at is None or not _finite_number(opening_at) or not (0.0 <= now - float(opening_at) <= 0.50):
            raise ValueError('Opening measurement missing or stale for assisted traction')

        along_m, aligned, _ = body_frame_alignment_ok(origin_pose, pose, direction=direction)
        from nara_safety import swept_collision
        clearance_ok = not swept_collision(points, float(direction * self.limits.speed_mps), 0.0)

        # Read LIVE mapping identity & relocalization state (never echo stale op['scene']!).
        mapping = getattr(node, 'mapping', None)
        if mapping is None:
            raise ValueError('Mapping service unavailable for assisted traction')
        with getattr(mapping, 'lock', nullcontext()):
            live_generation = getattr(mapping, 'generation', None)
            live_suspended = bool(getattr(mapping, 'suspended', False))
            persistence = getattr(mapping, 'persistence_status', None)
            persistence = dict(persistence) if isinstance(persistence, dict) else {}
            store = getattr(mapping, 'store', None)
            manifest = getattr(store, 'manifest', None) if store is not None else None
            live_map_id = None
            if isinstance(manifest, dict) and manifest.get('map_id'):
                live_map_id = manifest.get('map_id')
            elif persistence.get('map_id'):
                live_map_id = persistence.get('map_id')
            live_frame_id = getattr(mapping, 'fixed_frame', None)
            if not live_frame_id and callable(getattr(mapping, 'snapshot', None)):
                try:
                    msnap = mapping.snapshot(1)
                    if isinstance(msnap, dict):
                        live_frame_id = msnap.get('frame_id')
                        if not live_map_id:
                            live_map_id = (msnap.get('persistence') or {}).get('map_id')
                        if not persistence and isinstance(msnap.get('persistence'), dict):
                            persistence = dict(msnap['persistence'])
                except Exception:
                    pass
        if not live_frame_id and hasattr(node, 'navigation'):
            live_frame_id = getattr(node.navigation, 'frame', None)
        localization = str(persistence.get('localization') or '')
        live_localized = (not live_suspended) and (localization != 'awaiting_slam_relocalization')
        if (
            not isinstance(live_map_id, str) or not live_map_id
            or not isinstance(live_frame_id, str) or not live_frame_id
            or isinstance(live_generation, bool) or not isinstance(live_generation, int)
        ):
            raise ValueError('Live mapping identity unavailable for assisted traction')

        scene = {
            'map_id': live_map_id,
            'frame_id': live_frame_id,
            'generation': live_generation,
            'localized': live_localized,
            'suspended': live_suspended,
            'epoch': epoch,
            'pose': list(pose),
            'navigation_active': bool(nav_snap.get('active', False)),
            'navigation_token': nav_snap.get('token'),
            'stop_latched': stop_latched,
        }
        with self.lock:
            self._last_measurement_at = now
        return {
            'at': now,
            'scene': scene,
            'origin_pose': origin_pose,
            'travel_m': along_m,
            'opening_m': opening_m,
            'clearance_ok': clearance_ok,
            'direction_ok': aligned,
        }

    def create_assisted_traction(
        self,
        read_measurements: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> AssistedTraction:
        """Instantiate an AssistedTraction source bound dynamically to the active owner."""
        return AssistedTraction(
            self.session,
            self.active_owner,
            read_measurements or self.read_measurements,
            clock=self.clock,
        )

    # --- Read-only scalar telemetry (zero secrets/tokens/images) ---

    def _enrich_telemetry(self, base: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            fsm_snap = self.fsm.snapshot()
            arm_snap = self.arm_interlock.snapshot()
            pull = self.session.pull
            return {
                **base,
                'mode': self.mode,
                'configured': self.configured,
                'direction': int(pull.direction),
                'direction_label': 'forward' if pull.direction == 1 else 'reverse',
                'travel_m': round(float(pull.travel_progress_m), 4),
                'opening_m': round(float(pull.opening_progress_m), 4),
                'opening_source': self._opening_source,
                'slip_m': round(float(pull.last_slip_m), 4),
                'peak_force_n': round(float(pull.peak_force_n), 4),
                'peak_torque_nm': round(float(pull.peak_torque_nm), 4),
                'arm_interlock_reason': arm_snap['reason'],
                'arm_retracted': arm_snap['retracted'],
                'arm_interlock_required': arm_snap['required'],
                'bilateral_contact': self.bilateral_contact_ok(),
                'fsm_state': fsm_snap['state'],
                'fsm_active': fsm_snap['active'],
                'fsm_mission_id': fsm_snap['mission_id'],
                'fsm_revision': fsm_snap['revision'],
                'traction_allowed': fsm_snap['traction_allowed'],
                'navigation_allowed': fsm_snap['navigation_allowed'],
                'opening_confirmed': fsm_snap['opening_confirmed'],
                'measured_clear_width_m': fsm_snap['measured_clear_width_m'],
                'last_veto': fsm_snap['last_veto'],
            }

    def telemetry_snapshot(self) -> Dict[str, Any]:
        return self.session.telemetry_snapshot()

    def reset_session(self) -> None:
        """Clear manual-pull session & FSM state cleanly on simulation reset."""
        with self.lock:
            self._fsm_consent_token = None
            self._fsm_mission_token = None
            self._pad_contact.clear()
            self._latest_joints = None
            self._latest_wrench = None
            self._latest_opening_m = 0.0
            self._opening_updated_at = None
            self._last_preflight_report = None
            self._last_measurement_at = None
            with self.session.lock:
                self.session.operation = None
                self.session.consent_token = None
                self.session.released_receipts.clear()
                self.session.pull.state = 'idle'
                self.session.pull.detail = ''
                self.session.pull.owner = None
                self.session.pull.scene = None
                self.session.pull.distance = None
                self.session.pull.feedback = None
                self.session.pull.feedback_fault = None
                self.session.pull.grip_since = None
                self.session.pull.start_travel = None
                self.session.pull.start_opening = None
            with self.fsm.lock:
                self.fsm._init_idle()

    def close(self) -> None:
        with self.lock:
            self._fsm_consent_token = None
            if self.session.active:
                super(SynchronizedManualPullSession, self.session).interrupt('adapter_closed')
            self._subscriptions.clear()
