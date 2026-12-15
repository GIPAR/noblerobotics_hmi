"""Consent and sensor supervisor for assisted sliding-door traction.

Returns a bounded signed linear speed request in robot body frame; the robot
adapter must also apply its collision, direction and emergency checks. No
default human force limits, no actuator publishing, no simulation coordinates
and no model calls.
"""
from dataclasses import dataclass
import math
import secrets
import threading
import time


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_pose(pose):
    return (isinstance(pose, (list, tuple)) and len(pose) == 3
            and all(_finite_number(v) for v in pose))


def _valid_direction(direction):
    return isinstance(direction, int) and not isinstance(direction, bool) and direction in (1, -1)


def body_frame_displacement(origin_pose, current_pose, direction=1):
    """Compute pull-start body-frame displacement independent of world axes.

    Returns signed along-track progress in the authorized pull direction
    (positive when moving in the authorized direction, whether forward +1 or
    reverse -1), signed forward displacement, lateral drift, and heading drift.
    """
    if not _valid_direction(direction):
        raise ValueError('Pull direction must be +1 (forward) or -1 (reverse)')
    if not _valid_pose(origin_pose) or not _valid_pose(current_pose):
        raise ValueError('Finite 3-tuple poses (x, y, yaw) are required')
    x0, y0, yaw0 = map(float, origin_pose)
    x1, y1, yaw1 = map(float, current_pose)
    dx, dy = x1 - x0, y1 - y0
    c, s = math.cos(yaw0), math.sin(yaw0)
    forward_m = c * dx + s * dy
    lateral_m = -s * dx + c * dy
    dyaw_rad = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
    return {
        'along_m': direction * forward_m,
        'forward_m': forward_m,
        'lateral_m': lateral_m,
        'dyaw_rad': dyaw_rad,
        'direction': direction,
    }


def body_frame_alignment_ok(origin_pose, current_pose, direction=1, *,
                            max_lateral_m=0.025, max_yaw_rad=0.05):
    """Validate body-frame lateral and heading alignment for arbitrary door orientation."""
    if not (_finite_number(max_lateral_m) and max_lateral_m > 0
            and _finite_number(max_yaw_rad) and max_yaw_rad > 0):
        raise ValueError('Finite positive alignment tolerances are required')
    disp = body_frame_displacement(origin_pose, current_pose, direction=direction)
    aligned = abs(disp['lateral_m']) <= max_lateral_m and abs(disp['dyaw_rad']) <= max_yaw_rad
    return disp['along_m'], aligned, disp


@dataclass(frozen=True)
class PullLimits:
    force_n: float
    torque_nm: float
    hand_error_m: float
    speed_mps: float
    distance_m: float
    slip_m: float
    feedback_ttl_s: float = .25

    def __post_init__(self):
        if not all(_finite_number(v) and v > 0 for v in vars(self).values()):
            raise ValueError('Finite positive calibrated limits are required')
        if self.speed_mps > .08 or self.distance_m > .6 or self.feedback_ttl_s > .5:
            raise ValueError('Assisted pull exceeds operational bounds')


class ManualPull:
    feedback_fault_details = {
        'contact_lost': 'O sensor deixou de confirmar a pegada no puxador',
        'force_limit': 'A força medida no punho excedeu o limite',
        'torque_limit': 'O torque medido no punho excedeu o limite',
        'hand_position_limit': 'O deslocamento medido da mão excedeu o limite',
        'invalid_feedback': 'A leitura dos sensores da pegada ficou inválida',
    }

    def __init__(self, limits: PullLimits, *, clock=time.monotonic):
        self.limits = limits
        self.clock = clock
        self.lock = threading.RLock()
        self.state = 'idle'
        self.detail = 'Nenhuma assistência ativa'
        self.feedback = None
        self.owner = None
        self.scene = None
        self.token = None
        self.grip_since = None
        self.distance = None
        self.direction = 1
        self.start_pose = None
        self.start_travel = None
        self.start_opening = None
        self.feedback_fault = None
        self.travel_progress_m = 0.0
        self.opening_progress_m = 0.0
        self.last_slip_m = 0.0
        self.lateral_drift_m = 0.0
        self.yaw_drift_rad = 0.0
        self.peak_force_n = 0.0
        self.peak_torque_nm = 0.0
        self.peak_hand_error_m = 0.0
        self.last_commanded_speed_mps = 0.0

    @staticmethod
    def identity(scene):
        # Pose intentionally changes during the authorized straight pull.
        return tuple(scene.get(k) for k in ('map_id', 'frame_id', 'generation', 'epoch'))

    def begin(self, owner, scene, distance_m, *, direction=1):
        if not owner or any(scene.get(k) is None for k in ('map_id', 'frame_id', 'generation', 'epoch')):
            raise ValueError('Owner and localized scene are required')
        if not _finite_number(distance_m) or not 0 < distance_m <= self.limits.distance_m:
            raise ValueError('Pull distance exceeds calibrated session limit')
        if not _valid_direction(direction):
            raise ValueError('Pull direction must be +1 (forward) or -1 (reverse)')
        with self.lock:
            if self.state in {'awaiting_grip', 'awaiting_consent', 'pulling'}:
                raise ValueError('Another assisted pull is active')
            self.owner = owner
            self.scene = self.identity(scene)
            self.distance = float(distance_m)
            self.direction = direction
            pose = scene.get('pose')
            self.start_pose = tuple(map(float, pose)) if _valid_pose(pose) else None
            self.start_travel = None
            self.start_opening = None
            self.state = 'awaiting_grip'
            self.detail = 'Aguardando pegada medida e confirmação da pessoa'
            self.feedback = None
            self.token = None
            self.grip_since = None
            self.feedback_fault = None
            self.travel_progress_m = 0.0
            self.opening_progress_m = 0.0
            self.last_slip_m = 0.0
            self.lateral_drift_m = 0.0
            self.yaw_drift_rad = 0.0
            self.peak_force_n = 0.0
            self.peak_torque_nm = 0.0
            self.peak_hand_error_m = 0.0
            self.last_commanded_speed_mps = 0.0

    def observe(self, *, grip, force_n, torque_nm, hand_error_m):
        with self.lock:
            now = self.clock()
            if self.feedback is None or now - self.feedback['at'] > self.limits.feedback_ttl_s:
                self.grip_since = None
                if self.feedback is not None and self.state in {'awaiting_consent', 'pulling'}:
                    self._interrupt('O retorno da pegada ficou indisponível; a autorização anterior foi invalidada')
            values = (force_n, torque_nm, hand_error_m)
            valid = all(_finite_number(v) and v >= 0 for v in values)
            self.feedback = {
                'at': now, 'grip': grip is True, 'force_n': force_n,
                'torque_nm': torque_nm, 'hand_error_m': hand_error_m, 'valid': valid,
            }
            if valid:
                self.peak_force_n = max(self.peak_force_n, float(force_n))
                self.peak_torque_nm = max(self.peak_torque_nm, float(torque_nm))
                self.peak_hand_error_m = max(self.peak_hand_error_m, float(hand_error_m))
            violations = []
            if grip is not True:
                violations.append('contact_lost')
            if valid:
                for value, limit, reason in (
                    (force_n, self.limits.force_n, 'force_limit'),
                    (torque_nm, self.limits.torque_nm, 'torque_limit'),
                    (hand_error_m, self.limits.hand_error_m, 'hand_position_limit'),
                ):
                    if value > limit:
                        violations.append(reason)
            else:
                violations.append('invalid_feedback')
            safe = not violations
            self.grip_since = (self.grip_since if self.grip_since is not None else now) if safe else None
            if not safe and self.state in {'awaiting_consent', 'pulling'}:
                self.feedback_fault = {
                    'stage': self.state, 'violations': tuple(violations), 'grip': grip is True,
                    'force_n': force_n if valid else None, 'torque_nm': torque_nm if valid else None,
                    'hand_error_m': hand_error_m if valid else None,
                }
                self._interrupt('. '.join(self.feedback_fault_details[reason] for reason in violations))

    def _sensors_ready(self):
        f = self.feedback
        now = self.clock()
        return bool(
            f and f['valid'] and f['grip'] and 0 <= now - f['at'] <= self.limits.feedback_ttl_s
            and self.grip_since is not None and now - self.grip_since >= .3
        )

    def confirm_grip(self, owner, scene):
        with self.lock:
            if owner != self.owner or self.identity(scene) != self.scene or self.state != 'awaiting_grip':
                raise ValueError('Grip confirmation does not belong to this operation')
            if not self._sensors_ready():
                raise ValueError('Pegada ainda não confirmada por retorno recente e estável')
            self.state = 'awaiting_consent'
            self.token = secrets.token_hex(16)
            direction_text = 'para frente' if self.direction == 1 else 'para trás'
            self.detail = f'Pegada confirmada. Posso deslocar a cadeira devagar ({direction_text}) ao longo do trilho?'
            return self.token

    def authorize(self, owner, scene, token, *, confirmed):
        with self.lock:
            if self.state != 'awaiting_consent' or owner != self.owner or self.identity(scene) != self.scene:
                raise ValueError('Authorization does not belong to the pending operation')
            if not isinstance(token, str) or not self.token or not secrets.compare_digest(token, self.token):
                raise ValueError('Authorization token is no longer valid')
            if confirmed is not True:
                raise ValueError('Explicit separate consent is required')
            if not self._sensors_ready():
                self._interrupt('Retorno da pegada ficou indisponível antes da autorização')
                raise ValueError(self.detail)
            self.state = 'pulling'
            self.token = None
            self.started = self.clock()
            self.start_travel = None
            self.start_opening = None
            pose = scene.get('pose')
            if _valid_pose(pose):
                self.start_pose = tuple(map(float, pose))
            self.detail = 'Tração autorizada com supervisão de contato e força'

    def tick(self, scene, *, travel_m=None, opening_m, clearance_ok, direction_ok=None,
             emergency=False, pose=None, max_lateral_m=0.025, max_yaw_rad=0.05):
        with self.lock:
            if self.state not in {'awaiting_grip', 'awaiting_consent', 'pulling'}:
                self.last_commanded_speed_mps = 0.0
                return 0.0
            if emergency or self.identity(scene) != self.scene:
                self._interrupt('Parada, mapa ou missão mudou')
                return 0.0
            if self.state == 'awaiting_grip':
                self.last_commanded_speed_mps = 0.0
                return 0.0
            if not self._sensors_ready():
                self._interrupt('Retorno da pegada ficou indisponível')
                return 0.0
            if self.state != 'pulling':
                self.last_commanded_speed_mps = 0.0
                return 0.0
            current_pose = pose if pose is not None else scene.get('pose')
            if self.start_pose is None and _valid_pose(current_pose):
                self.start_pose = tuple(map(float, current_pose))
            if travel_m is None or direction_ok is None:
                if self.start_pose is None or not _valid_pose(current_pose):
                    self._interrupt('Sem pose localizada válida para medir deslocamento no referencial do corpo')
                    return 0.0
                try:
                    along_m, aligned, disp = body_frame_alignment_ok(
                        self.start_pose, current_pose, direction=self.direction,
                        max_lateral_m=max_lateral_m, max_yaw_rad=max_yaw_rad,
                    )
                except ValueError:
                    self._interrupt('Parâmetros inválidos de alinhamento no referencial do corpo')
                    return 0.0
                self.lateral_drift_m = disp['lateral_m']
                self.yaw_drift_rad = disp['dyaw_rad']
                if travel_m is None:
                    travel_m = along_m
                if direction_ok is None:
                    direction_ok = aligned
            elif self.start_pose is not None and _valid_pose(current_pose):
                disp = body_frame_displacement(self.start_pose, current_pose, direction=self.direction)
                self.lateral_drift_m = disp['lateral_m']
                self.yaw_drift_rad = disp['dyaw_rad']
            if clearance_ok is not True or direction_ok is not True:
                self._interrupt('Sem trajeto livre e alinhamento confirmado com o trilho')
                return 0.0
            if not all(_finite_number(v) for v in (travel_m, opening_m)):
                self._interrupt('Sem deslocamento e abertura medidos')
                return 0.0
            if self.start_travel is None:
                self.start_travel = float(travel_m)
                self.start_opening = float(opening_m)
            travel = float(travel_m) - self.start_travel
            opening = float(opening_m) - self.start_opening
            self.travel_progress_m = travel
            self.opening_progress_m = opening
            self.last_slip_m = abs(travel - opening)
            if travel < -.02 or opening < -.02 or self.last_slip_m > self.limits.slip_m:
                self._interrupt('Mão e porta não acompanharam o deslocamento esperado')
                return 0.0
            if travel >= self.distance or opening >= self.distance:
                self.state = 'complete'
                self.last_commanded_speed_mps = 0.0
                self.detail = 'Trecho autorizado concluído; parar e soltar antes de outra manobra'
                return 0.0
            if self.clock() - self.started > self.distance / self.limits.speed_mps * 3 + 5:
                self._interrupt('Prazo da tração terminou')
                return 0.0
            commanded = float(self.direction * self.limits.speed_mps)
            self.last_commanded_speed_mps = commanded
            return commanded

    def cancel(self, owner):
        with self.lock:
            if owner != self.owner:
                raise ValueError('Operation belongs to another user')
            if self.state in {'awaiting_grip', 'awaiting_consent', 'pulling'}:
                self._interrupt('Assistência cancelada pela pessoa')

    def _interrupt(self, detail):
        self.state = 'interrupted'
        self.detail = detail
        self.token = None
        self.last_commanded_speed_mps = 0.0

    def interrupt(self, reason):
        with self.lock:
            if self.state in {'awaiting_grip', 'awaiting_consent', 'pulling'}:
                self._interrupt(str(reason)[:300])

    def snapshot(self, owner):
        with self.lock:
            if owner != self.owner:
                return {'state': 'unavailable'}
            valid_fb = bool(self.feedback and self.feedback['valid'])
            result = {
                'state': self.state,
                'detail': self.detail,
                'distance_m': self.distance,
                'direction': self.direction,
                'direction_label': 'forward' if self.direction == 1 else 'reverse',
                'force_n': self.feedback['force_n'] if valid_fb else None,
                'torque_nm': self.feedback['torque_nm'] if valid_fb else None,
                'hand_error_m': self.feedback['hand_error_m'] if valid_fb else None,
                'feedback_age_s': max(0., self.clock() - self.feedback['at']) if self.feedback else None,
                'grip_confirmed': self._sensors_ready(),
                'travel_m': round(self.travel_progress_m, 4),
                'opening_m': round(self.opening_progress_m, 4),
                'slip_m': round(self.last_slip_m, 4),
                'lateral_drift_m': round(self.lateral_drift_m, 4),
                'yaw_drift_rad': round(self.yaw_drift_rad, 4),
                'peak_force_n': round(self.peak_force_n, 4),
                'peak_torque_nm': round(self.peak_torque_nm, 4),
                'commanded_speed_mps': round(self.last_commanded_speed_mps, 4),
            }
            if self.feedback_fault:
                result['feedback_fault'] = {
                    **self.feedback_fault,
                    'violations': list(self.feedback_fault['violations']),
                }
            return result


class ArmEnvelopeInterlock:
    """Normal teleoperation/Nav2 cannot drive with the study arm deployed.

    A separate verified pull adapter is required to permit traction. This class
    deliberately has no generic bypass or model-controlled unlock.
    """
    names = ('occupant_shoulder_yaw', 'occupant_shoulder_pitch', 'occupant_elbow', 'occupant_wrist_pitch')

    def __init__(self, *, required=False, clock=time.monotonic, max_age_s=0.4):
        self.required = required
        self.clock = clock
        self.max_age_s = float(max_age_s)
        self.lock = threading.RLock()
        self.at = None
        self.retracted = False
        self.last_stamp_ns = None

    def observe(self, names, positions, *, stamp_ns=None):
        values = dict(zip(names, positions))
        if not any(n in values for n in self.names):
            return
        with self.lock:
            if stamp_ns is not None:
                if (isinstance(stamp_ns, bool) or not isinstance(stamp_ns, int)
                        or stamp_ns <= 0
                        or (self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns)):
                    return
                self.last_stamp_ns = stamp_ns
            self.required = True
            self.at = self.clock()
            if not all(n in values and _finite_number(values[n]) for n in self.names):
                self.retracted = False
                return
            yaw, pitch, elbow, wrist = (values[n] for n in self.names)
            self.retracted = (
                abs(yaw) < .15 and abs(pitch) < .15
                and abs(elbow + math.pi / 2) < .20 and abs(wrist) < .15
            )

    def reason(self):
        with self.lock:
            if not self.required:
                return None
            if self.at is None or not 0 <= self.clock() - self.at <= self.max_age_s:
                return 'arm_feedback_stale'
            return None if self.retracted else 'arm_deployed'

    def snapshot(self):
        with self.lock:
            now = self.clock()
            return {
                'required': self.required,
                'retracted': self.retracted,
                'reason': self.reason(),
                'age_s': round(max(0.0, now - self.at), 4) if self.at is not None else None,
                'last_stamp_ns': self.last_stamp_ns,
            }
