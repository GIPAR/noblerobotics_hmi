"""Local, measured traction source for the independent final velocity writer.

Construction is an explicit robot-adapter decision, not a ROS/model unlock.
Normal commands remain excluded until measured release. The final writer still
owns collision checks, both scans, joint freshness, lease and emergency stop.
"""
import math
import threading
import time

from core.manual_pull import body_frame_alignment_ok


class AssistedTraction:
    def __init__(self, session, owner, read_measurements, *, clock=time.monotonic,
                 max_lateral_m=0.025, max_yaw_rad=0.05):
        # read_measurements must return one atomic local sensor snapshot in
        # bounded time. No RPC, model inference, topic wait or arm planning may
        # run inside the independent writer's 30 Hz callback.
        valid_owner = (isinstance(owner, str) and bool(owner.strip())) or callable(owner)
        if not valid_owner or not callable(read_measurements):
            raise ValueError('Owner and robot measurements required')
        self.session = session
        self._owner = owner
        self.read = read_measurements
        self.clock = clock
        self.max_lateral_m = float(max_lateral_m)
        self.max_yaw_rad = float(max_yaw_rad)
        self.lock = threading.RLock()
        self.last_telemetry = {
            'active': False,
            'owner': owner if isinstance(owner, str) else None,
            'direction': 1,
            'last_stage': 'idle',
            'last_reason': 'assistance_inactive',
            'last_speed_mps': 0.0,
            'last_travel_m': None,
            'last_opening_m': None,
            'last_lateral_drift_m': None,
            'last_yaw_drift_rad': None,
            'last_sample_age_s': None,
            'max_sample_age_s': 0.0,
            'sample_count': 0,
            'veto_count': 0,
            'last_error': None,
            'monotonic_s': None,
        }

    @property
    def owner(self):
        if callable(self._owner):
            resolved = self._owner()
            return resolved if isinstance(resolved, str) and resolved.strip() else None
        return self._owner

    @property
    def active(self):
        return self.session.active

    def interrupt(self, reason):
        self.session.interrupt('Último publicador: ' + str(reason))
        with self.lock:
            self.last_telemetry['veto_count'] += 1
            self.last_telemetry['last_error'] = str(reason)[:200]
            self.last_telemetry['last_speed_mps'] = 0.0

    def telemetry(self):
        with self.lock:
            return dict(self.last_telemetry)

    def _pull_direction(self):
        pull = getattr(self.session, 'pull', None)
        direction = getattr(pull, 'direction', 1)
        return direction if direction in (1, -1) and not isinstance(direction, bool) else 1

    def _origin_pose(self, sample):
        if 'origin_pose' in sample and sample['origin_pose'] is not None:
            return sample['origin_pose']
        op = getattr(self.session, 'operation', None)
        if isinstance(op, dict):
            return op.get('scene', {}).get('pose')
        return None

    def request(self, epoch):
        """Return bounded signed linear request and state; never a motor publication."""
        now = self.clock()
        if not self.active:
            with self.lock:
                self.last_telemetry.update(
                    active=False, last_reason='assistance_inactive', last_speed_mps=0.0, monotonic_s=round(now, 6)
                )
            return 0.0, 'assistance_inactive'
        resolved_owner = self.owner
        direction = self._pull_direction()
        try:
            if not resolved_owner:
                raise ValueError('assistance_owner_changed')
            sample = self.read()
            at = sample['at']
            scene = sample['scene']
            if (isinstance(at, bool) or not isinstance(at, (float, int)) or not math.isfinite(at)
                    or not 0 <= now - at <= .15):
                raise ValueError('assistance_feedback_stale')
            sample_age_s = max(0.0, now - float(at))
            if scene.get('epoch') != epoch:
                raise ValueError('assistance_epoch_changed')
            context = self.session.context(resolved_owner, scene)
            if not context:
                raise ValueError('assistance_owner_changed')
            travel_m = sample.get('travel_m')
            direction_ok = sample.get('direction_ok')
            lateral_drift_m = None
            yaw_drift_rad = None
            origin_pose = self._origin_pose(sample)
            current_pose = scene.get('pose')
            if travel_m is None or direction_ok is None:
                if origin_pose is None or current_pose is None:
                    raise ValueError('assistance_pose_invalid')
                along_m, aligned, disp = body_frame_alignment_ok(
                    origin_pose, current_pose, direction=direction,
                    max_lateral_m=sample.get('max_lateral_m', self.max_lateral_m),
                    max_yaw_rad=sample.get('max_yaw_rad', self.max_yaw_rad),
                )
                lateral_drift_m = disp['lateral_m']
                yaw_drift_rad = disp['dyaw_rad']
                if travel_m is None:
                    travel_m = along_m
                if direction_ok is None:
                    direction_ok = aligned
            elif origin_pose is not None and current_pose is not None:
                try:
                    _, _, disp = body_frame_alignment_ok(
                        origin_pose, current_pose, direction=direction,
                        max_lateral_m=self.max_lateral_m, max_yaw_rad=self.max_yaw_rad,
                    )
                    lateral_drift_m = disp['lateral_m']
                    yaw_drift_rad = disp['dyaw_rad']
                except ValueError:
                    pass
            opening_m = sample['opening_m']
            speed = self.session.tick(
                scene,
                travel_m=travel_m,
                opening_m=opening_m,
                clearance_ok=sample['clearance_ok'],
                direction_ok=direction_ok,
            )
            if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or abs(speed) > .08:
                raise ValueError('assistance_velocity_limit')
            if speed != 0.0 and speed * direction < 0.0:
                raise ValueError('assistance_direction_mismatch')
            updated = self.session.context(resolved_owner, scene)
            stage = updated['stage'] if updated else 'interrupted'
            if speed != 0.0 and stage == 'pulling':
                out_speed, out_reason = float(speed), 'ready'
            else:
                out_speed = 0.0
                out_reason = (
                    'assistance_complete' if stage == 'complete' else
                    'assistance_interrupted' if stage == 'interrupted' else
                    'assistance_waiting'
                )
            with self.lock:
                self.last_telemetry.update(
                    active=True,
                    owner=resolved_owner,
                    direction=direction,
                    last_stage=stage,
                    last_reason=out_reason,
                    last_speed_mps=round(out_speed, 4),
                    last_travel_m=round(float(travel_m), 4) if isinstance(travel_m, (int, float)) and math.isfinite(travel_m) else None,
                    last_opening_m=round(float(opening_m), 4) if isinstance(opening_m, (int, float)) and math.isfinite(opening_m) else None,
                    last_lateral_drift_m=round(lateral_drift_m, 4) if lateral_drift_m is not None else None,
                    last_yaw_drift_rad=round(yaw_drift_rad, 4) if yaw_drift_rad is not None else None,
                    last_sample_age_s=round(sample_age_s, 4),
                    max_sample_age_s=round(max(self.last_telemetry['max_sample_age_s'], sample_age_s), 4),
                    sample_count=self.last_telemetry['sample_count'] + 1,
                    last_error=None,
                    monotonic_s=round(now, 6),
                )
            return out_speed, out_reason
        except Exception as exc:
            self.interrupt(str(exc))
            with self.lock:
                self.last_telemetry.update(
                    active=self.active,
                    owner=resolved_owner,
                    direction=direction,
                    last_stage='interrupted',
                    last_reason='assistance_feedback_invalid',
                    last_speed_mps=0.0,
                    last_error=str(exc)[:200],
                    monotonic_s=round(now, 6),
                )
            return 0.0, 'assistance_feedback_invalid'
