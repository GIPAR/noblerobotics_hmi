"""Read-only preflight for the calibrated Gazebo study arm.

Safety-independent of LLM/VLM: evaluates synchronized RGB-D views, TF,
encoders, and calibrated kinematic self-occlusion attribution, emitting both a
Portuguese reply and a structured scalar telemetry report for the
Explainability HUD. Never publishes actuator commands or grants grasp consent.
"""
from __future__ import annotations

import copy
import inspect
from collections import deque
import math
import threading
import time

import numpy as np
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import TransformException

from backend.agent.context import scene_identity
from backend.agent.door_dialogue import same_scene
from core.manual_pull import ArmEnvelopeInterlock
from nara_gripper_clearance import plan_observed_grip
from nara_handle_approach import resolve_handle_reference
from nara_mapping import transform_matrix


class StudyArmPreflight:
    joints = (*ArmEnvelopeInterlock.names, 'occupant_front_clamp', 'occupant_back_clamp')
    JOINT_FRESHNESS_TTL_S = .15
    VIEW_FRESHNESS_TTL_S = .50
    CLOCK_SKEW_TOLERANCE_S = .02
    JOINT_SYNC_TOLERANCE_S = .10
    MAX_JOINT_DRIFT_RAD = .002

    def __init__(self, node, *, self_occlusion_mask=True, try_lift_before_open=True):
        self.node = node
        self.self_occlusion_mask = bool(self_occlusion_mask)
        self.try_lift_before_open = bool(try_lift_before_open)
        self.samples = deque(maxlen=600)
        self.lock = threading.Lock()
        self.last_report = None
        self.callback_group = MutuallyExclusiveCallbackGroup()
        self.base_frame = f'noblenara/{node.robot_codename}/base_link'
        self.subscription = node.create_subscription(
            JointState, f'/noblenara/{node.robot_codename}/joint_states', self.on_joints, 10,
            callback_group=self.callback_group)

    def on_joints(self, sample):
        stamp = Time.from_msg(sample.header.stamp).nanoseconds * 1e-9
        now = self.node.get_clock().now().nanoseconds * 1e-9
        age = now - stamp
        # Handle bounded /clock-vs-topic DDS jitter (-0.02..0 s) while keeping
        # strict <= 0.15 s staleness and > 0.02 s future-stamp rejection.
        if not (math.isfinite(age) and -self.CLOCK_SKEW_TOLERANCE_S <= age <= self.JOINT_FRESHNESS_TTL_S):
            return
        joints = dict(zip(sample.name, sample.position))
        if any(name not in joints or not math.isfinite(joints[name]) for name in self.joints):
            return
        with self.lock:
            self.samples.append((stamp, time.monotonic(), {name: float(joints[name]) for name in self.joints}))

    def same_arrival(self, scene, token, snapshot):
        nav = self.node.navigation.snapshot()
        with self.node.lock:
            current = scene_identity(self.node, snapshot)
        return (
            current['base_stationary'] is True
            and current['stop_latched'] is False
            and nav.get('token') == token
            and nav.get('status') == 'succeeded'
            and not nav.get('active')
            and same_scene(scene, current)
            and math.dist(scene['pose'][:2], current['pose'][:2]) <= .02
            and abs(math.remainder(scene['pose'][2] - current['pose'][2], math.tau)) <= .03
        )

    def read_views(self, mapping, frame):
        with mapping.lock:
            first = mapping.packet if not mapping.suspended and mapping.fixed_frame == frame else None
        if first is None or not 0 <= time.monotonic() - first[-1] <= self.VIEW_FRESHNESS_TTL_S:
            return None
        extra = mapping._prepare_assistance_capture(matching_stamp_s=first[4])
        packets = [first] + ([extra[0]] if extra is not None else [])
        with self.lock:
            samples = list(self.samples)
        if not samples or not 0 <= time.monotonic() - samples[-1][1] <= self.JOINT_FRESHNESS_TTL_S:
            return None
        now = self.node.get_clock().now().nanoseconds * 1e-9
        rest = samples[-1][2]
        views, map_to_bases = [], []
        for packet in packets:
            stamp = packet[4]
            age = now - stamp
            closest = min(samples, key=lambda sample: abs(sample[0] - stamp))
            if (
                not (math.isfinite(age) and -self.CLOCK_SKEW_TOLERANCE_S <= age <= self.VIEW_FRESHNESS_TTL_S)
                or abs(closest[0] - stamp) > self.JOINT_SYNC_TOLERANCE_S
            ):
                return None
            if any(abs(closest[2][joint] - rest[joint]) > self.MAX_JOINT_DRIFT_RAD for joint in rest):
                return None
            try:
                transform = mapping.tf.lookup_transform(frame, self.base_frame, Time(nanoseconds=round(stamp * 1e9)))
                map_to_base = np.linalg.inv(transform_matrix(transform))
            except (TransformException, ValueError, np.linalg.LinAlgError):
                return None
            if map_to_bases and (
                np.linalg.norm(map_to_base[:3, 3] - map_to_bases[0][:3, 3]) > .02
                or np.linalg.norm(map_to_base[:3, :3] - map_to_bases[0][:3, :3]) > .03
            ):
                return None
            map_to_bases.append(map_to_base)
            views.append((packet[1], packet[2], map_to_base @ packet[3]))
        return rest, views, map_to_bases[0]

    def snapshot(self):
        """Return a thread-safe scalar telemetry copy of the latest preflight report."""
        lock = getattr(self, 'lock', None)
        if lock is not None:
            with lock:
                report = getattr(self, 'last_report', None)
                return copy.deepcopy(report) if report is not None else None
        report = getattr(self, 'last_report', None)
        return copy.deepcopy(report) if report is not None else None

    def _record_report(self, report):
        lock = getattr(self, 'lock', None)
        if lock is not None:
            with lock:
                self.last_report = copy.deepcopy(report)
        else:
            self.last_report = copy.deepcopy(report)
        return report

    @staticmethod
    def _clean_stage_metrics(stage_data):
        if not isinstance(stage_data, dict):
            return None
        out = {
            'status': stage_data.get('status'),
            'free_samples': int(stage_data.get('free_samples', 0)),
            'surface_samples': int(stage_data.get('surface_samples', 0)),
            'unknown_samples': int(stage_data.get('unknown_samples', 0)),
            'sampled_poses': int(stage_data.get('sampled_poses', 0)),
        }
        if 'preparation_order' in stage_data:
            out['preparation_order'] = stage_data['preparation_order']
        if 'reason' in stage_data:
            out['reason'] = stage_data['reason']
        if 'first_uncleared_waypoint' in stage_data:
            out['first_uncleared_waypoint'] = int(stage_data['first_uncleared_waypoint'])
        cls = stage_data.get('classification')
        if isinstance(cls, dict):
            out['classification'] = {
                k: (list(v) if isinstance(v, (list, tuple)) else int(v))
                for k, v in cls.items()
            }
        return out

    @classmethod
    def _extract_stage_metrics(cls, plan, candidates):
        if plan is not None:
            segments = plan.get('inspection', {}).get('checked_segments', {})
            prep = segments.get('preparation')
            appr = segments.get('approach')
            prep_summary = cls._clean_stage_metrics(
                {**prep, 'preparation_order': plan.get('preparation_order', 'open_before_lift')}
            ) if isinstance(prep, dict) else None
            appr_summary = cls._clean_stage_metrics(appr) if isinstance(appr, dict) else None
            return {'preparation': prep_summary, 'approach': appr_summary}
        for candidate in candidates or ():
            sm = candidate.get('stage_metrics')
            if isinstance(sm, dict):
                return {
                    'preparation': cls._clean_stage_metrics(sm.get('preparation')),
                    'approach': cls._clean_stage_metrics(sm.get('approach')),
                }
            attempts = candidate.get('attempts')
            if attempts:
                first = attempts[0]
                if isinstance(first.get('stage_metrics'), dict):
                    return {
                        'preparation': cls._clean_stage_metrics(first['stage_metrics'].get('preparation')),
                        'approach': cls._clean_stage_metrics(first['stage_metrics'].get('approach')),
                    }
        return {'preparation': None, 'approach': None}

    @staticmethod
    def _classify_veto(candidates):
        """Derive structured veto_code, blocking_stage, and Portuguese reply."""
        if candidates and all(candidate.get('surface') != 'nearby_surface' for candidate in candidates):
            return 'target_surface_unconfirmed', 'target', None

        attempts = [
            attempt
            for candidate in (candidates or ())
            for attempt in candidate.get('attempts', ())
        ]
        # Calibration mismatch (Case C) takes highest diagnostic priority when all views failed calibration
        for attempt in attempts:
            if attempt.get('reason') == 'self_model_calibration_mismatch':
                return (
                    'self_model_calibration_mismatch',
                    attempt.get('stage') or 'preparation',
                    'A calibração do modelo cinemático do braço divergiu da profundidade medida. A verificação permanece bloqueada.',
                )

        # Any analytical self-collision veto
        for attempt in attempts:
            if attempt.get('status') == 'self_collision':
                return (
                    'analytical_self_collision',
                    attempt.get('stage') or 'preparation',
                    'A geometria calculada do braço não mantém folga segura em relação ao corpo ou à cadeira. A cadeira permanece parada.',
                )

        # Any external surface detected on finger path (hard veto)
        for candidate in (candidates or ()):
            if candidate.get('clearance') == 'near_observed_surface':
                return (
                    'external_surface_on_path',
                    candidate.get('stage') or 'preparation',
                    'A profundidade trouxe uma superfície externa perto da trajetória dos dedos. Preciso de outra observação para verificar o alcance.',
                )

        # Distinguish pure self-occlusion blocking camera view from unobserved / out-of-FOV unknown space
        unknown_candidates = [c for c in (candidates or ()) if c.get('clearance') == 'unknown']
        if unknown_candidates:
            has_self_occlusion = False
            has_non_self_unknown = False
            for attempt in attempts:
                cls = attempt.get('classification')
                if isinstance(cls, dict):
                    self_occ = int(cls.get('self_distal_surface', 0)) + int(cls.get('self_occluded_shadow', 0))
                    other_unk = (
                        int(cls.get('external_occluded_shadow', 0))
                        + int(cls.get('unknown_unobserved', 0))
                        + int(cls.get('fov_uncovered', 0))
                    )
                    if self_occ > 0:
                        has_self_occlusion = True
                    if other_unk > 0:
                        has_non_self_unknown = True
                else:
                    has_non_self_unknown = True
            stage = unknown_candidates[0].get('stage') or 'preparation'
            if has_self_occlusion and not has_non_self_unknown:
                return (
                    'self_occlusion_blocking_view',
                    stage,
                    'O braço ou a cadeira está ocluindo a câmera no trajeto dos dedos. Preciso de outra vista para verificar o alcance.',
                )
            return (
                'path_unobserved_unknown',
                stage,
                'Os sensores ainda não observaram todo o trajeto dos dedos. A cadeira permanece parada.',
            )

        return (
            'no_reachable_grip_site',
            'target',
            'As medições atuais ainda não sustentam um ponto de pegada alcançável.',
        )

    def _call_plan_observed_grip(self, rest, centre, surface, views):
        """Invoke ``plan_observed_grip`` with kinematic self-masking when supported."""
        use_mask = bool(getattr(self, 'self_occlusion_mask', True))
        use_dual = bool(getattr(self, 'try_lift_before_open', True))
        try:
            sig = inspect.signature(plan_observed_grip)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            kwargs = {}
            if use_mask and (accepts_var_kw or 'self_occlusion_mask' in params):
                kwargs['self_occlusion_mask'] = True
            if use_dual and (accepts_var_kw or 'try_lift_before_open' in params):
                kwargs['try_lift_before_open'] = True
            return plan_observed_grip(rest, centre, surface, views, **kwargs)
        except (TypeError, ValueError):
            return plan_observed_grip(rest, centre, surface, views)

    def evaluate(self, door_id, scene, token):
        """Run read-only preflight and return a structured explainability report."""
        now_wall = time.time()
        now_mono = time.monotonic()
        use_mask = bool(getattr(self, 'self_occlusion_mask', True))

        def build(verdict, veto_code, blocking_stage, reply_pt, *, view_count=0, stage_metrics=None, candidates_count=0):
            return self._record_report({
                'timestamp_s': now_wall,
                'monotonic_s': now_mono,
                'door_id': door_id,
                'navigation_token': token,
                'verdict': verdict,
                'veto_code': veto_code,
                'blocking_stage': blocking_stage,
                'reply_pt': reply_pt,
                'view_count': int(view_count),
                'self_occlusion_mask_enabled': use_mask,
                'candidates_evaluated': int(candidates_count),
                'stage_metrics': stage_metrics if stage_metrics is not None else {'preparation': None, 'approach': None},
            })

        mapping = self.node.mapping
        snapshot = mapping.snapshot(1)
        interrupted = 'A posição, o mapa ou a missão mudou durante a verificação do puxador.'
        if not self.same_arrival(scene, token, snapshot):
            return build('vetoed', 'scene_or_mission_changed', 'preflight', interrupted)
        frame = self.node.navigation.frame
        with mapping.lock:
            handle = resolve_handle_reference(snapshot, door_id, frame, anchor_poses=mapping.slam_poses)
        if handle is None:
            if mapping.request_handle_arrival_observation(door_id, navigation_token=token, scene=scene):
                return build(
                    'reobserve_requested',
                    'handle_reference_missing',
                    'preflight',
                    'Aguardo uma nova observação do puxador nesta posição. A cadeira permanece parada.',
                )
            return build(
                'vetoed',
                'handle_reference_missing',
                'preflight',
                'Preciso medir novamente o puxador. A observação nesta posição está indisponível.',
            )
        measured = self.read_views(mapping, frame)
        if measured is None:
            return build(
                'awaiting_sensors',
                'sensors_unsynchronized_or_stale',
                'preflight',
                'Aguardo profundidade, localização e encoders sincronizados para inspecionar o trajeto dos dedos.',
            )
        rest, views, map_to_base = measured
        interlock = ArmEnvelopeInterlock(required=True)
        interlock.observe(list(rest), list(rest.values()))
        if interlock.reason() is not None:
            return build(
                'vetoed',
                'arm_not_retracted',
                'preflight',
                'O braço precisa estar recolhido para verificar a aproximação de pegada.',
                view_count=len(views),
            )
        centre = (map_to_base @ np.r_[handle['position'], 1.])[:3]
        points = np.asarray(handle.get('points', []), dtype=float)
        surface = (
            (np.c_[points, np.ones(len(points))] @ map_to_base.T)[:, :3]
            if points.ndim == 2 and points.shape[1] == 3
            else []
        )
        plan, candidates = self._call_plan_observed_grip(rest, centre, surface, views)
        if not self.same_arrival(scene, token, mapping.snapshot(1)):
            return build('vetoed', 'scene_or_mission_changed', 'preflight', interrupted, view_count=len(views))

        stage_metrics = self._extract_stage_metrics(plan, candidates)
        if plan is not None:
            return build(
                'approved',
                'none',
                None,
                'A profundidade sustenta um trajeto amostrado para os dedos. Ainda falta verificar o contato no puxador.',
                view_count=len(views),
                stage_metrics=stage_metrics,
                candidates_count=len(candidates),
            )

        veto_code, blocking_stage, reply_pt = self._classify_veto(candidates)
        if veto_code == 'target_surface_unconfirmed':
            if mapping.request_handle_arrival_observation(door_id, navigation_token=token, scene=scene):
                return build(
                    'reobserve_requested',
                    veto_code,
                    blocking_stage,
                    'A profundidade atual ficou inconclusiva no puxador. Solicitei uma nova observação nesta posição.',
                    view_count=len(views),
                    stage_metrics=stage_metrics,
                    candidates_count=len(candidates),
                )
            return build(
                'vetoed',
                veto_code,
                blocking_stage,
                'A profundidade atual ficou inconclusiva no puxador. Aguardo uma nova leitura com a cadeira parada.',
                view_count=len(views),
                stage_metrics=stage_metrics,
                candidates_count=len(candidates),
            )

        return build(
            'vetoed',
            veto_code,
            blocking_stage,
            reply_pt,
            view_count=len(views),
            stage_metrics=stage_metrics,
            candidates_count=len(candidates),
        )

    def __call__(self, door_id, scene, token):
        return self.evaluate(door_id, scene, token)['reply_pt']
