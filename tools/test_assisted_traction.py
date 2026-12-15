"""Tests for bidirectional body-frame pull, AssistedTraction, and clean telemetry."""
import math
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from geometry_msgs.msg import Twist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.agent.manual_pull_session import ManualPullSession
from core.assisted_traction import AssistedTraction
from core.manual_pull import (
    ArmEnvelopeInterlock,
    ManualPull,
    PullLimits,
    body_frame_alignment_ok,
    body_frame_displacement,
)
from core.safety_bridge import SafetyNavigationBridge


class BidirectionalPullAndTractionTests(unittest.TestCase):
    def test_body_frame_displacement_handles_arbitrary_orientations_and_both_directions(self):
        for yaw0 in (0.0, math.pi / 4, math.pi / 2, math.pi, -3 * math.pi / 4):
            for direction in (1, -1):
                with self.subTest(yaw0=round(yaw0, 2), direction=direction):
                    origin = (2.5, -1.3, yaw0)
                    step = 0.22 * direction
                    current = (
                        origin[0] + step * math.cos(yaw0),
                        origin[1] + step * math.sin(yaw0),
                        yaw0 + 0.01,
                    )
                    along, ok, disp = body_frame_alignment_ok(origin, current, direction=direction)
                    self.assertTrue(ok)
                    self.assertAlmostEqual(along, 0.22, places=6)
                    self.assertAlmostEqual(disp['lateral_m'], 0.0, places=6)
                    self.assertAlmostEqual(disp['dyaw_rad'], 0.01, places=6)
                    # Lateral drift of 0.04 m perpendicular to yaw0 must fail alignment!
                    drifted = (
                        current[0] - 0.04 * math.sin(yaw0),
                        current[1] + 0.04 * math.cos(yaw0),
                        yaw0,
                    )
                    _, ok_drift, disp_drift = body_frame_alignment_ok(origin, drifted, direction=direction)
                    self.assertFalse(ok_drift)
                    self.assertAlmostEqual(abs(disp_drift['lateral_m']), 0.04, places=6)

    def test_manual_pull_reverse_direction_in_rotated_body_frame_and_telemetry(self):
        now = [10.0]
        limits = PullLimits(force_n=8.0, torque_nm=2.0, hand_error_m=0.08,
                            speed_mps=0.04, distance_m=0.30, slip_m=0.06)
        pull = ManualPull(limits, clock=lambda: now[0])
        yaw0 = math.pi / 2
        scene = {'map_id': 'm1', 'frame_id': 'map', 'generation': 1, 'epoch': 4, 'pose': [1.0, 2.0, yaw0]}
        pull.begin('alice', scene, 0.25, direction=-1)
        for _ in range(5):
            pull.observe(grip=True, force_n=2.1, torque_nm=0.3, hand_error_m=0.01)
            now[0] += 0.08
        token = pull.confirm_grip('alice', scene)
        self.assertIn('para trás', pull.snapshot('alice')['detail'])
        pull.authorize('alice', scene, token, confirmed=True)

        # Reverse along -Y in map frame (since yaw0 = +pi/2 -> forward is +Y, reverse is -Y)
        speed = pull.tick(scene, opening_m=0.0, clearance_ok=True)
        self.assertAlmostEqual(speed, -0.04)

        mid_scene = {**scene, 'pose': [1.0, 1.88, yaw0]}
        speed_mid = pull.tick(mid_scene, opening_m=0.12, clearance_ok=True)
        self.assertAlmostEqual(speed_mid, -0.04)
        snap = pull.snapshot('alice')
        self.assertEqual(snap['direction'], -1)
        self.assertEqual(snap['direction_label'], 'reverse')
        self.assertAlmostEqual(snap['travel_m'], 0.12, places=3)
        self.assertAlmostEqual(snap['opening_m'], 0.12, places=3)
        self.assertAlmostEqual(snap['peak_force_n'], 2.1, places=3)
        self.assertAlmostEqual(snap['commanded_speed_mps'], -0.04, places=4)

        end_scene = {**scene, 'pose': [1.0, 1.75, yaw0]}
        speed_end = pull.tick(end_scene, opening_m=0.25, clearance_ok=True)
        self.assertEqual(speed_end, 0.0)
        self.assertEqual(pull.state, 'complete')

    def test_manual_pull_interrupts_on_lateral_or_yaw_drift_in_body_frame(self):
        now = [10.0]
        limits = PullLimits(force_n=8.0, torque_nm=2.0, hand_error_m=0.08,
                            speed_mps=0.04, distance_m=0.30, slip_m=0.06)
        pull = ManualPull(limits, clock=lambda: now[0])
        scene = {'map_id': 'm1', 'frame_id': 'map', 'generation': 1, 'epoch': 4, 'pose': [0.0, 0.0, math.pi / 4]}
        pull.begin('alice', scene, 0.25, direction=1)
        for _ in range(5):
            pull.observe(grip=True, force_n=1.0, torque_nm=0.1, hand_error_m=0.01)
            now[0] += 0.08
        token = pull.confirm_grip('alice', scene)
        pull.authorize('alice', scene, token, confirmed=True)
        # Excessive yaw drift (0.12 rad > 0.05 rad)
        bad_scene = {**scene, 'pose': [0.05, 0.05, math.pi / 4 + 0.12]}
        self.assertEqual(pull.tick(bad_scene, opening_m=0.07, clearance_ok=True), 0.0)
        self.assertEqual(pull.state, 'interrupted')

    def test_assisted_traction_reverse_pull_with_dynamic_owner_and_safety_bridge(self):
        now = [time.monotonic()]
        limits = PullLimits(force_n=8.0, torque_nm=2.0, hand_error_m=0.08,
                            speed_mps=0.04, distance_m=0.25, slip_m=0.08)
        session = ManualPullSession(limits, clock=lambda: now[0])
        yaw0 = math.pi
        scene = {
            'map_id': 'm1', 'frame_id': 'map', 'generation': 1, 'epoch': 2,
            'pose': [3.0, 1.0, yaw0], 'navigation_active': False,
            'navigation_token': 9, 'stop_latched': False,
        }
        session.begin('conv-42', scene, 'observed-door', 0.25)
        # Set reverse pull direction directly on the session's ManualPull supervisor.
        session.pull.direction = -1
        for _ in range(5):
            session.observe(grip=True, force_n=1.2, torque_nm=0.1, hand_error_m=0.01)
            now[0] += 0.08
        for choice in ('confirm_grip', 'authorize_pull'):
            ctx = session.context('conv-42', scene)
            session.apply('conv-42', scene, ctx['operation_id'], ctx['revision'], choice)

        # Sample omits travel_m and direction_ok -> AssistedTraction derives both in body frame!
        sample = {
            'at': now[0],
            'scene': dict(scene),
            'opening_m': 0.0,
            'clearance_ok': True,
        }
        dynamic_owner = lambda: session.operation['owner'] if session.operation else None
        adapter = AssistedTraction(session, dynamic_owner, lambda: sample, clock=lambda: now[0])

        gate = ArmEnvelopeInterlock(required=True, clock=lambda: now[0])
        gate.observe(gate.names, [-1.57, -1.57, 0.0, 0.0])
        node = SimpleNamespace(
            lock=threading.RLock(), estop=False, latch_reason='estop',
            lease=now[0], safe_time=0.0, raw_time=now[0], raw_zero=True,
            epoch=2, revoked_epoch=1, command=Twist(),
            scans={'front': now[0], 'rear': now[0]},
            points={'front': [], 'rear': []},
            arm_interlock=gate, assisted_traction=adapter,
            final=Mock(), status=Mock(), ack=Mock(),
        )
        from unittest.mock import patch
        with patch('core.safety_bridge.time.monotonic', side_effect=lambda: now[0]):
            SafetyNavigationBridge.tick(node)
            pub = node.final.publish.call_args.args[0]
            self.assertAlmostEqual(pub.linear.x, -0.04)
            self.assertEqual(pub.angular.z, 0.0)
            telem = adapter.telemetry()
            self.assertEqual(telem['direction'], -1)
            self.assertEqual(telem['owner'], 'conv-42')
            self.assertEqual(telem['last_reason'], 'ready')
            self.assertAlmostEqual(telem['last_speed_mps'], -0.04)

            # Rear obstacle during reverse assisted pull MUST veto and interrupt session!
            node.points['rear'] = [[-0.28, 0.0]]
            SafetyNavigationBridge.tick(node)
            self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
            self.assertEqual(node.status.publish.call_args.args[0].data, 'collision')
            self.assertEqual(session.pull.state, 'interrupted')

    def test_assisted_traction_rejects_missing_dynamic_owner_and_direction_mismatch(self):
        now = [100.0]
        limits = PullLimits(force_n=8.0, torque_nm=2.0, hand_error_m=0.08,
                            speed_mps=0.04, distance_m=0.25, slip_m=0.08)
        session = ManualPullSession(limits, clock=lambda: now[0])
        scene = {
            'map_id': 'm1', 'frame_id': 'map', 'generation': 1, 'epoch': 1,
            'pose': [0.0, 0.0, 0.0], 'navigation_active': False, 'stop_latched': False,
        }
        session.begin('alice', scene, 'door-1', 0.25)
        adapter = AssistedTraction(
            session, lambda: None,
            lambda: {'at': now[0], 'scene': scene, 'travel_m': 0.0, 'opening_m': 0.0,
                     'clearance_ok': True, 'direction_ok': True},
            clock=lambda: now[0],
        )
        speed, reason = adapter.request(1)
        self.assertEqual(speed, 0.0)
        self.assertEqual(reason, 'assistance_feedback_invalid')
        self.assertEqual(session.pull.state, 'interrupted')

    def test_arm_envelope_interlock_monotonic_stamp_and_snapshot(self):
        now = [5.0]
        gate = ArmEnvelopeInterlock(required=True, clock=lambda: now[0])
        gate.observe(gate.names, [0.0, 0.0, -math.pi / 2, 0.0], stamp_ns=1_000)
        self.assertIsNone(gate.reason())
        snap = gate.snapshot()
        self.assertTrue(snap['retracted'])
        self.assertEqual(snap['last_stamp_ns'], 1_000)
        # Replayed stamp must NOT refresh freshness.
        now[0] += 0.5
        gate.observe(gate.names, [0.0, 0.0, -math.pi / 2, 0.0], stamp_ns=1_000)
        self.assertEqual(gate.reason(), 'arm_feedback_stale')
        # Strictly newer stamp restores freshness.
        gate.observe(gate.names, [0.0, 0.0, -math.pi / 2, 0.0], stamp_ns=2_000)
        self.assertIsNone(gate.reason())

    def test_body_frame_displacement_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            body_frame_displacement((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), direction=0)
        with self.assertRaises(ValueError):
            body_frame_displacement((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), direction=True)
        with self.assertRaises(ValueError):
            body_frame_displacement((float('nan'), 0.0, 0.0), (1.0, 0.0, 0.0))


if __name__ == '__main__':
    unittest.main()
