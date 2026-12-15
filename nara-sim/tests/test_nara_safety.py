import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/smartwheelchair/scripts'))
from nara_safety import swept_collision

class SafetyTests(unittest.TestCase):
    def test_front_overhang(self):
        self.assertTrue(swept_collision([[1.25,0]],.25,0))
    def test_reverse(self):
        self.assertTrue(swept_collision([[-.45,0]],-.15,0))
        self.assertFalse(swept_collision([[-2,0]],-.15,0))
    def test_rotation_front_corner(self):
        self.assertTrue(swept_collision([[.83,.70]],0,.5))
    def test_clear_space(self):
        self.assertFalse(swept_collision([[3,0],[0,3]],.25,.3))
    def test_non_finite(self):
        self.assertTrue(swept_collision([],float('nan'),0))
        self.assertTrue(swept_collision([[float('nan'),0]],.25,0))
    def test_recorded_handle_turn_can_slow_without_changing_curvature_or_margin(self):
        import numpy as np
        from nara_safety import limit_velocity
        with np.load(Path(__file__).parent/'fixtures/handle_safety_at_stop.npz') as data:
            points=data['points'];linear,angular=data['command']
        assert swept_collision(points,linear,angular)
        v,w,reason=limit_velocity(points,linear,angular)
        self.assertEqual(reason,'slow_motion')
        self.assertGreater(v,0.);self.assertLess(v,linear)
        self.assertAlmostEqual(v/linear,w/angular)
        self.assertFalse(swept_collision(points,v,w))
    def test_reducing_speed_does_not_unlock_an_occupied_body_or_existing_margin_violation(self):
        from nara_safety import limit_velocity
        for points in ([[1.,0.]],[[.97,.46]],[[0.,0.]]):
            v,w,reason=limit_velocity(points,.1,-.1)
            self.assertEqual((v,w,reason),(0.,0.,'blocked'))
    def test_limited_commands_never_speed_up_reverse_or_change_the_requested_curve(self):
        import numpy as np
        from nara_safety import limit_velocity
        rng=np.random.default_rng(114)
        for _ in range(80):
            points=rng.uniform([-1.2,-1.2],[2.4,1.2],(30,2))
            v0,w0=map(float,rng.uniform([-.25,-.5],[.35,.5]))
            v,w,reason=limit_velocity(points,v0,w0)
            self.assertLessEqual(abs(v),abs(v0)+1e-12)
            self.assertLessEqual(abs(w),abs(w0)+1e-12)
            self.assertGreaterEqual(v*v0,0.);self.assertGreaterEqual(w*w0,0.)
            if v or w:
                self.assertAlmostEqual(v*w0,w*v0)
                self.assertFalse(swept_collision(points,v,w))

    def test_nan_or_negative_horizon_and_margin_fail_closed(self):
        from nara_safety import limit_velocity
        for kwargs in (
            {'horizon': float('nan')},
            {'horizon': float('inf')},
            {'horizon': -0.1},
            {'margin': float('nan')},
            {'margin': float('inf')},
            {'margin': -0.1},
            {'margin': True},
            {'horizon': False},
        ):
            with self.subTest(kwargs=kwargs):
                self.assertTrue(swept_collision([[3.0, 0.0]], 0.1, 0.0, **kwargs))
                self.assertTrue(swept_collision([], 0.0, 0.0, **kwargs))
        self.assertEqual(limit_velocity([[3.0, 0.0]], float('nan'), 0.0), (0.0, 0.0, 'blocked'))

    def test_malformed_points_fail_closed_without_raising(self):
        import numpy as np
        from nara_safety import limit_velocity
        for bad in ([1.0, 2.0, 3.0], [1.0, 2.0], [[1.0, 2.0, 3.0]], np.empty((0, 3)), [['x', 'y']]):
            with self.subTest(bad=bad):
                self.assertTrue(swept_collision(bad, 0.1, 0.0))
                self.assertEqual(limit_velocity(bad, 0.1, 0.0), (0.0, 0.0, 'blocked'))

    def test_corner_crescent_allows_slow_straight_egress_without_deadlock(self):
        # Corner point at (xmax + 0.10, ymax + 0.10): L2 = 0.1414 >= 0.12 (outside L2 margin)
        corner_outer = [[0.97 + 0.10, 0.42 + 0.10]]
        self.assertFalse(swept_collision(corner_outer, -0.08, 0.0))
        self.assertTrue(swept_collision(corner_outer, 0.08, 0.0))
        # Corner point inside L2 margin (L2 = 0.0849 < 0.12, >= 0.02): straight reverse egress permitted, turn blocked
        corner_inner = [[0.97 + 0.06, 0.42 + 0.06]]
        self.assertFalse(swept_collision(corner_inner, -0.08, 0.0))
        self.assertTrue(swept_collision(corner_inner, 0.08, 0.0))
        self.assertTrue(swept_collision(corner_inner, 0.0, 0.1))

    def test_adaptive_step_sampling_catches_narrow_obstacle_on_long_horizon(self):
        # Long 4.0 s turning horizon where front overhang sweeps across a narrow post.
        self.assertTrue(swept_collision([[0.25, 1.35]], 0.25, 0.45, horizon=4.0))

    def test_zero_margin_still_blocks_body_overlap(self):
        self.assertTrue(swept_collision([[0.5, 0.0]], 0.1, 0.0, margin=0.0))
        self.assertFalse(swept_collision([[1.15, 0.0]], -0.08, 0.0, margin=0.0))

    def test_metric_continuity_rejects_unstamped_invalid_and_normalizes_negative_zero(self):
        from nav_msgs.msg import OccupancyGrid
        from nara_metric_continuity import fingerprint, can_resume

        def make_grid(sec=10, nanosec=0, ox=0.0):
            msg = OccupancyGrid()
            msg.header.frame_id = 'robot/map'
            msg.header.stamp.sec = sec
            msg.header.stamp.nanosec = nanosec
            msg.info.width = 10
            msg.info.height = 10
            msg.info.resolution = 0.1
            msg.info.origin.position.x = ox
            msg.info.origin.orientation.w = 1.0
            msg.data = [0] * 100
            return msg

        self.assertEqual(fingerprint(make_grid(sec=0, nanosec=0), 'writer-a'), {})
        self.assertEqual(fingerprint(make_grid(sec=5, nanosec=1_000_000_000), 'writer-a'), {})
        fp_pos = fingerprint(make_grid(sec=5, ox=0.0), 'writer-a')
        fp_neg = fingerprint(make_grid(sec=5, ox=-0.0), 'writer-a')
        self.assertTrue(fp_pos)
        self.assertEqual(fp_pos['geometry_sha256'], fp_neg['geometry_sha256'])
        self.assertFalse(can_resume(None, fp_pos))
        self.assertFalse(can_resume({**fp_pos, 'localized': True}, None))

    def test_session_odometry_rejects_invalid_and_rewound_samples(self):
        import threading
        from types import SimpleNamespace
        from unittest.mock import Mock
        from nav_msgs.msg import Odometry
        from nara_session_odometry import SessionOdometry

        node = SessionOdometry.__new__(SessionOdometry)
        node.lock = threading.RLock()
        node.origin = (0.0, 0.0, 0.0)
        node.last_pose = None
        node.last_received = 0.0
        node.last_stamp_ns = None
        node.last_reset_received = None
        node.last_reset_stamp_ns = None
        node.publisher = Mock()
        node.tf = Mock()

        def make_odom(sec=10, z=0.0, q=(0.0, 0.0, 0.0, 1.0), vx=0.0, cov0=0.0,
                      frame='odom', child='base'):
            msg = Odometry()
            msg.header.frame_id = frame
            msg.child_frame_id = child
            msg.header.stamp.sec = sec
            msg.pose.pose.position.x = 1.0
            msg.pose.pose.position.y = 2.0
            msg.pose.pose.position.z = z
            msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = q
            msg.twist.twist.linear.x = vx
            msg.pose.covariance = [cov0] + [0.0] * 35
            msg.twist.covariance = [0.0] * 36
            return msg

        for bad in (
            make_odom(z=float('nan')),
            make_odom(q=(0.0, 0.0, 0.0, 0.0)),
            make_odom(q=(0.0, 0.0, 0.0, 2.0)),
            make_odom(vx=float('nan')),
            make_odom(cov0=float('nan')),
            make_odom(frame=''),
            make_odom(frame='odom', child='odom'),
        ):
            SessionOdometry.update(node, bad)
        node.publisher.publish.assert_not_called()

        SessionOdometry.update(node, make_odom(sec=10))
        self.assertEqual(node.publisher.publish.call_count, 1)
        # Rewound and duplicate timestamps rejected.
        SessionOdometry.update(node, make_odom(sec=9))
        SessionOdometry.update(node, make_odom(sec=10))
        self.assertEqual(node.publisher.publish.call_count, 1)

        # First reset succeeds; immediate duplicate reset without fresh sample fails.
        resp1 = SimpleNamespace(success=False, message='')
        SessionOdometry.reset(node, None, resp1)
        self.assertTrue(resp1.success)
        resp2 = SimpleNamespace(success=False, message='')
        SessionOdometry.reset(node, None, resp2)
        self.assertFalse(resp2.success)
        # Fresh post-reset sample permits subsequent reset.
        SessionOdometry.update(node, make_odom(sec=11))
        resp3 = SimpleNamespace(success=False, message='')
        SessionOdometry.reset(node, None, resp3)
        self.assertTrue(resp3.success)
