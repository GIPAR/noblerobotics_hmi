"""Unit tests for SafetyNavigationBridge: odom/stamp watchdogs, locks, veto provenance."""
import json
import math
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState, LaserScan
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.manual_pull import ArmEnvelopeInterlock
from core.safety_bridge import SafetyNavigationBridge


def _make_odom(stamp_ns=10_000_000_000, x=0.0, y=0.0, z=0.0, q=(0.0, 0.0, 0.0, 1.0), vx=0.0, wz=0.0):
    msg = Odometry()
    msg.header.frame_id = 'noblenara/alfa/odom'
    msg.child_frame_id = 'noblenara/alfa/robot_footprint'
    msg.header.stamp.sec = int(stamp_ns // 1_000_000_000)
    msg.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
    msg.pose.pose.position.x = x
    msg.pose.pose.position.y = y
    msg.pose.pose.position.z = z
    msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = q
    msg.twist.twist.linear.x = vx
    msg.twist.twist.angular.z = wz
    return msg


def _make_scan(stamp_ns=10_000_000_000, ranges=None, angle_min=-1.0, angle_increment=0.1,
               range_min=0.1, range_max=10.0, frame_id='noblenara/alfa/hokuyo_link'):
    msg = LaserScan()
    msg.header.frame_id = frame_id
    msg.header.stamp.sec = int(stamp_ns // 1_000_000_000)
    msg.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
    msg.angle_min = angle_min
    msg.angle_increment = angle_increment
    msg.range_min = range_min
    msg.range_max = range_max
    msg.ranges = list(ranges if ranges is not None else [5.0] * 21)
    return msg


def _identity_tf(stamp_ns=10_000_000_000):
    tf = TransformStamped()
    tf.header.stamp.sec = int(stamp_ns // 1_000_000_000)
    tf.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
    tf.transform.rotation.w = 1.0
    return tf


class SafetyBridgeHardeningTests(unittest.TestCase):
    def make_node(self, *, odom_required=False, odom_tf_required=False, ros_now_ns=None):
        now = time.monotonic()
        cmd = Twist()
        cmd.linear.x = 0.15
        initial_ns = ros_now_ns() if callable(ros_now_ns) else ros_now_ns
        source_stamps = {}
        if isinstance(initial_ns, int) and initial_ns > 0:
            source_stamps = {'scan_front': initial_ns, 'scan_rear': initial_ns}
        node = SimpleNamespace(
            lock=threading.RLock(),
            ns='/noblenara/alfa',
            base='noblenara/alfa/robot_footprint',
            odom_frame='noblenara/alfa/odom',
            estop=False,
            latch_reason='estop',
            lease=now,
            safe_time=now,
            raw_time=now,
            raw_zero=False,
            epoch=2,
            revoked_epoch=1,
            command=cmd,
            watchdog_paused=False,
            watchdog_since=None,
            healthy_since=None,
            scans={'front': now, 'rear': now},
            points={'front': [], 'rear': []},
            odom_required=odom_required,
            odom_tf_required=odom_tf_required,
            odom_time=0.0,
            odom_stamp_ns=None,
            odom_pose=None,
            odom_twist=None,
            source_stamps=source_stamps,
            max_sensor_age_s=0.5,
            max_odom_age_s=0.5,
            lease_hard_latch_s=1.5,
            last_veto=None,
            last_tick_telemetry={},
            tf=SimpleNamespace(lookup_transform=lambda *_: _identity_tf(
                ros_now_ns() if callable(ros_now_ns) else (ros_now_ns or 10_000_000_000)
            )),
            final=Mock(),
            status=Mock(),
            ack=Mock(),
        )
        if ros_now_ns is not None:
            node.ros_clock_ns = ros_now_ns
        return node

    def test_odom_watchdog_fails_closed_when_missing_or_stale_and_allows_fresh_odom(self):
        ros_ns = [10_000_000_000]
        node = self.make_node(odom_required=True, ros_now_ns=lambda: ros_ns[0])
        SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'odom_watchdog')
        self.assertEqual(node.last_veto['code'], 'odom_watchdog')

        SafetyNavigationBridge.on_odom(node, _make_odom(stamp_ns=ros_ns[0]))
        SafetyNavigationBridge.tick(node)
        self.assertAlmostEqual(node.final.publish.call_args.args[0].linear.x, 0.15)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'ready')

        # ROS clock advances by 0.6 s with fresh scan but no new odom sample -> fail closed!
        ros_ns[0] += 600_000_000
        SafetyNavigationBridge.on_scan(node, _make_scan(stamp_ns=ros_ns[0]), 'front')
        SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'odom_watchdog')

    def test_odom_rejects_nan_zero_quaternion_and_replayed_stamps(self):
        ros_ns = [10_000_000_000]
        node = self.make_node(odom_required=True, ros_now_ns=lambda: ros_ns[0])
        for bad in (
            _make_odom(stamp_ns=ros_ns[0], z=float('nan')),
            _make_odom(stamp_ns=ros_ns[0], q=(0.0, 0.0, 0.0, 0.0)),
            _make_odom(stamp_ns=ros_ns[0], vx=float('nan')),
            _make_odom(stamp_ns=0),
            _make_odom(stamp_ns=ros_ns[0] - 600_000_000),
            _make_odom(stamp_ns=ros_ns[0] + 100_000_000),
        ):
            SafetyNavigationBridge.on_odom(node, bad)
            self.assertEqual(node.odom_time, 0.0)

        SafetyNavigationBridge.on_odom(node, _make_odom(stamp_ns=ros_ns[0]))
        first_time = node.odom_time
        self.assertGreater(first_time, 0.0)
        # Replayed exact same stamp must NOT refresh odom_time.
        ros_ns[0] += 100_000_000
        node.odom_time = first_time - 0.2
        SafetyNavigationBridge.on_odom(node, _make_odom(stamp_ns=10_000_000_000))
        self.assertEqual(node.odom_time, first_time - 0.2)

    def test_scan_rejects_replayed_stamp_zero_increment_and_detects_close_cluster(self):
        ros_ns = [10_000_000_000]
        node = self.make_node(ros_now_ns=lambda: ros_ns[0])
        node.scans['front'] = 0.0
        node.source_stamps.pop('scan_front', None)
        # Zero angle_increment rejected
        SafetyNavigationBridge.on_scan(node, _make_scan(stamp_ns=ros_ns[0], angle_increment=0.0), 'front')
        self.assertEqual(node.scans['front'], 0.0)
        # Valid scan accepted
        ros_ns[0] += 50_000_000
        SafetyNavigationBridge.on_scan(node, _make_scan(stamp_ns=ros_ns[0]), 'front')
        accepted_at = node.scans['front']
        self.assertGreater(accepted_at, 0.0)
        # Replayed scan with old stamp rejected
        node.scans['front'] = 0.0
        SafetyNavigationBridge.on_scan(node, _make_scan(stamp_ns=ros_ns[0]), 'front')
        self.assertEqual(node.scans['front'], 0.0)
        # Contiguous close-range cluster (< range_min) placed just ahead of front bumper blocks forward motion
        ros_ns[0] += 50_000_000
        tf_front = _identity_tf(ros_ns[0])
        tf_front.transform.translation.x = 0.92
        node.tf = SimpleNamespace(lookup_transform=lambda *_: tf_front)
        ranges = [5.0] * 8 + [0.05, 0.05, 0.05, 0.05, 0.05] + [5.0] * 8
        SafetyNavigationBridge.on_scan(node, _make_scan(stamp_ns=ros_ns[0], ranges=ranges), 'front')
        self.assertGreater(len(node.points['front']), 0)
        SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'collision')

    def test_joint_state_replayed_stamp_cannot_refresh_arm_interlock(self):
        ros_ns = [10_000_000_000]
        node = self.make_node(ros_now_ns=lambda: ros_ns[0])
        node.arm_interlock = ArmEnvelopeInterlock(required=True)
        msg = JointState(name=list(ArmEnvelopeInterlock.names), position=[0.0, 0.0, -math.pi / 2, 0.0])
        msg.header.stamp.sec = 10
        SafetyNavigationBridge.on_joint_states(node, msg)
        self.assertIsNone(node.arm_interlock.reason())
        # Replay exact same stamp after aging -> must NOT refresh.
        node.arm_interlock.at -= 0.6
        SafetyNavigationBridge.on_joint_states(node, msg)
        self.assertEqual(node.arm_interlock.reason(), 'arm_feedback_stale')

    def test_asymmetric_reverse_limit_and_twist_sanitization(self):
        node = self.make_node()
        # Reverse -0.30 exceeds -0.26 asymmetric reverse cap -> velocity_limit
        node.command.linear.x = -0.30
        SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'velocity_limit')

        # Reverse -0.25 is within [-0.26, 0.36] -> allowed
        node.command.linear.x = -0.25
        SafetyNavigationBridge.tick(node)
        self.assertAlmostEqual(node.final.publish.call_args.args[0].linear.x, -0.25)

        # on_safe strips stray non-zero/NaN lateral/roll components
        dirty = Twist()
        dirty.linear.x = 0.12
        dirty.linear.y = float('nan')
        dirty.linear.z = 9.0
        dirty.angular.x = 3.0
        dirty.angular.z = 0.1
        SafetyNavigationBridge.on_safe(node, dirty)
        self.assertEqual(node.command.linear.y, 0.0)
        self.assertEqual(node.command.linear.z, 0.0)
        self.assertEqual(node.command.angular.x, 0.0)
        SafetyNavigationBridge.tick(node)
        pub = node.final.publish.call_args.args[0]
        self.assertAlmostEqual(pub.linear.x, 0.12)
        self.assertEqual(pub.linear.y, 0.0)

        # on_safe ignores input while estop is latched
        node.estop = True
        SafetyNavigationBridge.on_safe(node, dirty)
        self.assertEqual(node.command.linear.x, 0.0)
        self.assertEqual(node.safe_time, 0.0)

    def test_cold_start_rejects_preexisting_enabled_lease_until_new_epoch(self):
        node = self.make_node()
        node.estop = True
        node.epoch = -1
        node.revoked_epoch = -1
        SafetyNavigationBridge.on_lease(node, String(data=json.dumps({'epoch': 50, 'enabled': True})))
        self.assertTrue(node.estop)
        self.assertEqual(node.latch_reason, 'estop_handshake_required')
        SafetyNavigationBridge.on_lease(node, String(data=json.dumps({'epoch': 50, 'enabled': True})))
        self.assertTrue(node.estop)
        # Strictly newer epoch unlatches cleanly.
        SafetyNavigationBridge.on_lease(node, String(data=json.dumps({'epoch': 51, 'enabled': True})))
        self.assertFalse(node.estop)

    def test_sustained_lease_outage_hard_latches_estop(self):
        node = self.make_node()
        t0 = 1000.0
        node.lease = t0 - 0.5
        with patch('core.safety_bridge.time.monotonic', return_value=t0):
            SafetyNavigationBridge.tick(node)
            self.assertFalse(node.estop)
            self.assertEqual(node.status.publish.call_args.args[0].data, 'gateway_watchdog')
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 1.6):
            SafetyNavigationBridge.tick(node)
            self.assertTrue(node.estop)
            self.assertEqual(node.status.publish.call_args.args[0].data, 'gateway_watchdog_latched')
            self.assertEqual(node.revoked_epoch, 2)
        # Same epoch enabled=True cannot unlatch after hard-latch!
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 1.7):
            SafetyNavigationBridge.on_lease(node, String(data=json.dumps({'epoch': 2, 'enabled': True})))
            self.assertTrue(node.estop)

    def test_rogue_cmd_vel_publisher_triggers_fail_closed_veto(self):
        node = self.make_node()
        node._last_pub_check = 0.0
        node.get_publishers_info_by_topic = lambda topic: [object(), object()]
        SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'rogue_cmd_vel_publisher')
        self.assertEqual(node.last_veto['code'], 'rogue_cmd_vel_publisher')

    def test_odom_tf_watchdog_when_enabled(self):
        ros_ns = [10_000_000_000]
        node = self.make_node(odom_tf_required=True, ros_now_ns=lambda: ros_ns[0])
        node.tf = SimpleNamespace(lookup_transform=lambda *_: _identity_tf(ros_ns[0] - 800_000_000))
        SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'odom_tf_watchdog')

        node.tf = SimpleNamespace(lookup_transform=lambda *_: _identity_tf(ros_ns[0] - 50_000_000))
        SafetyNavigationBridge.tick(node)
        self.assertAlmostEqual(node.final.publish.call_args.args[0].linear.x, 0.15)

    def test_last_veto_provenance_and_ack_json(self):
        node = self.make_node(odom_required=True)
        SafetyNavigationBridge.tick(node)
        veto = SafetyNavigationBridge.veto_snapshot(node)
        self.assertIsNotNone(veto)
        self.assertEqual(veto['code'], 'odom_watchdog')
        self.assertIn('odometria', veto['reason'])
        self.assertIn('sensor_ages_s', veto)
        self.assertIn('timestamp_s', veto)
        self.assertEqual(veto['published_linear_x'], 0.0)
        # Mutating returned snapshot cannot corrupt bridge state.
        veto['sensor_ages_s']['odom'] = 999.0
        self.assertNotEqual(node.last_veto['sensor_ages_s']['odom'], 999.0)
        ack_data = json.loads(node.ack.publish.call_args.args[0].data)
        self.assertEqual(ack_data['last_veto']['code'], 'odom_watchdog')
        self.assertIn('sensor_ages_s', ack_data)

    def test_concurrent_callbacks_are_thread_safe(self):
        node = self.make_node(odom_required=True)
        SafetyNavigationBridge.on_odom(node, _make_odom())
        errors = []

        def worker_tick():
            try:
                for _ in range(40):
                    SafetyNavigationBridge.tick(node)
                    SafetyNavigationBridge.veto_snapshot(node)
            except Exception as exc:
                errors.append(exc)

        def worker_inputs():
            try:
                cmd = Twist()
                cmd.linear.x = 0.1
                for i in range(40):
                    SafetyNavigationBridge.on_odom(node, _make_odom(stamp_ns=10_000_000_000 + (i + 1) * 10_000_000))
                    SafetyNavigationBridge.on_raw(node, cmd)
                    SafetyNavigationBridge.on_safe(node, cmd)
                    if i == 20:
                        SafetyNavigationBridge.on_lease(node, String(data=json.dumps({'epoch': 3, 'enabled': False})))
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=worker_tick)
        t2 = threading.Thread(target=worker_inputs)
        t1.start()
        t2.start()
        t1.join(3.0)
        t2.join(3.0)
        self.assertEqual(errors, [])
        self.assertTrue(node.estop)
        SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)

    def test_inv4_zero_ros_clock_and_use_sim_time_fail_closed(self):
        # ros_clock_ns=0 (use_sim_time before /clock) must reject unstamped odom/scan and stale TF!
        node = self.make_node(odom_required=True, odom_tf_required=True, ros_now_ns=0)
        node.use_sim_time = True
        node.scans = {'front': 0.0, 'rear': 0.0}
        node.source_stamps.clear()
        node.tf = SimpleNamespace(lookup_transform=lambda *_: _identity_tf(1_000_000_000))
        SafetyNavigationBridge.on_scan(node, _make_scan(stamp_ns=0), 'front')
        SafetyNavigationBridge.on_odom(node, _make_odom(stamp_ns=0))
        self.assertEqual(node.scans['front'], 0.0)
        self.assertEqual(node.odom_time, 0.0)
        SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertNotEqual(node.status.publish.call_args.args[0].data, 'ready')

        # Even if use_sim_time=True and clock returns None -> must fail closed!
        node2 = self.make_node(odom_required=False, odom_tf_required=False, ros_now_ns=None)
        node2.use_sim_time = True
        SafetyNavigationBridge.tick(node2)
        self.assertEqual(node2.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node2.status.publish.call_args.args[0].data, 'sensor_watchdog')

    def test_inv4_scans_stale_enforces_stamp_under_active_clock_and_positive_scan_time(self):
        ros_ns = [0]
        node = self.make_node(odom_required=True, odom_tf_required=True, ros_now_ns=lambda: ros_ns[0])
        node.scans = {'front': 0.0, 'rear': 0.0}
        node.source_stamps.clear()
        # Attempt to inject unstamped scan at clock=0 -> rejected!
        SafetyNavigationBridge.on_scan(node, _make_scan(stamp_ns=0), 'front')
        self.assertEqual(node.scans['front'], 0.0)
        # Even if scans['front'] had a monotonic timestamp without a ROS header stamp,
        # once ROS /clock starts at 100 s require_if_clock=True MUST fail closed!
        node.scans['front'] = time.monotonic()
        ros_ns[0] = 100_000_000_000
        SafetyNavigationBridge.on_odom(node, _make_odom(stamp_ns=ros_ns[0]))
        SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'sensor_watchdog')

        # Fresh stamped scan restores ready; scans['front']=0.0 with clock=None still fails closed!
        SafetyNavigationBridge.on_scan(node, _make_scan(stamp_ns=ros_ns[0]), 'front')
        SafetyNavigationBridge.tick(node)
        self.assertAlmostEqual(node.final.publish.call_args.args[0].linear.x, 0.15)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'ready')

        node_zero = self.make_node(ros_now_ns=None)
        node_zero.scans['front'] = 0.0
        with patch('core.safety_bridge.time.monotonic', return_value=0.1):
            node_zero.lease = 0.1
            node_zero.safe_time = 0.1
            node_zero.raw_time = 0.1
            SafetyNavigationBridge.tick(node_zero)
        self.assertEqual(node_zero.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node_zero.status.publish.call_args.args[0].data, 'sensor_watchdog')

    def test_inv4_nan_odom_tf_and_stale_or_nan_laser_tf_fail_closed_even_on_all_inf_scan(self):
        ros_ns = 100_000_000_000
        # 1. NaN translation or non-unit/NaN quaternion on odom->base TF -> fail closed!
        for bad_kwargs in (
            {'x': float('nan'), 'qw': 1.0},
            {'x': 0.0, 'qw': float('nan')},
            {'x': 0.0, 'qw': 0.0},
            {'x': 0.0, 'qw': 2.0},
        ):
            node = self.make_node(odom_required=True, odom_tf_required=True, ros_now_ns=ros_ns)
            SafetyNavigationBridge.on_odom(node, _make_odom(stamp_ns=ros_ns))
            bad_tf = _identity_tf(ros_ns)
            bad_tf.transform.translation.x = bad_kwargs['x']
            bad_tf.transform.rotation.w = bad_kwargs['qw']
            node.tf = SimpleNamespace(lookup_transform=lambda *_, tf=bad_tf: tf)
            SafetyNavigationBridge.tick(node)
            self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
            self.assertEqual(node.status.publish.call_args.args[0].data, 'odom_tf_watchdog')

        # 2. All-+inf scan with NaN or 99s-stale laser TF MUST be rejected unconditionally!
        for tf_case in ('nan_laser_tf', 'stale_laser_tf', 'zero_quat_laser_tf'):
            node = self.make_node(odom_required=True, odom_tf_required=True, ros_now_ns=ros_ns)
            node.scans = {'front': 0.0, 'rear': 0.0}
            node.source_stamps.clear()
            bad_laser_tf = _identity_tf(1_000_000_000 if tf_case == 'stale_laser_tf' else ros_ns)
            if tf_case == 'nan_laser_tf':
                bad_laser_tf.transform.translation.x = float('nan')
            elif tf_case == 'zero_quat_laser_tf':
                bad_laser_tf.transform.rotation.w = 0.0
            fresh_odom_tf = _identity_tf(ros_ns)
            node.tf = SimpleNamespace(
                lookup_transform=lambda target, _src, _t, lt=bad_laser_tf, ot=fresh_odom_tf: (
                    ot if target == node.odom_frame else lt
                )
            )
            SafetyNavigationBridge.on_odom(node, _make_odom(stamp_ns=ros_ns))
            SafetyNavigationBridge.on_scan(node, _make_scan(stamp_ns=ros_ns, ranges=[float('inf')] * 21), 'front')
            self.assertEqual(node.scans['front'], 0.0, f'Expected rejection for {tf_case}')
            SafetyNavigationBridge.tick(node)
            self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
            self.assertEqual(node.status.publish.call_args.args[0].data, 'sensor_watchdog')

        # 3. Static /tf_static laser TF (stamp == 0) with valid finite geometry IS accepted on all-+inf scan!
        node_static = self.make_node(odom_required=True, odom_tf_required=True, ros_now_ns=ros_ns)
        node_static.scans = {'front': 0.0, 'rear': 0.0}
        node_static.source_stamps.clear()
        static_laser_tf = _identity_tf(0)
        fresh_odom_tf = _identity_tf(ros_ns)
        node_static.tf = SimpleNamespace(
            lookup_transform=lambda target, _src, _t: fresh_odom_tf if target == node_static.odom_frame else static_laser_tf
        )
        SafetyNavigationBridge.on_odom(node_static, _make_odom(stamp_ns=ros_ns))
        SafetyNavigationBridge.on_scan(node_static, _make_scan(stamp_ns=ros_ns, ranges=[float('inf')] * 21), 'front')
        self.assertGreater(node_static.scans['front'], 0.0)
        SafetyNavigationBridge.tick(node_static)
        self.assertAlmostEqual(node_static.final.publish.call_args.args[0].linear.x, 0.15)
        self.assertEqual(node_static.status.publish.call_args.args[0].data, 'ready')

    def test_inv4_run_unified_passes_odom_tf_and_sim_time_flags(self):
        script = (ROOT / 'run_unified.sh').read_text(encoding='utf-8')
        self.assertIn('NARA_SAFETY_REQUIRE_ODOM_TF', script)
        self.assertIn('NARA_USE_SIM_TIME', script)

    def test_healthy_idle_standby_emits_idle_zero_without_wiping_safe_time_or_recording_veto(self):
        ros_ns = 20_000_000_000
        t0 = 500.0
        node = self.make_node(odom_required=True, odom_tf_required=True, ros_now_ns=ros_ns)
        node._final_pub_lock = threading.Lock()
        node.command = Twist()
        node.raw_zero = True
        node.safe_time = 0.0  # CollisionMonitor silent at cold start / after stop_pub_timeout
        node.raw_time = t0
        node.lease = t0
        node.scans = {'front': t0, 'rear': t0}
        with patch('core.safety_bridge.time.monotonic', return_value=t0):
            SafetyNavigationBridge.on_odom(node, _make_odom(stamp_ns=ros_ns))
            SafetyNavigationBridge.on_raw(node, Twist())
            SafetyNavigationBridge.tick(node)
        pub = node.final.publish.call_args.args[0]
        self.assertEqual((pub.linear.x, pub.angular.z), (0.0, 0.0))
        self.assertEqual(node.status.publish.call_args.args[0].data, 'idle')
        self.assertIsNone(node.last_veto)

        # Fresh zero echo on /cmd_vel/safe must NOT be wiped by subsequent 30 Hz zero /cmd_vel/raw.
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 0.03):
            SafetyNavigationBridge.on_safe(node, Twist())
            self.assertAlmostEqual(node.safe_time, t0 + 0.03)
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 0.06):
            SafetyNavigationBridge.on_raw(node, Twist())
            self.assertAlmostEqual(node.safe_time, t0 + 0.03)
            SafetyNavigationBridge.tick(node)
            self.assertEqual(node.status.publish.call_args.args[0].data, 'idle')

        # Transitioning from non-zero command to zero raw MUST still wipe safe_time and drop smoother tail.
        moving = Twist()
        moving.linear.x = 0.2
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 0.10):
            SafetyNavigationBridge.on_raw(node, moving)
            SafetyNavigationBridge.on_safe(node, moving)
            self.assertAlmostEqual(node.command.linear.x, 0.2)
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 0.13):
            SafetyNavigationBridge.on_raw(node, Twist())
            self.assertEqual(node.safe_time, 0.0)
            self.assertEqual(node.command.linear.x, 0.0)
            tail = Twist()
            tail.linear.x = 0.06
            SafetyNavigationBridge.on_safe(node, tail)
            SafetyNavigationBridge.tick(node)
            self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
            self.assertEqual(node.status.publish.call_args.args[0].data, 'idle')

    def test_hardware_invariants_checked_before_command_stream_during_idle(self):
        ros_ns = 30_000_000_000
        t0 = 600.0
        cases = (
            'rogue_cmd_vel_publisher',
            'estop',
            'gateway_watchdog',
            'sensor_watchdog',
            'odom_watchdog',
            'odom_tf_watchdog',
            'arm_feedback_stale',
            'arm_deployed',
        )
        for expected in cases:
            with self.subTest(fault=expected):
                node = self.make_node(odom_required=True, odom_tf_required=True, ros_now_ns=ros_ns)
                node._final_pub_lock = threading.Lock()
                node.command = Twist()
                node.raw_zero = True
                node.safe_time = 0.0  # Silent safe command stream while idle!
                node.raw_time = t0
                node.lease = t0
                node.scans = {'front': t0, 'rear': t0}
                node.arm_interlock = ArmEnvelopeInterlock(required=True)
                with patch('core.safety_bridge.time.monotonic', return_value=t0):
                    SafetyNavigationBridge.on_odom(node, _make_odom(stamp_ns=ros_ns))
                    node.arm_interlock.observe(ArmEnvelopeInterlock.names, [0.0, 0.0, -math.pi / 2, 0.0])
                    if expected == 'rogue_cmd_vel_publisher':
                        node._last_pub_check = 0.0
                        node.get_publishers_info_by_topic = lambda _topic: [object(), object()]
                    elif expected == 'estop':
                        node.estop = True
                    elif expected == 'gateway_watchdog':
                        node.lease = t0 - 0.4
                    elif expected == 'sensor_watchdog':
                        node.scans['front'] = 0.0
                    elif expected == 'odom_watchdog':
                        node.odom_time = 0.0
                    elif expected == 'odom_tf_watchdog':
                        node.tf = SimpleNamespace(lookup_transform=lambda *_: _identity_tf(ros_ns - 900_000_000))
                    elif expected == 'arm_feedback_stale':
                        node.arm_interlock.at = t0 - 1.0
                    elif expected == 'arm_deployed':
                        node.arm_interlock.observe(ArmEnvelopeInterlock.names, [-1.57, -1.57, 0.0, 0.0])
                    SafetyNavigationBridge.tick(node)
                pub = node.final.publish.call_args.args[0]
                self.assertEqual((pub.linear.x, pub.angular.z), (0.0, 0.0))
                self.assertEqual(node.status.publish.call_args.args[0].data, expected)
                self.assertEqual(node.last_veto['code'], expected)

    def test_idle_to_active_motion_transit_grace_and_command_watchdog_on_silent_safe_stream(self):
        t0 = 700.0
        node = self.make_node()
        node._final_pub_lock = threading.Lock()
        node.command = Twist()
        node.raw_zero = True
        node.safe_time = 0.0
        node.raw_time = t0
        node.lease = t0
        node.scans = {'front': t0, 'rear': t0}
        cmd = Twist()
        cmd.linear.x = 0.2

        # 1. Start from verified idle -> request non-zero motion on /cmd_vel/raw.
        with patch('core.safety_bridge.time.monotonic', return_value=t0):
            SafetyNavigationBridge.on_raw(node, cmd)
            SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'idle')

        # 2. Repeated 30 Hz raw commands inside <= 0.25 s transit grace stay strictly (0, 0) without forwarding raw.
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 0.12):
            node.lease = t0 + 0.12
            node.scans = {'front': t0 + 0.12, 'rear': t0 + 0.12}
            SafetyNavigationBridge.on_raw(node, cmd)
            SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'idle')

        # 3. Once > 0.25 s passes without /cmd_vel/safe arriving (dead smoother/collision_monitor) -> command_watchdog!
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 0.28):
            node.lease = t0 + 0.28
            node.scans = {'front': t0 + 0.28, 'rear': t0 + 0.28}
            SafetyNavigationBridge.on_raw(node, cmd)
            SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'command_watchdog')
        self.assertEqual(node.last_veto['code'], 'command_watchdog')

        # 4. Once fresh /cmd_vel/safe arrives -> transitions cleanly to ready and emits velocity.
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 0.30):
            node.lease = t0 + 0.30
            node.scans = {'front': t0 + 0.30, 'rear': t0 + 0.30}
            SafetyNavigationBridge.on_safe(node, cmd)
            SafetyNavigationBridge.tick(node)
        self.assertAlmostEqual(node.final.publish.call_args.args[0].linear.x, 0.2)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'ready')

        # 5. Stale /cmd_vel/raw while /cmd_vel/safe keeps republishing non-zero -> raw_command_watchdog!
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 0.60):
            node.lease = t0 + 0.60
            node.scans = {'front': t0 + 0.60, 'rear': t0 + 0.60}
            SafetyNavigationBridge.on_safe(node, cmd)
            SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'raw_command_watchdog')

    def test_watchdog_paused_recovers_cleanly_while_idle_and_flapping_still_hard_latches(self):
        t0 = 800.0
        node = self.make_node()
        node._final_pub_lock = threading.Lock()
        node.command = Twist()
        node.raw_zero = True
        node.safe_time = 0.0
        node.raw_time = t0
        node.lease = t0 - 0.35
        node.scans = {'front': t0, 'rear': t0}

        # Transient lease glitch while idle arms watchdog_paused.
        with patch('core.safety_bridge.time.monotonic', return_value=t0):
            SafetyNavigationBridge.tick(node)
        self.assertTrue(node.watchdog_paused)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'gateway_watchdog')

        # Rear scan stale during idle recovery must block recovery until BOTH lidars are healthy.
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 0.1):
            SafetyNavigationBridge.on_lease(node, String(data=json.dumps({'epoch': 2, 'enabled': True})))
            node.scans = {'front': t0 + 0.1, 'rear': 0.0}
            SafetyNavigationBridge.tick(node)
        self.assertTrue(node.watchdog_paused)
        self.assertIsNone(node.healthy_since)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'sensor_watchdog')

        # Continuous healthy link at idle completes 0.5 s recovering_link and clears watchdog_paused + watchdog_since.
        for offset, expected in ((0.2, 'recovering_link'), (0.5, 'recovering_link'), (0.75, 'idle')):
            with patch('core.safety_bridge.time.monotonic', return_value=t0 + offset):
                SafetyNavigationBridge.on_lease(node, String(data=json.dumps({'epoch': 2, 'enabled': True})))
                SafetyNavigationBridge.on_raw(node, Twist())
                node.scans = {'front': t0 + offset, 'rear': t0 + offset}
                SafetyNavigationBridge.tick(node)
                self.assertEqual(node.status.publish.call_args.args[0].data, expected)
                self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertFalse(node.watchdog_paused)
        self.assertIsNone(node.watchdog_since)
        self.assertIsNone(node.healthy_since)

        # Forward motion immediately after idle recovery must NOT detonate recovering_link!
        fwd = Twist()
        fwd.linear.x = 0.18
        with patch('core.safety_bridge.time.monotonic', return_value=t0 + 0.80):
            SafetyNavigationBridge.on_lease(node, String(data=json.dumps({'epoch': 2, 'enabled': True})))
            node.scans = {'front': t0 + 0.80, 'rear': t0 + 0.80}
            SafetyNavigationBridge.on_raw(node, fwd)
            SafetyNavigationBridge.on_safe(node, fwd)
            SafetyNavigationBridge.tick(node)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'ready')
        self.assertAlmostEqual(node.final.publish.call_args.args[0].linear.x, 0.18)

        # Flapping lease outage spanning >= 1.5 s without completing 0.5 s continuous recovery still hard-latches!
        t1 = 900.0
        node.command = Twist()
        node.raw_zero = True
        node.lease = t1 - 0.35
        node.scans = {'front': t1, 'rear': t1}
        with patch('core.safety_bridge.time.monotonic', return_value=t1):
            SafetyNavigationBridge.tick(node)
        self.assertFalse(node.estop)
        self.assertTrue(node.watchdog_paused)
        with patch('core.safety_bridge.time.monotonic', return_value=t1 + 0.3):
            SafetyNavigationBridge.on_lease(node, String(data=json.dumps({'epoch': 2, 'enabled': True})))
            node.scans = {'front': t1 + 0.3, 'rear': t1 + 0.3}
            SafetyNavigationBridge.tick(node)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'recovering_link')
        # Second drop at t1 + 1.6 (>= 1.5 s since watchdog_since) hard-latches!
        with patch('core.safety_bridge.time.monotonic', return_value=t1 + 1.6):
            node.scans = {'front': t1 + 1.6, 'rear': t1 + 1.6}
            SafetyNavigationBridge.tick(node)
        self.assertTrue(node.estop)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'gateway_watchdog_latched')

    def test_concurrent_estop_during_collision_check_preempts_and_never_publishes_nonzero(self):
        node = self.make_node()
        node._final_pub_lock = threading.Lock()
        published = []
        node.final = SimpleNamespace(publish=lambda msg: published.append((msg.linear.x, msg.angular.z)))
        entered_collision = threading.Event()
        allow_collision_finish = threading.Event()

        def slow_limit_velocity(_points, vx, wz):
            entered_collision.set()
            allow_collision_finish.wait(2.0)
            return vx, wz, 'clear'

        tick_thread = threading.Thread(target=lambda: SafetyNavigationBridge.tick(node))
        with patch('core.safety_bridge.limit_velocity', side_effect=slow_limit_velocity):
            tick_thread.start()
            self.assertTrue(entered_collision.wait(1.0), 'tick did not enter limit_velocity')
            # on_lease(enabled=False) MUST NOT block on limit_velocity (self.lock is free)!
            t_start = time.monotonic()
            SafetyNavigationBridge.on_lease(node, String(data=json.dumps({'epoch': 3, 'enabled': False})))
            estop_elapsed = time.monotonic() - t_start
            self.assertLess(estop_elapsed, 0.25)
            self.assertTrue(node.estop)
            self.assertEqual(published[-1], (0.0, 0.0))
            allow_collision_finish.set()
            tick_thread.join(2.0)
        # Every published Twist must be (0.0, 0.0) — in-flight tick NEVER overwrote e-stop zero!
        self.assertTrue(all(v == (0.0, 0.0) for v in published), f'Non-zero leaked after e-stop: {published}')
        self.assertEqual(node.status.publish.call_args.args[0].data, 'estop')

    def test_on_scan_stores_readonly_numpy_points_and_malformed_points_fail_closed(self):
        import numpy as np

        ros_ns = 40_000_000_000
        node = self.make_node(ros_now_ns=ros_ns)
        node.scans['front'] = 0.0
        node.source_stamps.pop('scan_front', None)
        SafetyNavigationBridge.on_scan(node, _make_scan(stamp_ns=ros_ns, ranges=[2.0] * 21), 'front')
        pts = node.points['front']
        self.assertIsInstance(pts, np.ndarray)
        self.assertEqual(pts.dtype, np.float64)
        self.assertFalse(pts.flags.writeable)
        self.assertEqual(pts.ndim, 2)
        self.assertEqual(pts.shape[1], 2)

        # Malformed point cloud injected into bridge must fail closed to 'collision'.
        node.points['rear'] = [[1.0, 2.0, 3.0]]
        SafetyNavigationBridge.tick(node)
        self.assertEqual(node.final.publish.call_args.args[0].linear.x, 0.0)
        self.assertEqual(node.status.publish.call_args.args[0].data, 'collision')

    def test_nara_agent_lease_loop_never_stalls_behind_node_lock_and_stop_cannot_be_overtaken(self):
        scripts_dir = str(ROOT / 'nara-sim/src/smartwheelchair/scripts')
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from nara_agent_node import NaraRosNode

        published_leases = []
        pub_times = []
        node = SimpleNamespace(
            lock=threading.RLock(),
            _lease_lock=threading.Lock(),
            _cmd_pub_lock=threading.Lock(),
            stop_requested=False,
            reset_in_progress=False,
            map_backup_in_progress=False,
            motion_epoch=10,
            lease_shutdown=threading.Event(),
            lease_pub=SimpleNamespace(publish=lambda msg: (
                published_leases.append(json.loads(msg.data)),
                pub_times.append(time.monotonic()),
            )),
            cmd_pub=Mock(),
            navigation=SimpleNamespace(cancel=Mock()),
            get_logger=lambda: Mock(),
        )
        t = threading.Thread(target=lambda: NaraRosNode._lease_loop(node), daemon=True)
        t.start()
        try:
            # Hold global node.lock for 260 ms — _lease_loop MUST keep publishing at ~20 Hz without stalling!
            with node.lock:
                start_count = len(published_leases)
                time.sleep(0.26)
                during_lock_count = len(published_leases) - start_count
            self.assertGreaterEqual(during_lock_count, 3, 'Lease loop stalled behind node.lock!')
            # Now invoke stop_robot() while _lease_loop continues running: no enabled=True may follow enabled=False!
            NaraRosNode.stop_robot(node)
            time.sleep(0.15)
        finally:
            node.lease_shutdown.set()
            t.join(1.0)
        first_false = next((i for i, p in enumerate(published_leases) if p['enabled'] is False), None)
        self.assertIsNotNone(first_false, 'stop_robot did not publish enabled=False')
        self.assertTrue(
            all(p['enabled'] is False for p in published_leases[first_false:]),
            f'Stale enabled=True overtook stop_robot: {published_leases[first_false:]}',
        )

    def test_nara_agent_vectorized_scan_callback_and_idle_ack_and_execute_motion_fail_fast(self):
        scripts_dir = str(ROOT / 'nara-sim/src/smartwheelchair/scripts')
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from nara_agent_node import NaraRosNode

        # 1. Vectorized scan_callback matches reference sector trig loop on finite, +inf, -inf, NaN, out-of-range.
        ranges = [
            float('nan'), 0.05, float('-inf'), 1.8, float('inf'), 3.2, 15.0,
            2.4, 0.9, float('inf'), 4.5, 1.1, float('nan'), 2.9, 0.6, 3.7,
        ]
        msg = _make_scan(ranges=ranges, angle_min=-math.pi, angle_increment=(2 * math.pi) / len(ranges),
                         range_min=0.1, range_max=10.0)

        def ref_sector(center):
            values = []
            for i, r in enumerate(msg.ranges):
                angle = msg.angle_min + i * msg.angle_increment - center
                if abs(math.atan2(math.sin(angle), math.cos(angle))) <= math.radians(25):
                    if math.isfinite(r) and msg.range_min <= r <= msg.range_max:
                        values.append(r)
                    elif r == math.inf:
                        values.append(msg.range_max)
            return min(values) if values else 0.0

        scan_node = SimpleNamespace(
            lock=threading.RLock(),
            scan_times={'front': 123.4, 'rear': 0.0},
            last_scan_time=0.0,
            raw_ranges=[],
            frontal_distance=999.0,
            left_distance=999.0,
            right_distance=999.0,
            update_safety_scan=lambda _m, _side: True,
        )
        NaraRosNode.scan_callback(scan_node, msg)
        self.assertAlmostEqual(scan_node.frontal_distance, ref_sector(0.0))
        self.assertAlmostEqual(scan_node.left_distance, ref_sector(math.pi / 2.0))
        self.assertAlmostEqual(scan_node.right_distance, ref_sector(-math.pi / 2.0))
        self.assertAlmostEqual(scan_node.last_scan_time, 123.4)

        # 2. _bridge_ack(status='idle') does NOT spam EXPLAIN_LEDGER, whereas real fault DOES.
        ack_node = SimpleNamespace(
            lock=threading.RLock(),
            bridge_ack_epoch=-1,
            bridge_ack_enabled=False,
            bridge_ack_time=0.0,
            safety_bridge_status='waiting',
            safety_bridge_time=0.0,
            safety_bridge_last_veto=None,
            safety_bridge_sensor_ages={},
        )
        with patch('nara_web_server.record_explain_event') as rec:
            NaraRosNode._bridge_ack(
                ack_node,
                String(data=json.dumps({'epoch': 5, 'enabled': True, 'status': 'idle', 'sensor_ages_s': {'lease': 0.01}})),
            )
            rec.assert_not_called()
            self.assertEqual(ack_node.safety_bridge_status, 'idle')

            NaraRosNode._bridge_ack(
                ack_node,
                String(data=json.dumps({
                    'epoch': 5, 'enabled': True, 'status': 'odom_watchdog',
                    'last_veto': {'code': 'odom_watchdog', 'reason': 'Odometria ausente'},
                })),
            )
            rec.assert_called_once()
            self.assertEqual(rec.call_args.kwargs['veto_code'], 'odom_watchdog')

        # 3. execute_motion fails fast on latched bridge states (gateway_watchdog_latched / estop_handshake_required).
        for latched in ('gateway_watchdog_latched', 'estop_handshake_required'):
            with self.subTest(latched=latched):
                now = 200.0
                mnode = SimpleNamespace(
                    lock=threading.RLock(), motion_epoch=7, stop_requested=False,
                    current_x=0.0, current_y=0.0, current_yaw=0.0, frontal_distance=5.0,
                    scan_times={'front': now, 'rear': now}, odom_received=now,
                    safety_bridge_time=now, safety_bridge_status=latched,
                    last_decision={}, get_logger=lambda: Mock(), safety_reason='',
                    publish_twist=Mock(return_value=True),
                )
                with patch('nara_agent_node.time.monotonic', return_value=now):
                    ok, detail = NaraRosNode.execute_motion(mnode, 0.2, 0.0, 2.0, distance_m=1.0, expected_epoch=7)
                self.assertFalse(ok)
                self.assertIn(latched, detail)
                # Only the terminal stop Twist(0, 0) from finish() is published — never forward velocity!
                mnode.publish_twist.assert_called_once_with(0.0, 0.0)


if __name__ == '__main__':
    unittest.main()
