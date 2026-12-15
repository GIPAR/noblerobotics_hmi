"""Real-chair ROS 2 runtime wiring: profile topics, actuation guards, battery, optional RTAB-Map.

No DDS traffic: rclpy ``Node`` primitives are replaced by in-memory recorders so
these tests can prove that *zero* Twist / lease messages are produced in
``shadow_mode`` or when the base Nav2 stack owns actuation (``base_nav2``).
"""
from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'nara-sim/src/smartwheelchair/scripts'
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geometry_msgs.msg import Twist  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import BatteryState, CompressedImage, LaserScan  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from core.robot_profile import RobotRuntimeProfile  # noqa: E402
import nara_agent_node as nan  # noqa: E402
import nara_navigation  # noqa: E402
import nara_simulation  # noqa: E402
from nara_navigation import NavigationService  # noqa: E402

_PROFILE_ENV_KEYS = (
    'NARA_ROBOT_PROFILE', 'NARA_SHADOW_MODE', 'NARA_CONFIRM_MOTION', 'NARA_USE_SIM_TIME',
    'ROS_DOMAIN_ID', 'NARA_SINGLE_LIDAR_360', 'NARA_ACTUATION_OWNER', 'NARA_RGBD_RELIABLE',
    'NARA_ASSISTANCE_ARM', 'NARA_ASSISTANCE_ADAPTER', 'NARA_MAP_FRAME', 'NARA_NAV2_ACTION',
)


def _profile(**env):
    return RobotRuntimeProfile.from_env('alfa', env={k: str(v) for k, v in env.items()})


REAL = dict(NARA_ROBOT_PROFILE='real_chair')


@pytest.fixture
def clean_env(monkeypatch):
    for key in _PROFILE_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------
# In-memory rclpy primitives
# ---------------------------------------------------------------------------
class _Pub:
    def __init__(self, msg_type, topic, qos):
        self.msg_type, self.topic, self.qos = msg_type, topic, qos
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class _Sub:
    def __init__(self, msg_type, topic, callback, qos):
        self.msg_type, self.topic, self.callback, self.qos = msg_type, topic, callback, qos


def _stub_node_init(self, name, **kwargs):
    self._stub_params = {p.name: p.value for p in kwargs.get('parameter_overrides', [])}
    self._stub_pubs = []
    self._stub_subs = []
    self._stub_logger = Mock()


def _stub_create_publisher(self, msg_type, topic, qos, **kwargs):
    pub = _Pub(msg_type, topic, qos)
    self._stub_pubs.append(pub)
    return pub


def _stub_create_subscription(self, msg_type, topic, callback, qos, **kwargs):
    sub = _Sub(msg_type, topic, callback, qos)
    self._stub_subs.append(sub)
    return sub


def _navigation_double():
    nav = MagicMock()
    nav.lock = threading.RLock()
    nav.active = False
    nav.requires_stop = False
    return nav


@pytest.fixture
def make_node(clean_env):
    created = []

    def factory(**env):
        for key, value in env.items():
            clean_env.setenv(key, str(value))
        with patch.object(Node, '__init__', _stub_node_init), \
                patch.object(Node, 'create_publisher', _stub_create_publisher), \
                patch.object(Node, 'create_subscription', _stub_create_subscription), \
                patch.object(Node, 'create_timer', lambda self, *a, **k: Mock()), \
                patch.object(Node, 'create_client', lambda self, *a, **k: Mock()), \
                patch.object(Node, 'get_parameter',
                             lambda self, name: SimpleNamespace(value=self._stub_params.get(name))), \
                patch.object(Node, 'get_logger', lambda self: self._stub_logger), \
                patch('nara_agent_node.MappingService', return_value=MagicMock()), \
                patch('nara_agent_node.NavigationService', side_effect=lambda node: _navigation_double()):
            node = nan.NaraRosNode('alfa')
        created.append(node)
        return node

    yield factory
    for node in created:
        node.lease_shutdown.set()
        node.lease_thread.join(timeout=1)
        node.safety_cmd_thread.join(timeout=1)


def _topics(node):
    return {sub.topic: sub for sub in node._stub_subs}


def _all_published(node):
    return [(pub.topic, msg) for pub in node._stub_pubs for msg in pub.messages]


# ---------------------------------------------------------------------------
# NaraRosNode profile wiring
# ---------------------------------------------------------------------------
def test_sim_profile_keeps_legacy_namespace_and_actuation(make_node):
    node = make_node()
    assert node.runtime_profile.mode == 'sim'
    assert node._stub_params['use_sim_time'] is True
    assert node.cmd_pub.topic == '/noblenara/alfa/cmd_vel/raw' and node.cmd_pub.qos == 1
    assert node.lease_pub.topic == '/noblenara/alfa/safety/lease'
    subs = _topics(node)
    for topic in ('/noblenara/alfa/safety/ack', '/noblenara/alfa/safety/status',
                  '/noblenara/alfa/scan', '/noblenara/alfa/scan_rear', '/noblenara/alfa/odom',
                  '/noblenara/alfa/camera_link/image', '/noblenara/alfa/battery_status'):
        assert topic in subs, topic
    assert subs['/noblenara/alfa/scan'].qos == 1
    assert subs['/noblenara/alfa/camera_link/image'].qos == 1  # rgbd_reliable sim default
    assert subs['/noblenara/alfa/battery_status'].msg_type is BatteryState
    assert node.scan_fallback_sub is None and node.odom_fallback_sub is None
    assert node.user_cam_sub is None
    assert node.safety_bridge_status == 'waiting'


def test_sim_use_sim_time_env_override_still_applies(make_node):
    node = make_node(NARA_USE_SIM_TIME='0')
    assert node._stub_params['use_sim_time'] is False
    assert node.runtime_profile.mode == 'sim'


def test_real_chair_base_nav2_has_no_twist_or_lease_writer(make_node):
    node = make_node(**REAL)
    profile = node.runtime_profile
    assert profile.actuation_owner == 'base_nav2' and not profile.may_publish_cmd_vel
    assert node._stub_params['use_sim_time'] is False
    assert node.cmd_pub is None and node.lease_pub is None
    assert not any(pub.msg_type is Twist for pub in node._stub_pubs)
    assert not any('/safety/' in pub.topic for pub in node._stub_pubs)
    subs = _topics(node)
    assert not any('/safety/' in topic for topic in subs)
    assert node.safety_bridge_status == 'external_base_nav2'
    # Real topics, single 360 LiDAR without rear scanner subscription.
    assert subs['/noblenara/scan_filtered'].qos is qos_profile_sensor_data
    assert '/noblenara/scan' in subs and node.rear_sub is None
    assert not any('scan_rear' in topic for topic in subs)
    assert '/odometry/filtered' in subs and '/noblenara/odom' in subs
    assert subs['/zed/zed_node/rgb/image_rect_color'].qos is qos_profile_sensor_data
    assert subs['/noblenara/battery_status'].msg_type is BatteryState
    assert subs['/noblenara/camera_usuario/compressed'].msg_type is CompressedImage


def test_real_chair_motion_paths_publish_zero_messages(make_node):
    node = make_node(**REAL)
    node.last_scan_time = time.monotonic()
    node.scan_times['front'] = time.monotonic()
    node.odom_received = time.monotonic()
    assert node.resume_robot() is True  # no bridge heartbeat required with base_nav2
    assert node.publish_twist(.2, 0.) is False
    assert node.safety_reason == nan.DIRECT_MOTION_BASE_NAV2_REASON
    ok, reason = node.execute_motion(.2, 0., 1., distance_m=.5)
    assert ok is False and reason == nan.DIRECT_MOTION_BASE_NAV2_REASON
    node.safety_tick()
    node.stop_robot()
    node.navigation.cancel.assert_called()  # cancelling our own Nav2 goal still works
    time.sleep(.15)  # lease / 30 Hz command threads had time to run
    assert _all_published(node) == []


@pytest.mark.parametrize('owner', ['safety_bridge', 'base_nav2'])
def test_shadow_mode_hard_guard_even_with_injected_publishers(make_node, owner):
    node = make_node(**REAL, NARA_SHADOW_MODE='1', NARA_ACTUATION_OWNER=owner)
    assert node.cmd_pub is None and node.lease_pub is None
    assert node.safety_bridge_status == 'shadow_readonly'
    assert not any('/safety/' in topic for topic in _topics(node))
    # Defense in depth: even if a writer were attached later, nothing goes out.
    node.cmd_pub = _Pub(Twist, '/noblenara/cmd_vel', 1)
    node.lease_pub = _Pub(String, '/noblenara/alfa/safety/lease', 1)
    node.last_scan_time = node.scan_times['front'] = node.odom_received = time.monotonic()
    node.resume_robot()
    node.publish_twist(.2, 0.)
    assert node.safety_reason == nan.DIRECT_MOTION_SHADOW_REASON
    node.execute_motion(.2, 0., 1.)
    node.safety_tick()
    node.stop_robot()
    node._lease_loop()  # returns immediately instead of streaming leases
    assert node.cmd_pub.messages == [] and node.lease_pub.messages == []


def test_real_chair_safety_bridge_owner_keeps_bridge_contract(make_node):
    node = make_node(**REAL, NARA_ACTUATION_OWNER='safety_bridge')
    assert node.cmd_pub.topic == '/noblenara/cmd_vel'
    assert node.lease_pub is not None
    assert '/noblenara/alfa/safety/ack' in _topics(node)
    assert node.safety_bridge_status == 'waiting'
    node.last_scan_time = time.monotonic()
    assert node.resume_robot() is False  # bridge heartbeat still mandatory


def test_primary_odom_and_scan_win_while_fresh(make_node):
    node = make_node(**REAL)
    node.odom_callback = Mock()
    node.scan_callback = Mock()
    node._odom_fallback_callback('fallback-before-primary')
    node._scan_fallback_callback('fallback-before-primary')
    assert node.odom_callback.call_count == 1 and node.scan_callback.call_count == 1
    node._odom_primary_callback('primary')
    node._scan_primary_callback('primary')
    node._odom_fallback_callback('fallback-ignored')
    node._scan_fallback_callback('fallback-ignored')
    assert [c.args[0] for c in node.odom_callback.call_args_list] == ['fallback-before-primary', 'primary']
    assert [c.args[0] for c in node.scan_callback.call_args_list] == ['fallback-before-primary', 'primary']
    node._primary_odom_time -= nan.FALLBACK_SOURCE_TIMEOUT_S + .1
    node._primary_scan_time -= nan.FALLBACK_SOURCE_TIMEOUT_S + .1
    node._odom_fallback_callback('fallback-after-timeout')
    node._scan_fallback_callback('fallback-after-timeout')
    assert node.odom_callback.call_args.args[0] == 'fallback-after-timeout'
    assert node.scan_callback.call_args.args[0] == 'fallback-after-timeout'


def test_real_chair_disables_study_arm_and_gazebo_adapter(make_node, clean_env):
    # Any attempt to import the sim-only arm modules would raise ImportError.
    clean_env.setitem(sys.modules, 'nara_assistance_preflight', None)
    clean_env.setitem(sys.modules, 'nara_manual_pull_adapter', None)
    node = make_node(**REAL, NARA_ASSISTANCE_ARM='1', NARA_USE_SIM_TIME='1',
                     NARA_ASSISTANCE_ADAPTER='study_gazebo')
    assert not hasattr(node, 'handle_preflight')
    assert node.manual_pull_adapter is None


# ---------------------------------------------------------------------------
# Single 360 LiDAR freshness + reverse fail-closed
# ---------------------------------------------------------------------------
def _guard_node(profile, *, front_age=0., rear_age=None):
    now = time.monotonic()
    return SimpleNamespace(
        lock=threading.RLock(), stop_requested=False, reset_in_progress=False,
        map_backup_in_progress=False, runtime_profile=profile,
        scan_times={'front': now - front_age, 'rear': 0.0 if rear_age is None else now - rear_age},
        obstacle_points={'front': [], 'rear': []}, odom_received=now, safety_reason='')


def _cmd(vx, wz=0.):
    twist = Twist()
    twist.linear.x = float(vx)
    twist.angular.z = float(wz)
    return twist


@pytest.mark.parametrize('vx,wz', [(.2, 0.), (0., .3), (.1, -.2)])
def test_single_lidar_forward_and_turn_do_not_wait_for_rear(vx, wz):
    node = _guard_node(_profile(**REAL))
    out = nan.NaraRosNode.guarded_command(node, _cmd(vx, wz))
    assert (out.linear.x, out.angular.z) != (0., 0.), node.safety_reason


@pytest.mark.parametrize('vx', [-.05, -.2])
def test_single_lidar_reverse_blocked_even_with_fresh_rear(vx):
    node = _guard_node(_profile(**REAL), rear_age=0.)
    out = nan.NaraRosNode.guarded_command(node, _cmd(vx))
    assert (out.linear.x, out.angular.z) == (0., 0.)
    assert node.safety_reason == nan.SINGLE_LIDAR_REVERSE_REASON


def test_single_lidar_stale_primary_scan_fails_closed():
    node = _guard_node(_profile(**REAL), front_age=1.)
    out = nan.NaraRosNode.guarded_command(node, _cmd(.2))
    assert (out.linear.x, out.angular.z) == (0., 0.)
    assert 'desatualizado' in node.safety_reason


def test_dual_lidar_sim_still_requires_rear_for_reverse():
    node = _guard_node(_profile())
    out = nan.NaraRosNode.guarded_command(node, _cmd(-.05))
    assert (out.linear.x, out.angular.z) == (0., 0.)
    assert 'desatualizado' in node.safety_reason


def test_single_lidar_execute_motion_rejects_reverse_without_publishing():
    profile = _profile(**REAL, NARA_ACTUATION_OWNER='safety_bridge')
    node = _guard_node(profile)
    node.motion_epoch = 1
    node.current_x = node.current_y = node.current_yaw = 0.
    node.publish_twist = Mock()
    ok, reason = nan.NaraRosNode.execute_motion(node, -.1, 0., 1., distance_m=.3)
    assert ok is False and reason == nan.SINGLE_LIDAR_REVERSE_REASON
    node.publish_twist.assert_not_called()


def _scan_tf(*, tx=0.59, ty=0.0, tz=0.265, qx=0.0, qy=0.0, qz=0.0, qw=1.0):
    return SimpleNamespace(
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=tx, y=ty, z=tz),
            rotation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
        )
    )


def _full_scan(ranges, *, frame_id='hokuyo_link', angle_min=-math.pi):
    msg = LaserScan()
    msg.header.frame_id = frame_id
    msg.angle_min = float(angle_min)
    msg.angle_increment = (2.0 * math.pi) / len(ranges)
    msg.range_min = 0.15
    msg.range_max = 12.0
    msg.ranges = list(ranges)
    return msg


def test_inverted_real_chair_lidar_keeps_left_right_unmirrored():
    # Upstream hokuyo_joint rpy="0 3.14 3.14" (~Rx(pi), q=(-1, 0, 0, 0)):
    # sensor +pi/2 points to robot RIGHT (-Y); sensor -pi/2 points to robot LEFT (+Y).
    n = 360
    ranges = [4.0] * n
    idx_sensor_pos_90 = int(round((math.pi / 2.0 - (-math.pi)) / (2.0 * math.pi / n)))
    idx_sensor_neg_90 = int(round((-math.pi / 2.0 - (-math.pi)) / (2.0 * math.pi / n)))
    idx_sensor_front = int(round((0.0 - (-math.pi)) / (2.0 * math.pi / n)))
    for d in range(-2, 3):
        ranges[(idx_sensor_pos_90 + d) % n] = 1.15  # physically on the chair's RIGHT (-Y)
        ranges[(idx_sensor_neg_90 + d) % n] = 2.65  # physically on the chair's LEFT (+Y)
        ranges[(idx_sensor_front + d) % n] = 1.85   # physically ahead (+X)
    msg = _full_scan(ranges)
    tf = _scan_tf(qx=-0.999999, qy=0.000796, qz=0.000796, qw=0.000001)  # exact rpy="0 3.14 3.14"
    node = SimpleNamespace(
        lock=threading.RLock(), robot_codename='alfa', runtime_profile=_profile(**REAL),
        mapping=SimpleNamespace(tf=SimpleNamespace(lookup_transform=Mock(return_value=tf))),
        obstacle_points={'front': [], 'rear': []}, safety_rays={},
        scan_times={'front': 0.0, 'rear': 0.0}, last_scan_time=0.0, raw_ranges=[],
        frontal_distance=999.0, left_distance=999.0, right_distance=999.0,
    )
    node.update_safety_scan = lambda m, side='front': nan.NaraRosNode.update_safety_scan(node, m, side)
    nan.NaraRosNode.scan_callback(node, msg)
    assert node.scan_times['front'] > 0.0
    assert node.frontal_distance == pytest.approx(1.85, abs=1e-2)
    assert node.right_distance == pytest.approx(1.15, abs=1e-2)
    assert node.left_distance == pytest.approx(2.65, abs=1e-2)
    import numpy as np
    pts = np.asarray(node.obstacle_points['front'], dtype=float)
    # Closest side cluster (1.15 m) must land at robot -Y (right), never mirrored to +Y.
    close_side = pts[(np.abs(pts[:, 0] - 0.59) < 0.25) & (np.abs(pts[:, 1]) < 1.5)]
    assert len(close_side) > 0 and np.all(close_side[:, 1] < -1.0)


def test_tilted_lidar_fails_closed_and_missing_tf_sector_falls_back_cleanly():
    # 45-degree pitch tilt -> |r_zz| = cos(45 deg) = 0.707 < 0.95 -> rejected fail-closed.
    tilted_tf = _scan_tf(qy=math.sin(math.pi / 8.0), qw=math.cos(math.pi / 8.0))
    msg = _full_scan([2.5] * 180)
    node = SimpleNamespace(
        lock=threading.RLock(), robot_codename='alfa', runtime_profile=_profile(**REAL),
        mapping=SimpleNamespace(tf=SimpleNamespace(lookup_transform=Mock(return_value=tilted_tf))),
        obstacle_points={'front': [], 'rear': []}, safety_rays={},
        scan_times={'front': 0.0, 'rear': 0.0}, last_scan_time=0.0, raw_ranges=[],
        frontal_distance=999.0, left_distance=999.0, right_distance=999.0,
    )
    assert nan.NaraRosNode.update_safety_scan(node, msg) is False
    assert node.scan_times['front'] == 0.0
    # TF-less node in unit tests / early startup falls back to raw scan angles without crashing.
    tfless = SimpleNamespace(
        lock=threading.RLock(), scan_times={'front': 1.0, 'rear': 0.0}, last_scan_time=0.0,
        raw_ranges=[], frontal_distance=999.0, left_distance=999.0, right_distance=999.0,
        update_safety_scan=lambda _m, _s='front': True,
    )
    nan.NaraRosNode.scan_callback(tfless, msg)
    assert tfless.frontal_distance == pytest.approx(2.5)


def test_single_lidar_box_filter_rear_nans_accepted_while_forward_occlusion_rejected():
    # Simulate LaserScanBoxFilter setting the ~112 deg rear chair/occupant cone
    # (~31% of 360 rays) + 4% random dropouts to NaN -> ~65% usable overall, >90% forward.
    n = 360
    angles = [-math.pi + i * (2.0 * math.pi / n) for i in range(n)]
    rear_filtered = [
        float('nan') if abs(a) > math.radians(124) or (i % 25 == 0 and abs(a) > 0.4) else 3.0
        for i, a in enumerate(angles)
    ]
    msg = _full_scan(rear_filtered)
    tf = _scan_tf(qx=-1.0, qw=0.0)  # upside-down RPLiDAR

    def make_scan_node(profile):
        return SimpleNamespace(
            lock=threading.RLock(), robot_codename='alfa', runtime_profile=profile,
            mapping=SimpleNamespace(tf=SimpleNamespace(lookup_transform=Mock(return_value=tf))),
            obstacle_points={'front': [], 'rear': []}, safety_rays={},
            scan_times={'front': 0.0, 'rear': 0.0},
        )

    real_node = make_scan_node(_profile(**REAL))
    assert nan.NaraRosNode.update_safety_scan(real_node, msg) is True
    assert real_node.scan_times['front'] > 0.0

    # Dual-LiDAR sim keeps the stricter 0.80 whole-scan requirement unchanged.
    sim_node = make_scan_node(_profile())
    assert nan.NaraRosNode.update_safety_scan(sim_node, msg) is False

    # Forward hemisphere occluded (< 70% usable in [-pi/2, +pi/2]) still fails closed
    # even when total usable rays exceed 50% (e.g. rear/sides valid, front blinded).
    front_blinded = [float('nan') if abs(a) < math.radians(65) else 3.0 for a in angles]
    blinded_node = make_scan_node(_profile(**REAL))
    assert nan.NaraRosNode.update_safety_scan(blinded_node, _full_scan(front_blinded)) is False


# ---------------------------------------------------------------------------
# BatteryState telemetry
# ---------------------------------------------------------------------------
def _battery_node():
    node = nan.NaraRosNode.__new__(nan.NaraRosNode)
    node._battery_lock = threading.Lock()
    node._battery_state = None
    return node


def _battery(voltage=float('nan'), percentage=float('nan'),
             status=BatteryState.POWER_SUPPLY_STATUS_DISCHARGING):
    msg = BatteryState()
    msg.voltage = float(voltage)
    msg.percentage = float(percentage)
    msg.power_supply_status = status
    return msg


def test_battery_without_messages_reports_no_data():
    assert _battery_node().battery_snapshot() == {
        'voltage': None, 'percentage': None, 'status': 'Sem dados', 'source': None, 'age_s': None}


@pytest.mark.parametrize('raw,expected', [
    (.84, 84.0), (62.5, 62.5), (1.0, 100.0), (1.0001, 100.0), (1.01, 100.0),
    (100.0, 100.0), (100.04, 100.0),
])
def test_battery_percentage_scaling(raw, expected):
    node = _battery_node()
    node.battery_callback(_battery(voltage=25.2, percentage=raw))
    snap = node.battery_snapshot()
    assert snap['percentage'] == pytest.approx(expected)
    assert snap['voltage'] == pytest.approx(25.2, abs=1e-3)
    assert snap['source'] == 'ros_battery_state'
    assert snap['age_s'] is not None and snap['age_s'] >= 0.


def test_battery_esp32_unpopulated_zero_pct_with_healthy_voltage_is_none():
    node = _battery_node()
    # Unpatched ESP32 zero-initializes percentage=0.0f on a full 25.2 V 24V pack.
    node.battery_callback(_battery(voltage=25.2, percentage=0.0))
    snap = node.battery_snapshot()
    assert snap['voltage'] == pytest.approx(25.2, abs=1e-3)
    assert snap['percentage'] is None
    assert snap['status'] == 'Sem dados'
    assert snap['source'] == 'ros_battery_state'
    # Genuine 0.0% on a depleted pack (< 21.0 V) or unknown voltage stays 0.0% Depletada.
    node.battery_callback(_battery(voltage=19.8, percentage=0.0))
    low = node.battery_snapshot()
    assert low['voltage'] == pytest.approx(19.8, abs=1e-3)
    assert low['percentage'] == pytest.approx(0.0)
    assert low['status'] == 'Depletada'
    node.battery_callback(_battery(voltage=float('nan'), percentage=0.0))
    no_v = node.battery_snapshot()
    assert no_v['voltage'] is None and no_v['percentage'] == pytest.approx(0.0)
    assert no_v['status'] == 'Depletada'


@pytest.mark.parametrize('raw', [float('nan'), float('inf'), -float('inf'), -1.0, 100.06, 100.5])
def test_battery_invalid_percentage_is_none_never_zero(raw):
    node = _battery_node()
    node.battery_callback(_battery(voltage=24.0, percentage=raw))
    snap = node.battery_snapshot()
    assert snap['percentage'] is None
    assert snap['status'] == 'Sem dados'
    assert snap['voltage'] == pytest.approx(24.0)


@pytest.mark.parametrize('voltage', [float('nan'), float('inf'), 0.0, -3.0])
def test_battery_invalid_voltage_is_none(voltage):
    node = _battery_node()
    node.battery_callback(_battery(voltage=voltage, percentage=.5))
    snap = node.battery_snapshot()
    assert snap['voltage'] is None and snap['percentage'] == pytest.approx(50.0)


def test_battery_power_supply_status_mapping():
    node = _battery_node()
    node.battery_callback(_battery(percentage=.10, status=BatteryState.POWER_SUPPLY_STATUS_CHARGING))
    assert node.battery_snapshot()['status'] == 'Carregando'
    node.battery_callback(_battery(percentage=float('nan'), status=BatteryState.POWER_SUPPLY_STATUS_CHARGING))
    snap = node.battery_snapshot()
    assert snap['status'] == 'Carregando' and snap['percentage'] is None
    node.battery_callback(_battery(percentage=.20, status=BatteryState.POWER_SUPPLY_STATUS_FULL))
    assert node.battery_snapshot()['status'] == 'Carregada'


@pytest.mark.parametrize('pct,voltage,label', [
    (.95, 25.2, 'Carregada'), (.70, 24.8, 'Carregada'), (.69, 24.4, 'Boa'), (.30, 23.2, 'Boa'),
    (.29, 22.8, 'Fraca'), (.15, 21.6, 'Fraca'), (.14, 21.2, 'Depletada'), (0., 19.8, 'Depletada'),
])
def test_battery_threshold_labels(pct, voltage, label):
    node = _battery_node()
    node.battery_callback(_battery(voltage=voltage, percentage=pct))
    assert node.battery_snapshot()['status'] == label


def test_battery_stale_reading_expires_to_no_data():
    node = _battery_node()
    node.battery_callback(_battery(voltage=24.5, percentage=.8))
    node._battery_state['received'] -= 20.0
    snap = node.battery_snapshot()
    assert snap['voltage'] is None and snap['percentage'] is None
    assert snap['status'] == 'Sem dados' and snap['source'] is None
    assert snap['age_s'] >= 20.0
    assert node.battery_snapshot(max_age_s=60.0)['percentage'] == pytest.approx(80.0)


def test_battery_status_labels_are_frontend_canonical():
    canonical = {'Carregando', 'Carregada', 'Boa', 'Fraca', 'Depletada', 'Sem dados'}
    messages = (ROOT / 'frontend/src/i18n/messages.ts').read_text(encoding='utf-8')
    for label in canonical:
        assert f"'{label}'" in messages or f'"{label}"' in messages, label


# ---------------------------------------------------------------------------
# nara_rgbd_mapping: optional rtabmap_msgs, ZED topics/QoS, real frames
# ---------------------------------------------------------------------------
def _load_mapping_without_rtabmap():
    saved = {k: sys.modules.get(k) for k in ('rtabmap_msgs', 'rtabmap_msgs.msg')}
    sys.modules['rtabmap_msgs'] = None
    sys.modules.pop('rtabmap_msgs.msg', None)
    try:
        spec = importlib.util.spec_from_file_location('nara_rgbd_mapping_no_rtabmap',
                                                      SCRIPTS / 'nara_rgbd_mapping.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def _build_mapping(module, node, tmp_path):
    store = SimpleNamespace(session_dir=tmp_path / 'session', manifest={'map_id': 'm1'},
                            load=lambda: None, root=tmp_path, world_hash='0123456789abcdef')
    import nara_object_detector
    import nara_detection_preview
    import nara_closed_doors
    with patch.object(module, 'MapStore', return_value=store), \
            patch.object(module, 'SurfaceMesh'), patch.object(module, 'VisitMemory'), \
            patch.object(module, 'DoorVisionDetector', return_value=SimpleNamespace(error=None, profile='t')), \
            patch.object(module, 'Buffer'), patch.object(module, 'TransformListener'), \
            patch.object(module, 'message_filters') as filters, \
            patch.object(nara_object_detector, 'YoloXDetector'), \
            patch.object(nara_detection_preview, 'ObjectPreviewDetector'), \
            patch.object(nara_closed_doors, 'ClosedDoorObservations'):
        service = module.MappingService(node)
    return service, filters


def _mapping_node(profile=None):
    node = MagicMock()
    node.robot_codename = 'alfa'
    if profile is None:
        del node.runtime_profile
    else:
        node.runtime_profile = profile
    return node


def _shutdown(service):
    for name in ('worker', 'geometry_worker', 'summary_worker', 'door_worker'):
        getattr(service, name).shutdown(wait=False)


def test_rgbd_mapping_runs_without_rtabmap_msgs_on_real_chair(tmp_path):
    module = _load_mapping_without_rtabmap()
    assert module._HAS_RTABMAP_MSGS is False and module.Info is None and module.MapGraph is None
    node = _mapping_node(_profile(**REAL))
    service, filters = _build_mapping(module, node, tmp_path)
    try:
        assert service.info_sub is None and service.graph_sub is None
        assert service.rtabmap_available is False
        sub_calls = node.create_subscription.call_args_list
        assert all(call.args[0] is not None for call in sub_calls)
        topics = [call.args[1] for call in sub_calls]
        assert not any(t.endswith('/info') or t.endswith('/mapGraph') for t in topics)
        assert '/map' in topics
        assert service.fixed_frame == 'map' and service.base_frame == 'robot_footprint'
        assert service.odom_frame == 'odom'
        assert service._base_frame_id() == 'robot_footprint' and service._map_topic() == '/map'
        rgbd = [(c.args[2], c.kwargs['qos_profile']) for c in filters.Subscriber.call_args_list]
        assert [t for t, _ in rgbd] == ['/zed/zed_node/rgb/image_rect_color',
                                         '/zed/zed_node/depth/depth_registered',
                                         '/zed/zed_node/rgb/camera_info']
        assert all(qos is qos_profile_sensor_data for _, qos in rgbd)
        node.create_client.reset_mock()
        service.save = Mock(return_value={'status': 'saved'})
        result = service.save_bundle()
        assert result['slam_backup'] == 'unavailable'
        node.create_client.assert_not_called()
    finally:
        _shutdown(service)


def test_rgbd_mapping_real_chair_skips_rtabmap_even_when_msgs_installed_and_blocks_shadow_pub(tmp_path, clean_env):
    import nara_rgbd_mapping
    assert nara_rgbd_mapping._HAS_RTABMAP_MSGS is True
    node = _mapping_node(_profile(**REAL, NARA_SHADOW_MODE='1'))
    service, _ = _build_mapping(nara_rgbd_mapping, node, tmp_path)
    try:
        assert service.use_rtabmap is False
        assert service.info_sub is None and service.graph_sub is None and service.cloud_sub is None
        topics = [call.args[1] for call in node.create_subscription.call_args_list]
        assert topics == ['/map']
        assert service.room_events_pub is None
        node.create_publisher.assert_not_called()
        # Even if a publisher mock were attached, shadow mode emits zero /room_transitions.
        injected_pub = Mock()
        service.room_events_pub = injected_pub
        memory = SimpleNamespace(
            drain_room_events=lambda: [{'from_region_id': 'r1', 'to_region_id': 'r2'}],
            summary_input=lambda _r: None,
        )
        service._emit_room_transitions(memory, service.generation)
        injected_pub.publish.assert_not_called()
        # save_bundle returns unavailable immediately without /rtabmap/backup client.
        node.create_client.reset_mock()
        service.save = Mock(return_value={'status': 'saved'})
        res = service.save_bundle()
        assert res['slam_backup'] == 'unavailable'
        node.create_client.assert_not_called()
    finally:
        _shutdown(service)


def test_rgbd_mapping_real_chair_opt_in_rtabmap_env(tmp_path, clean_env):
    import nara_rgbd_mapping
    clean_env.setenv('NARA_USE_RTABMAP', '1')
    node = _mapping_node(_profile(**REAL))
    service, _ = _build_mapping(nara_rgbd_mapping, node, tmp_path)
    try:
        assert service.use_rtabmap is True
        topics = [call.args[1] for call in node.create_subscription.call_args_list]
        assert '/noblenara/alfa/info' in topics and '/noblenara/alfa/mapGraph' in topics
    finally:
        _shutdown(service)


def test_rgbd_mapping_sim_legacy_node_keeps_rtabmap_and_reliable_qos(tmp_path, clean_env):
    import nara_rgbd_mapping
    assert nara_rgbd_mapping._HAS_RTABMAP_MSGS is True
    node = _mapping_node(None)
    service, filters = _build_mapping(nara_rgbd_mapping, node, tmp_path)
    try:
        topics = [call.args[1] for call in node.create_subscription.call_args_list]
        assert '/noblenara/alfa/info' in topics and '/noblenara/alfa/mapGraph' in topics
        assert '/noblenara/alfa/map' in topics
        assert service.fixed_frame == 'noblenara/alfa/map'
        assert service._base_frame_id() == 'noblenara/alfa/robot_footprint'
        rgbd = [(c.args[2], c.kwargs['qos_profile']) for c in filters.Subscriber.call_args_list]
        assert [t for t, _ in rgbd] == ['/noblenara/alfa/camera_link/image',
                                         '/noblenara/alfa/camera_link/depth_image',
                                         '/noblenara/alfa/camera_link/camera_info']
        assert all(isinstance(qos, QoSProfile) and qos is not qos_profile_sensor_data for _, qos in rgbd)
    finally:
        _shutdown(service)


# ---------------------------------------------------------------------------
# nara_navigation: shadow block, real topics/frames, graceful plugin fallback
# ---------------------------------------------------------------------------
def _nav_node(profile):
    node = MagicMock()
    node.robot_codename = 'alfa'
    node.runtime_profile = profile
    return node


def _built_nav(profile):
    node = _nav_node(profile)
    with patch('nara_navigation.ActionClient') as client:
        nav = NavigationService(node)
    return nav, node, client


def test_navigation_real_chair_uses_global_nav2_and_plain_frames():
    nav, node, client = _built_nav(_profile(**REAL))
    assert nav.action_name == '/navigate_to_pose'
    action_names = [call.args[2] for call in client.call_args_list]
    assert '/navigate_to_pose' in action_names and '/navigate_through_poses' in action_names
    assert nav.frame == 'map' and nav.odom_frame == 'odom' and nav.base_frame == 'robot_footprint'
    assert nav.local_costmap_frame == 'odom'
    topics = [call.args[1] for call in node.create_subscription.call_args_list]
    assert '/map' in topics and '/plan' in topics
    assert node.create_client.call_args.args[1] == '/bt_navigator/get_state'
    assert nav.controller_server_default == '/controller_server'
    assert nav.is_real_chair is True and nav.shadow_mode is False


def test_navigation_sim_profile_matches_legacy_namespace():
    nav, node, client = _built_nav(_profile())
    assert nav.action_name == '/noblenara/alfa/navigate_to_pose'
    assert nav.frame == 'noblenara/alfa/map' and nav._base_frame() == 'noblenara/alfa/robot_footprint'
    topics = [call.args[1] for call in node.create_subscription.call_args_list]
    assert '/noblenara/alfa/map' in topics and '/noblenara/alfa/plan' in topics
    assert nav._follow_path_plugin_ids(True) == ('HandleApproach', 'handle_goal_checker', 'handle_progress_checker')


def test_navigation_shadow_mode_never_dispatches_or_cancels_over_dds():
    nav, node, _ = _built_nav(_profile(**REAL, NARA_SHADOW_MODE='1'))
    nav.client = Mock()
    nav.route_client = Mock()
    nav.follow_client = Mock()
    nav.planner = Mock()
    ok, detail = nav.send(1., 2., 0., expected_epoch=0)
    assert ok is False and detail == nara_navigation.SHADOW_BLOCKED_DETAIL
    assert nav.status == 'shadow_blocked'
    assert nav.events[-1]['event'] == 'EVENT_NAVIGATION_SHADOW_BLOCKED'
    ok, _ = nav.send_nav2_route([(0., 0., 0.), (1., 1., 0.)], expected_epoch=0)
    assert ok is False
    ok, _ = nav.send_handle_approach((0., 0., 0.), (.5, 0., 0.), expected_epoch=0)
    assert ok is False
    ok, _ = nav.ensure_door_precision(expected_epoch=0)
    assert ok is False
    nav._door_precision_restore = ('/controller_server', ['a'], [Mock()], 0)
    node.create_client.reset_mock()
    ok, detail = nav.restore_door_precision()
    assert ok is False and detail == nara_navigation.SHADOW_BLOCKED_DETAIL
    node.create_client.assert_not_called()
    cost, detail = nav.path_cost(1., 2., 0., expected_epoch=0)
    assert cost is None and detail == nara_navigation.SHADOW_BLOCKED_DETAIL
    nav.cancel(reason='teste')
    fake_handle = Mock()
    nav._request_cancel(fake_handle, nav.token)
    for client in (nav.client, nav.route_client, nav.follow_client, nav.planner):
        client.send_goal_async.assert_not_called()
        client.server_is_ready.assert_not_called()
    fake_handle.cancel_goal_async.assert_not_called()
    assert nav.status == 'shadow_blocked' and not nav.active


def _sendable(nav):
    from concurrent.futures import Future
    import numpy as np
    import rclpy.time
    now = rclpy.time.Time.from_msg(rclpy.time.Time(seconds=20).to_msg())  # same clock type as TF stamps
    tf = SimpleNamespace(header=SimpleNamespace(stamp=now.to_msg()))
    nav.node.lock = threading.RLock()
    nav.node.motion_epoch = 3
    nav.node.stop_requested = False
    nav.node.reset_in_progress = False
    nav.node.map_backup_in_progress = False
    nav.node.last_scan_time = time.monotonic()
    nav.node.get_clock = lambda: SimpleNamespace(now=lambda: now)
    nav.node.mapping.tf.lookup_transform.return_value = tf
    nav.navigator_active = True
    nav.client = Mock()
    nav.client.server_is_ready.return_value = True
    nav.acceptance = Future()
    nav.client.send_goal_async.return_value = nav.acceptance
    nav.grid = np.zeros((100, 100), np.int8)
    nav.meta = {'origin': [-5., -5.], 'resolution': .1}
    return nav


def test_navigation_real_chair_base_nav2_send_and_cancel_still_work():
    nav, _, _ = _built_nav(_profile(**REAL))
    _sendable(nav)
    ok, reason = nav.send_nav2_goal(1., .5, 0., expected_epoch=3, behavior_tree='/host/only/door_crossing.xml')
    assert ok, reason
    goal = nav.client.send_goal_async.call_args.args[0]
    assert goal.behavior_tree == ''  # sim-only BT (HandleExact/door checkers) not forced on real Nav2
    assert goal.pose.header.frame_id == 'map'
    lookup_args = nav.node.mapping.tf.lookup_transform.call_args.args
    assert lookup_args[:2] == ('map', 'robot_footprint')
    handle = SimpleNamespace(accepted=True, get_result_async=Mock(return_value=Mock()),
                             cancel_goal_async=Mock(return_value=Mock()))
    nav.acceptance.set_result(handle)
    assert nav.status == 'navigating'
    nav.cancel(reason='parada')
    handle.cancel_goal_async.assert_called_once()
    assert nav.status == 'canceling'


def test_navigation_real_chair_degrades_handle_plugins_to_defaults():
    nav, _, _ = _built_nav(_profile(**REAL))
    assert nav._follow_path_plugin_ids(True) == ('', '', '')
    assert nav._follow_path_plugin_ids(False) == ('', '', '')
    assert nav._behavior_tree_for_goal('/x/handle_alignment.xml') == ''
    with patch.dict(os.environ, {'NARA_REAL_CHAIR_FORWARD_BT': '1'}):
        assert nav._behavior_tree_for_goal('/x/handle_alignment.xml') == '/x/handle_alignment.xml'
    sim, _, _ = _built_nav(_profile())
    assert sim._behavior_tree_for_goal('/x/handle_alignment.xml') == '/x/handle_alignment.xml'


def test_navigation_real_chair_path_query_never_requests_handle_exact():
    import rclpy.time
    nav, _, _ = _built_nav(_profile(**REAL))
    nav.node.get_clock = lambda: SimpleNamespace(now=lambda: rclpy.time.Time(seconds=20))
    nav.node.stop_requested = False
    nav.node.motion_epoch = 1
    nav.node.reset_in_progress = False
    nav.planner = Mock()
    nav.planner.server_is_ready.return_value = True
    nav.planner.send_goal_async.side_effect = RuntimeError('stop after goal capture')
    nav.path_cost(1., 1., 0., expected_epoch=1, start_pose=(0., 0., 0.))
    assert nav.planner.send_goal_async.call_args.args[0].planner_id != 'HandleExact'


# ---------------------------------------------------------------------------
# nara_simulation.SimulationReset fail-closed on hardware / shadow
# ---------------------------------------------------------------------------
def _reset_service(profile=None, use_sim_time=None):
    node = SimpleNamespace(lock=threading.RLock(), robot_codename='alfa', reset_in_progress=False,
                           map_backup_in_progress=False, stop_robot=Mock(),
                           navigation=SimpleNamespace(active=False, clear_session=Mock()),
                           mapping=SimpleNamespace(begin_reset=Mock(), end_reset=Mock()))
    if profile is not None:
        node.runtime_profile = profile
    if use_sim_time is not None:
        node.get_parameter = lambda name: SimpleNamespace(value=use_sim_time)
    explorer = SimpleNamespace(cancel_event=threading.Event(), thread=None, clear_session=Mock())
    return nara_simulation.SimulationReset(node, explorer)


@pytest.mark.parametrize('kwargs,expected', [
    ({'profile': _profile(**REAL)}, nara_simulation.SIM_RESET_HARDWARE_BLOCKED),
    ({'profile': _profile(NARA_USE_SIM_TIME='0')}, nara_simulation.SIM_RESET_HARDWARE_BLOCKED),
    ({'profile': _profile(NARA_SHADOW_MODE='1')}, nara_simulation.SIM_RESET_SHADOW_BLOCKED),
    ({'profile': _profile(**REAL, NARA_SHADOW_MODE='1')}, nara_simulation.SIM_RESET_SHADOW_BLOCKED),
    ({'use_sim_time': False}, nara_simulation.SIM_RESET_HARDWARE_BLOCKED),
])
def test_simulation_reset_fails_closed_without_spawning_gz(kwargs, expected, clean_env):
    service = _reset_service(**kwargs)
    with patch('nara_simulation.subprocess.run') as run, patch('nara_simulation.threading.Thread') as thread:
        ok, detail = service.start()
        assert ok is False and detail == expected
        service._run()
        for call in (lambda: service._gazebo('set_pose', 'x', 'gz.msgs.Pose'),
                     lambda: service._gazebo_topic('/a/b', 'data: 0', 'gz.msgs.Double'),
                     service._verify_gazebo_origin):
            with pytest.raises(RuntimeError, match=re.escape(expected)):
                call()
    run.assert_not_called()
    thread.assert_not_called()
    service.node.stop_robot.assert_not_called()
    service.node.mapping.begin_reset.assert_not_called()
    assert service.node.reset_in_progress is False
    snap = service.snapshot()
    assert snap['status'] == 'blocked' and snap['detail'] == expected and snap['active'] is False


@pytest.mark.parametrize('env,expected', [
    ({'NARA_ROBOT_PROFILE': 'real_chair'}, nara_simulation.SIM_RESET_HARDWARE_BLOCKED),
    ({'NARA_USE_SIM_TIME': '0'}, nara_simulation.SIM_RESET_HARDWARE_BLOCKED),
    ({'NARA_SHADOW_MODE': '1'}, nara_simulation.SIM_RESET_SHADOW_BLOCKED),
    ({'NARA_ROBOT_PROFILE': 'bogus'}, nara_simulation.SIM_RESET_INVALID_PROFILE),
])
def test_simulation_reset_profileless_node_reads_env_fail_closed(env, expected, clean_env):
    for key, value in env.items():
        clean_env.setenv(key, value)
    service = _reset_service()
    with patch('nara_simulation.subprocess.run') as run:
        assert service.start() == (False, expected)
    run.assert_not_called()


def test_simulation_reset_sim_profile_is_still_allowed(clean_env):
    service = _reset_service(profile=_profile(), use_sim_time=True)
    assert service.hardware_block_reason() is None
    with patch('nara_simulation.threading.Thread') as thread:
        ok, _ = service.start()
    assert ok is True
    thread.return_value.start.assert_called_once()
    service.node.stop_robot.assert_called_once()


# ---------------------------------------------------------------------------
# nara_exploration & nara_recovery on real_chair (base_nav2 + single_lidar_360) & shadow
# ---------------------------------------------------------------------------
def test_exploration_and_recovery_real_chair_and_shadow_mode(clean_env):
    import numpy as np
    from geometry_msgs.msg import TransformStamped
    import nara_exploration
    from nara_exploration import ExplorationService
    from nara_recovery import RecoveryService

    now = time.monotonic()
    now_ns = 20_000_000_000
    tf = TransformStamped()
    tf.header.stamp.sec = 19
    tf.header.stamp.nanosec = 900_000_000
    tf.transform.translation.x = 1.25
    tf.transform.translation.y = -0.4
    tf.transform.rotation.w = 1.0

    # 1. Shadow mode refuses ExplorationService.start() before touching Nav2 or spawning threads.
    shadow_node = SimpleNamespace(
        lock=threading.RLock(), robot_codename='alfa', motion_epoch=2, stop_requested=False,
        runtime_profile=_profile(**REAL, NARA_SHADOW_MODE='1'),
        scan_times={'front': now, 'rear': 0.0},
        navigation=SimpleNamespace(active=False, snapshot=Mock()),
        publish_twist=Mock(), stop_robot=Mock(),
    )
    shadow_exp = ExplorationService(shadow_node, lambda: 'model')
    ok, detail = shadow_exp.start(expected_epoch=2)
    assert ok is False and detail == nara_exploration.EXPLORATION_SHADOW_BLOCKED
    assert shadow_exp.snapshot()['status'] == 'shadow_blocked'
    shadow_node.navigation.snapshot.assert_not_called()

    # 2. Real chair (base_nav2 + single_lidar_360): rear scan is 0.0, safety_bridge_time is 0.0,
    # bridge_ack_enabled is False, and base_frame is 'robot_footprint'.
    lookup = Mock(return_value=tf)
    real_node = SimpleNamespace(
        lock=threading.RLock(), robot_codename='alfa', motion_epoch=4, stop_requested=False,
        runtime_profile=_profile(**REAL),
        scan_times={'front': now, 'rear': 0.0},
        safety_bridge_time=0.0, safety_bridge_status='external_base_nav2',
        bridge_ack_enabled=False, bridge_ack_epoch=-1, bridge_ack_time=0.0,
        navigation=SimpleNamespace(
            lock=threading.RLock(), active=False, frame='map',
            _base_frame=lambda: 'robot_footprint',
            grid=np.zeros((20, 20), dtype=np.int16),
            meta={'origin': [-2.0, -2.0], 'resolution': 0.2},
            snapshot=lambda: {'active': False, 'status': 'idle', 'server_ready': True,
                              'grid': {'w': 20}, 'map_to_odom': {'x': 0.0}},
            cancel=Mock(),
        ),
        mapping=SimpleNamespace(
            tf=SimpleNamespace(lookup_transform=lookup),
            memory=SimpleNamespace(investigation_mask=lambda *a: (None, None)),
        ),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now_ns)),
        publish_twist=Mock(), stop_robot=Mock(),
    )
    exp = ExplorationService(real_node, lambda: 'model')
    # _pose() queries ('map', 'robot_footprint'), never 'noblenara/alfa/robot_footprint'.
    pose = exp._pose()
    assert pose[:2] == pytest.approx((1.25, -0.4))
    assert lookup.call_args.args[:2] == ('map', 'robot_footprint')
    # _backoff() returns False immediately on single_lidar_360 / base_nav2 without publishing Twist.
    assert exp._backoff(4, threading.Event()) is False
    real_node.publish_twist.assert_not_called()

    # start() succeeds without rear scan or SafetyBridge ack, and _run() dispatches cleanly.
    dispatched = []
    exp.graph = SimpleNamespace(
        invoke=lambda s: (dispatched.append(s['pose']),
                          {'goal': {'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'kind': 'frontier', 'path_estimate_m': 1.0},
                           'accepted': True, 'reason': 'ok'})[1]
    )
    ticks = [0]

    class OneTickEvent:
        def wait(self, _s):
            ticks[0] += 1
            real_node.scan_times['front'] = time.monotonic()
            return ticks[0] > 1

        def is_set(self):
            return ticks[0] > 1

    with patch('nara_exploration.threading.Thread') as thread_cls:
        ok, _ = exp.start(expected_epoch=4)
    assert ok is True
    thread_cls.return_value.start.assert_called_once()
    exp._run(4, OneTickEvent())
    assert len(dispatched) == 1
    assert exp.snapshot()['goals_sent'] == 1

    # 3. RecoveryService returns [] / False immediately when may_publish_cmd_vel is False.
    rec = RecoveryService(real_node, lambda: 'model')
    assert rec.candidates() == []
    assert rec.run(4, threading.Event()) is False
    assert rec.last['status'] == 'disabled_external_actuation'
    real_node.publish_twist.assert_not_called()

