"""Real-wheelchair deployment profile, single-LiDAR safety mode and Jetson launch assets."""
from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'nara-sim/src/smartwheelchair/scripts'
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.robot_profile import RobotRuntimeProfile  # noqa: E402
from core.safety_bridge import SafetyNavigationBridge, transform_xy  # noqa: E402

RUN_JETSON = ROOT / 'run_jetson.sh'
BUILD_ARM64 = ROOT / 'native/nara_fast_core/build_arm64.sh'
DOCKERFILE_JETSON = ROOT / 'nara-sim/docker/Dockerfile.jetson-arm64'
PROFILE_SRC = ROOT / 'core/robot_profile.py'


# ---------------------------------------------------------------------------
# RobotRuntimeProfile
# ---------------------------------------------------------------------------

def test_sim_profile_defaults_match_simulation_namespace():
    p = RobotRuntimeProfile.from_env('alfa', env={})
    assert p.mode == 'sim'
    assert p.robot_codename == 'alfa'
    assert p.shadow_mode is False
    assert p.confirm_motion is False
    assert p.use_sim_time is True
    assert p.ros_domain_id == 0
    assert p.single_lidar_360 is False
    assert p.actuation_owner == 'safety_bridge'
    assert p.rgbd_reliable is True
    assert p.push_to_talk_default is False
    ns = '/noblenara/alfa'
    assert p.cmd_vel_raw_topic == f'{ns}/cmd_vel/raw'
    assert p.odom_topic == f'{ns}/odom'
    assert p.scan_topic == f'{ns}/scan'
    assert p.scan_rear_topic == f'{ns}/scan_rear'
    assert p.camera_rgb_topic == f'{ns}/camera_link/image'
    assert p.camera_depth_topic == f'{ns}/camera_link/depth_image'
    assert p.camera_info_topic == f'{ns}/camera_link/camera_info'
    assert p.battery_topic == f'{ns}/battery_status'
    assert p.map_topic == f'{ns}/map'
    assert p.nav2_action == f'{ns}/navigate_to_pose'
    assert (p.map_frame, p.odom_frame, p.base_frame) == (
        'noblenara/alfa/map', 'noblenara/alfa/odom', 'noblenara/alfa/robot_footprint')
    assert p.user_cam_topic is None
    assert p.odom_fallback_topic is None and p.scan_fallback_topic is None
    assert p.may_publish_cmd_vel is True


def test_sim_profile_follows_codename():
    p = RobotRuntimeProfile.from_env('beta', env={'NARA_ROBOT_PROFILE': 'sim'})
    assert p.cmd_vel_raw_topic == '/noblenara/beta/cmd_vel/raw'
    assert p.base_frame == 'noblenara/beta/robot_footprint'


def test_real_chair_profile_defaults_match_gipar_noblenara_stack():
    p = RobotRuntimeProfile.from_env('alfa', env={'NARA_ROBOT_PROFILE': 'real_chair'})
    assert p.mode == 'real_chair' and p.is_real_chair
    assert p.shadow_mode is False
    assert p.confirm_motion is True
    assert p.use_sim_time is False
    assert p.ros_domain_id == 77
    assert p.single_lidar_360 is True
    assert p.actuation_owner == 'base_nav2'
    assert p.rgbd_reliable is False
    assert p.push_to_talk_default is True
    assert p.cmd_vel_raw_topic == '/noblenara/cmd_vel'
    assert p.odom_topic == '/odometry/filtered'
    assert p.odom_fallback_topic == '/noblenara/odom'
    assert p.scan_topic == '/noblenara/scan_filtered'
    assert p.scan_fallback_topic == '/noblenara/scan'
    assert p.scan_rear_topic is None
    assert p.battery_topic == '/noblenara/battery_status'
    assert p.camera_rgb_topic == '/zed/zed_node/rgb/image_rect_color'
    assert p.camera_depth_topic == '/zed/zed_node/depth/depth_registered'
    assert p.camera_info_topic == '/zed/zed_node/rgb/camera_info'
    assert p.user_cam_topic == '/noblenara/camera_usuario/compressed'
    assert p.map_topic == '/map'
    assert p.nav2_action == '/navigate_to_pose'
    assert (p.map_frame, p.odom_frame, p.base_frame) == ('map', 'odom', 'robot_footprint')
    # base_nav2 owns actuation: the HMI must never write /noblenara/cmd_vel.
    assert p.may_publish_cmd_vel is False


def test_real_chair_env_overrides_and_shadow_mode():
    env = {
        'NARA_ROBOT_PROFILE': 'real_chair',
        'NARA_SHADOW_MODE': '1',
        'NARA_CONFIRM_MOTION': '0',
        'NARA_USE_SIM_TIME': 'true',
        'ROS_DOMAIN_ID': '42',
        'NARA_SINGLE_LIDAR_360': 'no',
        'NARA_ACTUATION_OWNER': 'safety_bridge',
        'NARA_RGBD_RELIABLE': '1',
        'NARA_ODOM_TOPIC': '/noblenara/odom',
        'NARA_SCAN_TOPIC': '/noblenara/scan',
        'NARA_USER_CAM_TOPIC': 'none',
        'NARA_MAP_FRAME': 'world_map',
    }
    p = RobotRuntimeProfile.from_env('alfa', env=env)
    assert p.shadow_mode is True
    assert p.confirm_motion is False
    assert p.use_sim_time is True
    assert p.ros_domain_id == 42
    assert p.single_lidar_360 is False
    assert p.actuation_owner == 'safety_bridge'
    assert p.rgbd_reliable is True
    assert p.odom_topic == '/noblenara/odom'
    assert p.scan_topic == '/noblenara/scan'
    assert p.user_cam_topic is None
    assert p.map_frame == 'world_map'
    # Shadow mode always forbids velocity writes, even as safety_bridge owner.
    assert p.may_publish_cmd_vel is False
    assert RobotRuntimeProfile.from_env('alfa', env={**env, 'NARA_SHADOW_MODE': '0'}).may_publish_cmd_vel is True


def test_sim_env_overrides_single_lidar_and_domain():
    p = RobotRuntimeProfile.from_env('alfa', env={'NARA_SINGLE_LIDAR_360': '1', 'ROS_DOMAIN_ID': '5'})
    assert p.mode == 'sim' and p.single_lidar_360 is True and p.ros_domain_id == 5


def test_from_env_reads_process_environment(monkeypatch):
    for key in list(os.environ):
        if key.startswith('NARA_') or key == 'ROS_DOMAIN_ID':
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('NARA_ROBOT_PROFILE', 'real_chair')
    monkeypatch.setenv('NARA_SHADOW_MODE', '1')
    p = RobotRuntimeProfile.from_env()
    assert p.mode == 'real_chair' and p.shadow_mode is True and p.robot_codename == 'alfa'


@pytest.mark.parametrize('env', [
    {'NARA_ROBOT_PROFILE': 'real'},
    {'NARA_ROBOT_PROFILE': 'REAL-CHAIR'},
    {'NARA_ROBOT_PROFILE': 'gazebo'},
    {'NARA_SHADOW_MODE': 'maybe'},
    {'NARA_CONFIRM_MOTION': '2'},
    {'NARA_ACTUATION_OWNER': 'agent'},
    {'ROS_DOMAIN_ID': '-1'},
    {'ROS_DOMAIN_ID': '233'},
    {'ROS_DOMAIN_ID': 'seventy'},
    {'NARA_ODOM_TOPIC': 'odometry/filtered'},
    {'NARA_ODOM_TOPIC': 'none'},
    {'NARA_CMD_VEL_RAW_TOPIC': '/bad topic'},
    {'NARA_BASE_FRAME': '/robot_footprint'},
])
def test_invalid_settings_fail_closed_with_value_error(env):
    with pytest.raises(ValueError):
        RobotRuntimeProfile.from_env('alfa', env=env)


@pytest.mark.parametrize('codename', ['', '1alfa', 'alfa/beta', 'al fa', None])
def test_invalid_codename_raises(codename):
    with pytest.raises(ValueError):
        RobotRuntimeProfile.from_env(codename, env={})


def test_profile_is_frozen():
    p = RobotRuntimeProfile.from_env('alfa', env={})
    with pytest.raises(Exception):
        p.mode = 'real_chair'  # type: ignore[misc]


def test_to_public_dict_is_json_serializable_summary():
    p = RobotRuntimeProfile.from_env('alfa', env={'NARA_ROBOT_PROFILE': 'real_chair', 'NARA_SHADOW_MODE': '1'})
    public = p.to_public_dict()
    assert set(public) == {
        'mode', 'shadow_mode', 'confirm_motion', 'use_sim_time', 'ros_domain_id',
        'single_lidar_360', 'actuation_owner', 'push_to_talk_default',
    }
    assert json.loads(json.dumps(public)) == {
        'mode': 'real_chair',
        'shadow_mode': True,
        'confirm_motion': True,
        'use_sim_time': False,
        'ros_domain_id': 77,
        'single_lidar_360': True,
        'actuation_owner': 'base_nav2',
        'push_to_talk_default': True,
    }
    json.dumps(p.to_dict())
    assert p.topics()['scan_topic'] == '/noblenara/scan_filtered'


def test_robot_profile_is_pure_stdlib():
    tree = ast.parse(PROFILE_SRC.read_text(encoding='utf-8'))
    allowed = {'__future__', 'os', 're', 'dataclasses', 'typing'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split('.')[0] in allowed, alias.name
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or '').split('.')[0] in allowed, node.module


# ---------------------------------------------------------------------------
# SafetyNavigationBridge single 360° LiDAR mode
# ---------------------------------------------------------------------------

def _bridge(clock, ros_ns, *, single_lidar, vx=0.0, wz=0.0, rear_fresh=False, front_age_s=0.0):
    t0 = clock[0]
    ns0 = ros_ns[0]
    front_t = t0 - front_age_s
    front_ns = ns0 - int(front_age_s * 1e9)
    stamps = {'odom': ns0, 'scan_front': front_ns}
    if rear_fresh:
        stamps['scan_rear'] = ns0
    cmd = Twist()
    cmd.linear.x = vx
    cmd.angular.z = wz
    node = SimpleNamespace(
        lock=threading.RLock(),
        _final_pub_lock=threading.Lock(),
        ns='/noblenara/alfa',
        estop=False,
        latch_reason='estop',
        lease=t0,
        safe_time=t0,
        raw_time=t0,
        raw_zero=False,
        motion_requested_since=t0,
        epoch=5,
        revoked_epoch=4,
        command=cmd,
        watchdog_paused=False,
        watchdog_since=None,
        healthy_since=None,
        scans={'front': front_t, 'rear': t0 if rear_fresh else 0.0},
        points={'front': [], 'rear': []},
        odom_required=True,
        odom_tf_required=False,
        odom_time=t0,
        odom_frame='odom',
        base='base',
        ros_clock_ns=lambda: ros_ns[0],
        source_stamps=stamps,
        max_sensor_age_s=0.5,
        max_odom_age_s=0.5,
        lease_hard_latch_s=1.5,
        arm_interlock=None,
        assisted_traction=None,
        last_veto=None,
        final=Mock(),
        status=Mock(),
        ack=Mock(),
    )
    if single_lidar is not None:
        node.single_lidar_360 = single_lidar
    return node


def _tick(node, clock):
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.tick(node)
    published = node.final.publish.call_args.args[0]
    status = node.status.publish.call_args.args[0].data
    return published, status


@pytest.mark.parametrize('vx,wz', [(0.2, 0.0), (0.0, 0.3), (0.15, -0.2)])
def test_single_lidar_forward_and_turn_ready_without_rear_scan(vx, wz):
    clock, ros_ns = [100.0], [100_000_000_000]
    node = _bridge(clock, ros_ns, single_lidar=True, vx=vx, wz=wz)
    published, status = _tick(node, clock)
    assert status == 'ready'
    assert (published.linear.x != 0.0) or (published.angular.z != 0.0)
    assert published.linear.x >= 0.0
    assert node.last_veto is None


@pytest.mark.parametrize('vx,wz', [(-0.05, 0.0), (-0.2, 0.3), (-0.011, 0.0)])
def test_single_lidar_reverse_is_vetoed_fail_closed(vx, wz):
    clock, ros_ns = [100.0], [100_000_000_000]
    node = _bridge(clock, ros_ns, single_lidar=True, vx=vx, wz=wz)
    published, status = _tick(node, clock)
    assert status == 'single_lidar_reverse_blocked'
    assert published.linear.x == 0.0 and published.angular.z == 0.0
    assert node.last_veto['code'] == 'single_lidar_reverse_blocked'
    assert 'LiDAR' in node.last_veto['reason']
    ack = json.loads(node.ack.publish.call_args.args[0].data)
    assert ack['status'] == 'single_lidar_reverse_blocked'


def test_single_lidar_reverse_vetoed_even_with_fresh_rear_scan():
    clock, ros_ns = [100.0], [100_000_000_000]
    node = _bridge(clock, ros_ns, single_lidar=True, vx=-0.1, rear_fresh=True)
    _, status = _tick(node, clock)
    assert status == 'single_lidar_reverse_blocked'


def test_single_lidar_assisted_reverse_pull_vetoed_and_interrupted():
    clock, ros_ns = [100.0], [100_000_000_000]
    node = _bridge(clock, ros_ns, single_lidar=True)

    class ReversePullAdapter:
        active = True

        def __init__(self):
            self.interrupted = []

        def request(self, _epoch):
            return -0.05, 'ready'

        def interrupt(self, reason):
            self.interrupted.append(reason)

    adapter = ReversePullAdapter()
    node.assisted_traction = adapter
    published, status = _tick(node, clock)
    assert status == 'single_lidar_reverse_blocked'
    assert published.linear.x == 0.0
    assert adapter.interrupted == ['single_lidar_reverse_blocked']


def test_single_lidar_stale_primary_scan_fails_closed():
    clock, ros_ns = [100.0], [100_000_000_000]
    node = _bridge(clock, ros_ns, single_lidar=True, vx=0.2, front_age_s=0.8)
    published, status = _tick(node, clock)
    assert status == 'sensor_watchdog'
    assert published.linear.x == 0.0 and published.angular.z == 0.0


def test_single_lidar_missing_primary_scan_fails_closed():
    clock, ros_ns = [100.0], [100_000_000_000]
    node = _bridge(clock, ros_ns, single_lidar=True, vx=0.2)
    node.scans['front'] = 0.0
    node.source_stamps.pop('scan_front')
    _, status = _tick(node, clock)
    assert status == 'sensor_watchdog'


def test_single_lidar_watchdog_recovery_does_not_wait_for_rear_scan():
    clock, ros_ns = [100.0], [100_000_000_000]
    node = _bridge(clock, ros_ns, single_lidar=True, vx=0.2)
    node.watchdog_paused = True
    node.healthy_since = clock[0] - 1.0
    _, status = _tick(node, clock)
    assert status == 'ready'
    assert node.watchdog_paused is False

    dual = _bridge(clock, ros_ns, single_lidar=None, vx=0.2)
    dual.watchdog_paused = True
    dual.healthy_since = clock[0] - 1.0
    _, dual_status = _tick(dual, clock)
    assert dual_status == 'sensor_watchdog'


@pytest.mark.parametrize('single_lidar', [None, False])
def test_dual_lidar_default_behavior_unchanged(single_lidar):
    clock, ros_ns = [100.0], [100_000_000_000]
    # Forward-only needs just the front scan.
    node = _bridge(clock, ros_ns, single_lidar=single_lidar, vx=0.2)
    _, status = _tick(node, clock)
    assert status == 'ready'
    # Turning / reverse still require the rear scan in dual-LiDAR mode.
    for vx, wz in ((0.0, 0.3), (-0.1, 0.0)):
        node = _bridge(clock, ros_ns, single_lidar=single_lidar, vx=vx, wz=wz)
        published, status = _tick(node, clock)
        assert status == 'sensor_watchdog'
        assert published.linear.x == 0.0 and published.angular.z == 0.0
    # With a fresh rear scan, slow reverse is allowed (no single-LiDAR veto).
    node = _bridge(clock, ros_ns, single_lidar=single_lidar, vx=-0.1, rear_fresh=True)
    published, status = _tick(node, clock)
    assert status == 'ready'
    assert published.linear.x < 0.0


def test_bridge_constructor_reads_single_lidar_env(monkeypatch):
    import rclpy

    started = False
    if not rclpy.ok():
        rclpy.init()
        started = True
    nodes = []
    try:
        monkeypatch.setenv('NARA_SINGLE_LIDAR_360', '1')
        single = SafetyNavigationBridge('alfa', use_sim_time=False)
        nodes.append(single)
        assert single.single_lidar_360 is True
        topics = {sub.topic_name for sub in single.subscriptions}
        assert '/noblenara/alfa/scan' in topics
        assert '/noblenara/alfa/scan_rear' not in topics

        monkeypatch.delenv('NARA_SINGLE_LIDAR_360', raising=False)
        dual = SafetyNavigationBridge('alfa', use_sim_time=False)
        nodes.append(dual)
        assert dual.single_lidar_360 is False
        assert '/noblenara/alfa/scan_rear' in {sub.topic_name for sub in dual.subscriptions}

        explicit = SafetyNavigationBridge('alfa', use_sim_time=False, single_lidar_360=True)
        nodes.append(explicit)
        assert explicit.single_lidar_360 is True
    finally:
        for n in nodes:
            n.destroy_node()
        if started:
            rclpy.shutdown()


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """URDF fixed-axis RPY -> quaternion (qx, qy, qz, qw)."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return (qx, qy, qz, qw)


def _scan_tf(stamp_ns: int, q: tuple[float, float, float, float], tx: float = 0.59, ty: float = 0.0):
    qx, qy, qz, qw = q
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)),
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=tx, y=ty, z=0.265),
            rotation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
        ),
    )


def _make_360_scan(stamp_ns: int, ranges, *, angle_min: float = -math.pi, angle_increment: float | None = None):
    n = len(ranges)
    inc = (2.0 * math.pi / n) if angle_increment is None else angle_increment
    msg = LaserScan()
    msg.header.frame_id = 'hokuyo_link'
    msg.header.stamp.sec = int(stamp_ns // 1_000_000_000)
    msg.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
    msg.angle_min = float(angle_min)
    msg.angle_increment = float(inc)
    msg.range_min = 0.15
    msg.range_max = 12.0
    msg.ranges = [float(v) for v in ranges]
    return msg


def _scan_node(clock, ros_ns, *, single_lidar: bool, tf_quat: tuple[float, float, float, float], tx: float = 0.59):
    node = _bridge(clock, ros_ns, single_lidar=single_lidar)
    node.scans['front'] = 0.0
    node.source_stamps = {}
    node.tf = SimpleNamespace(lookup_transform=lambda *_: _scan_tf(ros_ns[0], tf_quat, tx=tx))
    return node


@pytest.mark.parametrize('quat', [
    (-1.0, 0.0, 0.0, 0.0),
    _quat_from_rpy(0.0, math.pi, math.pi),
    _quat_from_rpy(0.0, 3.14, 3.14),
])
def test_inverted_lidar_maps_rays_without_left_right_mirroring(quat):
    clock, ros_ns = [100.0], [100_000_000_000]
    node = _scan_node(clock, ros_ns, single_lidar=True, tf_quat=quat, tx=0.59)
    # 360 rays over [-pi, +pi): mark distinct ranges at sensor 0 (front), +pi/2, and -pi/2.
    n = 360
    ranges = [float('inf')] * n
    idx_zero = 180        # angle = 0.0 rad -> robot +X (front)
    idx_plus_90 = 270     # angle = +pi/2 in inverted sensor -> robot -Y (right, NOT left!)
    idx_minus_90 = 90     # angle = -pi/2 in inverted sensor -> robot +Y (left)
    ranges[idx_zero] = 2.0
    ranges[idx_plus_90] = 2.5
    ranges[idx_minus_90] = 3.0
    msg = _make_360_scan(ros_ns[0], ranges)

    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.on_scan(node, msg, 'front')

    assert node.scans['front'] == clock[0]
    pts = node.points['front']
    assert pts.shape == (3, 2)
    # Sensor 0 -> (+2.59, 0.0)
    assert any(abs(x - 2.59) < 0.02 and abs(y) < 0.02 for x, y in pts), pts
    # Sensor +pi/2 -> (0.59, -2.5) on robot RIGHT (-Y), never mirrored to +2.5!
    assert any(abs(x - 0.59) < 0.02 and abs(y - (-2.5)) < 0.02 for x, y in pts), pts
    assert not any(abs(x - 0.59) < 0.02 and abs(y - 2.5) < 0.02 for x, y in pts), pts
    # Sensor -pi/2 -> (0.59, +3.0) on robot LEFT (+Y)
    assert any(abs(x - 0.59) < 0.02 and abs(y - 3.0) < 0.02 for x, y in pts), pts

    # Helper transform_xy also honors inverted Z without Y-mirroring.
    tf_pts = transform_xy(_scan_tf(ros_ns[0], quat, tx=0.59, ty=0.0), np.array([[2.0, 0.0], [0.0, 2.5]]))
    assert tf_pts[0, 0] == pytest.approx(2.59, abs=0.02) and tf_pts[0, 1] == pytest.approx(0.0, abs=0.02)
    assert tf_pts[1, 0] == pytest.approx(0.59, abs=0.02) and tf_pts[1, 1] == pytest.approx(-2.5, abs=0.02)


@pytest.mark.parametrize('quat', [
    _quat_from_rpy(0.0, math.radians(25.0), 0.0),    # upright tilted: r_zz ~= +0.906 < 0.95
    _quat_from_rpy(math.radians(155.0), 0.0, 0.0),   # inverted tilted: r_zz ~= -0.906 > -0.95
    _quat_from_rpy(math.radians(90.0), 0.0, 0.0),    # vertical wall mount: r_zz == 0.0
])
def test_tilted_non_planar_lidar_fails_closed(quat):
    clock, ros_ns = [100.0], [100_000_000_000]
    node = _scan_node(clock, ros_ns, single_lidar=True, tf_quat=quat)
    msg = _make_360_scan(ros_ns[0], [3.5] * 360)
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.on_scan(node, msg, 'front')
    assert node.scans['front'] == 0.0
    assert 'scan_front' not in node.source_stamps


def test_single_lidar_accepts_rear_box_filter_nans_and_rejects_occluded_forward_sector():
    clock, ros_ns = [100.0], [100_000_000_000]
    inv_quat = _quat_from_rpy(0.0, 3.14, 3.14)
    n = 360
    inc = 2.0 * math.pi / n

    # Case 1: ~31% rear-cone NaNs from LaserScanBoxFilter (|angle| >= 124 deg) + ~4% random dropouts -> ~65% usable.
    box_filtered = []
    for i in range(n):
        ang = -math.pi + i * inc
        if abs(ang) >= math.radians(124.0) or (i % 25 == 0):
            box_filtered.append(float('nan'))
        else:
            box_filtered.append(3.2)
    usable_ratio = sum(math.isfinite(r) for r in box_filtered) / n
    assert 0.62 <= usable_ratio <= 0.68

    single = _scan_node(clock, ros_ns, single_lidar=True, tf_quat=inv_quat)
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.on_scan(single, _make_360_scan(ros_ns[0], box_filtered), 'front')
    assert single.scans['front'] == clock[0]
    assert single.source_stamps['scan_front'] == ros_ns[0]

    # Dual-LiDAR default (min_usable_ratio=0.80) stays unchanged and rejects a 65% scan.
    dual = _scan_node(clock, ros_ns, single_lidar=False, tf_quat=(0.0, 0.0, 0.0, 1.0))
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.on_scan(dual, _make_360_scan(ros_ns[0], box_filtered), 'front')
    assert dual.scans['front'] == 0.0

    # Case 2: Whole scan >= 0.50 usable (~0.65), BUT forward [-pi/2, +pi/2] sector < 0.70 usable (~0.55) -> reject!
    fwd_occluded = []
    for i in range(n):
        ang = -math.pi + i * inc
        if abs(ang) <= (math.pi * 0.5):
            fwd_occluded.append(float('nan') if (i % 20 < 9) else 3.0)  # 55% forward usable (< 0.70)
        else:
            fwd_occluded.append(float('nan') if (i % 4 == 0) else 3.0)   # 75% rear usable -> 65% overall
    overall = sum(math.isfinite(r) for r in fwd_occluded) / n
    assert overall >= 0.60
    node_occ = _scan_node(clock, ros_ns, single_lidar=True, tf_quat=inv_quat)
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.on_scan(node_occ, _make_360_scan(ros_ns[0], fwd_occluded), 'front')
    assert node_occ.scans['front'] == 0.0
    assert 'scan_front' not in node_occ.source_stamps

    # Case 3: Forward sector clean (80%), but whole scan < 0.50 usable (~0.40) -> reject!
    whole_too_low = [
        3.0 if (abs(-math.pi + i * inc) <= (math.pi * 0.5) and i % 5 != 0) else float('nan')
        for i in range(n)
    ]
    node_low = _scan_node(clock, ros_ns, single_lidar=True, tf_quat=inv_quat)
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.on_scan(node_low, _make_360_scan(ros_ns[0], whole_too_low), 'front')
    assert node_low.scans['front'] == 0.0


# ---------------------------------------------------------------------------
# Jetson launch & build assets
# ---------------------------------------------------------------------------

def test_jetson_scripts_are_executable_and_parse():
    for path in (RUN_JETSON, BUILD_ARM64):
        assert path.is_file(), path
        assert path.stat().st_mode & stat.S_IXUSR, f'{path} must be executable'
    subprocess.run(['bash', '-n', str(RUN_JETSON), str(BUILD_ARM64)], check=True)
    subprocess.run(['bash', '-n', str(BUILD_ARM64)], check=True)


def test_run_jetson_contract():
    src = RUN_JETSON.read_text(encoding='utf-8')
    for needle in (
        'export NARA_ROBOT_PROFILE=real_chair',
        'export ROS_DOMAIN_ID=77',
        'export NARA_USE_SIM_TIME=0',
        'export NARA_RGBD_RELIABLE=0',
        'export NARA_ASSISTANCE_ARM=0',
        'NARA_CONFIRM_MOTION="${NARA_CONFIRM_MOTION:-1}"',
        'NARA_LLM_MODEL="${NARA_LLM_MODEL:-nara-pilot-q4}"',
        'NARA_OLLAMA_NUM_CTX="${NARA_OLLAMA_NUM_CTX:-4096}"',
        'NARA_LANGUAGE_MODE="${NARA_LANGUAGE_MODE:-auto}"',
        'NARA_ACTUATION_OWNER="${NARA_ACTUATION_OWNER:-base_nav2}"',
        'NARA_JETSON_IMAGE="${NARA_JETSON_IMAGE:-nara-hmi:jetson-arm64}"',
        '-e "ROS_LOG_DIR=${ROS_LOG_DIR:-/tmp/roslogs}"',
        '-e "ROS_HOME=${ROS_HOME:-/tmp/.ros}"',
        '-e "NARA_SHADOW_AUDIT_LOG=${NARA_SHADOW_AUDIT_LOG:-/workspace/nara-sim/evidence/maps/nara_shadow_audit.jsonl}"',
        'nara-sim/config/dds_udp.xml',
        'FASTRTPS_DEFAULT_PROFILES_FILE',
        '127.0.0.1',
        '/api/health',
        '--shadow',
        '--codename',
        'NARA_SHADOW_MODE=1',
        'NARA_HMI_PASSWORD',
        'NARA_MQTT_',
        'NARA_PATH_ACTION',
        'NARA_NAV2_ROUTE_ACTION',
        'NARA_NAV2_LIFECYCLE_SERVICE',
        'NARA_GLOBAL_COSTMAP_TOPIC',
        'NARA_CONTROLLER_PARAMETER_SERVICE',
        'NARA_PATH_PLANNER_ID',
        'NARA_USE_RTABMAP',
        '/zed/zed_node/rgb/color/rect/image',
        '/zed/zed_node/rgb/color/rect/camera_info',
    ):
        assert needle in src, needle
    code = '\n'.join(line for line in src.splitlines() if not line.lstrip().startswith('#'))
    # Deployable from any checkout and never tied to the simulator.
    assert 'git branch' not in code and 'AULO-LLM' not in code
    assert 'nara_research_sim' not in code and 'nara_navigation_stack' not in code
    assert 'GZ_' not in code and 'gazebo' not in code.lower()
    assert 'NARA_SIM_OPAQUE_DEPTH_APERTURES' not in code


def _run_jetson_dry(args, extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith('NARA_')}
    env.update(extra_env or {})
    return subprocess.run(['bash', str(RUN_JETSON), *args], env=env, capture_output=True, text=True, timeout=20)


def test_run_jetson_rejects_bad_arguments_before_touching_docker():
    assert _run_jetson_dry(['--bogus']).returncode == 2
    assert _run_jetson_dry(['--codename']).returncode == 2
    assert _run_jetson_dry(['--codename', '9bad/name']).returncode == 2
    help_out = _run_jetson_dry(['--help'])
    assert help_out.returncode == 0 and '--shadow' in help_out.stdout
    assert '/zed/zed_node/rgb/color/rect/image' in help_out.stdout
    owner = _run_jetson_dry(['--shadow'], {'NARA_ACTUATION_OWNER': 'safety_bridge'})
    assert owner.returncode == 1 and 'base_nav2' in owner.stderr
    bad_owner = _run_jetson_dry([], {'NARA_ACTUATION_OWNER': 'agent'})
    assert bad_owner.returncode == 2


def test_build_arm64_contract():
    src = BUILD_ARM64.read_text(encoding='utf-8')
    for needle in (
        'CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/nara_fast_core_arm64_target}"',
        'cortex-a78ae',
        '-C target-cpu=',
        'uname -m',
        'aarch64',
        '--target',
        'build --release',
        ' test ',
        'libnara_fast_core.so',
        'mv -f',
        '/target"',
    ):
        assert needle in src, needle
    assert not (ROOT / 'native/nara_fast_core/target').exists()


def test_build_arm64_rejects_in_tree_target_dir_and_bad_args():
    env = {**os.environ, 'CARGO_TARGET_DIR': str(ROOT / 'native/nara_fast_core/target')}
    res = subprocess.run(['bash', str(BUILD_ARM64), '--no-test'], env=env, capture_output=True, text=True, timeout=20)
    assert res.returncode == 2 and 'outside' in res.stderr
    res = subprocess.run(['bash', str(BUILD_ARM64), '--bogus'], capture_output=True, text=True, timeout=20)
    assert res.returncode == 2
    assert not (ROOT / 'native/nara_fast_core/target').exists()


def test_dockerfile_jetson_arm64_is_lean_multistage():
    src = DOCKERFILE_JETSON.read_text(encoding='utf-8')
    froms = re.findall(r'^FROM\s+(.+)$', src, flags=re.MULTILINE)
    assert len(froms) == 2
    assert all('--platform=linux/arm64' in f for f in froms)
    assert 'rust:1-slim' in froms[0] and ' AS fastcore' in froms[0]
    assert 'ros:jazzy-ros-base' in froms[1]
    assert 'cortex-a78ae' in src
    assert 'COPY --from=fastcore' in src
    assert 'NARA_FAST_CORE_LIB=' in src
    assert 'ROS_LOG_DIR=/tmp/roslogs' in src
    assert 'ROS_HOME=/tmp/.ros' in src
    for pkg in ('fastapi', 'uvicorn', 'pydantic', 'python3-opencv', 'ros-jazzy-cv-bridge',
                'ros-jazzy-nav2-msgs', 'paho-mqtt'):
        assert pkg in src, pkg
    lowered = '\n'.join(
        line for line in src.lower().splitlines() if not line.lstrip().startswith('#')
    )
    for bloat in ('gazebo', 'gz-', 'rviz', 'desktop-full', 'desktop', 'ros-gz', 'slam-toolbox', 'navigation2'):
        assert bloat not in lowered, bloat


def test_jetson_assets_need_no_tooling_side_effects():
    # Pure static checks above must not have created any in-tree cargo target dir.
    assert not (ROOT / 'native/nara_fast_core/target').exists()
    assert shutil.which('bash') is not None
