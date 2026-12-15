"""Regression suite for Plan 003: core safety FSM, NaN/TF fail-closed gates,
lock ordering / 30 Hz critical section, ManualPullAdapter sync, O(N) closed-door
snapshots, ExplorationService recovery, and SemanticMemory/VisitMemory safety.
"""
from __future__ import annotations

import math
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'nara-sim/src/smartwheelchair/scripts'
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.assisted_door_fsm import AssistedDoorFSM, AssistedDoorState
from core.manual_pull import PullLimits
from core.safety_bridge import SafetyNavigationBridge
from nara_agent_node import NaraRosNode
from nara_assistance_preflight import StudyArmPreflight
from nara_closed_doors import ClosedDoorObservations
from nara_door_vision import _fit_passage_plane, surface_in_measured_passage
from nara_exploration import ExplorationService
from nara_gripper_clearance import inspect_pad_path
from nara_manual_pull_adapter import ManualPullAdapter
from nara_mapping import transform_matrix
from nara_navigation import NavigationService
from nara_semantic_memory import SemanticMemory
from nara_table_approach import knee_space, verify_alignment_entry_gate
from nara_visit_memory import VisitMemory


def _fsm_scene(**overrides):
    base = {
        'map_id': 'map-hardening-1',
        'frame_id': 'noblenara/alfa/map',
        'generation': 1,
        'motion_epoch': 10,
        'navigation_token': 4,
        'stop_latched': False,
        'navigation_active': False,
        'localized': True,
        'pose': (0.0, 0.0, 0.0),
    }
    base.update(overrides)
    return base


def _make_tf(tx=0.0, ty=0.0, tz=0.0, qx=0.0, qy=0.0, qz=0.0, qw=1.0):
    return SimpleNamespace(
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=tx, y=ty, z=tz),
            rotation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
        )
    )


def _advance_fsm_to_preflight_deployed(fsm, scene, owner='alice'):
    started = fsm.detect_blocked_door(owner, 'door-obs-1', scene)
    token = started['mission_token']
    snap = fsm.offer_user_choice(scene)
    fsm.choose_assist_handle(owner, snap['revision'], scene, views_ready=True, handle_view_count=3, mission_token=token)
    fsm.confirm_handle_arrival(scene, position_error_m=0.01, yaw_error_rad=0.01)
    fsm.start_grip_preflight(scene, adapter_configured=True)
    snap = fsm.record_preflight_result(scene, clearance_ok=True, unknown_samples=0, surface_samples=0)
    return token, snap


# ---------------------------------------------------------------------------
# Step 1: AssistedDoorFSM deadlock & veto crash
# ---------------------------------------------------------------------------

def test_fsm_offer_user_choice_rejects_when_arm_deployed():
    fsm = AssistedDoorFSM()
    scene = _fsm_scene()
    _advance_fsm_to_preflight_deployed(fsm, scene)
    assert fsm.state == AssistedDoorState.GRIP_PREFLIGHT
    assert fsm.arm_deployed is True

    with pytest.raises(ValueError, match='arm is deployed'):
        fsm.offer_user_choice(scene)
    assert fsm.state == AssistedDoorState.GRIP_PREFLIGHT
    assert fsm.arm_deployed is True

    # Safety veto from GRIP_PREFLIGHT with arm_deployed transitions cleanly to RELEASING_ARM (no ValueError).
    fsm.veto('estop', 'Emergency stop')
    assert fsm.state == AssistedDoorState.RELEASING_ARM


def test_fsm_releasing_arm_scene_change_after_confirmed_release_terminates_vetoed():
    fsm = AssistedDoorFSM()
    scene = _fsm_scene()
    token, snap = _advance_fsm_to_preflight_deployed(fsm, scene)
    fsm.confirm_grip('alice', snap['revision'], scene, grip_stable=True, grip_stable_s=0.35, mission_token=token)
    fsm.begin_release(scene, base_stopped=True)
    assert fsm.state == AssistedDoorState.RELEASING_ARM
    assert fsm.arm_deployed is True

    # Scene changes (map_id changed) right when arm release is confirmed.
    changed_scene = _fsm_scene(map_id='map-hardening-2')
    with pytest.raises(ValueError, match='map_changed'):
        fsm.confirm_arm_released(
            changed_scene, separated=True, retracted=True, base_stopped=True, arm_interlock_clear=True
        )
    assert fsm.arm_deployed is False
    assert fsm.state == AssistedDoorState.VETOED
    assert not fsm.active
    assert any(n['stage'] == 'mission_vetoed' for n in fsm.notices)
    # Cleanly resettable from VETOED (not wedged in RELEASING_ARM).
    fsm.reset()
    assert fsm.state == AssistedDoorState.IDLE


# ---------------------------------------------------------------------------
# Step 2: Fail-open NaN / non-finite TF, pose, and LinAlgError gates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('kwargs', [
    {'qx': float('nan')},
    {'qw': float('inf')},
    {'tx': float('nan')},
    {'tz': float('-inf')},
    {'qx': 0.0, 'qy': 0.0, 'qz': 0.0, 'qw': 0.0},
    {'qx': 0.0, 'qy': 0.0, 'qz': 0.0, 'qw': 2.0},
    {'qw': True},
])
def test_transform_matrix_rejects_nonfinite_and_invalid_quaternions(kwargs):
    with pytest.raises(ValueError):
        transform_matrix(_make_tf(**kwargs))


def test_transform_matrix_accepts_valid_unit_tf():
    mat = transform_matrix(_make_tf(tx=1.5, ty=-0.5, tz=0.2, qz=math.sin(math.pi / 4), qw=math.cos(math.pi / 4)))
    assert mat.shape == (4, 4)
    assert np.isfinite(mat).all()
    assert np.allclose(mat[:3, 3], [1.5, -0.5, 0.2])


def test_update_safety_scan_rejects_nonfinite_tf_and_preserves_close_obstacle_clusters():
    node = SimpleNamespace(
        lock=threading.RLock(),
        robot_codename='alfa',
        mapping=SimpleNamespace(tf=SimpleNamespace(lookup_transform=Mock(return_value=_make_tf(tx=float('nan'))))),
        obstacle_points={'front': [], 'rear': []},
        safety_rays={},
        scan_times={'front': 0.0, 'rear': 0.0},
    )
    scan = LaserScan()
    scan.header.frame_id = 'laser_front'
    scan.angle_min = -0.5
    scan.angle_increment = 0.05
    scan.range_min = 0.30
    scan.range_max = 8.0
    scan.ranges = [2.0] * 20

    # 1. Non-finite TF must return False and MUST NOT refresh scan_times.
    assert NaraRosNode.update_safety_scan(node, scan) is False
    assert node.scan_times['front'] == 0.0

    # 2. Valid TF with >=3 contiguous < range_min rays preserves close obstacle at range_min.
    # Place sensor at x=0.85 m so range_min=0.30 m lies at x ~ 1.15 m (outside FOOTPRINT xmax=0.97).
    node.mapping.tf.lookup_transform = Mock(return_value=_make_tf(tx=0.85, ty=0.0, tz=0.0))
    scan.ranges = [2.0] * 8 + [0.12, 0.12, 0.12, 0.12] + [2.0] * 8
    assert NaraRosNode.update_safety_scan(node, scan) is True
    assert node.scan_times['front'] > 0.0
    pts = np.asarray(node.obstacle_points['front'], dtype=float)
    assert len(pts) == 20
    # Close obstacle rays at x = 0.85 + 0.30 * cos(angle) ~ 1.15 m must be present.
    assert np.count_nonzero((pts[:, 0] > 1.05) & (pts[:, 0] < 1.25)) == 4

    # 3. Single isolated < range_min ray (noise glitch) is NOT treated as a close-obstacle cluster.
    scan.ranges = [2.0] * 10 + [0.12] + [2.0] * 9
    assert NaraRosNode.update_safety_scan(node, scan) is True
    pts_iso = np.asarray(node.obstacle_points['front'], dtype=float)
    assert np.count_nonzero((pts_iso[:, 0] > 1.05) & (pts_iso[:, 0] < 1.25)) == 0


def test_odom_callback_bounds_trajectory_points_at_5000():
    node = SimpleNamespace(
        lock=threading.RLock(),
        _last_odom_stamp_ns=None,
        odom_received=0.0,
        current_x=0.0,
        current_y=0.0,
        current_yaw=0.0,
        current_linear_speed=0.0,
        current_angular_speed=0.0,
        last_recorded_pos=(0.0, 0.0),
        trajectory_points=[{'x': float(i), 'y': 0.0, 'yaw': 0.0, 't': 0.0} for i in range(5000)],
    )
    msg = Odometry()
    msg.pose.pose.position.x = 9999.0
    msg.pose.pose.position.y = 0.0
    msg.pose.pose.orientation.w = 1.0
    NaraRosNode.odom_callback(node, msg)
    assert isinstance(node.trajectory_points, list)
    assert len(node.trajectory_points) == 5000
    assert node.trajectory_points[-1]['x'] == 9999.0


def test_table_approach_nan_fails_closed_in_alignment_gate_and_knee_space():
    goal = {
        'x': 1.0, 'y': 0.0, 'yaw': 0.0,
        'standoff_m': 0.26, 'table_height_m': 0.78,
        'edge_index': 0, 'edge_id': 'normal_180',
    }
    depth = np.full((32, 32), 3.0, dtype=float)
    k = np.array([[50.0, 0.0, 16.0], [0.0, 50.0, 16.0], [0.0, 0.0, 1.0]])
    tf = np.eye(4)

    # 1. NaN robot_pose must reject with alignment_pose_error (not pass NaN > tol == False).
    gate_nan_pose = verify_alignment_entry_gate(goal, (depth, k, tf), robot_pose=(float('nan'), 0.0, 0.0))
    assert gate_nan_pose['allow_entry'] is False
    assert gate_nan_pose['reason'] == 'alignment_pose_error'

    gate_nan_yaw = verify_alignment_entry_gate(goal, (depth, k, tf), robot_pose=(0.4, 0.0, float('nan')))
    assert gate_nan_yaw['allow_entry'] is False
    assert gate_nan_yaw['reason'] == 'alignment_pose_error'

    # 2. NaN table_height_m or NaN goal pose must fail closed in knee_space().
    ks_nan_height = knee_space({**goal, 'table_height_m': float('nan')}, (depth, k, tf))
    assert ks_nan_height['status'] == 'unknown'
    assert ks_nan_height['reason'] == 'invalid_goal_geometry'

    ks_nan_x = knee_space({**goal, 'x': float('nan')}, (depth, k, tf))
    assert ks_nan_x['status'] == 'unknown'
    assert ks_nan_x['reason'] == 'invalid_goal_geometry'


def test_navigation_map_rejects_invalid_metadata_and_lifecycle_clears_door_precision():
    nav = NavigationService.__new__(NavigationService)
    nav.node = SimpleNamespace(mapping=SimpleNamespace(suspended=False))
    nav.lock = threading.RLock()
    nav.frame = 'noblenara/alfa/map'
    nav.grid = None
    nav.meta = None
    nav.png = b''
    nav.version = 0
    nav.map_time = 0.0
    nav._state_rev = 0
    nav.navigator_active = True
    nav._door_precision_restore = ('/ctrl', ['a'], [1], 5)

    def _grid(w=4, h=4, res=0.05, ox=0.0, oy=0.0, qz=0.0, qw=1.0, data=None):
        msg = OccupancyGrid()
        msg.header.frame_id = nav.frame
        msg.info.width = w
        msg.info.height = h
        msg.info.resolution = res
        msg.info.origin.position.x = ox
        msg.info.origin.position.y = oy
        msg.info.origin.orientation.z = qz
        msg.info.origin.orientation.w = qw
        msg.data = ([0] * (max(0, w) * max(0, h))) if data is None else data
        return msg

    bad_grids = [
        _grid(w=0, h=4, data=[]),
        _grid(w=4, h=0, data=[]),
        _grid(res=0.0),
        _grid(res=-0.05),
        _grid(res=float('nan')),
        _grid(ox=float('nan')),
        _grid(qw=float('nan')),
        _grid(qw=0.0),
        _grid(qz=0.5, qw=math.sqrt(0.75)),
        _grid(w=4, h=4, data=[0] * 10),
    ]
    for msg in bad_grids:
        nav._map(msg)
        assert nav.grid is None and nav.version == 0

    # Valid grid succeeds.
    nav._map(_grid())
    assert nav.grid is not None and nav.version == 1

    # Nav2 lifecycle going inactive clears stale _door_precision_restore under lock.
    fut = SimpleNamespace(result=lambda: SimpleNamespace(current_state=SimpleNamespace(id=2)))
    nav.lifecycle_future = fut
    nav._lifecycle_result(fut)
    assert nav.navigator_active is False
    assert nav._door_precision_restore is None


def test_gripper_clearance_nonfinite_and_singular_matrix_fail_closed():
    rest = {
        'occupant_shoulder_yaw': 0.0,
        'occupant_shoulder_pitch': 0.0,
        'occupant_elbow': -math.pi / 2,
        'occupant_wrist_pitch': 0.0,
        'occupant_front_clamp': 0.0,
        'occupant_back_clamp': 0.0,
    }
    depth = np.full((32, 32), 1.5, dtype=float)
    k = np.array([[50.0, 0.0, 16.0], [0.0, 50.0, 16.0], [0.0, 0.0, 1.0]])

    nan_mat = np.eye(4)
    nan_mat[0, 3] = float('nan')
    res_nan = inspect_pad_path([rest], depth, k, nan_mat, self_occlusion_joints=True)
    assert res_nan['status'] == 'unknown'

    singular_mat = np.zeros((4, 4))
    res_sing = inspect_pad_path([rest], depth, k, singular_mat, self_occlusion_joints=True)
    assert res_sing['status'] == 'unknown'


def test_door_vision_nan_bbox_and_linalg_error_return_none_safely():
    depth = np.full((64, 64), 2.0, dtype=float)
    k = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
    tf = np.eye(4)
    frame = {
        'bbox': [float('nan'), 0.1, 0.9, 0.9],
        'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.2,
        'frame_outline_3d': [[2.0, 0.6, 0.0], [2.0, 0.6, 2.0], [2.0, -0.6, 2.0], [2.0, -0.6, 0.0]],
    }
    assert surface_in_measured_passage(depth, k, tf, frame) is None
    assert surface_in_measured_passage(depth, k, tf, {**frame, 'bbox': [0.1, 0.1, 0.9, 0.9], 'yaw': float('nan')}) is None
    assert surface_in_measured_passage(depth, k, tf, {**frame, 'bbox': [0.1, 0.1, 0.9, 0.9], 'width_m': float('nan')}) is None

    pts = np.ones((50, 3), dtype=float)
    pts[0, 0] = float('nan')
    assert _fit_passage_plane(pts, np.ones(50), tf) is None

    pts_ok = np.random.default_rng(7).normal(size=(50, 3))
    with patch('nara_door_vision.np.linalg.eigh', side_effect=np.linalg.LinAlgError('svd failed')):
        assert _fit_passage_plane(pts_ok, np.ones(50), tf) is None


# ---------------------------------------------------------------------------
# Step 3: Lock ordering & SafetyNavigationBridge unlocked adapter.request()
# ---------------------------------------------------------------------------

def test_safety_bridge_tick_runs_adapter_request_outside_lock_and_rechecks_estop():
    now = time.monotonic()
    lock_free_during_request = []
    estop_flipped_during_request = [False]

    bridge = SimpleNamespace(
        lock=threading.RLock(),
        _final_pub_lock=threading.Lock(),
        estop=False,
        latch_reason='estop',
        lease=now,
        safe_time=0.0,
        raw_time=now,
        raw_zero=True,
        epoch=5,
        revoked_epoch=4,
        command=Twist(),
        scans={'front': now, 'rear': now},
        points={'front': [], 'rear': []},
        arm_interlock=None,
        final=Mock(),
        status=Mock(),
        ack=Mock(),
    )

    class ProbeAdapter:
        active = True

        def __init__(self, flip_estop=False):
            self.flip_estop = flip_estop
            self.interrupted = []

        def request(self, epoch):
            def _probe():
                acquired = bridge.lock.acquire(blocking=False)
                if acquired:
                    bridge.lock.release()
                lock_free_during_request.append(acquired)
            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=1.0)
            if self.flip_estop:
                with bridge.lock:
                    bridge.estop = True
                    estop_flipped_during_request[0] = True
            return 0.04, 'ready'

        def interrupt(self, reason):
            self.interrupted.append(reason)

    # 1. Verify bridge.lock is NOT held during adapter.request().
    adapter_ok = ProbeAdapter(flip_estop=False)
    bridge.assisted_traction = adapter_ok
    with patch('core.safety_bridge.time.monotonic', return_value=now):
        SafetyNavigationBridge.tick(bridge)
    assert lock_free_during_request == [True], 'bridge.lock was held across adapter.request()!'
    assert bridge.final.publish.call_args.args[0].linear.x == pytest.approx(0.04)

    # 2. Verify concurrent E-stop during unlocked adapter.request() forces zero output.
    lock_free_during_request.clear()
    adapter_estop = ProbeAdapter(flip_estop=True)
    bridge.assisted_traction = adapter_estop
    with patch('core.safety_bridge.time.monotonic', return_value=now):
        SafetyNavigationBridge.tick(bridge)
    assert lock_free_during_request == [True]
    assert estop_flipped_during_request[0] is True
    assert bridge.final.publish.call_args.args[0].linear.x == 0.0
    assert bridge.status.publish.call_args.args[0].data == 'estop'


def test_navigation_snapshot_never_called_inside_node_lock():
    now = time.monotonic()

    def _assert_node_lock_free(node_lock, records):
        def _probe():
            got = node_lock.acquire(blocking=False)
            if got:
                node_lock.release()
            records.append(got)
        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=1.0)

    # (A) StudyArmPreflight.same_arrival()
    rec_a = []
    node_a = SimpleNamespace(
        lock=threading.RLock(),
        stop_requested=False,
        motion_epoch=3,
        current_x=0.0, current_y=0.0, current_yaw=0.0,
        current_linear_speed=0.0, current_angular_speed=0.0,
        odom_received=now,
        mapping=SimpleNamespace(generation=1, suspended=False),
    )
    node_a.navigation = SimpleNamespace(
        snapshot=lambda: (_assert_node_lock_free(node_a.lock, rec_a), {'token': 7, 'status': 'succeeded', 'active': False})[1]
    )
    preflight = StudyArmPreflight.__new__(StudyArmPreflight)
    preflight.node = node_a
    snap = {
        'frame_id': 'map',
        'persistence': {'map_id': 'm1', 'localization': 'current_session'},
        'semantic_memory': {'last_visit_pose': [0.0, 0.0, 0.0]},
        'last_visit_pose_received_monotonic_s': now,
    }
    scene = {
        'map_id': 'm1', 'frame_id': 'map', 'generation': 1, 'epoch': 3,
        'pose': [0.0, 0.0, 0.0], 'base_stationary': True, 'stop_latched': False,
    }
    assert preflight.same_arrival(scene, 7, snap) is True
    assert rec_a == [True], 'StudyArmPreflight.same_arrival called navigation.snapshot() while holding node.lock!'

    # (B) ExplorationService.start()
    rec_b = []
    node_b = SimpleNamespace(
        lock=threading.RLock(),
        motion_epoch=3,
        stop_requested=False,
        scan_times={'front': now, 'rear': now},
        safety_bridge_time=now,
        safety_bridge_status='ready',
        bridge_ack_enabled=True,
        bridge_ack_epoch=3,
        bridge_ack_time=now,
        stop_robot=Mock(),
    )
    node_b.navigation = SimpleNamespace(
        active=False,
        snapshot=lambda: (_assert_node_lock_free(node_b.lock, rec_b), {'server_ready': False, 'grid': None, 'map_to_odom': None})[1],
    )
    exp = ExplorationService(node_b, lambda: 'model')
    ok, _ = exp.start(expected_epoch=3)
    assert ok is False
    assert rec_b == [True], 'ExplorationService.start called navigation.snapshot() while holding node.lock!'

    # (C) ManualPullAdapter.read_measurements()
    rec_c = []
    clock = [100.0]
    node_c = SimpleNamespace(
        lock=threading.RLock(),
        current_x=1.0, current_y=2.0, current_yaw=0.0,
        current_linear_speed=0.0, current_angular_speed=0.0,
        odom_received=clock[0],
        motion_epoch=5,
        stop_requested=False,
        scan_times={'front': clock[0], 'rear': clock[0]},
        obstacle_points={'front': [], 'rear': []},
        mapping=SimpleNamespace(
            lock=threading.RLock(),
            generation=1,
            suspended=False,
            fixed_frame='map',
            persistence_status={'map_id': 'm1', 'localization': 'current_session'},
        ),
    )
    node_c.navigation = SimpleNamespace(
        frame='map',
        snapshot=lambda: (_assert_node_lock_free(node_c.lock, rec_c), {'active': False, 'token': 11})[1],
    )
    adapter = ManualPullAdapter(
        node_c, mode='human_occupant', clock=lambda: clock[0], attach_ros=False,
    )
    sc = {
        'map_id': 'm1', 'frame_id': 'map', 'generation': 1, 'epoch': 5,
        'pose': [1.0, 2.0, 0.0], 'base_stationary': True, 'stop_latched': False,
        'navigation_active': False, 'navigation_token': 11,
    }
    adapter.begin_manual_grip('alice', 'door-1', sc, 11)
    rec_c.clear()
    sample = adapter.read_measurements()
    assert sample['scene']['navigation_token'] == 11
    assert rec_c == [True], 'ManualPullAdapter.read_measurements called navigation.snapshot() while holding node.lock!'

    # (D) backend.agent.manual_door.execute() request_help branch
    from backend.agent.manual_door import ManualDoorDialogues, execute as execute_manual_door
    from backend.agent.state import RobotAction

    rec_d = []
    node_d = SimpleNamespace(
        lock=threading.RLock(),
        robot_codename='alfa',
        stop_requested=False,
        motion_epoch=3,
        current_x=0.0, current_y=0.0, current_yaw=0.0,
        current_linear_speed=0.0, current_angular_speed=0.0,
        odom_received=now,
        mapping=SimpleNamespace(
            generation=1,
            suspended=False,
            snapshot=lambda _limit=1: {
                'frame_id': 'map',
                'persistence': {'map_id': 'm1', 'localization': 'current_session'},
                'semantic_memory': {'last_visit_pose': [0.0, 0.0, 0.0]},
                'last_visit_pose_received_monotonic_s': now,
            },
        ),
    )
    node_d.navigation = SimpleNamespace(
        active=False,
        token=5,
        snapshot=lambda: (_assert_node_lock_free(node_d.lock, rec_d), {'active': False, 'token': 5, 'status': 'idle'})[1],
    )
    dialogues = ManualDoorDialogues(clock=lambda: now)
    scene_d = {
        'map_id': 'm1', 'frame_id': 'map', 'generation': 1, 'epoch': 3,
        'pose': [0.0, 0.0, 0.0], 'base_stationary': True, 'stop_latched': False,
    }
    dialogues.offer('conv-1', 'door-1', 'sliding', scene_d, {'active': False, 'token': 5, 'status': 'idle'})
    agent_d = SimpleNamespace(ros_node=node_d, manual_door_dialogues=dialogues)
    rec_d.clear()
    res_d = execute_manual_door(agent_d, {
        'conversation_id': 'conv-1',
        'motion_epoch': 3,
        'can_request_operator_help': True,
        'action_plan': RobotAction(action_type='assist_door', target_id='door-1', door_assistance='request_help', explanation='help'),
    })
    assert 'Registrei o pedido de ajuda' in res_d['execution_result']
    assert rec_d and all(rec_d), f'manual_door.execute called nav.snapshot() while holding node.lock: {rec_d}'


# ---------------------------------------------------------------------------
# Step 4: ManualPullAdapter split-brain, grip_since=None, direction_ok=None, opening_at=None
# ---------------------------------------------------------------------------

def _make_adapter_harness(clock):
    node = SimpleNamespace(
        lock=threading.RLock(),
        current_x=1.0, current_y=2.0, current_yaw=0.0,
        current_linear_speed=0.0, current_angular_speed=0.0,
        odom_received=clock[0],
        motion_epoch=5,
        stop_requested=False,
        scan_times={'front': clock[0], 'rear': clock[0]},
        obstacle_points={'front': [], 'rear': []},
        navigation=SimpleNamespace(frame='map', snapshot=lambda: {'active': False, 'token': 11}),
        mapping=SimpleNamespace(
            lock=threading.RLock(),
            generation=1,
            suspended=False,
            fixed_frame='map',
            persistence_status={'map_id': 'm1', 'localization': 'current_session'},
        ),
    )
    limits = PullLimits(
        force_n=8.0, torque_nm=2.0, hand_error_m=0.08,
        speed_mps=0.04, distance_m=0.40, slip_m=0.08, feedback_ttl_s=0.25,
    )
    adapter = ManualPullAdapter(
        node, mode='human_occupant', limits=limits, clock=lambda: clock[0], attach_ros=False,
    )
    scene = {
        'map_id': 'm1', 'frame_id': 'map', 'generation': 1, 'epoch': 5,
        'pose': [1.0, 2.0, 0.0], 'base_stationary': True, 'stop_latched': False,
        'navigation_active': False, 'navigation_token': 11,
    }
    return node, adapter, scene


def test_manual_pull_adapter_begin_rollback_never_wedges_fsm():
    clock = [50.0]
    _, adapter, scene = _make_adapter_harness(clock)

    # Invalid distance_m > limit raises ValueError and leaves FSM clean (not arm_deployed=True with session inactive).
    with pytest.raises(ValueError):
        adapter.begin_manual_grip('alice', 'door-1', scene, 11, distance_m=2.0)
    assert adapter.session.active is False
    assert adapter.fsm.arm_deployed is False
    assert not adapter.fsm.active

    # Even if session.begin() itself raises unexpectedly, FSM does not stay wedged with arm_deployed=True.
    with patch.object(adapter.session, 'begin', side_effect=ValueError('boom')):
        with pytest.raises(ValueError, match='boom'):
            adapter.begin_manual_grip('alice', 'door-1', scene, 11, distance_m=0.30)
    assert adapter.session.active is False
    assert adapter.fsm.arm_deployed is False
    assert adapter.fsm.state == AssistedDoorState.VETOED

    # Subsequent valid begin_manual_grip recovers cleanly from VETOED.
    reply = adapter.begin_manual_grip('alice', 'door-1', scene, 11, distance_m=0.30)
    assert 'Segure o puxador' in reply
    assert adapter.session.active is True
    assert adapter.fsm.state == AssistedDoorState.GRIP_PREFLIGHT


def test_manual_pull_adapter_sync_choice_rejects_missing_grip_since_and_rolls_back():
    clock = [60.0]
    _, adapter, scene = _make_adapter_harness(clock)
    adapter.begin_manual_grip('alice', 'door-1', scene, 11, distance_m=0.30)

    # Feed stable grip so session.apply would pass, then simulate grip_since=None before _sync_choice.
    for _ in range(5):
        adapter.observe_wrench(force_n=1.0, torque_nm=0.1, hand_error_m=0.01, grip=True)
        clock[0] += 0.08
    adapter.session.pull.grip_since = None
    with pytest.raises(ValueError, match='0.30 s'):
        adapter._sync_choice('alice', scene, 'confirm_grip', {})
    # Session and FSM stayed synchronized (interrupted/releasing, never fabricated 0.30 s!).
    assert adapter.session.pull.state == 'interrupted'
    assert adapter.fsm.state == AssistedDoorState.RELEASING_ARM


def test_manual_pull_adapter_sync_tick_direction_none_and_clearance_omitted():
    clock = [70.0]
    _, adapter, scene = _make_adapter_harness(clock)
    adapter.begin_manual_grip('alice', 'door-1', scene, 11, distance_m=0.30)
    for _ in range(5):
        adapter.observe_wrench(force_n=1.0, torque_nm=0.1, hand_error_m=0.01, grip=True)
        clock[0] += 0.08
    c1 = adapter.session.context('alice', scene)
    c2 = adapter.session.apply('alice', scene, c1['operation_id'], c1['revision'], 'confirm_grip')
    adapter.session.apply('alice', scene, c2['operation_id'], c2['revision'], 'authorize_pull')

    # 1. direction_ok=None with aligned body-frame pose MUST succeed (not bool(None) -> False!).
    moved_aligned = {**scene, 'pose': [1.05, 2.0, 0.0]}
    spd = adapter.session.tick(moved_aligned, opening_m=0.05, clearance_ok=True, direction_ok=None)
    assert spd == pytest.approx(0.04)
    assert adapter.fsm.state == AssistedDoorState.PULLING_SEGMENT

    # 2. Omitted clearance_ok MUST fail closed (never default to True!).
    spd_no_clear = adapter._sync_tick(moved_aligned, 0.04, {'direction_ok': True})
    assert spd_no_clear == 0.0
    assert adapter.fsm.state == AssistedDoorState.RELEASING_ARM


def test_manual_pull_adapter_read_measurements_fails_closed_when_opening_unset():
    clock = [80.0]
    _, adapter, scene = _make_adapter_harness(clock)
    adapter.begin_manual_grip('alice', 'door-1', scene, 11, distance_m=0.30)
    adapter._opening_updated_at = None
    with pytest.raises(ValueError, match='Opening measurement'):
        adapter.read_measurements()


# ---------------------------------------------------------------------------
# Step 5: ClosedDoorObservations SLAM rebase & O(N) snapshots, Exploration, Memory
# ---------------------------------------------------------------------------

def test_closed_doors_transparent_hypothesis_rebases_with_slam_poses_and_single_snapshot():
    k = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    depth = np.full((120, 160), 2.0, dtype=float)
    tf = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    obs = ClosedDoorObservations(clock=lambda: 11.0)

    # Record initial transparent hypothesis anchored at slam node 1 = (0, 0, 0), door at x=2.0.
    capture1 = {
        'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map', 'map_id': 'm1',
        'slam_anchor': {'id': 1, 'pose': {'x': 0.0, 'y': 0.0, 'yaw': 0.0}},
    }
    packet1 = (rgb, depth, k, tf, 10.0, 10.5)
    geom1 = {
        'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.4,
        'frame_outline_3d': [[2.0, 0.7, 0.0], [2.0, 0.7, 2.0], [2.0, -0.7, 2.0], [2.0, -0.7, 0.0]],
    }
    id1 = obs.record_transparent_hypothesis(
        None, state='glass_hypothesis', packet=packet1, capture=capture1,
        keyframe_id='v1', geometry=geom1, poses={1: {'x': 0.0, 'y': 0.0, 'yaw': 0.0}},
    )
    assert id1 is not None and len(obs.entries) == 1

    # SLAM loop-closure shifts node 1 by +2.0 m in x; new observation at x=4.0 must match existing entry!
    poses_after = {1: {'x': 2.0, 'y': 0.0, 'yaw': 0.0}, 2: {'x': 2.0, 'y': 0.0, 'yaw': 0.0}}
    capture2 = {
        'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map', 'map_id': 'm1',
        'slam_anchor': {'id': 2, 'pose': {'x': 2.0, 'y': 0.0, 'yaw': 0.0}},
    }
    packet2 = (rgb, depth, k, tf, 12.0, 10.8)
    geom2 = {
        'x': 4.0, 'y': 0.0, 'yaw': 0.0, 'width_m': 1.4,
        'frame_outline_3d': [[4.0, 0.7, 0.0], [4.0, 0.7, 2.0], [4.0, -0.7, 2.0], [4.0, -0.7, 0.0]],
    }
    id2 = obs.record_transparent_hypothesis(
        None, state='glass_hypothesis', packet=packet2, capture=capture2,
        keyframe_id='v2', geometry=geom2, poses=poses_after,
    )
    assert id2 == id1
    assert len(obs.entries) == 1

    # Add a second distinct door so we have >=2 entries, then verify projected_preview() and add() call snapshot() ONCE.
    geom3 = {
        'x': 8.0, 'y': 3.0, 'yaw': 0.0, 'width_m': 1.4,
        'frame_outline_3d': [[8.0, 3.7, 0.0], [8.0, 3.7, 2.0], [8.0, 2.3, 2.0], [8.0, 2.3, 0.0]],
    }
    obs.record_transparent_hypothesis(
        None, state='glass_hypothesis', packet=packet2, capture=capture2,
        keyframe_id='v3', geometry=geom3, poses=poses_after,
    )
    assert len(obs.entries) == 2

    orig_snapshot = obs.snapshot
    snap_calls = []

    def counting_snapshot(*args, **kwargs):
        snap_calls.append((args, kwargs))
        return orig_snapshot(*args, **kwargs)

    obs.snapshot = counting_snapshot
    obs.projected_preview(packet2, capture2, poses=poses_after, localized=True)
    assert len(snap_calls) == 1, f'Expected 1 snapshot() call in projected_preview, got {len(snap_calls)}'

    snap_calls.clear()
    fake_support = {
        'position': [4.0, 0.0, 1.0],
        'normal': [-1.0, 0.0, 0.0],
        'surface_outline_3d': geom2['frame_outline_3d'],
        'surface_width_m': 1.4,
        'surface_height_m': 2.0,
        'plane_fit': 'ransac',
        'plane_inlier_fraction': 0.95,
        'depth_is_door_surface': True,
    }
    proposals = [
        {'state': 'closed', 'bbox': [0.2, 0.1, 0.8, 0.9], 'kind': 'sliding'},
        {'state': 'closed', 'bbox': [0.2, 0.1, 0.8, 0.9], 'kind': 'sliding'},
        {'state': 'closed', 'bbox': [0.2, 0.1, 0.8, 0.9], 'kind': 'sliding'},
    ]
    with patch('nara_closed_doors.surface_support', return_value=fake_support):
        obs.add(proposals, packet2, capture2, 'v4', poses=poses_after)
    assert len(snap_calls) == 1, f'Expected 1 snapshot() call in add() across 3 proposals, got {len(snap_calls)}'


def test_exploration_latched_stops_post_recovery_pose_fault_and_none_grid():
    now = time.monotonic()
    # 1. Full latched-stop status set rejected in start().
    for status in ('estop', 'estop_handshake_required', 'gateway_watchdog_latched', 'rogue_cmd_vel_publisher'):
        node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=1,
            stop_requested=False,
            scan_times={'front': now, 'rear': now},
            safety_bridge_time=now,
            safety_bridge_status=status,
            bridge_ack_enabled=True,
            bridge_ack_epoch=1,
            bridge_ack_time=now,
            navigation=SimpleNamespace(active=False, snapshot=lambda: {'server_ready': True, 'grid': {}, 'map_to_odom': {}}),
        )
        svc = ExplorationService(node, lambda: 'model')
        ok, _ = svc.start(expected_epoch=1)
        assert ok is False

    # 2. _backoff() returns False cleanly when grid is None (no AttributeError).
    node_none = SimpleNamespace(
        lock=threading.RLock(),
        motion_epoch=1,
        stop_requested=False,
        navigation=SimpleNamespace(active=False, lock=threading.RLock(), grid=None, meta=None),
        publish_twist=Mock(return_value=False),
    )
    svc_none = ExplorationService(node_none, lambda: 'model')
    svc_none._pose = lambda: (0.0, 0.0, 0.0)
    assert svc_none._backoff(1, threading.Event()) is False

    # 3. Post-recovery _pose() failure enters localization_fault instead of crashing _run() as failed.
    clock = [100.0]
    recovery_ran = [False]
    statuses_seen = []

    def flaky_pose():
        if recovery_ran[0]:
            recovery_ran[0] = False
            raise RuntimeError('transient TF loss after recovery')
        return (0.0, 0.0, 0.0)

    nav_states = iter([
        {'active': False, 'status': 'idle'},
        {'active': False, 'status': 'failed'},
    ])
    node_rec = SimpleNamespace(
        lock=threading.RLock(),
        motion_epoch=1,
        stop_requested=False,
        safety_bridge_time=clock[0],
        safety_bridge_status='ready',
        scan_times={'front': clock[0], 'rear': clock[0]},
        navigation=SimpleNamespace(
            lock=threading.RLock(),
            active=False,
            grid=np.zeros((10, 10), dtype=np.int16),
            meta={'origin': [0.0, 0.0], 'resolution': 1.0},
            snapshot=lambda: next(nav_states, {'active': False, 'status': 'idle'}),
            cancel=Mock(),
        ),
        mapping=SimpleNamespace(memory=SimpleNamespace(investigation_mask=lambda *a: (None, None))),
        stop_robot=Mock(),
        publish_twist=Mock(),
    )

    class BoundedEvent:
        def __init__(self, max_ticks=6):
            self.ticks = 0
            self.max_ticks = max_ticks

        def wait(self, sec):
            self.ticks += 1
            clock[0] += sec
            node_rec.safety_bridge_time = clock[0]
            node_rec.scan_times = {'front': clock[0], 'rear': clock[0]}
            return self.ticks >= self.max_ticks

        def is_set(self):
            return self.ticks >= self.max_ticks

    svc_rec = ExplorationService(node_rec, lambda: 'model')
    orig_update = svc_rec.update

    def track_update(**kw):
        if 'status' in kw:
            statuses_seen.append(kw['status'])
        return orig_update(**kw)

    svc_rec.update = track_update
    svc_rec._pose = flaky_pose

    def run_recovery(*_a):
        recovery_ran[0] = True
        return False

    svc_rec.recovery = SimpleNamespace(run=run_recovery, last={})
    svc_rec.graph = SimpleNamespace(
        invoke=lambda s: {'goal': {'x': 1.0, 'y': 0.0, 'yaw': 0.0, 'kind': 'survey', 'path_estimate_m': 1.0}, 'accepted': True, 'reason': 'ok'}
    )
    with patch('nara_exploration.time.monotonic', side_effect=lambda: clock[0]):
        svc_rec._run(1, BoundedEvent(max_ticks=5))
    assert 'recovering' in statuses_seen
    assert 'localization_fault' in statuses_seen
    assert 'failed' not in statuses_seen

    # 4. _run() handles navigation.grid is None cleanly without crashing.
    node_rec.navigation.grid = None
    node_rec.navigation.meta = None
    statuses_none = []
    svc_none_run = ExplorationService(node_rec, lambda: 'model')
    orig_u2 = svc_none_run.update
    svc_none_run.update = lambda **kw: (statuses_none.append(kw['status']) if 'status' in kw else None, orig_u2(**kw))[1]
    svc_none_run._pose = lambda: (0.0, 0.0, 0.0)
    with patch('nara_exploration.time.monotonic', side_effect=lambda: clock[0]):
        svc_none_run._run(1, BoundedEvent(max_ticks=3))
    assert 'waiting_for_safe_goal' in statuses_none
    assert 'failed' not in statuses_none

    # 5. _run() terminates with safety_fault on all latched-stop bridge statuses.
    for status in ('estop_handshake_required', 'gateway_watchdog_latched', 'rogue_cmd_vel_publisher'):
        clock_s = [200.0]
        node_s = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=1,
            stop_requested=False,
            safety_bridge_time=clock_s[0],
            safety_bridge_status=status,
            scan_times={'front': clock_s[0], 'rear': clock_s[0]},
            navigation=SimpleNamespace(lock=threading.RLock(), active=False, grid=None, meta=None, snapshot=lambda: {'active': False}, cancel=Mock()),
            mapping=SimpleNamespace(memory=SimpleNamespace(investigation_mask=lambda *a: (None, None))),
            stop_robot=Mock(),
            publish_twist=Mock(),
        )
        svc_s = ExplorationService(node_s, lambda: 'model')
        ev_s = SimpleNamespace(
            wait=lambda sec: (clock_s.__setitem__(0, clock_s[0] + 2.0), False)[1],
            is_set=lambda: False,
        )
        with patch('nara_exploration.time.monotonic', side_effect=lambda: clock_s[0]):
            svc_s._run(1, ev_s)
        assert svc_s.snapshot()['status'] == 'safety_fault'


def test_semantic_and_visit_memory_evicted_keyframe_unlocked_persist_and_single_write():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'memory.json'
        sm = SemanticMemory(path=path, map_id='m1')

        # Verify add() AND persist() release self.lock before json.dumps / disk I/O!
        lock_free_during_dumps = []
        orig_dumps = __import__('json').dumps

        def probe_dumps(*args, **kwargs):
            def _try():
                got = sm.lock.acquire(blocking=False)
                if got:
                    sm.lock.release()
                lock_free_during_dumps.append(got)
            t = threading.Thread(target=_try)
            t.start()
            t.join(timeout=1.0)
            return orig_dumps(*args, **kwargs)

        with patch('nara_semantic_memory.json.dumps', side_effect=probe_dumps):
            sm.add(
                {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map'},
                {'room_type': 'sala', 'description': 'd', 'visible_labels': []},
                [], 'YWJj', 'model', 1.0,
            )
            sm.persist()
        assert lock_free_during_dumps == [True, True], f'self.lock was held during JSON serialization: {lock_free_during_dumps}'

        # Evicted / missing keyframe returns None cleanly instead of raising StopIteration.
        assert sm.complete_frame('view-999999', {'room_type': 'sala', 'description': 'd', 'visible_labels': []}, [], 'm') is None

        # VisitMemory.add() must persist ONCE (not twice), and VisitMemory.complete_frame handles evicted keyframes.
        vpath = Path(tmp) / 'visit.json'
        vm = VisitMemory(path=vpath, map_id='m1')
        persist_calls = []
        orig_persist = vm.persist
        vm.persist = lambda: (persist_calls.append(1), orig_persist())[1]
        vm.add(
            {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map', 'stamp_s': 1.0},
            {'room_type': 'sala', 'description': 'd', 'visible_labels': []},
            [], 'YWJj', 'model', 1.0,
        )
        assert len(persist_calls) == 1, f'Expected 1 persist() in VisitMemory.add, got {len(persist_calls)}'
        assert vm.complete_frame('view-999999', {'room_type': 'sala', 'description': 'd', 'visible_labels': []}, [], 'm') is None


# ---------------------------------------------------------------------------
# Round-1 adversarial concurrency, advancing-clock & split-brain regressions
# ---------------------------------------------------------------------------

def _make_advancing_bridge(clock_ref, ros_ns_ref, *, odom_tf_fresh=None):
    t0 = clock_ref[0]
    ns0 = ros_ns_ref[0]

    def _tf_lookup(_odom, _base, _t):
        stamp_ns = ros_ns_ref[0] if odom_tf_fresh is None else odom_tf_fresh[0]
        return SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)),
            transform=SimpleNamespace(
                translation=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
        )

    return SimpleNamespace(
        lock=threading.RLock(),
        _final_pub_lock=threading.Lock(),
        estop=False,
        latch_reason='estop',
        lease=t0,
        safe_time=t0,
        raw_time=t0,
        raw_zero=False,
        motion_requested_since=t0,
        epoch=5,
        revoked_epoch=4,
        command=Twist(),
        scans={'front': t0, 'rear': t0},
        points={'front': [], 'rear': []},
        odom_required=True,
        odom_tf_required=odom_tf_fresh is not None,
        odom_time=t0,
        odom_frame='odom',
        base='base',
        tf=SimpleNamespace(lookup_transform=_tf_lookup),
        ros_clock_ns=lambda: ros_ns_ref[0],
        source_stamps={'odom': ns0, 'scan_front': ns0, 'scan_rear': ns0},
        max_sensor_age_s=0.5,
        max_odom_age_s=0.5,
        arm_interlock=None,
        assisted_traction=None,
        final=Mock(),
        status=Mock(),
        ack=Mock(),
    )


def test_safety_bridge_advancing_clock_concurrent_sensors_and_stalled_request():
    # (a) Concurrent on_odom / on_scan during unlocked adapter.request() MUST NOT cause false watchdog abort.
    clock = [100.0]
    ros_ns = [100_000_000_000]
    bridge = _make_advancing_bridge(clock, ros_ns)

    class ConcurrentSensorAdapter:
        active = True

        def __init__(self):
            self.interrupted = []

        def request(self, _epoch):
            # Simulate concurrent 50 Hz odom + 20 Hz scan callbacks advancing clock & stamps while unlocked.
            clock[0] += 0.02
            ros_ns[0] += 20_000_000
            with bridge.lock:
                bridge.odom_time = clock[0]
                bridge.scans['front'] = clock[0]
                bridge.scans['rear'] = clock[0]
                bridge.source_stamps['odom'] = ros_ns[0]
                bridge.source_stamps['scan_front'] = ros_ns[0]
                bridge.source_stamps['scan_rear'] = ros_ns[0]
            return 0.04, 'ready'

        def interrupt(self, reason):
            self.interrupted.append(reason)

    adapter_ok = ConcurrentSensorAdapter()
    bridge.assisted_traction = adapter_ok
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.tick(bridge)
    assert bridge.final.publish.call_args.args[0].linear.x == pytest.approx(0.04)
    assert bridge.status.publish.call_args.args[0].data == 'ready'
    assert adapter_ok.interrupted == []

    # (b1) Stalled adapter.request() (+0.60 s) MUST fail closed on expired lease (gateway_watchdog).
    clock_b = [200.0]
    ros_ns_b = [200_000_000_000]
    bridge_b = _make_advancing_bridge(clock_b, ros_ns_b)

    class StalledLeaseAdapter:
        active = True

        def __init__(self):
            self.interrupted = []

        def request(self, _epoch):
            clock_b[0] += 0.60
            ros_ns_b[0] += 600_000_000
            return 0.04, 'ready'

        def interrupt(self, reason):
            self.interrupted.append(reason)

    stalled_lease = StalledLeaseAdapter()
    bridge_b.assisted_traction = stalled_lease
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock_b[0]):
        SafetyNavigationBridge.tick(bridge_b)
    assert bridge_b.final.publish.call_args.args[0].linear.x == 0.0
    assert bridge_b.status.publish.call_args.args[0].data == 'gateway_watchdog'
    assert stalled_lease.interrupted == ['gateway_watchdog']

    # (b2) Stalled adapter.request() with fresh lease but expired scans MUST fail closed (sensor_watchdog).
    clock_s = [300.0]
    ros_ns_s = [300_000_000_000]
    bridge_s = _make_advancing_bridge(clock_s, ros_ns_s)

    class StalledScanAdapter:
        active = True

        def __init__(self):
            self.interrupted = []

        def request(self, _epoch):
            clock_s[0] += 0.60
            ros_ns_s[0] += 600_000_000
            with bridge_s.lock:
                bridge_s.lease = clock_s[0]
            return 0.04, 'ready'

        def interrupt(self, reason):
            self.interrupted.append(reason)

    stalled_scan = StalledScanAdapter()
    bridge_s.assisted_traction = stalled_scan
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock_s[0]):
        SafetyNavigationBridge.tick(bridge_s)
    assert bridge_s.final.publish.call_args.args[0].linear.x == 0.0
    assert bridge_s.status.publish.call_args.args[0].data == 'sensor_watchdog'
    assert stalled_scan.interrupted == ['sensor_watchdog']

    # (b3) Stalled adapter.request() where odom TF expires MUST fail closed (odom_tf_watchdog).
    clock_tf = [400.0]
    ros_ns_tf = [400_000_000_000]
    tf_stamp_ns = [400_000_000_000]
    bridge_tf = _make_advancing_bridge(clock_tf, ros_ns_tf, odom_tf_fresh=tf_stamp_ns)

    class StalledTfAdapter:
        active = True

        def __init__(self):
            self.interrupted = []

        def request(self, _epoch):
            clock_tf[0] += 0.60
            ros_ns_tf[0] += 600_000_000
            with bridge_tf.lock:
                bridge_tf.lease = clock_tf[0]
                bridge_tf.odom_time = clock_tf[0]
                bridge_tf.scans['front'] = clock_tf[0]
                bridge_tf.scans['rear'] = clock_tf[0]
                bridge_tf.source_stamps = {'odom': ros_ns_tf[0], 'scan_front': ros_ns_tf[0], 'scan_rear': ros_ns_tf[0]}
            return 0.04, 'ready'

        def interrupt(self, reason):
            self.interrupted.append(reason)

    stalled_tf = StalledTfAdapter()
    bridge_tf.assisted_traction = stalled_tf
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock_tf[0]):
        SafetyNavigationBridge.tick(bridge_tf)
    assert bridge_tf.final.publish.call_args.args[0].linear.x == 0.0
    assert bridge_tf.status.publish.call_args.args[0].data == 'odom_tf_watchdog'
    assert stalled_tf.interrupted == ['odom_tf_watchdog']


def test_safety_bridge_toctou_races_across_adapter_request_limit_velocity_and_final_pub():
    # 1. Epoch change, adapter swap, and adapter.request() exception during unlocked request().
    for case in ('epoch', 'swap', 'exception'):
        clock = [500.0]
        ros_ns = [500_000_000_000]
        bridge = _make_advancing_bridge(clock, ros_ns)

        class RaceAdapter:
            active = True

            def __init__(self):
                self.interrupted = []

            def request(self, _epoch):
                if case == 'epoch':
                    with bridge.lock:
                        bridge.epoch = 6
                    return 0.04, 'ready'
                if case == 'swap':
                    with bridge.lock:
                        bridge.assisted_traction = SimpleNamespace(active=False)
                    return 0.04, 'ready'
                raise RuntimeError('sensor driver crashed')

            def interrupt(self, reason):
                self.interrupted.append(reason)

        ad = RaceAdapter()
        bridge.assisted_traction = ad
        with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
            SafetyNavigationBridge.tick(bridge)
        assert bridge.final.publish.call_args.args[0].linear.x == 0.0
        if case == 'epoch':
            assert bridge.status.publish.call_args.args[0].data == 'assistance_interrupted'
            assert ad.interrupted == ['epoch_changed']
        elif case == 'swap':
            assert bridge.status.publish.call_args.args[0].data == 'assistance_interrupted'
        else:
            assert bridge.status.publish.call_args.args[0].data == 'assistance_feedback_invalid'

    # 2. Adapter deactivation or swap during unlocked limit_velocity() MUST zero assisted velocity.
    for mut in ('deactivate', 'swap_none'):
        clock = [600.0]
        ros_ns = [600_000_000_000]
        bridge = _make_advancing_bridge(clock, ros_ns)

        class ActiveAdapter:
            def __init__(self):
                self.active = True
                self.interrupted = []

            def request(self, _epoch):
                return 0.04, 'ready'

            def interrupt(self, reason):
                self.interrupted.append(reason)

        ad = ActiveAdapter()
        bridge.assisted_traction = ad

        def mutating_limit(_pts, vx, wz):
            if mut == 'deactivate':
                ad.active = False
            else:
                bridge.assisted_traction = None
            return vx, wz, 'clear'

        with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]), \
             patch('core.safety_bridge.limit_velocity', side_effect=mutating_limit):
            SafetyNavigationBridge.tick(bridge)
        assert bridge.final.publish.call_args.args[0].linear.x == 0.0
        assert bridge.status.publish.call_args.args[0].data == 'assistance_interrupted'

    # 3. Adapter becoming active during unlocked limit_velocity() in normal mode MUST zero normal motion.
    clock = [700.0]
    ros_ns = [700_000_000_000]
    bridge = _make_advancing_bridge(clock, ros_ns)
    normal_cmd = Twist()
    normal_cmd.linear.x = 0.20
    bridge.command = normal_cmd
    emerged = SimpleNamespace(active=False, interrupt=Mock())
    bridge.assisted_traction = emerged

    def activate_during_limit(_pts, vx, wz):
        emerged.active = True
        return vx, wz, 'clear'

    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]), \
         patch('core.safety_bridge.limit_velocity', side_effect=activate_during_limit):
        SafetyNavigationBridge.tick(bridge)
    assert bridge.final.publish.call_args.args[0].linear.x == 0.0
    assert bridge.status.publish.call_args.args[0].data == 'assistance_waiting'

    # 4. Adapter deactivated between second bridge.lock release and _final_pub_lock MUST still zero output.
    clock2 = [750.0]
    ros_ns2 = [750_000_000_000]
    bridge2 = _make_advancing_bridge(clock2, ros_ns2)

    class LateDeactivateAdapter:
        def __init__(self):
            self.active = True

        def request(self, _epoch):
            return 0.04, 'ready'

        def interrupt(self, _reason):
            pass

    ad2 = LateDeactivateAdapter()
    bridge2.assisted_traction = ad2

    class DeactivatingFinalLock:
        def __enter__(self):
            ad2.active = False
            return self

        def __exit__(self, *args):
            return False

    bridge2._final_pub_lock = DeactivatingFinalLock()
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock2[0]):
        SafetyNavigationBridge.tick(bridge2)
    assert bridge2.final.publish.call_args.args[0].linear.x == 0.0
    assert bridge2.status.publish.call_args.args[0].data == 'assistance_interrupted'


def test_manual_pull_adapter_read_measurements_advancing_clock_concurrent_odom_and_stall():
    clock = [200.0]
    node, adapter, scene = _make_adapter_harness(clock)
    adapter.begin_manual_grip('alice', 'door-1', scene, 11, distance_m=0.30)

    # (a) Concurrent 50 Hz odom + scan arriving while nav.snapshot() runs MUST NOT fail with negative age.
    def nav_snap_with_concurrent_odom():
        clock[0] += 0.02
        with node.lock:
            node.odom_received = clock[0]
            node.scan_times['front'] = clock[0]
            node.scan_times['rear'] = clock[0]
        return {'active': False, 'token': 11}

    node.navigation.snapshot = nav_snap_with_concurrent_odom
    sample = adapter.read_measurements()
    assert sample['at'] == pytest.approx(200.02)
    assert sample['scene']['navigation_token'] == 11

    # (b) Stalled nav.snapshot() (+0.25 s with no fresh odom) MUST fail closed as stale odom.
    def stalled_nav_snap():
        clock[0] += 0.25
        return {'active': False, 'token': 11}

    node.navigation.snapshot = stalled_nav_snap
    with pytest.raises(ValueError, match='Odometry measurement stale'):
        adapter.read_measurements()


def test_manual_pull_adapter_sync_wedge_paths_and_misaligned_direction_none():
    # 1. _sync_release_confirmed() after completed segment with changed map_id MUST NOT wedge FSM in RELEASING_ARM!
    clock1 = [100.0]
    _, adapter1, scene1 = _make_adapter_harness(clock1)
    adapter1.begin_manual_grip('alice', 'door-1', scene1, 11, distance_m=0.30)
    for _ in range(5):
        adapter1.observe_wrench(force_n=1.0, torque_nm=0.1, hand_error_m=0.01, grip=True)
        clock1[0] += 0.08
    c1 = adapter1.session.context('alice', scene1)
    c2 = adapter1.session.apply('alice', scene1, c1['operation_id'], c1['revision'], 'confirm_grip')
    c3 = adapter1.session.apply('alice', scene1, c2['operation_id'], c2['revision'], 'authorize_pull')
    adapter1.session.tick(scene1, travel_m=0.0, opening_m=0.0, clearance_ok=True, direction_ok=True)
    adapter1.session.tick({**scene1, 'pose': [1.31, 2.0, 0.0]}, travel_m=0.31, opening_m=0.31, clearance_ok=True, direction_ok=True)
    assert adapter1.fsm.state == AssistedDoorState.PULLING_SEGMENT
    assert adapter1.fsm.segment_complete is True

    # Map changed before confirm_release(): FSM must cleanly terminate in VETOED with arm_deployed=False.
    changed_scene1 = {**scene1, 'map_id': 'map-changed-after-pull', 'pose': [1.31, 2.0, 0.0]}
    snap_after = adapter1.confirm_release(
        'alice', changed_scene1, c3['operation_id'], separated=True, retracted=True, base_stopped=True,
    )
    assert adapter1.session.active is False
    assert adapter1.fsm.arm_deployed is False
    assert adapter1.fsm.state == AssistedDoorState.VETOED
    assert snap_after['state'] == 'VETOED'
    # Subsequent mission recovers cleanly (not permanently wedged).
    reply_next = adapter1.begin_manual_grip('alice', 'door-2', changed_scene1, 11, distance_m=0.30)
    assert 'Segure o puxador' in reply_next
    assert adapter1.session.active is True

    # 2. _sync_prepare_next_segment() failure on continue_pull rolls back BOTH session and FSM (zero split-brain).
    clock2 = [200.0]
    _, adapter2, scene2 = _make_adapter_harness(clock2)
    adapter2.begin_manual_grip('alice', 'door-1', scene2, 11, distance_m=0.30)
    for _ in range(5):
        adapter2.observe_wrench(force_n=1.0, torque_nm=0.1, hand_error_m=0.01, grip=True)
        clock2[0] += 0.08
    d1 = adapter2.session.context('alice', scene2)
    d2 = adapter2.session.apply('alice', scene2, d1['operation_id'], d1['revision'], 'confirm_grip')
    adapter2.session.apply('alice', scene2, d2['operation_id'], d2['revision'], 'authorize_pull')
    adapter2.session.tick(scene2, travel_m=0.0, opening_m=0.0, clearance_ok=True, direction_ok=True)
    adapter2.session.tick({**scene2, 'pose': [1.31, 2.0, 0.0]}, travel_m=0.31, opening_m=0.31, clearance_ok=True, direction_ok=True)
    d_done = adapter2.session.context('alice', {**scene2, 'pose': [1.31, 2.0, 0.0]})
    with patch.object(adapter2.fsm, 'prepare_next_segment', side_effect=ValueError('fsm prepare failed')):
        with pytest.raises(ValueError, match='fsm prepare failed'):
            adapter2.session.apply('alice', {**scene2, 'pose': [1.31, 2.0, 0.0], 'base_stationary': True},
                                   d_done['operation_id'], d_done['revision'], 'continue_pull')
    assert adapter2.session.pull.state == 'interrupted'
    assert adapter2.fsm.state == AssistedDoorState.RELEASING_ARM

    # 3. _sync_choice('confirm_grip') when FSM is in RELEASING_ARM raises ValueError and interrupts session.
    clock3 = [300.0]
    _, adapter3, scene3 = _make_adapter_harness(clock3)
    adapter3.begin_manual_grip('alice', 'door-1', scene3, 11, distance_m=0.30)
    for _ in range(5):
        adapter3.observe_wrench(force_n=1.0, torque_nm=0.1, hand_error_m=0.01, grip=True)
        clock3[0] += 0.08
    adapter3.fsm.veto('external_fault', 'vetoed before confirm')
    assert adapter3.fsm.state == AssistedDoorState.RELEASING_ARM
    e1 = adapter3.session.context('alice', scene3)
    with pytest.raises(ValueError, match='Cannot confirm grip from FSM state RELEASING_ARM'):
        adapter3.session.apply('alice', scene3, e1['operation_id'], e1['revision'], 'confirm_grip')
    assert adapter3.session.pull.state == 'interrupted'
    assert adapter3.fsm.state == AssistedDoorState.RELEASING_ARM

    # 4. Misaligned pose with direction_ok=None MUST fail closed (0.0 m/s, interrupted + RELEASING_ARM).
    clock4 = [400.0]
    _, adapter4, scene4 = _make_adapter_harness(clock4)
    adapter4.begin_manual_grip('alice', 'door-1', scene4, 11, distance_m=0.30)
    for _ in range(5):
        adapter4.observe_wrench(force_n=1.0, torque_nm=0.1, hand_error_m=0.01, grip=True)
        clock4[0] += 0.08
    f1 = adapter4.session.context('alice', scene4)
    f2 = adapter4.session.apply('alice', scene4, f1['operation_id'], f1['revision'], 'confirm_grip')
    adapter4.session.apply('alice', scene4, f2['operation_id'], f2['revision'], 'authorize_pull')
    # Lateral drift 0.20 m (> 0.025 m tolerance) with direction_ok=None.
    misaligned = {**scene4, 'pose': [1.05, 2.20, 0.0]}
    spd_mis = adapter4.session.tick(misaligned, opening_m=0.05, clearance_ok=True, direction_ok=None)
    assert spd_mis == 0.0
    assert adapter4.session.pull.state == 'interrupted'
    assert adapter4.fsm.state == AssistedDoorState.RELEASING_ARM


def test_semantic_memory_out_of_order_persist_and_tmp_cleanup_and_optional_guards():
    import json

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'ordered.json'
        sm = SemanticMemory(path=path, map_id='m1')
        sm.add(
            {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map'},
            {'room_type': 'sala', 'description': 'first', 'visible_labels': []},
            [], 'YWJj', 'model', 1.0,
        )

        # Simulate out-of-order persist: Thread 1 captures seq=2, pauses inside json.dumps;
        # Thread 2 adds a newer frame (seq=3) and persists; Thread 1 resumes and MUST NOT clobber seq=3!
        t1_in_dumps = threading.Event()
        release_t1 = threading.Event()
        orig_dumps = json.dumps
        t1_ident = [None]

        def slow_first_dumps(obj, *args, **kwargs):
            if threading.get_ident() == t1_ident[0]:
                t1_in_dumps.set()
                release_t1.wait(timeout=2.0)
            return orig_dumps(obj, *args, **kwargs)

        with patch('nara_semantic_memory.json.dumps', side_effect=slow_first_dumps):
            def run_t1():
                t1_ident[0] = threading.get_ident()
                sm.persist()

            t1 = threading.Thread(target=run_t1)
            t1.start()
            assert t1_in_dumps.wait(timeout=2.0)
            sm.add(
                {'x': 1.5, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map'},
                {'room_type': 'sala', 'description': 'second-newer', 'visible_labels': []},
                [], 'YWJj', 'model', 2.0,
            )
            release_t1.set()
            t1.join(timeout=2.0)
            assert not t1.is_alive()

        on_disk = json.loads(path.read_text(encoding='utf-8'))
        assert len(on_disk['keyframes']) == 2
        assert on_disk['keyframes'][-1]['description'] == 'second-newer'

        # Disk failure during replace() MUST clean up orphan .tmp file.
        with patch.object(Path, 'replace', side_effect=OSError('ENOSPC')):
            with pytest.raises(OSError, match='ENOSPC'):
                sm.persist()
        assert not path.with_suffix('.tmp').exists()

    # Optional guards: non-finite width_m in record_transparent_hypothesis & non-numeric camera_pair_skew_s in knee_space.
    k = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    depth = np.full((120, 160), 2.0, dtype=float)
    tf = np.eye(4)
    obs = ClosedDoorObservations(clock=lambda: 11.0)
    did = obs.record_transparent_hypothesis(
        None, state='glass_hypothesis', packet=(rgb, depth, k, tf, 10.0, 10.5),
        capture={'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'frame_id': 'map'},
        keyframe_id='v1', geometry={'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'width_m': float('nan')},
    )
    assert did is not None
    assert obs.snapshot()[0]['surface_width_m'] == 1.0

    goal = {'x': 1.0, 'y': 0.0, 'yaw': 0.0, 'standoff_m': 0.26, 'table_height_m': 0.78}
    ks = knee_space(goal, None, camera_pair_skew_s='bad-skew')
    assert ks['camera_pair_skew_s'] is None and ks['status'] == 'unknown'


# ---------------------------------------------------------------------------
# Critical #8, #9 + FSM NaN + Dead Code Adversarial Regressions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'stall_fault,expected_status',
    [
        ('lease_expired', 'gateway_watchdog'),
        ('lease_hard_latched', 'gateway_watchdog_latched'),
        ('scan_expired', 'sensor_watchdog'),
        ('odom_expired', 'odom_watchdog'),
        ('odom_tf_expired', 'odom_tf_watchdog'),
        ('safe_cmd_expired', 'command_watchdog'),
        ('raw_cmd_expired', 'raw_command_watchdog'),
        ('rogue_pub_emerged', 'rogue_cmd_vel_publisher'),
        ('arm_stale', 'arm_feedback_stale'),
    ],
)
def test_safety_bridge_post_limit_velocity_stall_revalidates_all_watchdogs_fail_closed(stall_fault, expected_status):
    from core.manual_pull import ArmEnvelopeInterlock

    clock = [1000.0]
    ros_ns = [1_000_000_000_000]
    tf_ns = [1_000_000_000_000]
    bridge = _make_advancing_bridge(clock, ros_ns, odom_tf_fresh=tf_ns)
    cmd = Twist()
    cmd.linear.x = 0.20
    bridge.command = cmd
    bridge._last_pub_check = clock[0]
    bridge._rogue_cmd_vel = False

    if stall_fault == 'arm_stale':
        bridge.arm_interlock = ArmEnvelopeInterlock(required=True, clock=lambda: clock[0], max_age_s=0.4)
        bridge.arm_interlock.observe(ArmEnvelopeInterlock.names, [0.0, 0.0, -math.pi / 2, 0.0])

    def stalled_limit_velocity(_pts, vx, wz):
        dt = 1.60 if stall_fault == 'lease_hard_latched' else 0.55
        if stall_fault == 'lease_hard_latched':
            bridge.watchdog_since = clock[0]
        clock[0] += dt
        ros_ns[0] += int(dt * 1_000_000_000)

        # Keep every non-target channel fresh so we isolate the exact target watchdog!
        if stall_fault not in ('lease_expired', 'lease_hard_latched'):
            bridge.lease = clock[0]
        if stall_fault != 'scan_expired':
            bridge.scans['front'] = clock[0]
            bridge.scans['rear'] = clock[0]
            bridge.source_stamps['scan_front'] = ros_ns[0]
            bridge.source_stamps['scan_rear'] = ros_ns[0]
        if stall_fault != 'odom_expired':
            bridge.odom_time = clock[0]
            bridge.source_stamps['odom'] = ros_ns[0]
        if stall_fault != 'odom_tf_expired':
            tf_ns[0] = ros_ns[0]
        if stall_fault != 'safe_cmd_expired':
            bridge.safe_time = clock[0]
        else:
            bridge.raw_time = clock[0]
        if stall_fault != 'raw_cmd_expired':
            bridge.raw_time = clock[0]
        if stall_fault == 'rogue_pub_emerged':
            bridge._last_pub_check = 0.0
            bridge.get_publishers_info_by_topic = lambda _topic: [object(), object()]
        return vx, wz, 'clear'

    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]), \
         patch('core.safety_bridge.limit_velocity', side_effect=stalled_limit_velocity):
        SafetyNavigationBridge.tick(bridge)

    pub = bridge.final.publish.call_args.args[0]
    assert (pub.linear.x, pub.angular.z) == (0.0, 0.0)
    assert bridge.status.publish.call_args.args[0].data == expected_status
    assert bridge.last_veto is not None and bridge.last_veto['code'] == expected_status


def test_safety_bridge_final_pub_lock_stall_revalidates_freshness_before_publish():
    clock = [2000.0]
    ros_ns = [2_000_000_000_000]
    bridge = _make_advancing_bridge(clock, ros_ns)
    cmd = Twist()
    cmd.linear.x = 0.18
    bridge.command = cmd

    class StallingFinalLock:
        def __enter__(self):
            # Stall 0.60 s right before _final_pub_lock enters; scans & lease go stale!
            clock[0] += 0.60
            ros_ns[0] += 600_000_000
            bridge.lease = clock[0]  # keep lease fresh so scan staleness is tested under _final_pub_lock
            return self

        def __exit__(self, *args):
            return False

    bridge._final_pub_lock = StallingFinalLock()
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.tick(bridge)

    pub = bridge.final.publish.call_args.args[0]
    assert (pub.linear.x, pub.angular.z) == (0.0, 0.0)
    assert bridge.status.publish.call_args.args[0].data == 'sensor_watchdog'
    assert bridge.last_veto is not None and bridge.last_veto['code'] == 'sensor_watchdog'


def test_safety_bridge_rogue_publisher_exception_fails_closed_and_throttles_logs():
    from core.safety_bridge import _check_rogue_cmd_vel_publisher

    logger = Mock()
    clock = [100.0]
    ros_ns = [100_000_000_000]
    bridge = _make_advancing_bridge(clock, ros_ns)
    bridge.ns = '/noblenara/alfa'
    bridge.get_logger = lambda: logger
    cmd = Twist()
    cmd.linear.x = 0.15
    bridge.command = cmd

    # 1. Exception from clean state (_rogue_cmd_vel=False) MUST fail closed (True), NEVER return False!
    bridge._rogue_cmd_vel = False
    bridge._last_pub_check = 0.0
    bridge.get_publishers_info_by_topic = Mock(side_effect=RuntimeError('rmw graph unavailable'))
    assert _check_rogue_cmd_vel_publisher(bridge, clock[0]) is True
    assert bridge._rogue_cmd_vel is True
    assert logger.error.call_count == 1

    # Full tick with failing publisher query publishes 0.0 and emits rogue_cmd_vel_publisher veto.
    bridge._last_pub_check = 0.0
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.tick(bridge)
    assert bridge.final.publish.call_args.args[0].linear.x == 0.0
    assert bridge.status.publish.call_args.args[0].data == 'rogue_cmd_vel_publisher'
    # Error log is throttled within 5.0 s window!
    assert logger.error.call_count == 1

    # 2. After 6.0 s, another exception still keeps _rogue_cmd_vel=True and logs once more.
    clock[0] += 6.0
    assert _check_rogue_cmd_vel_publisher(bridge, clock[0]) is True
    assert logger.error.call_count == 2

    # 3. Recovery once RMW graph succeeds with single authorized publisher.
    clock[0] += 1.0
    bridge.get_publishers_info_by_topic = Mock(return_value=[object()])
    assert _check_rogue_cmd_vel_publisher(bridge, clock[0]) is False
    assert bridge._rogue_cmd_vel is False


def test_safety_bridge_on_joint_states_commits_stamp_only_after_observe_succeeds_and_on_scan_logs():
    from sensor_msgs.msg import JointState
    from core.manual_pull import ArmEnvelopeInterlock

    clock = [300.0]
    ros_ns = [300_000_000_000]
    logger = Mock()
    bridge = _make_advancing_bridge(clock, ros_ns)
    bridge.get_logger = lambda: logger
    real_arm = ArmEnvelopeInterlock(required=True, clock=lambda: clock[0])
    bridge.arm_interlock = real_arm

    def _js(stamp_ns, positions, names=None):
        msg = JointState()
        msg.name = list(ArmEnvelopeInterlock.names if names is None else names)
        msg.position = list(positions)
        msg.header.stamp.sec = int(stamp_ns // 1_000_000_000)
        msg.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
        return msg

    # 1. NaN positions or mismatched lengths MUST NOT commit source_stamps['joint_states'], and force retracted=False!
    real_arm.retracted = True
    SafetyNavigationBridge.on_joint_states(bridge, _js(ros_ns[0], [float('nan'), 0.0, -math.pi / 2, 0.0]))
    assert 'joint_states' not in bridge.source_stamps
    assert real_arm.retracted is False

    SafetyNavigationBridge.on_joint_states(bridge, _js(ros_ns[0], [0.0]))  # len mismatch
    assert 'joint_states' not in bridge.source_stamps

    # 2. Exception inside arm.observe MUST NOT commit source_stamps['joint_states']!
    with patch.object(real_arm, 'observe', side_effect=RuntimeError('joint decoder fault')):
        with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
            SafetyNavigationBridge.on_joint_states(bridge, _js(ros_ns[0], [0.0, 0.0, -math.pi / 2, 0.0]))
    assert 'joint_states' not in bridge.source_stamps
    assert logger.warn.call_count == 1

    # 3. Spy on arm.observe: verify stamp is NOT committed during arm.observe, and IS committed right after!
    stamp_during_observe = []
    orig_observe = real_arm.observe

    def spy_observe(*args, **kwargs):
        stamp_during_observe.append(bridge.source_stamps.get('joint_states'))
        return orig_observe(*args, **kwargs)

    with patch.object(real_arm, 'observe', side_effect=spy_observe):
        SafetyNavigationBridge.on_joint_states(bridge, _js(ros_ns[0], [0.0, 0.0, -math.pi / 2, 0.0]))
    assert stamp_during_observe == [None], 'source_stamps committed BEFORE arm.observe completed!'
    assert bridge.source_stamps.get('joint_states') == ros_ns[0]
    assert real_arm.retracted is True

    # 4. on_scan exception preserves prior points & scan timestamp and logs throttled warning.
    prior_pts = np.array([[1.2, 0.0]], dtype=np.float64)
    prior_pts.setflags(write=False)
    bridge.points['front'] = prior_pts
    bridge.scans['front'] = 299.9
    prev_scan_ns = bridge.source_stamps['scan_front']
    bridge.tf = SimpleNamespace(lookup_transform=Mock(side_effect=RuntimeError('tf lookup boom')))

    scan = LaserScan()
    scan.header.frame_id = 'laser_front'
    ros_ns[0] += 10_000_000
    scan.header.stamp.sec = int(ros_ns[0] // 1_000_000_000)
    scan.header.stamp.nanosec = int(ros_ns[0] % 1_000_000_000)
    scan.angle_min = -0.5
    scan.angle_increment = 0.1
    scan.range_min = 0.1
    scan.range_max = 8.0
    scan.ranges = [2.0] * 10

    logger.warn.reset_mock()
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.on_scan(bridge, scan, 'front')
        SafetyNavigationBridge.on_scan(bridge, scan, 'front')  # throttled within 2.0 s
    assert bridge.scans['front'] == 299.9
    assert bridge.source_stamps['scan_front'] == prev_scan_ns
    assert bridge.points['front'] is prior_pts
    assert logger.warn.call_count == 1


def test_assisted_door_config_rejects_nan_inf_nonpositive_across_all_thresholds():
    import core.assisted_door_fsm as fsm_mod
    from core.assisted_door_fsm import AssistedDoorConfig

    # Dead unused constant ARM_DEPLOYED_STATES removed
    assert not hasattr(fsm_mod, 'ARM_DEPLOYED_STATES')

    # Default config remains valid
    cfg = AssistedDoorConfig()
    assert cfg.max_slip_m == pytest.approx(0.08)

    float_fields = (
        'max_arrival_pos_error_m',
        'max_arrival_yaw_error_rad',
        'min_grip_stable_s',
        'max_segment_distance_m',
        'max_speed_mps',
        'max_slip_m',
        'min_passage_width_m',
        'consent_ttl_s',
        'help_ttl_s',
        'max_sensor_hold_s',
    )
    for field in float_fields:
        for bad_val in (float('nan'), float('inf'), float('-inf'), 0.0, -0.05, True, False):
            with pytest.raises(ValueError, match=field):
                AssistedDoorConfig(**{field: bad_val})

    for int_field, bad_ints in (
        ('required_handle_views', (0, -1, True, False, 1.5, float('nan'))),
        ('max_approach_replans', (-1, True, False, 1.5, float('nan'))),
        ('max_preflight_reobservations', (-1, True, False, 1.5, float('nan'))),
    ):
        for bad_val in bad_ints:
            with pytest.raises(ValueError, match=int_field):
                AssistedDoorConfig(**{int_field: bad_val})


def test_safety_bridge_final_pub_lock_concurrent_sensor_and_tf_updates_never_trigger_negative_age_veto():
    import json

    clock = [500.0]
    ros_ns = [500_000_000_000]
    tf_ns = [500_000_000_000]
    bridge = _make_advancing_bridge(clock, ros_ns, odom_tf_fresh=tf_ns)

    class AssistedPullStub:
        def __init__(self):
            self.active = True
            self.interrupted = []

        def request(self, _epoch):
            return 0.04, 'ready'

        def interrupt(self, reason):
            self.interrupted.append(reason)

    pull = AssistedPullStub()
    bridge.assisted_traction = pull

    # Simulate 50 Hz /odom + 20 Hz /scan + /tf callbacks committing fresh timestamps
    # inside lookup_transform (right in the middle of unlocked _odom_tf_is_fresh and _final_pub_lock)!
    def advancing_tf_lookup(_odom, _base, _t):
        clock[0] += 0.02
        ros_ns[0] += 20_000_000
        tf_ns[0] = ros_ns[0]
        bridge.lease = clock[0]
        bridge.odom_time = clock[0]
        bridge.scans['front'] = clock[0]
        bridge.scans['rear'] = clock[0]
        bridge.source_stamps['odom'] = ros_ns[0]
        bridge.source_stamps['scan_front'] = ros_ns[0]
        bridge.source_stamps['scan_rear'] = ros_ns[0]
        return SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=tf_ns[0] // 1_000_000_000, nanosec=tf_ns[0] % 1_000_000_000)),
            transform=SimpleNamespace(
                translation=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
        )

    bridge.tf = SimpleNamespace(lookup_transform=advancing_tf_lookup)
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.tick(bridge)

    assert bridge.final.publish.call_args.args[0].linear.x == pytest.approx(0.04)
    assert bridge.status.publish.call_args.args[0].data == 'ready'
    assert pull.interrupted == []
    ack_data = json.loads(bridge.ack.publish.call_args.args[0].data)
    assert ack_data['status'] == 'ready'

    # Also verify on_scan accepts a scan when /tf advances ROS clock during lookup_transform!
    scan = LaserScan()
    scan.header.frame_id = 'laser_front'
    ros_ns[0] += 20_000_000
    scan.header.stamp.sec = int(ros_ns[0] // 1_000_000_000)
    scan.header.stamp.nanosec = int(ros_ns[0] % 1_000_000_000)
    scan.angle_min = -0.5
    scan.angle_increment = 0.1
    scan.range_min = 0.1
    scan.range_max = 8.0
    scan.ranges = [2.0] * 15
    prev_scan_t = bridge.scans['front']
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.on_scan(bridge, scan, 'front')
    assert bridge.scans['front'] > prev_scan_t


def test_safety_bridge_late_epoch_change_and_estop_in_final_pub_lock_sync_telemetry_and_interrupt():
    import json

    # 1. Late epoch change in assisted mode inside _final_pub_lock interrupts adapter & syncs telemetry/ack/veto!
    clock1 = [600.0]
    ros_ns1 = [600_000_000_000]
    bridge1 = _make_advancing_bridge(clock1, ros_ns1)

    class LateEpochAdapter:
        def __init__(self):
            self.active = True
            self.interrupted = []

        def request(self, _epoch):
            return 0.04, 'ready'

        def interrupt(self, reason):
            self.interrupted.append(reason)

    ad1 = LateEpochAdapter()
    bridge1.assisted_traction = ad1

    class EpochBumpingFinalLock:
        def __init__(self, target):
            self.target = target

        def __enter__(self):
            self.target.epoch = 6
            return self

        def __exit__(self, *args):
            return False

    bridge1._final_pub_lock = EpochBumpingFinalLock(bridge1)
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock1[0]):
        SafetyNavigationBridge.tick(bridge1)
    assert bridge1.final.publish.call_args.args[0].linear.x == 0.0
    assert bridge1.status.publish.call_args.args[0].data == 'assistance_interrupted'
    assert ad1.interrupted == ['epoch_changed']
    assert bridge1.last_veto is not None and bridge1.last_veto['code'] == 'assistance_interrupted'
    assert bridge1.last_tick_telemetry['status'] == 'assistance_interrupted'
    assert bridge1.last_tick_telemetry['epoch'] == 6
    ack1 = json.loads(bridge1.ack.publish.call_args.args[0].data)
    assert ack1['epoch'] == 6 and ack1['status'] == 'assistance_interrupted'
    assert ack1['last_veto']['code'] == 'assistance_interrupted'

    # 2. Late epoch change in normal mode (raw_zero=False) inside _final_pub_lock emits status='idle' and epoch=6!
    clock2 = [700.0]
    ros_ns2 = [700_000_000_000]
    bridge2 = _make_advancing_bridge(clock2, ros_ns2)
    cmd2 = Twist()
    cmd2.linear.x = 0.20
    bridge2.command = cmd2
    bridge2._final_pub_lock = EpochBumpingFinalLock(bridge2)
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock2[0]):
        SafetyNavigationBridge.tick(bridge2)
    assert bridge2.final.publish.call_args.args[0].linear.x == 0.0
    assert bridge2.status.publish.call_args.args[0].data == 'idle'
    assert getattr(bridge2, 'last_veto', None) is None
    assert bridge2.last_tick_telemetry['status'] == 'idle'
    assert bridge2.last_tick_telemetry['epoch'] == 6
    ack2 = json.loads(bridge2.ack.publish.call_args.args[0].data)
    assert ack2['epoch'] == 6 and ack2['status'] == 'idle'

    # 3. Late estop=True inside _final_pub_lock records last_veto and updates telemetry/ack!
    clock3 = [800.0]
    ros_ns3 = [800_000_000_000]
    bridge3 = _make_advancing_bridge(clock3, ros_ns3)
    bridge3.command = cmd2

    class EstopFinalLock:
        def __enter__(self):
            bridge3.estop = True
            return self

        def __exit__(self, *args):
            return False

    bridge3._final_pub_lock = EstopFinalLock()
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock3[0]):
        SafetyNavigationBridge.tick(bridge3)
    assert bridge3.final.publish.call_args.args[0].linear.x == 0.0
    assert bridge3.status.publish.call_args.args[0].data == 'estop'
    assert bridge3.last_veto is not None and bridge3.last_veto['code'] == 'estop'
    assert bridge3.last_tick_telemetry['status'] == 'estop'
    ack3 = json.loads(bridge3.ack.publish.call_args.args[0].data)
    assert ack3['enabled'] is False and ack3['last_veto']['code'] == 'estop'


def test_bridge_watchdog_latch_syncs_stop_requested_context_and_safety_guard():
    """External SafetyNavigationBridge latch must surface in stop_requested, context, and safety_guard."""
    import json
    from types import MethodType
    from std_msgs.msg import String
    from backend.agent.context import observed_context, scene_identity
    from backend.agent.graph import NaraAgentSystem
    from backend.agent.state import RobotAction
    from nara_agent_node import NaraRosNode

    now = time.monotonic()
    node = SimpleNamespace(
        lock=threading.RLock(),
        motion_epoch=42,
        stop_requested=False,
        last_control_release=(41, 42),
        manual_command=Twist(),
        safety_reason='Controle liberado',
        safety_bridge_status='ready',
        safety_bridge_time=now,
        safety_bridge_last_veto=None,
        safety_bridge_sensor_ages={},
        bridge_ack_epoch=42,
        bridge_ack_enabled=True,
        bridge_ack_time=now,
        last_scan_time=now,
        frontal_distance=4.5,
        odom_received=now,
        current_linear_speed=0.0,
        current_angular_speed=0.0,
        navigation=SimpleNamespace(active=False),
        mapping=SimpleNamespace(
            generation=1,
            lock=threading.RLock(),
            detection_preview=None,
            snapshot=lambda _limit=1: {
                'frame_id': 'map',
                'sensor_age_s': 0.1,
                'persistence': {'map_id': 'm1'},
                'semantic_memory': {'last_visit_pose': [1.0, 0.0, 0.0], 'portals': [], 'visits': [], 'regions': []},
                'objects': [],
                'closed_doors': [],
            },
        ),
    )
    node._bridge_ack = MethodType(NaraRosNode._bridge_ack, node)

    # 1. External bridge hard-latch on active motion_epoch flips stop_requested=True immediately.
    ack_latched = String(data=json.dumps({
        'epoch': 42,
        'enabled': False,
        'status': 'gateway_watchdog_latched',
        'last_veto': {'code': 'gateway_watchdog_latched', 'reason': 'Falha prolongada do lease'},
        'sensor_ages_s': {'lease': 2.1},
    }))
    node._bridge_ack(ack_latched)
    assert node.stop_requested is True
    assert node.last_control_release is None
    assert node.safety_bridge_status == 'gateway_watchdog_latched'

    # 2. observed_context & scene_identity report stop_latched=True even if stop_requested were False.
    node.stop_requested = False
    ctx = observed_context(node)
    assert ctx['telemetry']['stop_latched'] is True
    assert ctx['telemetry']['safety_bridge_status'] == 'gateway_watchdog_latched'
    assert ctx['scene_identity']['stop_latched'] is True

    # 3. node_safety_guard fails closed on latched bridge status even if stop_requested were False.
    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.ros_node = node
    agent.exploration = SimpleNamespace(active=False)
    guard_out = agent.node_safety_guard({
        'action_plan': RobotAction(action_type='forward', distance_m=5.0, explanation='Avançar 5 m'),
        'motion_epoch': 42,
    })
    assert guard_out['safety_approved'] is False
    assert 'gateway_watchdog_latched' in guard_out['safety_reason']

    # 4. Stale ACK from old epoch (42) after resume_robot bumped motion_epoch to 43 must NOT re-latch!
    node.motion_epoch = 43
    node.stop_requested = False
    node._bridge_ack(ack_latched)
    assert node.stop_requested is False


def test_safety_bridge_transient_lease_jitter_recovers_without_false_hard_latch():
    """Brief intermittent lease jitters must recover via recovering_link; only continuous >=1.5 s loss latches."""
    import json
    from std_msgs.msg import String

    clock = [1000.0]
    ros_ns = [1_000_000_000_000]
    tf_ns = [1_000_000_000_000]
    bridge = _make_advancing_bridge(clock, ros_ns, odom_tf_fresh=tf_ns)
    cmd = Twist()
    cmd.linear.x = 0.20
    bridge.command = cmd
    bridge.raw_zero = False

    def _refresh_sensors():
        bridge.scans['front'] = clock[0]
        bridge.scans['rear'] = clock[0]
        bridge.source_stamps['scan_front'] = ros_ns[0]
        bridge.source_stamps['scan_rear'] = ros_ns[0]
        bridge.odom_time = clock[0]
        bridge.source_stamps['odom'] = ros_ns[0]
        tf_ns[0] = ros_ns[0]

    # 1. Brief 0.35 s lease jitter triggers gateway_watchdog (wiping safe_time=0 while raw_zero stays False).
    clock[0] += 0.35
    ros_ns[0] += 350_000_000
    _refresh_sensors()
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.tick(bridge)
    assert bridge.status.publish.call_args.args[0].data == 'gateway_watchdog'
    assert bridge.watchdog_paused is True
    assert bridge.estop is False

    # 2. Fresh lease arrives; even while safe_time is still 0 (command_watchdog), recovering_link MUST
    # complete after 0.5 s of healthy lease/sensors/odom/TF instead of deadlocking forever!
    for _ in range(7):
        clock[0] += 0.10
        ros_ns[0] += 100_000_000
        _refresh_sensors()
        bridge.raw_time = clock[0]
        with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
            SafetyNavigationBridge.on_lease(bridge, String(data=json.dumps({'epoch': bridge.epoch, 'enabled': True})))
            SafetyNavigationBridge.tick(bridge)
    assert bridge.watchdog_paused is False
    assert bridge.watchdog_since is None
    assert bridge.estop is False

    # 3. A second brief 0.35 s jitter 4 s later must NOT falsely hard-latch!
    clock[0] += 0.35
    ros_ns[0] += 350_000_000
    _refresh_sensors()
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.tick(bridge)
    assert bridge.status.publish.call_args.args[0].data == 'gateway_watchdog'
    assert bridge.estop is False

    # 4. A genuinely continuous >= 1.5 s lease outage STILL hard-latches gateway_watchdog_latched!
    clock[0] += 1.60
    ros_ns[0] += 1_600_000_000
    _refresh_sensors()
    with patch('core.safety_bridge.time.monotonic', side_effect=lambda: clock[0]):
        SafetyNavigationBridge.tick(bridge)
    assert bridge.status.publish.call_args.args[0].data == 'gateway_watchdog_latched'
    assert bridge.estop is True
