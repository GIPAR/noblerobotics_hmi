"""End-to-end assisted glass-door lifecycle + /api/cognitive/explain + lifespan regression suite.

Exercises the real production modules cohesively in one session without bypassing
any safety seam or hardcoding world coordinates:
  arrival -> grip preflight -> explicit grip confirmation -> separate explicit
  traction consent -> 30 Hz SafetyNavigationBridge + AssistedTraction multi-segment
  pull -> measured release/retraction -> independent doorway opening confirmation
  -> crossing completion, plus live /api/cognitive/explain and zero-warning lifespan.
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import warnings
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from geometry_msgs.msg import Twist
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'nara-sim/src/smartwheelchair/scripts'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

import nara_web_server as web
from backend.agent.context import scene_identity
from backend.agent.conversation import ConversationMemory
from backend.agent.graph import NaraAgentSystem
from backend.agent.manual_door import ManualDoorDialogues
from backend.agent.state import RobotAction
from core.assisted_door_fsm import AssistedDoorState
from core.manual_pull import PullLimits
from core.safety_bridge import SafetyNavigationBridge
from nara_agent_node import NaraRosNode
from nara_manual_pull_adapter import ManualPullAdapter
from nara_orchestration import REGISTRY


def _build_gateway_harness(
    *,
    clock_ref,
    pose=(2.0, 1.0, 0.4),
    mode='study_gazebo',
    preflight_report=None,
    handle_views=3,
    oldest_view_age_s=18.5,
    handle_conflict=False,
):
    """Build a realistic gateway + agent + adapter + safety-bridge harness on a shared clock."""
    now = clock_ref[0]
    door_id = 'door-obs-glass-1'
    portal_id = 'portal-obs-1'

    closed_door_entry = {
        'id': door_id,
        'observed_portal_id': portal_id,
        'kind': 'glass_sliding',
        'state': 'closed_hypothesis',
        'frame_id': 'map',
        'handle_conflict_stamp_s': 50.0 if handle_conflict else None,
        'handle': {
            'multi_view_count': handle_views,
            'visual_age_s': oldest_view_age_s,
            'oldest_view_age_s': oldest_view_age_s,
            'newest_view_age_s': max(0.0, oldest_view_age_s - 10.0),
            'remaining_freshness_s': max(0.0, 120.0 - oldest_view_age_s),
            'freshness_basis': 'base_ttl',
            'view_diversity': {'max_baseline_m': 0.72, 'max_parallax_deg': 28.4},
        },
    }

    snapshot = {
        'frame_id': 'map',
        'sensor_age_s': 0.08,
        'persistence': {'map_id': 'session-map-e2e', 'localization': 'current_session'},
        'semantic_memory': {
            'last_visit_pose': list(pose),
            'last_visit_stamp': now,
            'portals': [],
        },
        'last_visit_pose_received_monotonic_s': now,
        'closed_doors': [closed_door_entry],
        'status': {
            'handle_observation': {
                'door_id': door_id,
                'state': 'ready' if handle_views >= 3 else 'analyzing',
                'stage': 'at_handle' if handle_views >= 3 else 'viewpoint',
                'active_views': handle_views,
                'required_views': 3,
                'oldest_view_age_s': oldest_view_age_s,
                'remaining_freshness_s': max(0.0, 120.0 - oldest_view_age_s),
                'freshness_basis': 'base_ttl',
                'handle_conflict': handle_conflict,
                'vlm_fallback_active': False,
                'vlm_provider': 'ollama',
            },
        },
    }

    events_mock = SimpleNamespace(
        snapshot=lambda: {'pending': [], 'pending_by_tier': {'0': 0, '1': 0, '2': 0}},
    )
    mapping = SimpleNamespace(
        lock=threading.RLock(),
        generation=1,
        suspended=False,
        slam_poses={},
        persistence_status={'map_id': 'session-map-e2e', 'localization': 'current_session'},
        status=snapshot['status'],
        closed_doors=SimpleNamespace(snapshot=lambda _poses: snapshot['closed_doors']),
        events=events_mock,
        snapshot=lambda _limit=1: snapshot,
    )
    nav_state = {'token': 17, 'active': False, 'status': 'succeeded', 'events': []}
    nav = SimpleNamespace(
        lock=threading.RLock(),
        frame='map',
        token=17,
        active=False,
        status='succeeded',
        events=[],
        snapshot=lambda: dict(nav_state),
        send=Mock(return_value=(True, 'Meta enviada ao Nav2')),
        cancel=Mock(),
    )

    node = SimpleNamespace(
        lock=threading.RLock(),
        robot_codename='alfa',
        mapping=mapping,
        navigation=nav,
        stop_requested=False,
        reset_in_progress=False,
        map_backup_in_progress=False,
        motion_epoch=5,
        current_x=float(pose[0]),
        current_y=float(pose[1]),
        current_yaw=float(pose[2]),
        current_linear_speed=0.0,
        current_angular_speed=0.0,
        odom_received=now,
        frontal_distance=2.5,
        left_distance=1.5,
        right_distance=1.5,
        scan_times={'front': now, 'rear': now},
        obstacle_points={'front': [], 'rear': []},
        safety_bridge_status='ready',
        safety_bridge_time=now,
        safety_bridge_last_veto=None,
        safety_bridge_sensor_ages={'front_scan': 0.04, 'rear_scan': 0.04},
        bridge_ack_epoch=5,
        bridge_ack_enabled=True,
        bridge_ack_time=now,
        safety_reason='Comando autorizado pelos sensores',
        last_decision={'action_type': 'assist_door', 'intent_source': 'ollama', 'intent_latency_ms': 185.0},
        motion_progress={'status': 'idle', 'requested_m': None, 'traveled_m': 0.0},
        mission_proposal=None,
        last_vision={},
        trajectory_points=[],
        semantic_landmarks=[],
        cmd_pub=Mock(),
        lease_pub=Mock(),
        manual_command=Twist(),
        last_command_time=0.0,
        last_control_release=None,
    )
    node.guarded_command = MethodType(NaraRosNode.guarded_command, node)
    node.publish_twist = MethodType(NaraRosNode.publish_twist, node)
    node.stop_robot = MethodType(NaraRosNode.stop_robot, node)
    node.begin_manual_grip = MethodType(NaraRosNode.begin_manual_grip, node)
    node.request_manual_pull_release = MethodType(NaraRosNode.request_manual_pull_release, node)
    node._bridge_ack = MethodType(NaraRosNode._bridge_ack, node)

    preflight_state = {
        'report': preflight_report or {
            'verdict': 'approved',
            'veto_code': 'none',
            'blocking_stage': None,
            'reply_pt': 'A profundidade sustenta um trajeto amostrado para os dedos. Ainda falta verificar o contato no puxador.',
            'view_count': 2,
            'self_occlusion_mask_enabled': True,
            'stage_metrics': {
                'preparation': {'status': 'observed_free', 'free_samples': 1200, 'surface_samples': 0, 'unknown_samples': 0, 'sampled_poses': 24},
                'approach': {'status': 'observed_free', 'free_samples': 900, 'surface_samples': 0, 'unknown_samples': 0, 'sampled_poses': 18},
            },
        }
    }

    class FakePreflight:
        def evaluate(self, _door_id, _scene, _token):
            return dict(preflight_state['report'])

        def snapshot(self):
            return dict(preflight_state['report'])

        def __call__(self, d_id, sc, tok):
            return self.evaluate(d_id, sc, tok)['reply_pt']

    node.handle_preflight = FakePreflight()

    limits = PullLimits(
        force_n=8.0, torque_nm=2.0, hand_error_m=0.08,
        speed_mps=0.04, distance_m=0.40, slip_m=0.08, feedback_ttl_s=0.25,
    )
    adapter = ManualPullAdapter(
        node,
        mode=mode,
        limits=limits,
        clock=lambda: clock_ref[0],
        attach_ros=False,
    )
    node.manual_pull_adapter = adapter
    node.manual_pull_session = adapter.session

    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.ros_node = node
    agent.command_lock = threading.Lock()
    agent.conversations = ConversationMemory()
    agent.manual_door_dialogues = ManualDoorDialogues(clock=lambda: clock_ref[0])
    agent.exploration = SimpleNamespace(
        active=False,
        snapshot=lambda: {'active': False, 'status': 'idle'},
        start=Mock(return_value=(True, 'ok')),
        stop=Mock(),
        cancel_event=threading.Event(),
    )

    traction = adapter.create_assisted_traction()
    bridge = SimpleNamespace(
        estop=False,
        lease=now,
        safe_time=0.0,
        raw_time=now,
        epoch=5,
        revoked_epoch=4,
        command=Twist(),
        scans={'front': now, 'rear': now},
        points={'front': [], 'rear': []},
        arm_interlock=adapter.arm_interlock,
        assisted_traction=traction,
        final=Mock(),
        status=Mock(),
        ack=Mock(),
    )

    return {
        'node': node,
        'agent': agent,
        'adapter': adapter,
        'traction': traction,
        'bridge': bridge,
        'snapshot': snapshot,
        'nav_state': nav_state,
        'preflight_state': preflight_state,
        'door_id': door_id,
        'portal_id': portal_id,
    }


def _bridge_tick(bridge, clock_ref, node, *, arm_deployed=True):
    now = clock_ref[0]
    bridge.lease = now
    bridge.scans = {'front': now, 'rear': now}
    node.odom_received = now
    node.scan_times = {'front': now, 'rear': now}
    node.safety_bridge_time = now
    adapter = getattr(node, 'manual_pull_adapter', None)
    if adapter is not None and adapter.arm_interlock.required:
        joints = [-1.57, -1.57, 0.0, 0.0] if arm_deployed else [0.0, 0.0, -math.pi / 2, 0.0]
        adapter.observe_joints(adapter.arm_interlock.names, joints)
    with patch('core.safety_bridge.time.monotonic', return_value=now):
        SafetyNavigationBridge.tick(bridge)
    # Feed bridge's real /safety/ack payload back into NaraRosNode._bridge_ack.
    ack_msg = bridge.ack.publish.call_args.args[0]
    node._bridge_ack(ack_msg)
    return bridge.final.publish.call_args.args[0], bridge.status.publish.call_args.args[0].data


def _feed_stable_grip(adapter, clock_ref, *, steps=5, dt=0.08, force_n=1.6, torque_nm=0.12):
    for _ in range(steps):
        adapter.observe_contact('front', hit=True, pairs=[('front_pad', 'door_handle')])
        adapter.observe_contact('back', hit=True, pairs=[('back_pad', 'door_handle')])
        adapter.observe_wrench(force_n=force_n, torque_nm=torque_nm, hand_error_m=0.01)
        clock_ref[0] += dt
    adapter.observe_contact('front', hit=True, pairs=[('front_pad', 'door_handle')])
    adapter.observe_contact('back', hit=True, pairs=[('back_pad', 'door_handle')])
    adapter.observe_wrench(force_n=force_n, torque_nm=torque_nm, hand_error_m=0.01)


def test_full_assisted_glass_door_e2e_lifecycle_explain_and_zero_warning_lifespan():
    clock = [time.monotonic()]
    owner = 'e2e-assisted-session-00000000001'
    pose0 = (2.0, 1.0, 0.4)
    h = _build_gateway_harness(clock_ref=clock, pose=pose0, mode='study_gazebo')
    node, agent, adapter, bridge = h['node'], h['agent'], h['adapter'], h['bridge']
    door_id, portal_id = h['door_id'], h['portal_id']

    # Register initial conversation + arrival at handle.
    ticket, _ = agent.conversations.begin(owner, 'Aproxime do puxador da porta de vidro.')
    agent.conversations.finish(owner, ticket, 'Aproximação enviada.')
    init_scene = scene_identity(node, h['snapshot'])
    agent.manual_door_dialogues.offer(owner, door_id, 'glass_sliding', init_scene, node.navigation.snapshot(),
                                      observed_portal_id=portal_id)
    agent.manual_door_dialogues.approach(owner, init_scene, {'x': pose0[0], 'y': pose0[1], 'yaw': pose0[2]}, 17)

    with warnings.catch_warnings(record=True) as caught, \
         patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': agent, 'last_chat_messages': [], 'state_history': []}), \
         patch.dict(os.environ, {'NARA_AI_ENABLED': '1'}), \
         patch('backend.agent.context.time.monotonic', side_effect=lambda: clock[0]), \
         patch('backend.agent.graph.time.monotonic', side_effect=lambda: clock[0]):
        warnings.simplefilter('always', DeprecationWarning)
        with TestClient(web.app) as client:
            assert web.SERVER_LOOP is not None
            assert web.TELEMETRY_TASK is not None and not web.TELEMETRY_TASK.done()
            task_ref = web.TELEMETRY_TASK

            # 1. Verify /api/state exposes compact handle_telemetry & manual_pull without point-cloud bloat.
            state_resp = client.get('/api/state')
            assert state_resp.status_code == 200
            state_json = state_resp.json()
            assert state_json['status'] == 'online'
            assert state_json['handle_telemetry']['door_id'] == door_id
            assert state_json['handle_telemetry']['multi_view_count'] == 3
            assert state_json['handle_telemetry']['required_views'] == 3
            assert 'points' not in state_json
            assert state_json['manual_pull']['active'] is False
            assert state_json['assisted_door_fsm']['state'] == 'IDLE'

            # 2. Arrival event delivered to owner only.
            ev = client.post('/api/chat/events', json={'conversation_id': owner}).json()['events']
            assert len(ev) == 1 and ev[0]['stage'] == 'at_handle'
            assert client.post('/api/chat/events', json={'conversation_id': 'other-user-0000000000000001'}).json()['events'] == []

            # 3. External-obstacle preflight veto MUST block grip initiation and show up in /api/cognitive/explain.
            h['preflight_state']['report'] = {
                'verdict': 'vetoed',
                'veto_code': 'external_surface_on_path',
                'blocking_stage': 'approach',
                'reply_pt': 'A profundidade trouxe uma superfície externa perto da trajetória dos dedos.',
                'view_count': 2,
                'self_occlusion_mask_enabled': True,
                'stage_metrics': {
                    'preparation': {'status': 'observed_free', 'free_samples': 500, 'surface_samples': 0, 'unknown_samples': 0, 'sampled_poses': 10},
                    'approach': {'status': 'near_observed_surface', 'free_samples': 400, 'surface_samples': 42, 'unknown_samples': 0, 'sampled_poses': 10},
                },
            }
            verify_action = RobotAction(
                action_type='assist_door', target_id=door_id, door_assistance='verify_grip',
                explanation='Iniciar verificação de pegada.',
            )
            veto_res = agent.node_assist_door({
                'conversation_id': owner, 'motion_epoch': node.motion_epoch, 'action_plan': verify_action,
            })
            assert 'superfície externa' in veto_res['execution_result']
            assert not adapter.session.active
            assert adapter.fsm.state == AssistedDoorState.VETOED

            explain_veto = client.get('/api/cognitive/explain').json()
            veto_codes = {v['code'] for v in explain_veto['active_vetoes']}
            assert 'grip_preflight_blocked' in veto_codes
            assert explain_veto['authority_boundary']['independent_safety_invariant'] is True
            assert explain_veto['authority_boundary']['llm_can_command_velocity'] is False
            assert explain_veto['authority_boundary']['llm_can_bypass_estop'] is False

            # 4. Clear preflight -> begin_manual_grip transitions cleanly to awaiting_grip at 0.0 m/s!
            h['preflight_state']['report'] = {
                'verdict': 'approved',
                'veto_code': 'none',
                'blocking_stage': None,
                'reply_pt': 'A profundidade sustenta um trajeto amostrado para os dedos.',
                'view_count': 2,
                'self_occlusion_mask_enabled': True,
                'stage_metrics': {
                    'preparation': {'status': 'observed_free', 'free_samples': 1200, 'surface_samples': 0, 'unknown_samples': 0, 'sampled_poses': 24},
                    'approach': {'status': 'observed_free', 'free_samples': 900, 'surface_samples': 0, 'unknown_samples': 0, 'sampled_poses': 18},
                },
            }
            # Refresh arrival dialogue entry since preflight ran cleanly.
            start_res = agent.node_assist_door({
                'conversation_id': owner, 'motion_epoch': node.motion_epoch, 'action_plan': verify_action,
            })
            assert 'Segure o puxador' in start_res['execution_result']
            assert adapter.session.active is True
            assert adapter.fsm.state == AssistedDoorState.GRIP_PREFLIGHT
            assert adapter.fsm.traction_allowed is False
            # Stale manual_door_dialogues cleared once ManualPullSession took over.
            assert owner not in agent.manual_door_dialogues.entries

            # Simulate arm extending to grasp handle.
            adapter.observe_joints(adapter.arm_interlock.names, [-1.57, -1.57, 0.0, 0.0])

            # Concurrent motion & Nav2 endpoints MUST return HTTP 409 while manual pull is active.
            assert client.post('/api/motion', json={'motion_epoch': 5, 'linear': 0.1, 'angular': 0.0}).status_code == 409
            assert client.post('/api/navigation/goal', json={'x': 3.0, 'y': 1.0, 'yaw': 0.4}).status_code == 409
            assert client.post('/api/explore/start').status_code == 409
            assert node.publish_twist(0.1, 0.0, expected_epoch=5) is False

            # Bridge MUST output 0.0 m/s before grip confirmation!
            cmd, status = _bridge_tick(bridge, clock, node)
            assert cmd.linear.x == 0.0 and cmd.angular.z == 0.0
            assert status == 'assistance_waiting'

            # 5. Feed stable bilateral grip (>= 0.30 s) -> grip_ready notice emitted, still 0.0 m/s!
            _feed_stable_grip(adapter, clock)
            node.odom_received = clock[0]
            grip_events = client.post('/api/chat/events', json={'conversation_id': owner}).json()['events']
            assert len(grip_events) == 1 and grip_events[0]['stage'] == 'grip_ready'

            # Inspect read-only /api/assistance/manual-pull (no token leakage!).
            mp_resp = client.get(f'/api/assistance/manual-pull?conversation_id={owner}').json()
            assert mp_resp['active'] is True
            assert mp_resp['context']['stage'] == 'awaiting_grip'
            assert 'confirm_grip' in mp_resp['context']['choices']
            assert 'authorize_pull' not in mp_resp['context']['choices']
            assert adapter._fsm_consent_token is None

            # 6. Step 1 consent: explicit confirm_grip via HTTP consent endpoint (NEVER authorizes traction!).
            c1 = client.post('/api/assistance/manual-pull/consent', json={
                'conversation_id': owner,
                'operation_id': mp_resp['context']['operation_id'],
                'revision': mp_resp['context']['revision'],
                'choice': 'confirm_grip',
            })
            assert c1.status_code == 200
            c1_data = c1.json()
            assert c1_data['context']['stage'] == 'awaiting_consent'
            assert c1_data['assisted_door_fsm']['state'] == 'AWAITING_PULL_CONSENT'
            assert c1_data['assisted_door_fsm']['traction_allowed'] is False
            # Token must NEVER leak in HTTP JSON!
            assert adapter._fsm_consent_token not in json.dumps(c1_data)
            assert adapter.session.consent_token not in json.dumps(c1_data)

            # Bridge STILL outputs 0.0 m/s until SEPARATE authorize_pull consent!
            cmd, status = _bridge_tick(bridge, clock, node)
            assert cmd.linear.x == 0.0 and status == 'assistance_waiting'

            # Wrong owner & stale revision MUST be rejected with HTTP 409!
            assert client.post('/api/assistance/manual-pull/consent', json={
                'conversation_id': 'intruder-0000000000000000000001',
                'operation_id': c1_data['context']['operation_id'],
                'revision': c1_data['context']['revision'],
                'choice': 'authorize_pull',
            }).status_code == 409
            assert client.post('/api/assistance/manual-pull/consent', json={
                'conversation_id': owner,
                'operation_id': c1_data['context']['operation_id'],
                'revision': c1_data['context']['revision'] - 1,
                'choice': 'authorize_pull',
            }).status_code == 409

            # 7. Step 2 SEPARATE consent: authorize_pull -> SafetyNavigationBridge drives Segment 1!
            c2 = client.post('/api/assistance/manual-pull/consent', json={
                'conversation_id': owner,
                'operation_id': c1_data['context']['operation_id'],
                'revision': c1_data['context']['revision'],
                'choice': 'authorize_pull',
            })
            assert c2.status_code == 200
            assert c2.json()['context']['stage'] == 'pulling'
            assert adapter.fsm.state == AssistedDoorState.PULLING_SEGMENT
            assert adapter.fsm.traction_allowed is True

            # Execute Segment 1 along yaw=0.4 body axis (0.0 m -> 0.40 m) under 30 Hz final writer.
            c_yaw, s_yaw = math.cos(pose0[2]), math.sin(pose0[2])
            for step_dist in (0.0, 0.15, 0.30):
                node.current_x = pose0[0] + step_dist * c_yaw
                node.current_y = pose0[1] + step_dist * s_yaw
                h['snapshot']['semantic_memory']['last_visit_pose'] = [node.current_x, node.current_y, pose0[2]]
                adapter.observe_contact('front', hit=True)
                adapter.observe_contact('back', hit=True)
                adapter.observe_wrench(force_n=2.1, torque_nm=0.15, hand_error_m=0.01)
                adapter.observe_opening(step_dist, source='rgbd_kinematic_contact')
                cmd, status = _bridge_tick(bridge, clock, node)
                assert cmd.linear.x == pytest.approx(0.04)
                assert cmd.angular.z == 0.0
                assert status == 'ready'
                clock[0] += 0.05

            # Reach 0.40 m segment target -> stops automatically at 0.0 m/s and emits pull_segment_complete!
            node.current_x = pose0[0] + 0.40 * c_yaw
            node.current_y = pose0[1] + 0.40 * s_yaw
            h['snapshot']['semantic_memory']['last_visit_pose'] = [node.current_x, node.current_y, pose0[2]]
            adapter.observe_contact('front', hit=True)
            adapter.observe_contact('back', hit=True)
            adapter.observe_wrench(force_n=1.9, torque_nm=0.10, hand_error_m=0.01)
            adapter.observe_opening(0.40, source='rgbd_kinematic_contact')
            cmd, status = _bridge_tick(bridge, clock, node)
            assert cmd.linear.x == 0.0
            assert status == 'assistance_complete'
            assert adapter.session.pull.state == 'complete'
            assert adapter.fsm.segment_complete is True
            assert adapter.fsm.traction_allowed is False

            seg_events = client.post('/api/chat/events', json={'conversation_id': owner}).json()['events']
            assert len(seg_events) == 1 and seg_events[0]['stage'] == 'pull_segment_complete'

            # 8. Multi-segment continuation (Segment 2) requires brand-new grip confirmation + separate consent!
            mp_done = client.get(f'/api/assistance/manual-pull?conversation_id={owner}').json()
            assert 'continue_pull' in mp_done['context']['choices']
            assert 'release_arm' in mp_done['context']['choices']

            c_cont = client.post('/api/assistance/manual-pull/consent', json={
                'conversation_id': owner,
                'operation_id': mp_done['context']['operation_id'],
                'revision': mp_done['context']['revision'],
                'choice': 'continue_pull',
            })
            assert c_cont.status_code == 200
            assert c_cont.json()['context']['segment_index'] == 2
            assert c_cont.json()['context']['stage'] == 'awaiting_grip'
            assert adapter.fsm.state == AssistedDoorState.GRIP_CONFIRMED

            _feed_stable_grip(adapter, clock)
            node.odom_received = clock[0]
            mp_seg2 = client.get(f'/api/assistance/manual-pull?conversation_id={owner}').json()
            c_g2 = client.post('/api/assistance/manual-pull/consent', json={
                'conversation_id': owner,
                'operation_id': mp_seg2['context']['operation_id'],
                'revision': mp_seg2['context']['revision'],
                'choice': 'confirm_grip',
            }).json()
            assert c_g2['context']['stage'] == 'awaiting_consent'
            assert adapter.fsm.state == AssistedDoorState.AWAITING_PULL_CONSENT

            c_a2 = client.post('/api/assistance/manual-pull/consent', json={
                'conversation_id': owner,
                'operation_id': c_g2['context']['operation_id'],
                'revision': c_g2['context']['revision'],
                'choice': 'authorize_pull',
            }).json()
            assert c_a2['context']['stage'] == 'pulling'
            assert adapter.fsm.segment_index == 2

            for seg2_dist in (0.0, 0.40):
                total = 0.40 + seg2_dist
                node.current_x = pose0[0] + total * c_yaw
                node.current_y = pose0[1] + total * s_yaw
                h['snapshot']['semantic_memory']['last_visit_pose'] = [node.current_x, node.current_y, pose0[2]]
                adapter.observe_contact('front', hit=True)
                adapter.observe_contact('back', hit=True)
                adapter.observe_wrench(force_n=2.0, torque_nm=0.14, hand_error_m=0.01)
                adapter.observe_opening(total, source='rgbd_kinematic_contact')
                cmd, status = _bridge_tick(bridge, clock, node)
                if seg2_dist == 0.0:
                    assert cmd.linear.x == pytest.approx(0.04)
                else:
                    assert cmd.linear.x == 0.0 and status == 'assistance_complete'
                clock[0] += 0.05

            # 9. Explicit release_arm request -> FSM enters RELEASING_ARM; base stays locked until sensors confirm!
            mp_rel = client.get(f'/api/assistance/manual-pull?conversation_id={owner}').json()
            c_rel = client.post('/api/assistance/manual-pull/consent', json={
                'conversation_id': owner,
                'operation_id': mp_rel['context']['operation_id'],
                'revision': mp_rel['context']['revision'],
                'choice': 'release_arm',
            })
            assert c_rel.status_code == 200
            assert adapter.fsm.state == AssistedDoorState.RELEASING_ARM
            assert adapter.session.active is True

            # Attempting confirm_release while arm_interlock still reports arm_deployed MUST FAIL CLOSED!
            rel_scene = {**scene_identity(node, h['snapshot']), 'navigation_token': 17, 'navigation_active': False, 'stop_latched': False}
            with pytest.raises(ValueError, match='interlock'):
                adapter.confirm_release(
                    owner, rel_scene, mp_rel['context']['operation_id'],
                    separated=True, retracted=True, base_stopped=True,
                )
            assert adapter.session.active is True

            # Measured separation + stowed arm joints -> confirm_release succeeds -> CONFIRMING_OPENING!
            adapter.observe_contact('front', hit=False)
            adapter.observe_contact('back', hit=False)
            adapter.observe_joints(adapter.arm_interlock.names, [0.0, 0.0, -math.pi / 2, 0.0])
            assert adapter.arm_interlock.reason() is None
            rel_fsm = adapter.confirm_release(
                owner, rel_scene, mp_rel['context']['operation_id'],
                separated=True, retracted=True, base_stopped=True,
            )
            assert rel_fsm['state'] == 'CONFIRMING_OPENING'
            assert adapter.session.active is False

            released_events = client.post('/api/chat/events', json={'conversation_id': owner}).json()['events']
            assert len(released_events) == 1 and released_events[0]['stage'] == 'pull_released'

            # 10. Post-release independent RGB-D opening confirmation (traction NEVER implies traversability!).
            ok_partial, snap_partial = adapter.confirm_doorway_opening(
                rel_scene, opening_confirmed=False, clear_width_m=0.72, costmap_clear=True,
            )
            assert not ok_partial and snap_partial['state'] == 'CONFIRMING_OPENING'
            assert adapter.fsm.navigation_allowed is False

            ok_open, snap_open = adapter.confirm_doorway_opening(
                rel_scene, opening_confirmed=True, clear_width_m=1.48, costmap_clear=True,
            )
            assert ok_open and snap_open['state'] == 'CROSSING'
            assert adapter.fsm.navigation_allowed is True

            # 11. Verified Nav2 crossing -> COMPLETED!
            final_fsm = adapter.complete_crossing(rel_scene, room_transition_confirmed=True)
            assert final_fsm['state'] == 'COMPLETED'
            assert final_fsm['commanded_speed_mps'] == 0.0
            assert not adapter.fsm.active

            # 12. Verify /api/cognitive/explain & export.jsonl output clean, JSON-valid, secret-free telemetry.
            explain_final = client.get('/api/cognitive/explain').json()
            dumped = json.dumps(explain_final, ensure_ascii=False, allow_nan=False)
            assert explain_final['status'] == 'online'
            assert explain_final['assisted_door_fsm']['state'] == 'COMPLETED'
            assert explain_final['handle_telemetry']['multi_view_count'] == 3
            assert explain_final['authority_boundary']['independent_safety_invariant'] is True
            assert 'consent_token' not in dumped and 'mission_token' not in dumped

            export_resp = client.get('/api/cognitive/explain/export.jsonl')
            assert export_resp.status_code == 200
            lines = [json.loads(line) for line in export_resp.text.splitlines() if line.strip()]
            assert len(lines) >= 1

        # Lifespan shutdown cleanup verified!
        assert web.SERVER_LOOP is None
        assert web.TELEMETRY_TASK is None
        assert task_ref.done()

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == [], f'Expected 0 DeprecationWarnings, got: {dep_warnings}'


def test_reverse_pull_at_45_degree_orientation_uses_body_frame_without_world_axes():
    clock = [time.monotonic()]
    owner = 'e2e-reverse-pull-000000000000001'
    yaw = math.radians(45.0)
    pose0 = (3.5, -2.2, yaw)
    h = _build_gateway_harness(clock_ref=clock, pose=pose0, mode='study_gazebo')
    node, adapter, bridge = h['node'], h['adapter'], h['bridge']

    scene0 = {**scene_identity(node, h['snapshot']), 'navigation_token': 17, 'navigation_active': False, 'stop_latched': False}
    reply = adapter.begin_manual_grip(owner, h['door_id'], scene0, 17, direction=-1, distance_m=0.30)
    assert 'Segure o puxador' in reply
    _feed_stable_grip(adapter, clock)
    adapter.observe_joints(adapter.arm_interlock.names, [-1.57, -1.57, 0.0, 0.0])

    for choice in ('confirm_grip', 'authorize_pull'):
        ctx = adapter.session.context(owner, scene0)
        adapter.session.apply(owner, scene0, ctx['operation_id'], ctx['revision'], choice)

    # Reverse travel along -yaw (45 deg): dx = -d*cos(45), dy = -d*sin(45) -> signed speed -0.04 m/s.
    c_yaw, s_yaw = math.cos(yaw), math.sin(yaw)
    for d in (0.0, 0.15):
        node.current_x = pose0[0] - d * c_yaw
        node.current_y = pose0[1] - d * s_yaw
        adapter.observe_contact('front', hit=True)
        adapter.observe_contact('back', hit=True)
        adapter.observe_wrench(force_n=1.8, torque_nm=0.1, hand_error_m=0.01)
        adapter.observe_opening(d, source='rgbd_kinematic_contact')
        cmd, status = _bridge_tick(bridge, clock, node)
        assert cmd.linear.x == pytest.approx(-0.04)
        assert cmd.angular.z == 0.0
        assert status == 'ready'
        clock[0] += 0.05

    # Complete reverse segment at 0.30 m.
    node.current_x = pose0[0] - 0.30 * c_yaw
    node.current_y = pose0[1] - 0.30 * s_yaw
    adapter.observe_contact('front', hit=True)
    adapter.observe_contact('back', hit=True)
    adapter.observe_wrench(force_n=1.8, torque_nm=0.1, hand_error_m=0.01)
    adapter.observe_opening(0.30, source='rgbd_kinematic_contact')
    cmd, status = _bridge_tick(bridge, clock, node)
    assert cmd.linear.x == 0.0
    assert status == 'assistance_complete'


def test_fault_injection_force_spike_estop_unconfigured_and_human_occupant_mode():
    # (A) Force spike during active pull -> immediate 0.0 m/s + /api/cognitive/explain surfaces manual_pull_fault.
    clock = [time.monotonic()]
    owner = 'e2e-fault-session-00000000000001'
    h = _build_gateway_harness(clock_ref=clock, mode='study_gazebo')
    node, agent, adapter, bridge = h['node'], h['agent'], h['adapter'], h['bridge']
    scene0 = {**scene_identity(node, h['snapshot']), 'navigation_token': 17, 'navigation_active': False, 'stop_latched': False}
    adapter.begin_manual_grip(owner, h['door_id'], scene0, 17, distance_m=0.30)
    adapter.observe_joints(adapter.arm_interlock.names, [-1.57, -1.57, 0.0, 0.0])
    _feed_stable_grip(adapter, clock)
    for choice in ('confirm_grip', 'authorize_pull'):
        ctx = adapter.session.context(owner, scene0)
        adapter.session.apply(owner, scene0, ctx['operation_id'], ctx['revision'], choice)

    # Inject wrist force limit violation (9.5 N > 8.0 N).
    adapter.observe_wrench(force_n=9.5, torque_nm=0.2, hand_error_m=0.01)
    cmd, status = _bridge_tick(bridge, clock, node)
    assert cmd.linear.x == 0.0
    assert adapter.session.pull.state == 'interrupted'
    assert adapter.fsm.state == AssistedDoorState.RELEASING_ARM

    with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': agent, 'last_chat_messages': [], 'state_history': []}):
        with TestClient(web.app) as client:
            explained = client.get('/api/cognitive/explain').json()
            codes = {v['code'] for v in explained['active_vetoes']}
            assert 'manual_pull_fault' in codes
            assert 'arm_interlock' in codes

            # E-stop via POST /api/explore/stop works immediately and surfaces estop_latched.
            assert client.post('/api/explore/stop').status_code == 200
            assert node.stop_requested is True
            explained_stop = client.get('/api/cognitive/explain').json()
            assert 'estop_latched' in {v['code'] for v in explained_stop['active_vetoes']}

    # (B) Unconfigured mode='none' fails closed without fabricating grip or actuators.
    clock_b = [time.monotonic()]
    hb = _build_gateway_harness(clock_ref=clock_b, mode='none')
    sb = {**scene_identity(hb['node'], hb['snapshot']), 'navigation_token': 17, 'navigation_active': False, 'stop_latched': False}
    refused = hb['adapter'].begin_manual_grip(owner, hb['door_id'], sb, 17)
    assert 'Nenhum adaptador calibrado' in refused
    assert not hb['adapter'].session.active
    assert hb['adapter'].fsm.state == AssistedDoorState.IDLE

    # (C) Real-wheelchair mode='human_occupant' enforces two-step consent without Gazebo study-arm joints.
    clock_c = [time.monotonic()]
    hc = _build_gateway_harness(clock_ref=clock_c, mode='human_occupant')
    hc['node'].handle_preflight = None
    sc = {**scene_identity(hc['node'], hc['snapshot']), 'navigation_token': 17, 'navigation_active': False, 'stop_latched': False}
    started = hc['adapter'].begin_manual_grip(owner, hc['door_id'], sc, 17, distance_m=0.25)
    assert 'Segure o puxador' in started
    assert hc['adapter'].arm_interlock.required is False
    for _ in range(5):
        hc['adapter'].observe_wrench(force_n=1.2, torque_nm=0.1, hand_error_m=0.01, grip=True)
        clock_c[0] += 0.08
    for choice in ('confirm_grip', 'authorize_pull'):
        ctx = hc['adapter'].session.context(owner, sc)
        hc['adapter'].session.apply(owner, sc, ctx['operation_id'], ctx['revision'], choice)
    hc['adapter'].observe_opening(0.0)
    cmd_c, status_c = _bridge_tick(hc['bridge'], clock_c, hc['node'])
    assert cmd_c.linear.x == pytest.approx(0.04) and status_c == 'ready'


def test_cognitive_explain_handles_offline_expired_handle_and_bridge_vetoes():
    # Offline gateway returns clean offline explanation with authority boundary intact.
    with patch.dict(web.SHARED_STATE, {'ros_node': None, 'agent_system': None}):
        with TestClient(web.app) as client:
            off = client.get('/api/cognitive/explain').json()
            assert off['status'] == 'offline'
            assert off['authority_boundary']['independent_safety_invariant'] is True

    # Online with expired handle (> 120 s) + frontal LiDAR obstacle + stale rear scan + bridge veto.
    clock = [time.monotonic()]
    h = _build_gateway_harness(clock_ref=clock, handle_views=2, oldest_view_age_s=125.0)
    node, agent = h['node'], h['agent']
    node.frontal_distance = 0.42
    node.scan_times['rear'] = clock[0] - 1.2
    node._bridge_ack(String(data=json.dumps({
        'epoch': 5,
        'enabled': True,
        'status': 'collision',
        'sensor_ages_s': {'front_scan': 0.05, 'rear_scan': 1.2},
        'last_veto': {'code': 'collision', 'reason': 'Filtro geométrico vetou colisão prevista', 'timestamp_s': time.time()},
    })))
    REGISTRY.record('commands', 'safety_guard', 'completed', 'e2e-trace-1', {'safety_approved': False}, 0.002)

    with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': agent, 'last_chat_messages': [], 'state_history': []}):
        with TestClient(web.app) as client:
            explained = client.get('/api/cognitive/explain?layer=safety_bridge&limit=5').json()
            codes = {v['code'] for v in explained['active_vetoes']}
            assert 'frontal_obstacle' in codes
            assert 'lidar_rear_stale' in codes
            assert 'handle_views_expired' in codes
            assert 'bridge_collision' in codes
            assert explained['safety_bridge_status'] == 'collision'
            assert explained['handle_inspection']['remaining_freshness_s'] == 0.0
            assert any(item['veto_code'] == 'collision' for item in explained['veto_timeline'])


def test_inv3_read_measurements_tracks_live_mapping_and_fails_closed_on_change():
    clock = [200.0]
    owner = 'inv3-live-map-0000000000000001'
    h = _build_gateway_harness(clock_ref=clock, pose=(1.0, 2.0, 0.0), mode='study_gazebo')
    node, adapter, traction = h['node'], h['adapter'], h['traction']
    with patch('backend.agent.context.time.monotonic', side_effect=lambda: clock[0]):
        base_scene = {
            **scene_identity(node, h['snapshot']),
            'navigation_token': 17, 'navigation_active': False, 'stop_latched': False,
        }
        adapter.begin_manual_grip(owner, h['door_id'], base_scene, navigation_token=17)
        _feed_stable_grip(adapter, clock)
        node.odom_received = clock[0]
        node.scan_times = {'front': clock[0], 'rear': clock[0]}
        adapter.observe_opening(0.0)
        for choice in ('confirm_grip', 'authorize_pull'):
            ctx = adapter.session.context(owner, base_scene)
            adapter.session.apply(owner, base_scene, ctx['operation_id'], ctx['revision'], choice)

        spd_before, reason_before = traction.request(epoch=node.motion_epoch)
        assert spd_before == pytest.approx(0.04) and reason_before == 'ready'

        # Mutate live mapping state (map_id, generation, frame_id, suspended, relocalizing)
        node.mapping.persistence_status['map_id'] = 'map-COMPLETELY-DIFFERENT'
        node.mapping.generation = 99
        node.mapping.fixed_frame = 'different_frame/map'
        node.mapping.suspended = True
        node.mapping.persistence_status['localization'] = 'awaiting_slam_relocalization'
        node.navigation.frame = 'different_frame/map'
        clock[0] += 0.05
        node.odom_received = clock[0]
        node.scan_times = {'front': clock[0], 'rear': clock[0]}
        adapter.observe_contact('front', hit=True)
        adapter.observe_contact('back', hit=True)
        adapter.observe_wrench(force_n=1.0, torque_nm=0.1, hand_error_m=0.01)
        adapter.observe_opening(0.02)
        node.current_x = 1.02

        live_sample = adapter.read_measurements()
        assert live_sample['scene']['map_id'] == 'map-COMPLETELY-DIFFERENT'
        assert live_sample['scene']['generation'] == 99
        assert live_sample['scene']['frame_id'] == 'different_frame/map'
        assert live_sample['scene']['suspended'] is True
        assert live_sample['scene']['localized'] is False

        spd_after, reason_after = traction.request(epoch=node.motion_epoch)
        assert spd_after == 0.0
        assert reason_after != 'ready'


def test_inv3_begin_manual_grip_blocks_non_terminal_fsm_and_enforces_traction_allowed():
    clock = [300.0]
    owner1 = 'inv3-owner1-000000000000000001'
    owner2 = 'inv3-owner2-000000000000000002'
    h = _build_gateway_harness(clock_ref=clock, pose=(1.0, 2.0, 0.0), mode='study_gazebo')
    node, adapter, traction = h['node'], h['adapter'], h['traction']
    with patch('backend.agent.context.time.monotonic', side_effect=lambda: clock[0]):
        sc1 = {**scene_identity(node, h['snapshot']), 'navigation_token': 17, 'navigation_active': False, 'stop_latched': False}
        adapter.begin_manual_grip(owner1, h['door_id'], sc1, navigation_token=17)
        _feed_stable_grip(adapter, clock)
        node.odom_received = clock[0]
        node.scan_times = {'front': clock[0], 'rear': clock[0]}
        adapter.observe_opening(0.0)
        c1 = adapter.session.context(owner1, sc1)
        c2 = adapter.session.apply(owner1, sc1, c1['operation_id'], c1['revision'], 'confirm_grip')
        c3 = adapter.session.apply(owner1, sc1, c2['operation_id'], c2['revision'], 'authorize_pull')

        # Finish segment 1 and confirm release -> FSM enters non-terminal CONFIRMING_OPENING!
        adapter.session.tick(sc1, travel_m=0.0, opening_m=0.0, clearance_ok=True, direction_ok=True)
        clock[0] += 0.05
        node.current_x = 1.41
        node.odom_received = clock[0]
        node.scan_times = {'front': clock[0], 'rear': clock[0]}
        adapter.observe_contact('front', hit=True)
        adapter.observe_contact('back', hit=True)
        adapter.observe_wrench(force_n=1.0, torque_nm=0.1, hand_error_m=0.01)
        adapter.observe_opening(0.41)
        adapter.session.tick({**sc1, 'pose': [1.41, 2.0, 0.0]}, travel_m=0.41, opening_m=0.41, clearance_ok=True, direction_ok=True)
        adapter.observe_joints(adapter.arm_interlock.names, [0.0, 0.0, -math.pi / 2, 0.0])
        adapter.confirm_release(owner1, {**sc1, 'pose': [1.41, 2.0, 0.0]}, c3['operation_id'], separated=True, retracted=True, base_stopped=True)
        assert adapter.fsm.state == AssistedDoorState.CONFIRMING_OPENING
        assert adapter.session.active is False

        # Attempting to start Door 2 by owner2 while Door 1 FSM is still non-terminal MUST be rejected!
        refused = adapter.begin_manual_grip(owner2, 'door-2', {**sc1, 'pose': [1.41, 2.0, 0.0]}, navigation_token=17)
        assert 'missão de porta assistida em andamento' in refused
        assert adapter.session.active is False
        assert adapter.fsm.door_id == h['door_id']
        assert traction.request(epoch=node.motion_epoch)[0] == 0.0


def test_c05_no_deadlock_on_begin_manual_grip_estop_and_continue_pull():
    # Deadlock #2: preflight acquiring node.lock concurrent with stop_robot() (node.lock -> adapter.lock)
    clock = [400.0]
    owner = 'c05-deadlock-00000000000000001'
    h = _build_gateway_harness(clock_ref=clock, pose=(1.0, 2.0, 0.0), mode='study_gazebo')
    node, adapter = h['node'], h['adapter']
    with patch('backend.agent.context.time.monotonic', side_effect=lambda: clock[0]):
        sc = {**scene_identity(node, h['snapshot']), 'navigation_token': 17, 'navigation_active': False, 'stop_latched': False}
        preflight_entered = threading.Event()
        proceed_preflight = threading.Event()

        def slow_preflight(_door_id, _scene, _tok):
            preflight_entered.set()
            proceed_preflight.wait(timeout=2.0)
            with node.lock:
                _ = node.motion_epoch
            return {'verdict': 'approved', 'veto_code': 'none', 'reply_pt': 'ok'}

        adapter._preflight_fn = slow_preflight
        result_box = []
        t_grip = threading.Thread(target=lambda: result_box.append(adapter.begin_manual_grip(owner, h['door_id'], sc, 17)))
        t_grip.start()
        assert preflight_entered.wait(timeout=2.0)
        # E-stop acquires node.lock -> adapter.on_estop() -> adapter.lock while preflight is running!
        t_stop = threading.Thread(target=node.stop_robot)
        t_stop.start()
        t_stop.join(timeout=2.0)
        assert not t_stop.is_alive(), 'Deadlock detected between stop_robot() and begin_manual_grip()!'
        proceed_preflight.set()
        t_grip.join(timeout=2.0)
        assert not t_grip.is_alive(), 'begin_manual_grip() hung after concurrent stop_robot()!'
        assert node.stop_requested is True
        assert adapter.session.active is False  # Re-checked stop_latched after preflight!

    # Deadlock #3: continue_pull must release session.lock BEFORE acquiring adapter.lock!
    clock2 = [500.0]
    h2 = _build_gateway_harness(clock_ref=clock2, pose=(1.0, 2.0, 0.0), mode='study_gazebo')
    node2, adapter2 = h2['node'], h2['adapter']
    with patch('backend.agent.context.time.monotonic', side_effect=lambda: clock2[0]):
        sc2 = {**scene_identity(node2, h2['snapshot']), 'navigation_token': 17, 'navigation_active': False, 'stop_latched': False}
        adapter2.begin_manual_grip(owner, h2['door_id'], sc2, 17)
        _feed_stable_grip(adapter2, clock2)
        node2.odom_received = clock2[0]
        adapter2.observe_opening(0.0)
        c1 = adapter2.session.context(owner, sc2)
        c2 = adapter2.session.apply(owner, sc2, c1['operation_id'], c1['revision'], 'confirm_grip')
        c3 = adapter2.session.apply(owner, sc2, c2['operation_id'], c2['revision'], 'authorize_pull')
        adapter2.session.tick(sc2, travel_m=0.0, opening_m=0.0, clearance_ok=True, direction_ok=True)
        adapter2.session.tick(sc2, travel_m=0.40, opening_m=0.40, clearance_ok=True, direction_ok=True)
        c_done = adapter2.session.context(owner, sc2)

        lock_held_from_other_thread = []
        orig_sync = adapter2._sync_prepare_next_segment

        def probe_sync_clean(*args, **kwargs):
            def _try_lock():
                got = adapter2.session.lock.acquire(blocking=False)
                if got:
                    adapter2.session.lock.release()
                lock_held_from_other_thread.append(not got)
            t = threading.Thread(target=_try_lock)
            t.start()
            t.join(timeout=1.0)
            return orig_sync(*args, **kwargs)

        adapter2._sync_prepare_next_segment = probe_sync_clean
        adapter2.session.apply(owner, {**sc2, 'base_stationary': True}, c_done['operation_id'], c_done['revision'], 'continue_pull')
        assert lock_held_from_other_thread == [False], 'session.lock was still held when _sync_prepare_next_segment ran!'


def test_c05_perception_queue_int_parallax_rad_chain_of_custody_and_clear_bridge_statuses():
    clock = [600.0]
    h = _build_gateway_harness(clock_ref=clock, mode='study_gazebo')
    node, agent = h['node'], h['agent']
    # Real PerceptionEvents.snapshot() returns 'pending' as an int, not a list!
    node.mapping.events = SimpleNamespace(
        snapshot=lambda: {'pending': 4, 'pending_by_tier': {0: 1, 1: 2, 2: 1}},
    )
    # Real nara_closed_doors.py emits max_parallax_rad (radians), not max_parallax_deg!
    door_handle = h['snapshot']['closed_doors'][0]['handle']
    door_handle['view_diversity'] = {'max_baseline_m': 0.85, 'max_parallax_rad': math.radians(31.5)}
    door_handle['freshness_basis'] = 'chain_of_custody'
    h['snapshot']['status']['handle_observation']['freshness_basis'] = 'chain_of_custody'
    h['snapshot']['status']['handle_observation']['oldest_view_age_s'] = 180.0
    h['snapshot']['status']['handle_observation']['remaining_freshness_s'] = 60.0
    # Bridge status='assistance_complete' must NOT raise a false critical bridge veto!
    node.safety_bridge_status = 'assistance_complete'

    with patch.dict(web.SHARED_STATE, {'ros_node': node, 'agent_system': agent, 'last_chat_messages': [], 'state_history': []}):
        with TestClient(web.app) as client:
            st = client.get('/api/state').json()
            assert st['perception_queue']['pending_count'] == 4
            assert st['handle_telemetry']['max_parallax_deg'] == pytest.approx(31.5, abs=0.05)
            assert st['handle_telemetry']['ttl_s'] == 240.0

            ex = client.get('/api/cognitive/explain').json()
            assert ex['perception_queue']['pending_count'] == 4
            codes = {v['code'] for v in ex['active_vetoes']}
            assert 'bridge_assistance_complete' not in codes
            assert 'handle_views_expired' not in codes


def test_c05_simulation_reset_clears_active_manual_pull_session_and_fsm():
    from nara_simulation import SimulationReset

    clock = [time.monotonic()]
    owner = 'c05-reset-00000000000000000001'
    h = _build_gateway_harness(clock_ref=clock, pose=(0.0, 0.0, 0.0), mode='study_gazebo')
    node, adapter = h['node'], h['adapter']
    node._last_odom_stamp_ns = 123456789
    node.navigation.clear_session = Mock()
    node.mapping.begin_reset = Mock()
    node.mapping.end_reset = Mock()
    sc = {**scene_identity(node, h['snapshot']), 'navigation_token': 17, 'navigation_active': False, 'stop_latched': False}
    adapter.begin_manual_grip(owner, h['door_id'], sc, 17)
    assert adapter.session.active is True
    assert adapter.fsm.active is True

    explorer = SimpleNamespace(cancel_event=threading.Event(), thread=None, clear_session=Mock())
    svc = SimulationReset(node, explorer)
    svc._archive = Mock(return_value='/tmp/archive')
    svc._call = Mock(return_value=SimpleNamespace(success=True, message='ok'))
    svc._gazebo = Mock()
    svc._gazebo_topic = Mock()
    svc._verify_gazebo_origin = Mock()
    node.scan_times = {'front': time.monotonic(), 'rear': time.monotonic()}
    svc._run()

    assert svc.snapshot()['status'] == 'done'
    assert adapter.session.active is False
    assert adapter.fsm.state == AssistedDoorState.IDLE
    assert node._last_odom_stamp_ns is None
