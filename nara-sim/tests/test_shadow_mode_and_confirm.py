"""Real-chair shadow-mode audit + propose-and-confirm gate (graph + gateway + telemetry)."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / 'nara-sim/src/smartwheelchair/scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi.testclient import TestClient  # noqa: E402

import backend.agent.graph as graph_mod  # noqa: E402
from backend.agent.graph import MOTION_CONFIRM_ACTIONS, PROPOSAL_TTL_S, NaraAgentSystem  # noqa: E402
from backend.agent.intent import ParsedIntent  # noqa: E402
from backend.agent.state import RobotAction  # noqa: E402


class _Profile:
    def __init__(self, *, shadow_mode=False, confirm_motion=False, mode='real_chair',
                 actuation_owner='safety_bridge', single_lidar_360=False, may_publish_cmd_vel=None,
                 camera_rgb_topic='/zed/zed_node/rgb/image_rect_color',
                 user_cam_topic='/noblenara/camera_usuario/compressed'):
        self.shadow_mode = shadow_mode
        self.confirm_motion = confirm_motion
        self.mode = mode
        self.actuation_owner = actuation_owner
        self.single_lidar_360 = single_lidar_360
        self.may_publish_cmd_vel = (
            (not shadow_mode and actuation_owner == 'safety_bridge')
            if may_publish_cmd_vel is None else may_publish_cmd_vel
        )
        self.camera_rgb_topic = camera_rgb_topic
        self.user_cam_topic = user_cam_topic

    def to_public_dict(self):
        return {
            'mode': self.mode, 'shadow_mode': self.shadow_mode, 'confirm_motion': self.confirm_motion,
            'use_sim_time': False, 'ros_domain_id': 77, 'single_lidar_360': self.single_lidar_360,
            'actuation_owner': self.actuation_owner, 'push_to_talk_default': True,
        }


def _make_node(profile=None):
    node = SimpleNamespace(
        lock=threading.RLock(),
        motion_epoch=4,
        stop_requested=False,
        last_decision={},
        frontal_distance=3.0,
        left_distance=2.0,
        right_distance=2.0,
        current_x=1.0,
        current_y=2.0,
        current_yaw=0.1,
        mission_proposal=None,
        navigation=SimpleNamespace(active=False, snapshot=lambda: {'active': False}),
        execute_motion=Mock(return_value=(True, 'Avancei 1.00 m medidos pela odometria.')),
        stop_robot=Mock(),
    )
    if profile is not None:
        node.runtime_profile = profile
    return node


def _make_agent(node):
    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.text_model_name = 'nara-pilot-q4'
    agent.ollama_base_url = 'http://127.0.0.1:9'
    agent.ros_node = node
    agent.exploration = SimpleNamespace(active=False, stop=Mock(), start=Mock(return_value=(True, 'Explorando.')))
    agent.command_lock = threading.Lock()
    agent.node_approach_door = Mock(return_value={'execution_result': 'Aproximação enviada ao Nav2.'})
    agent.node_cross_door = Mock(return_value={'execution_result': 'Travessia enviada ao Nav2.'})
    agent.graph = agent._build_graph()
    return agent


def _intent(action_type, **kw):
    explanation = kw.pop('explanation', 'ok')
    return ParsedIntent(RobotAction(action_type=action_type, explanation=explanation, **kw), 'deterministic')


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.audit = Path(self.tmp.name) / 'shadow.jsonl'
        env = {'NARA_AI_ENABLED': '1', 'NARA_SHADOW_AUDIT_LOG': str(self.audit)}
        self.env = patch.dict(os.environ, env)
        self.env.start()
        self.addCleanup(self.env.stop)
        for key in ('NARA_SHADOW_MODE', 'NARA_CONFIRM_MOTION'):
            os.environ.pop(key, None)
        ctx = patch('backend.agent.context.observed_context', return_value={})
        ctx.start()
        self.addCleanup(ctx.stop)

    def run_cmd(self, agent, text, parsed, **kw):
        with patch('backend.agent.graph.parse_robot_intent', return_value=parsed) as parse:
            reply = agent.process_command(text, **kw)
        return reply, parse

    def audit_lines(self):
        if not self.audit.exists():
            return []
        return [json.loads(line) for line in self.audit.read_text(encoding='utf-8').splitlines() if line.strip()]


class ShadowModeTests(_Base):
    def test_shadow_mode_audits_motion_and_never_moves(self):
        node = _make_node(_Profile(shadow_mode=True, confirm_motion=True))
        agent = _make_agent(node)
        reply, _ = self.run_cmd(agent, 'Avance um metro', _intent('forward', distance_m=1.0))
        self.assertIn('[MODO SOMBRA]', reply)
        node.execute_motion.assert_not_called()
        self.assertIsNone(node.mission_proposal)
        lines = self.audit_lines()
        self.assertEqual(len(lines), 1)
        rec = lines[0]
        self.assertEqual(set(rec) >= {'timestamp', 'user_text', 'action_type', 'args', 'gate_blocked', 'world_state_summary'}, True)
        self.assertEqual(rec['action_type'], 'move_relative')
        self.assertEqual(rec['args']['distance_m'], 1.0)
        self.assertEqual(rec['args']['internal_action_type'], 'forward')
        self.assertFalse(rec['gate_blocked'])
        self.assertFalse(rec['executed'])
        self.assertEqual(rec['user_text'], 'Avance um metro')
        self.assertEqual(rec['world_state_summary']['motion_epoch'], 4)
        self.assertEqual(rec['world_state_summary']['profile_mode'], 'real_chair')

    def test_shadow_mode_english_reply_and_door_tools_not_dispatched(self):
        node = _make_node(_Profile(shadow_mode=True))
        agent = _make_agent(node)
        reply, _ = self.run_cmd(agent, 'Approach the door please', _intent('approach_door', target_id='portal-1'))
        self.assertIn('[SHADOW MODE]', reply)
        agent.node_approach_door.assert_not_called()
        reply, _ = self.run_cmd(agent, 'Explore the room', _intent('explore'))
        agent.exploration.start.assert_not_called()
        self.assertEqual([r['action_type'] for r in self.audit_lines()], ['approach_door', 'explore'])

    def test_shadow_mode_records_gate_blocked_turns(self):
        node = _make_node(_Profile(shadow_mode=True))
        agent = _make_agent(node)
        gated = ParsedIntent(
            RobotAction(action_type='chat', explanation='A porta está fechada.'), 'rejected', 'A porta está fechada.',
            routing={'mode': 'nara_pilot_grounding_gate', 'gate_reason': 'ungrounded_target', 'gated_target_id': 'portal-9'},
        )
        self.run_cmd(agent, 'Atravesse a porta 9', gated)
        lines = self.audit_lines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0]['gate_blocked'])
        self.assertEqual(lines[0]['args']['gate_reason'], 'ungrounded_target')
        node.execute_motion.assert_not_called()

    def test_shadow_audit_write_failure_is_graceful(self):
        node = _make_node(_Profile(shadow_mode=True))
        agent = _make_agent(node)
        with patch.dict(os.environ, {'NARA_SHADOW_AUDIT_LOG': str(Path(self.tmp.name) / 'missing-dir' / 'a.jsonl')}):
            reply, _ = self.run_cmd(agent, 'Avance um metro', _intent('forward', distance_m=1.0))
        self.assertIn('[MODO SOMBRA]', reply)
        node.execute_motion.assert_not_called()

    def test_env_fallback_without_runtime_profile(self):
        node = _make_node()
        agent = _make_agent(node)
        with patch.dict(os.environ, {'NARA_SHADOW_MODE': '1'}):
            reply, _ = self.run_cmd(agent, 'Avance um metro', _intent('forward', distance_m=1.0))
        self.assertIn('[MODO SOMBRA]', reply)
        node.execute_motion.assert_not_called()

    def test_stop_and_read_only_tools_are_never_intercepted(self):
        node = _make_node(_Profile(shadow_mode=True, confirm_motion=True))
        agent = _make_agent(node)
        reply, _ = self.run_cmd(agent, 'pare', _intent('stop'))
        node.stop_robot.assert_called_once()
        self.assertNotIn('MODO SOMBRA', reply)
        reply, _ = self.run_cmd(agent, 'oi', _intent('chat', explanation='Olá! Como posso ajudar?'))
        self.assertEqual(reply, 'Olá! Como posso ajudar?')
        self.assertEqual(self.audit_lines(), [])
        for tool in ('stop', 'chat', 'describe_environment', 'list_places', 'status'):
            self.assertNotIn(tool, MOTION_CONFIRM_ACTIONS)


class ProposeAndConfirmTests(_Base):
    def setUp(self):
        super().setUp()
        self.node = _make_node(_Profile(confirm_motion=True))
        self.agent = _make_agent(self.node)

    def propose(self, text='Avance um metro', parsed=None, **kw):
        reply, _ = self.run_cmd(self.agent, text, parsed or _intent('forward', distance_m=1.0), **kw)
        return reply

    def test_motion_is_held_until_explicit_api_confirmation(self):
        reply = self.propose()
        self.assertIn('Proposta pronta: avançar 1.0 m', reply)
        self.assertIn("diga 'confirmar'", reply)
        self.node.execute_motion.assert_not_called()
        proposal = self.node.mission_proposal
        self.assertEqual(proposal['action_type'], 'move_relative')
        self.assertEqual(len(proposal['proposal_id']), 12)
        self.assertAlmostEqual(proposal['expires_at'] - proposal['created_at'], PROPOSAL_TTL_S)
        self.assertEqual(proposal['scene_epoch'], {'motion_epoch': 4, 'stop_requested': False})
        self.assertEqual(proposal['language'], 'pt-BR')
        self.assertEqual(proposal['action']['distance_m'], 1.0)
        result = self.agent.confirm_mission_proposal(proposal['proposal_id'])
        self.assertTrue(result['ok'], result)
        self.node.execute_motion.assert_called_once()
        self.assertEqual(self.node.execute_motion.call_args.kwargs['distance_m'], 1.0)
        self.assertEqual(self.node.execute_motion.call_args.kwargs['expected_epoch'], 4)
        self.assertIn('Avancei', result['reply'])
        self.assertIsNone(self.node.mission_proposal)
        # Single use: a double-click can never execute twice.
        again = self.agent.confirm_mission_proposal(proposal['proposal_id'])
        self.assertFalse(again['ok'])
        self.assertEqual(again['reason'], 'missing')
        self.node.execute_motion.assert_called_once()

    def test_english_proposal_prompt(self):
        reply = self.propose('Approach door portal-1', _intent('approach_door', target_id='portal-1'))
        self.assertIn('Proposal ready:', reply)
        self.assertIn("say 'confirm'", reply)
        self.agent.node_approach_door.assert_not_called()
        self.assertEqual(self.node.mission_proposal['language'], 'en-US')
        result = self.agent.confirm_mission_proposal(None)
        self.assertTrue(result['ok'])
        self.agent.node_approach_door.assert_called_once()
        self.assertEqual(self.agent.node_approach_door.call_args.args[0]['action_plan'].target_id, 'portal-1')

    def test_vocal_confirmation_and_cancellation(self):
        self.propose(conversation_id='conv-confirm-000001')
        with patch('backend.agent.graph.parse_robot_intent') as parse:
            reply = self.agent.process_command('sim, pode ir', conversation_id='conv-confirm-000001')
        parse.assert_not_called()
        self.node.execute_motion.assert_called_once()
        self.assertIn('Avancei', reply)
        self.propose(conversation_id='conv-confirm-000001')
        with patch('backend.agent.graph.parse_robot_intent') as parse:
            reply = self.agent.process_command('Cancelar.', conversation_id='conv-confirm-000001')
        parse.assert_not_called()
        self.assertIn('Proposta cancelada', reply)
        self.assertIsNone(self.node.mission_proposal)
        self.node.execute_motion.assert_called_once()

    def test_mismatched_id_and_expired_ttl_fail_closed(self):
        self.propose()
        pid = self.node.mission_proposal['proposal_id']
        bad = self.agent.confirm_mission_proposal('ffffffffffff')
        self.assertEqual(bad['reason'], 'mismatch')
        self.assertIsNotNone(self.node.mission_proposal)
        now = time.monotonic()
        self.node.mission_proposal['created_at'] = now - 25.0
        self.node.mission_proposal['expires_at'] = now - 5.0
        expired = self.agent.confirm_mission_proposal(pid)
        self.assertEqual(expired['reason'], 'expired')
        self.assertIsNone(self.node.mission_proposal)
        self.node.execute_motion.assert_not_called()
        # A forged TTL longer than 20 s is rejected too.
        self.propose()
        p = self.node.mission_proposal
        p['expires_at'] = p['created_at'] + 120.0
        self.assertEqual(self.agent.confirm_mission_proposal(None)['reason'], 'expired')
        self.node.execute_motion.assert_not_called()

    def test_estop_and_epoch_change_invalidate_proposal(self):
        self.propose()
        self.node.stop_requested = True
        result = self.agent.confirm_mission_proposal(None)
        self.assertEqual(result['reason'], 'stop_latched')
        self.assertIsNone(self.node.mission_proposal)
        self.node.stop_requested = False
        self.propose()
        self.node.motion_epoch += 1
        result = self.agent.confirm_mission_proposal(None)
        self.assertEqual(result['reason'], 'scene_changed')
        self.assertIsNone(self.node.mission_proposal)
        self.node.execute_motion.assert_not_called()

    def test_no_proposal_is_created_under_stop_latch(self):
        self.node.stop_requested = True
        reply = self.propose()
        self.assertIn('parada está ativa', reply.lower())
        self.assertIsNone(self.node.mission_proposal)

    def test_l0_stop_bypasses_confirmation_and_clears_proposal(self):
        self.propose()
        self.assertIsNotNone(self.node.mission_proposal)
        reply, _ = self.run_cmd(self.agent, 'pare agora', _intent('stop'))
        self.node.stop_robot.assert_called_once()
        self.assertIsNone(self.node.mission_proposal)
        self.assertNotIn('Proposta', reply)

    def test_busy_command_lock_refuses_api_confirmation(self):
        self.propose()
        self.agent.command_lock.acquire()
        try:
            result = self.agent.confirm_mission_proposal(None)
        finally:
            self.agent.command_lock.release()
        self.assertEqual(result['reason'], 'busy')
        self.node.execute_motion.assert_not_called()

    def test_confirm_disabled_by_default_in_sim(self):
        node = _make_node()
        agent = _make_agent(node)
        self.run_cmd(agent, 'Avance um metro', _intent('forward', distance_m=1.0))
        node.execute_motion.assert_called_once()
        self.assertIsNone(node.mission_proposal)


class GatewayProposalTests(_Base):
    def setUp(self):
        super().setUp()
        import nara_web_server as web
        self.web = web
        self.node = _make_node(_Profile(confirm_motion=True))
        self.node.battery_snapshot = lambda: {'voltage': 24.6, 'percentage': 81.234, 'status': 'Descarregando',
                                              'source': '/noblenara/battery_status', 'age_s': 0.4}
        self.agent = _make_agent(self.node)

    def client(self, agent=True):
        return patch.dict(self.web.SHARED_STATE, {
            'ros_node': self.node,
            'agent_system': self.agent if agent else None,
            'active_state_node': 'IDLE',
            'state_history': [],
            'last_chat_messages': [],
        })

    def test_confirm_endpoint_executes_once_and_then_409(self):
        self.run_cmd(self.agent, 'Avance um metro', _intent('forward', distance_m=1.0))
        pid = self.node.mission_proposal['proposal_id']
        with self.client(), TestClient(self.web.app) as client:
            ok = client.post('/api/agent/confirm-proposal', json={'proposal_id': pid})
            self.assertEqual(ok.status_code, 200, ok.text)
            self.assertEqual(ok.json()['status'], 'confirmed')
            self.assertEqual(ok.json()['action_type'], 'move_relative')
            self.node.execute_motion.assert_called_once()
            again = client.post('/api/agent/confirm-proposal', json={'proposal_id': pid})
            self.assertEqual(again.status_code, 409)
            self.node.execute_motion.assert_called_once()

    def test_confirm_endpoint_409_on_stop_latch_and_expiry(self):
        self.run_cmd(self.agent, 'Avance um metro', _intent('forward', distance_m=1.0))
        self.node.stop_requested = True
        with self.client(), TestClient(self.web.app) as client:
            resp = client.post('/api/agent/confirm-proposal', json={})
            self.assertEqual(resp.status_code, 409)
            self.assertIn('parada', resp.json()['detail'].lower())
        self.node.stop_requested = False
        self.run_cmd(self.agent, 'Avance um metro', _intent('forward', distance_m=1.0))
        self.node.mission_proposal['created_at'] -= 30.0
        self.node.mission_proposal['expires_at'] -= 30.0
        with self.client(), TestClient(self.web.app) as client:
            resp = client.post('/api/agent/confirm-proposal')
            self.assertEqual(resp.status_code, 409)
        self.node.execute_motion.assert_not_called()

    def test_cancel_endpoint_and_cross_origin_block(self):
        self.run_cmd(self.agent, 'Avance um metro', _intent('forward', distance_m=1.0))
        pid = self.node.mission_proposal['proposal_id']
        with self.client(), TestClient(self.web.app) as client:
            evil = client.post('/api/agent/confirm-proposal', json={'proposal_id': pid},
                               headers={'Origin': 'https://evil.example'})
            self.assertEqual(evil.status_code, 403)
            bad = client.post('/api/agent/confirm-proposal', json={'proposal_id': 'not-hex!'})
            self.assertEqual(bad.status_code, 422)
            canceled = client.post('/api/agent/cancel-proposal', json={'proposal_id': pid})
            self.assertEqual(canceled.status_code, 200, canceled.text)
            self.assertEqual(canceled.json()['status'], 'canceled')
            missing = client.post('/api/agent/cancel-proposal', json={'proposal_id': pid})
            self.assertEqual(missing.status_code, 409)
        self.node.execute_motion.assert_not_called()

    def test_state_and_telemetry_expose_battery_profile_and_sanitized_proposal(self):
        self.run_cmd(self.agent, 'Avance um metro', _intent('forward', distance_m=1.0))
        pid = self.node.mission_proposal['proposal_id']
        with self.client(agent=False), TestClient(self.web.app) as client:
            st = client.get('/api/state').json()
        self.assertEqual(st['battery'], {'voltage': 24.6, 'percentage': 81.2, 'status': 'Descarregando',
                                         'source': '/noblenara/battery_status', 'age_s': 0.4})
        self.assertEqual(st['runtime_profile']['mode'], 'real_chair')
        self.assertTrue(st['runtime_profile']['confirm_motion'])
        self.assertTrue(st['runtime_profile']['push_to_talk_default'])
        mp = st['mission_proposal']
        self.assertEqual(mp['proposal_id'], pid)
        self.assertEqual(mp['action_type'], 'move_relative')
        self.assertIn('avançar', mp['summary'])
        self.assertTrue(0 < mp['remaining_s'] <= 20)
        for internal in ('dispatch', 'action', 'scene_epoch', 'created_at', 'expires_at', 'conversation_id'):
            self.assertNotIn(internal, mp)
        tel = json.loads(self.web._build_telemetry_message(self.node))['payload']
        self.assertEqual(tel['battery']['percentage'], 81.2)
        self.assertEqual(tel['runtime_profile']['mode'], 'real_chair')
        self.assertEqual(tel['mission_proposal']['proposal_id'], pid)

    def test_state_defaults_without_battery_or_profile(self):
        node = _make_node()
        with patch.dict(self.web.SHARED_STATE, {'ros_node': node, 'agent_system': None, 'active_state_node': 'IDLE',
                                                'state_history': [], 'last_chat_messages': []}), \
                TestClient(self.web.app) as client:
            st = client.get('/api/state').json()
        self.assertEqual(st['battery'], {'voltage': None, 'percentage': None, 'status': 'Sem dados', 'source': None})
        self.assertEqual(st['runtime_profile']['mode'], 'sim')
        self.assertFalse(st['runtime_profile']['shadow_mode'])
        self.assertFalse(st['runtime_profile']['confirm_motion'])
        self.assertIsNone(st['mission_proposal'])

    def test_shadow_mode_blocks_manual_gateway_motion(self):
        self.node.runtime_profile = _Profile(shadow_mode=True)
        self.node.publish_twist = Mock(return_value=True)
        with self.client(), TestClient(self.web.app) as client:
            resp = client.post('/api/motion', json={'motion_epoch': 4, 'linear': 0.2, 'angular': 0.0})
            self.assertEqual(resp.status_code, 409)
            self.assertIn('MODO SOMBRA', resp.json()['detail'])
        self.node.publish_twist.assert_not_called()

    def test_base_nav2_resume_succeeds_without_bridge_ack_and_shadow_blocks_resume(self):
        self.node.runtime_profile = _Profile(actuation_owner='base_nav2', confirm_motion=True)
        self.node.stop_requested = True
        self.node.bridge_ack_epoch = -1
        self.node.bridge_ack_enabled = False
        self.node.bridge_ack_time = 0.0

        def _resume():
            self.node.stop_requested = False
            self.node.motion_epoch += 1
            return True

        self.node.resume_robot = _resume
        with self.client(), TestClient(self.web.app) as client:
            ok = client.post('/api/control/resume')
            self.assertEqual(ok.status_code, 200, ok.text)
            self.assertEqual(ok.json(), {'status': 'ready', 'motion_epoch': 5})
            self.assertFalse(self.node.stop_requested)
            self.node.stop_robot.assert_not_called()

            # Shadow mode must refuse /api/control/resume upfront.
            self.node.runtime_profile = _Profile(shadow_mode=True, actuation_owner='base_nav2')
            blocked = client.post('/api/control/resume')
            self.assertEqual(blocked.status_code, 409)
            self.assertIn('MODO SOMBRA', blocked.json()['detail'])

    def test_confirm_endpoint_returns_safety_approved_false_on_lidar_veto_and_records_conversation(self):
        from backend.agent.conversation import ConversationMemory
        self.agent.conversations = ConversationMemory()
        cid = 'conv-veto-check-01'
        self.run_cmd(self.agent, 'Avance um metro', _intent('forward', distance_m=1.0), conversation_id=cid)
        pid = self.node.mission_proposal['proposal_id']
        # Obstacle appears right in front before operator clicks Confirm.
        self.node.frontal_distance = 0.35
        with self.client(), TestClient(self.web.app) as client:
            resp = client.post('/api/agent/confirm-proposal', json={'proposal_id': pid})
            self.assertEqual(resp.status_code, 200, resp.text)
            body = resp.json()
            self.assertFalse(body['safety_approved'])
            self.assertIn('Obstáculo detectado', body['reply'])
        self.node.execute_motion.assert_not_called()
        _, history = self.agent.conversations.begin(cid, 'próxima pergunta')
        self.assertTrue(any('Obstáculo detectado' in turn['content'] for turn in history if turn['role'] == 'assistant'))

    def test_shadow_mode_blocks_manual_pull_consent_except_cancel(self):
        self.node.runtime_profile = _Profile(shadow_mode=True)
        session = SimpleNamespace(apply=Mock(return_value={'prompt': 'Cancelado.', 'stage': 'idle', 'revision': 2}))
        self.node.manual_pull_session = session
        self.node.mapping = SimpleNamespace(snapshot=lambda _limit=0: {'semantic_memory': {}, 'persistence': {}}, generation=1)
        payload = {
            'conversation_id': 'conv-manual-pull-01',
            'operation_id': 'op-manual-01',
            'revision': 1,
            'choice': 'authorize_pull',
        }
        with self.client(), TestClient(self.web.app) as client:
            blocked = client.post('/api/assistance/manual-pull/consent', json=payload)
            self.assertEqual(blocked.status_code, 409)
            self.assertIn('MODO SOMBRA', blocked.json()['detail'])
            session.apply.assert_not_called()
            allowed_cancel = client.post('/api/assistance/manual-pull/consent', json={**payload, 'choice': 'cancel'})
            self.assertEqual(allowed_cancel.status_code, 200, allowed_cancel.text)
            session.apply.assert_called_once()


class Round2HardeningTests(_Base):
    def test_assist_door_requires_confirmation_when_confirm_motion_is_enabled(self):
        node = _make_node(_Profile(confirm_motion=True, shadow_mode=False))
        agent = _make_agent(node)
        agent.node_assist_door = Mock(return_value={'execution_result': 'Aproximação ao puxador iniciada.'})
        agent.graph = agent._build_graph()
        for choice in ('approach_handle', 'inspect_viewpoint', 'authorize_pull', 'continue_pull'):
            with self.subTest(choice=choice):
                reply, _ = self.run_cmd(
                    agent, f'assist {choice}',
                    _intent('assist_door', target_id='door-1', door_assistance=choice),
                )
                self.assertIn('Proposta pronta', reply)
                agent.node_assist_door.assert_not_called()
                self.assertEqual(node.mission_proposal['action_type'], 'assist_door')
                confirmed = agent.confirm_mission_proposal(node.mission_proposal['proposal_id'])
                self.assertTrue(confirmed['ok'])
                self.assertEqual(agent.node_assist_door.call_count, 1)
                agent.node_assist_door.reset_mock()

        # Read-only assist_door choices (status, cancel, request_help) are NOT intercepted.
        for ro_choice in ('status', 'cancel', 'request_help'):
            reply, _ = self.run_cmd(
                agent, f'assist {ro_choice}',
                _intent('assist_door', target_id='door-1', door_assistance=ro_choice),
            )
            self.assertIsNone(node.mission_proposal)
            agent.node_assist_door.assert_called_once()
            agent.node_assist_door.reset_mock()

    def test_base_nav2_move_relative_dispatches_via_nav2_and_vetoes_single_lidar_reverse_upfront(self):
        profile = _Profile(confirm_motion=True, actuation_owner='base_nav2', single_lidar_360=True)
        node = _make_node(profile)
        sent_goals = []

        def _send_nav2_goal(x, y, yaw, expected_epoch=None, **_kw):
            sent_goals.append((round(x, 3), round(y, 3), round(yaw, 3), expected_epoch))
            return True, 'ok'

        node.navigation = SimpleNamespace(
            active=False, frame='map', grid=None, meta=None,
            send_nav2_goal=_send_nav2_goal,
            snapshot=lambda: {'active': False, 'status': 'succeeded', 'map_to_odom': None},
            cancel=Mock(),
        )
        node.mapping = SimpleNamespace(
            generation=1,
            snapshot=lambda _limit=1: {
                'frame_id': 'map',
                'persistence': {'map_id': 'm1', 'localization': 'current_session'},
                'semantic_memory': {'last_visit_pose': [2.0, 3.0, 0.0]},
            },
        )
        agent = _make_agent(node)

        # 1. Backward with single_lidar_360=True is vetoed BEFORE creating a doomed proposal.
        rev_reply, _ = self.run_cmd(agent, 'Recue 1 metro', _intent('backward', distance_m=1.0))
        self.assertIn('Ré bloqueada', rev_reply)
        self.assertIsNone(node.mission_proposal)
        self.assertEqual(sent_goals, [])

        # 2. Forward 1.5 m creates proposal and dispatches (3.5, 3.0, 0.0) via Nav2 on confirm.
        fwd_reply, _ = self.run_cmd(agent, 'Avance 1,5 m', _intent('forward', distance_m=1.5))
        self.assertIn('Proposta pronta', fwd_reply)
        res = agent.confirm_mission_proposal(node.mission_proposal['proposal_id'])
        self.assertTrue(res['ok'], res)
        self.assertTrue(res['safety_approved'])
        node.execute_motion.assert_not_called()
        self.assertEqual(sent_goals[-1], (3.5, 3.0, 0.0, 4))

        # 3. Turn left 90° dispatches (2.0, 3.0, pi/2) via Nav2.
        self.run_cmd(agent, 'Gire à esquerda', _intent('turn_left', angle_deg=90.0))
        res_turn = agent.confirm_mission_proposal(node.mission_proposal['proposal_id'])
        self.assertTrue(res_turn['ok'])
        self.assertTrue(res_turn['safety_approved'])
        self.assertEqual(sent_goals[-1], (2.0, 3.0, round(math.pi / 2, 3), 4))

        # 4. Unlocalized base_nav2 fails closed cleanly with safety_approved=False.
        node.mapping.snapshot = lambda _limit=1: {
            'frame_id': 'map',
            'persistence': {'map_id': 'm1', 'localization': 'awaiting_slam_relocalization'},
            'semantic_memory': {'last_visit_pose': None},
        }
        self.run_cmd(agent, 'Avance 1 m', _intent('forward', distance_m=1.0))
        unloc = agent.confirm_mission_proposal(node.mission_proposal['proposal_id'])
        self.assertFalse(unloc['safety_approved'])
        self.assertIn('Localização', unloc['reply'])

    def test_turn_by_angle_fails_fast_on_base_nav2_and_supports_single_lidar(self):
        from backend.agent.motion import turn_by_angle
        node = _make_node(_Profile(actuation_owner='base_nav2', single_lidar_360=True))
        node.publish_twist = Mock(return_value=False)
        t0 = time.perf_counter()
        ok, msg = turn_by_angle(node, math.pi / 2, 4)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertFalse(ok)
        self.assertLess(elapsed_ms, 50.0)
        self.assertIn('base Nav2', msg)
        node.publish_twist.assert_not_called()
        self.assertFalse(graph_mod._can_publish_direct_twist(node))

        # Single-LiDAR with safety_bridge owner must not require scan_times['rear'].
        clock = [50.0]
        sim_single = _make_node(_Profile(actuation_owner='safety_bridge', single_lidar_360=True, mode='sim'))
        sim_single.odom_received = 50.0
        sim_single.safety_bridge_time = 50.0
        sim_single.scan_times = {'front': 50.0, 'rear': 0.0}
        sim_single.current_yaw = 0.0

        def _pub(_v, w, expected_epoch=None):
            sim_single.current_yaw += w * 0.5
            clock[0] += 0.1
            sim_single.odom_received = clock[0]
            sim_single.safety_bridge_time = clock[0]
            sim_single.scan_times['front'] = clock[0]
            return True

        sim_single.publish_twist = _pub
        with patch('backend.agent.motion.time.monotonic', side_effect=lambda: clock[0]), \
                patch('backend.agent.motion.time.sleep', side_effect=lambda _dt: None):
            ok_s, msg_s = turn_by_angle(sim_single, math.radians(20.0), 4)
        self.assertTrue(ok_s, msg_s)

    def test_stale_proposal_cleared_on_new_turn_and_vocal_ownership_and_pose_drift_enforced(self):
        node = _make_node(_Profile(confirm_motion=True))
        node.mapping = SimpleNamespace(
            generation=2,
            snapshot=lambda _limit=0: {'persistence': {'map_id': 'map-a'}, 'semantic_memory': {}},
        )
        agent = _make_agent(node)

        # 1. Vocal confirm/cancel strictly enforces conversation_id match (including None mismatch).
        self.run_cmd(agent, 'Avance 2 m', _intent('forward', distance_m=2.0), conversation_id='conv-owner-0001')
        wrong_cancel = agent.process_command('cancelar', conversation_id='conv-other-0002')
        self.assertIn('outra conversa', wrong_cancel)
        self.assertIsNotNone(node.mission_proposal)
        none_confirm = agent.process_command('confirmar', conversation_id=None)
        self.assertIn('outra conversa', none_confirm)
        self.assertIsNotNone(node.mission_proposal)

        # 2. A subsequent non-concurrent turn entering parse_intent clears the stale proposal.
        self.run_cmd(
            agent, 'Tem alguma porta?',
            _intent('chat', explanation='A porta está fechada. Posso me aproximar a 1,5 m da porta.'),
            conversation_id='conv-owner-0001',
        )
        self.assertIsNone(node.mission_proposal)

        # 3. record_pending_offer also clears any held proposal.
        self.run_cmd(agent, 'Avance 2 m', _intent('forward', distance_m=2.0), conversation_id='conv-owner-0001')
        self.assertIsNotNone(node.mission_proposal)
        agent.record_pending_offer(
            'conv-owner-0001',
            {'map_id': 'map-a', 'generation': 2, 'pose': [1.0, 2.0, 0.1], 'pose_received_monotonic_s': 10.0},
            tool='approach_door', target_id='portal-1',
        )
        self.assertIsNone(node.mission_proposal)

        # 4. Physical joystick drift (>= 0.5 m or >= 0.35 rad) or map generation change invalidates proposal.
        self.run_cmd(agent, 'Avance 1 m', _intent('forward', distance_m=1.0), conversation_id='conv-owner-0001')
        node.current_x += 0.55
        drifted = agent.confirm_mission_proposal(None)
        self.assertEqual(drifted['reason'], 'scene_changed')
        self.assertIsNone(node.mission_proposal)
        node.execute_motion.assert_not_called()

        self.run_cmd(agent, 'Avance 1 m', _intent('forward', distance_m=1.0), conversation_id='conv-owner-0001')
        node.mapping.generation = 3
        gen_changed = agent.confirm_mission_proposal(None)
        self.assertEqual(gen_changed['reason'], 'scene_changed')
        node.execute_motion.assert_not_called()

    def test_shadow_audit_hardening_against_symlink_fifo_loose_perms_and_nan(self):
        import backend.auth as auth_mod
        node = _make_node(_Profile(shadow_mode=True))
        node.current_x = float('nan')
        agent = _make_agent(node)

        # 1. Default path uses DATA_ROOT / 'shadow_audit.jsonl' with mode 0600 (and tightens pre-existing 0666).
        data_dir = Path(self.tmp.name) / 'private_data'
        data_dir.mkdir()
        default_log = data_dir / 'shadow_audit.jsonl'
        default_log.write_text('', encoding='utf-8')
        os.chmod(default_log, 0o666)
        with patch.dict(os.environ, {'NARA_SHADOW_AUDIT_LOG': ''}), \
                patch.object(auth_mod, 'DATA_ROOT', data_dir):
            ok = agent._write_shadow_audit(
                user_text='teste', action_type='move_relative',
                args={'nan_val': float('nan'), 'arr': [1.0, float('inf')]}, gate_blocked=False,
            )
        self.assertTrue(ok)
        self.assertEqual(os.stat(default_log).st_mode & 0o777, 0o600)
        parsed = json.loads(default_log.read_text(encoding='utf-8').strip())
        self.assertIsNone(parsed['args']['nan_val'])
        self.assertEqual(parsed['args']['arr'], [1.0, None])

        # 2. Symlink target is rejected via O_NOFOLLOW without modifying target file.
        victim = Path(self.tmp.name) / 'victim.txt'
        victim.write_text('untouched\n', encoding='utf-8')
        symlink_log = Path(self.tmp.name) / 'symlink.jsonl'
        symlink_log.symlink_to(victim)
        with patch.dict(os.environ, {'NARA_SHADOW_AUDIT_LOG': str(symlink_log)}):
            self.assertFalse(agent._write_shadow_audit(
                user_text='x', action_type='explore', args={}, gate_blocked=False,
            ))
        self.assertEqual(victim.read_text(encoding='utf-8'), 'untouched\n')

        # 3. Pre-created FIFO is rejected immediately without blocking (O_NONBLOCK + S_ISREG).
        fifo_log = Path(self.tmp.name) / 'pipe.jsonl'
        os.mkfifo(fifo_log)
        t0 = time.perf_counter()
        with patch.dict(os.environ, {'NARA_SHADOW_AUDIT_LOG': str(fifo_log)}):
            self.assertFalse(agent._write_shadow_audit(
                user_text='x', action_type='explore', args={}, gate_blocked=False,
            ))
        self.assertLess(time.perf_counter() - t0, 0.2)

    def test_robots_real_chair_camera_routes_primary_and_user_compressed_stream(self):
        import asyncio
        from backend import robots
        node = _make_node(_Profile(
            mode='real_chair', actuation_owner='base_nav2',
            camera_rgb_topic='/zed/zed_node/rgb/image_rect_color',
            user_cam_topic='/noblenara/camera_usuario/compressed',
        ))
        node.robot_codename = 'alfa'
        node.latest_camera_frame = (1, b'\xff\xd8\xff\xe0primary-zed-jpeg\xff\xd9')
        node.user_cam_snapshot = lambda: {'data': b'\xff\xd8\xff\xe0user-tablet-jpeg\xff\xd9', 'format': 'jpeg', 'age_s': 0.1}
        node.get_topic_names_and_types = Mock(side_effect=AssertionError('must not query sim Image topic graph'))
        data_dir = Path(self.tmp.name) / 'robots_data'
        data_dir.mkdir()
        with patch.object(robots, 'DATA_ROOT', data_dir):
            robots.configure(lambda: node)
            self.addCleanup(lambda: robots.configure(lambda: None))

            async def _read_first_chunks():
                r_main = await robots.robot_camera('nara-alfa', 'main')
                c_main = await asyncio.wait_for(r_main.body_iterator.__anext__(), timeout=1.5)
                await r_main.body_iterator.aclose()
                r_sec = await robots.robot_camera('nara-alfa', 'secondary')
                c_sec = await asyncio.wait_for(r_sec.body_iterator.__anext__(), timeout=1.5)
                await r_sec.body_iterator.aclose()
                return c_main, c_sec

            c_main, c_sec = asyncio.run(_read_first_chunks())
        self.assertIn(b'primary-zed-jpeg', c_main)
        self.assertIn(b'user-tablet-jpeg', c_sec)
        node.get_topic_names_and_types.assert_not_called()


if __name__ == '__main__':
    unittest.main()
