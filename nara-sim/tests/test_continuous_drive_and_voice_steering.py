"""Tests for continuous forward driving, gentle 10 deg voice-prosody steering, and estop non-hallucination."""
import math
import sys
import threading
import time
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'nara-sim/src/smartwheelchair/scripts'))

from backend.agent.voice_steering import (
    DEFAULT_CRUISE_SPEED_MPS,
    DEFAULT_STEERING_ANGLE_DEG,
    MAX_CRUISE_SPEED_MPS,
    MAX_PROSODY_STEERING_DEG,
    MIN_CRUISE_SPEED_MPS,
    SLOW_CRUISE_SPEED_MPS,
    VoiceProsody,
    assistant_asked_choice_or_door_question,
    assistant_mentioned_door_context,
    compute_adjusted_cruise_speed,
    detect_direct_steering_command,
    detect_speed_adjustment,
    is_continuous_forward_command,
    is_direct_motion_request,
    is_prepositional_side_referent,
    resolve_initial_cruise_speed,
    resolve_steering_angle,
)


class VoiceSteeringRulesTests(unittest.TestCase):
    def test_continuous_forward_recognition_distinguishes_distances_and_doors(self):
        for phrase in (
            'ande para frente',
            'ande ae para frente',
            'vai para frente',
            'siga em frente',
            'para frente',
            'frente',
            'go forward',
            'move forward',
            'keep going straight',
        ):
            with self.subTest(phrase=phrase):
                self.assertTrue(is_continuous_forward_command(phrase))

        for non_continuous in (
            'ande 5 metros',
            'ande 10 metros para frente',
            'avance dois metros',
            'chegue mais perto',
            'atravesse a porta da frente',
            'aproxime da porta',
            'não ande para frente',
            'recue',
            'esquerda',
            'pode andar para frente?',
        ):
            with self.subTest(phrase=non_continuous):
                self.assertFalse(is_continuous_forward_command(non_continuous))

    def test_direct_steering_default_is_10_deg_and_scales_with_voice_prosody(self):
        self.assertEqual(detect_direct_steering_command('esquerda'), 'turn_left')
        self.assertEqual(detect_direct_steering_command('direita'), 'turn_right')
        self.assertEqual(detect_direct_steering_command('esqueeerda!'), 'turn_left')
        self.assertEqual(detect_direct_steering_command('vai pra direita'), 'turn_right')
        self.assertIsNone(detect_direct_steering_command('atravesse a porta da esquerda'))
        self.assertIsNone(detect_direct_steering_command('ande 2 metros para a esquerda'))
        self.assertIsNone(detect_direct_steering_command('não vire à direita'))

        # Bare 'esquerda' defaults to gentle 10 deg
        default_res = resolve_steering_angle('esquerda')
        self.assertEqual(default_res.angle_deg, DEFAULT_STEERING_ANGLE_DEG)
        self.assertEqual(default_res.source, 'default_gentle')

        # Real voice prosody scales monotonically with duration/intensity/intonation
        soft = resolve_steering_angle(
            'esquerda',
            prosody=VoiceProsody(duration_ms=340, rms_peak=0.05, intensity_ratio=1.6, pitch_hz=150, pitch_delta_hz=5),
        )
        medium = resolve_steering_angle(
            'esquerda',
            prosody=VoiceProsody(duration_ms=880, rms_peak=0.18, intensity_ratio=3.8, pitch_hz=180, pitch_delta_hz=42),
        )
        strong = resolve_steering_angle(
            'esquerda',
            prosody=VoiceProsody(duration_ms=1600, rms_peak=0.45, intensity_ratio=7.0, pitch_hz=230, pitch_delta_hz=95),
        )
        self.assertEqual(soft.source, 'voice_prosody')
        self.assertAlmostEqual(soft.angle_deg, 8.0, delta=3.0)
        self.assertGreater(medium.angle_deg, soft.angle_deg + 8.0)
        self.assertGreater(strong.angle_deg, medium.angle_deg + 8.0)
        self.assertLessEqual(strong.angle_deg, MAX_PROSODY_STEERING_DEG)

        # Typed elongation and softeners also modulate cleanly
        gentle_txt = resolve_steering_angle('um pouco para a direita')
        elong_txt = resolve_steering_angle('esqueeerda!')
        self.assertLess(gentle_txt.angle_deg, DEFAULT_STEERING_ANGLE_DEG)
        self.assertGreater(elong_txt.angle_deg, DEFAULT_STEERING_ANGLE_DEG + 10.0)

        # Explicit degrees always override prosody
        explicit = resolve_steering_angle('vire 90 graus para a esquerda', prosody=VoiceProsody(duration_ms=300))
        self.assertEqual(explicit.angle_deg, 90.0)
        self.assertEqual(explicit.source, 'explicit')
        half_turn = resolve_steering_angle('meia volta')
        self.assertEqual(half_turn.angle_deg, 180.0)

    def test_context_aware_steering_prevents_hijack_under_choice_question_and_door_context(self):
        # Exact live transcript free-text chat question from NARA (without pending_door armed)
        live_question = (
            'Não consigo identificar com certeza o estado de abertura nem a direção. '
            'Você prefere informar à esquerda ou à direita, e confirmar se a passagem é aberta ou vidreira?'
        )
        history_choice = [
            {'role': 'user', 'content': 'atravesse a porta'},
            {'role': 'assistant', 'content': live_question},
        ]
        self.assertTrue(assistant_asked_choice_or_door_question(history_choice))
        self.assertTrue(assistant_mentioned_door_context(history_choice))

        # Structured door disambiguation question also detected
        self.assertTrue(
            assistant_asked_choice_or_door_question([
                {
                    'role': 'assistant',
                    'content': 'Qual porta você quer atravessar? Vejo 2: 1: à esquerda, a 2.5 m; 2: à direita, a 2.8 m.',
                }
            ])
        )
        self.assertTrue(
            assistant_asked_choice_or_door_question([
                {
                    'role': 'assistant',
                    'content': 'Para atravessar um vão, preciso de uma direção e um estado de abertura confirmados.',
                }
            ])
        )

        # Normal driving / non-choice replies MUST NOT trigger choice-question suppression
        for normal_reply in (
            '✅ Ajustando 10° para a direita (ajuste padrão suave).',
            '✅ Avançando continuamente para frente até ordem de parada ou sensor de obstáculo.',
            'Olá! Como posso ajudar?',
            'Ainda não vejo nenhuma porta localizada recentemente para atravessar. Posso observar novamente com a câmera; nenhum movimento foi enviado.',
        ):
            with self.subTest(normal_reply=normal_reply):
                self.assertFalse(assistant_asked_choice_or_door_question([{'role': 'assistant', 'content': normal_reply}]))

        # When choice_question_active=True, NEVER hijack any short side reply
        for side_reply in (
            'a direita', 'à direita', 'direita', 'da direita', 'a da direita',
            'a esquerda', 'à esquerda', 'esquerda', 'da esquerda', 'a da esquerda',
            'left', 'right', 'the right', 'on the left',
        ):
            with self.subTest(side_reply=side_reply):
                self.assertIsNone(detect_direct_steering_command(side_reply, choice_question_active=True))
                self.assertFalse(is_direct_motion_request(side_reply, choice_question_active=True))

        # When door context was just displayed (e.g. visible_door_report without open question),
        # prepositional referent answers are NOT hijacked, while bare/verb/prosody steering stays instant!
        door_report = (
            '👁️ Visão da NARA: Vejo 2 portas: 1: à esquerda, a 2.5 m (abertura ainda incerta); '
            '2: à direita, a 2.8 m (parece fechada).'
        )
        self.assertFalse(assistant_asked_choice_or_door_question([{'role': 'assistant', 'content': door_report}]))
        self.assertTrue(assistant_mentioned_door_context([{'role': 'assistant', 'content': door_report}]))

        for prep_ref in (
            'a direita', 'à direita', 'da direita', 'a da direita',
            'a esquerda', 'à esquerda', 'da esquerda', 'a da esquerda',
            'the right', 'on the right', 'the left', 'on the left',
        ):
            with self.subTest(prep_ref=prep_ref):
                self.assertTrue(is_prepositional_side_referent(prep_ref))
                self.assertIsNone(detect_direct_steering_command(prep_ref, door_or_choice_context=True))

        for direct_steer, expected in (
            ('esquerda', 'turn_left'),
            ('direita', 'turn_right'),
            ('vai pra direita', 'turn_right'),
            ('esqueeerda!', 'turn_left'),
            ('vire à direita', 'turn_right'),
        ):
            with self.subTest(direct_steer=direct_steer):
                self.assertFalse(is_prepositional_side_referent(direct_steer))
                self.assertEqual(detect_direct_steering_command(direct_steer, door_or_choice_context=True), expected)
                self.assertEqual(
                    detect_direct_steering_command(direct_steer, door_or_choice_context=True, in_continuous_cruise=True),
                    expected,
                )

        # Bare confirmation replies ('pode ir', 'go ahead') must NOT hijack as continuous forward
        for confirm_phrase in ('pode ir', 'vai', 'ir', 'go ahead'):
            with self.subTest(confirm_phrase=confirm_phrase):
                self.assertFalse(is_continuous_forward_command(confirm_phrase))
        for valid_fwd in ('pode ir para frente', 'vai para frente', 'go forward', 'go straight ahead', 'ande devagar para frente'):
            with self.subTest(valid_fwd=valid_fwd):
                self.assertTrue(is_continuous_forward_command(valid_fwd))

    def test_speed_adjustment_detection_and_bounded_cruise_speed_changes(self):
        for phrase, expected in (
            ('mais devagar', 'slower'),
            ('devagar', 'slower'),
            ('ande mais devagar', 'slower'),
            ('diminui a velocidade', 'slower'),
            ('desacelera', 'slower'),
            ('slower', 'slower'),
            ('slow down', 'slower'),
            ('mais rápido', 'faster'),
            ('acelera', 'faster'),
            ('aumenta a velocidade', 'faster'),
            ('faster', 'faster'),
            ('speed up', 'faster'),
            ('velocidade normal', 'normal'),
            ('normal speed', 'normal'),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(detect_speed_adjustment(phrase), expected)

        for non_speed in ('não acelere', 'mais devagar?', 'atravesse a porta devagar', 'ande 2 metros devagar', 'esquerda'):
            with self.subTest(non_speed=non_speed):
                self.assertIsNone(detect_speed_adjustment(non_speed))

        self.assertEqual(resolve_initial_cruise_speed('ande devagar para frente'), SLOW_CRUISE_SPEED_MPS)
        self.assertEqual(resolve_initial_cruise_speed('ande para frente'), DEFAULT_CRUISE_SPEED_MPS)

        v1, ch1 = compute_adjusted_cruise_speed(DEFAULT_CRUISE_SPEED_MPS, 'slower')
        self.assertTrue(ch1)
        self.assertLess(v1, DEFAULT_CRUISE_SPEED_MPS)
        v_min, ch_min = compute_adjusted_cruise_speed(MIN_CRUISE_SPEED_MPS, 'slower')
        self.assertEqual(v_min, MIN_CRUISE_SPEED_MPS)
        self.assertFalse(ch_min)

        self.assertEqual(MAX_CRUISE_SPEED_MPS, 0.35)
        v_up, ch_up = compute_adjusted_cruise_speed(DEFAULT_CRUISE_SPEED_MPS, 'faster')
        self.assertTrue(ch_up)
        self.assertGreater(v_up, DEFAULT_CRUISE_SPEED_MPS)
        v_max, ch_max = compute_adjusted_cruise_speed(MAX_CRUISE_SPEED_MPS, 'faster')
        self.assertEqual(v_max, MAX_CRUISE_SPEED_MPS)
        self.assertLessEqual(v_max, 0.35)
        self.assertFalse(ch_max)

        v_norm, ch_norm = compute_adjusted_cruise_speed(MIN_CRUISE_SPEED_MPS, 'normal')
        self.assertEqual(v_norm, DEFAULT_CRUISE_SPEED_MPS)
        self.assertTrue(ch_norm)


class ContinuousCruiseNodeTests(unittest.TestCase):
    def _make_node(self):
        from nara_agent_node import NaraRosNode

        node = SimpleNamespace(
            lock=threading.RLock(),
            _lease_lock=threading.Lock(),
            _cmd_pub_lock=threading.Lock(),
            motion_epoch=7,
            stop_requested=False,
            navigation=SimpleNamespace(active=False, cancel=Mock()),
            current_x=0.0,
            current_y=0.0,
            current_yaw=0.0,
            frontal_distance=20.0,
            odom_received=time.monotonic(),
            scan_times={'front': time.monotonic(), 'rear': time.monotonic()},
            safety_bridge_time=time.monotonic(),
            safety_bridge_status='ready',
            last_decision={},
            motion_progress={'status': 'idle', 'requested_m': None, 'traveled_m': 0.0},
            safety_reason='',
            manual_command=None,
            get_logger=lambda: Mock(),
            _cruise_cancel=threading.Event(),
            _cruise_thread=None,
            _cruise_active=False,
            _cruise_epoch=None,
            _cruise_linear_x=0.25,
            _cruise_steer_remaining_rad=0.0,
        )
        node.is_continuous_motion_active = MethodType(NaraRosNode.is_continuous_motion_active, node)
        node.cancel_continuous_motion = MethodType(NaraRosNode.cancel_continuous_motion, node)
        node.steer_continuous = MethodType(NaraRosNode.steer_continuous, node)
        node.start_continuous_motion = MethodType(NaraRosNode.start_continuous_motion, node)
        return node

    def test_continuous_cruise_steers_on_the_fly_and_stops_on_obstacle_sensor(self):
        node = self._make_node()
        notices = []
        commands = []

        def fake_publish(vx, wz, expected_epoch=None):
            now = time.monotonic()
            with node.lock:
                node.odom_received = now
                node.scan_times = {'front': now, 'rear': now}
                node.safety_bridge_time = now
                node.current_x += vx * 0.1 * math.cos(node.current_yaw)
                node.current_y += vx * 0.1 * math.sin(node.current_yaw)
                node.current_yaw += wz * 0.1
                commands.append((vx, wz))
            return True

        node.publish_twist = fake_publish
        ok, msg = node.start_continuous_motion(
            linear_x=0.25,
            angular_z=0.0,
            expected_epoch=7,
            on_stop=notices.append,
        )
        self.assertTrue(ok, msg)
        self.assertTrue(node.is_continuous_motion_active())

        # Let it roll forward briefly, then queue a 10 deg left steering adjustment while moving
        time.sleep(0.25)
        steer_ok, steer_msg = node.steer_continuous(math.radians(10.0), expected_epoch=7)
        self.assertTrue(steer_ok, steer_msg)
        time.sleep(0.95)
        self.assertGreater(math.degrees(node.current_yaw), 6.0)
        self.assertTrue(node.is_continuous_motion_active())

        # Trigger front LiDAR obstacle (< 0.80 m) -> automatic sensor brake without hard-latching estop
        with node.lock:
            node.frontal_distance = 0.65
        deadline = time.monotonic() + 2.0
        while node.is_continuous_motion_active() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(node.is_continuous_motion_active())
        self.assertFalse(node.stop_requested)
        self.assertTrue(notices and 'obstáculo' in notices[0].lower(), notices)
        self.assertEqual(commands[-1], (0.0, 0.0))

    def test_stop_robot_cancels_continuous_cruise_immediately(self):
        node = self._make_node()
        node.publish_twist = lambda vx, wz, expected_epoch=None: True
        ok, _ = node.start_continuous_motion(linear_x=0.25, expected_epoch=7)
        self.assertTrue(ok)
        self.assertTrue(node.is_continuous_motion_active())
        node.cancel_continuous_motion(join_timeout=1.0)
        self.assertFalse(node.is_continuous_motion_active())


class GraphContinuousAndLatchTests(unittest.TestCase):
    def test_direct_motion_under_estop_never_calls_ollama_or_hallucinates_door(self):
        from backend.agent.graph import NaraAgentSystem

        self.assertTrue(is_direct_motion_request('ande ae para frente'))
        self.assertTrue(is_direct_motion_request('ande 10 metros para frente'))

        node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=3,
            stop_requested=True,
            safety_bridge_status='gateway_watchdog_latched',
            frontal_distance=4.5,
            navigation=SimpleNamespace(active=False, snapshot=lambda: {}),
            mapping=SimpleNamespace(snapshot=lambda _n=1: {'persistence': {'map_id': 'm1'}}),
            last_decision={},
            runtime_profile=None,
            is_continuous_motion_active=lambda: False,
        )
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.ros_node = node
        agent.exploration = SimpleNamespace(active=False)
        agent.text_model_name = 'nara-pilot-v2-q8'
        agent.ollama_base_url = 'http://localhost:11434'
        agent.clear_mission_proposal = Mock()
        agent._runtime_flags = lambda: (False, False)

        state = {
            'user_input': 'ande ae para frente',
            'motion_epoch': 3,
            'resolved_language': 'pt-BR',
            'language_mode': 'pt-BR',
            'conversation_history': [],
        }
        with patch('backend.agent.graph.parse_robot_intent', side_effect=AssertionError('Must not call Ollama under latched estop')):
            parsed_out = agent.node_parse_intent(state)
        self.assertEqual(parsed_out['intent_source'], 'deterministic')
        guard_out = agent.node_safety_guard({**state, **parsed_out})
        self.assertFalse(guard_out['safety_approved'])
        self.assertNotIn('porta', guard_out['safety_reason'].lower())
        self.assertIn('controle', guard_out['safety_reason'].lower())

    def test_graph_never_hijacks_a_direita_after_free_text_door_question_or_pending_states(self):
        import copy
        import json
        from backend.agent.door_dialogue import DoorDialogues, door_options
        from backend.agent.graph import NaraAgentSystem

        scene = {
            'pose': [0.0, 0.0, 0.0],
            'pose_received_monotonic_s': 100.0,
            'epoch': 4,
            'generation': 1,
            'map_id': 'door-lab',
            'frame_id': 'map',
        }
        doors = [
            {'id': 'door-left', 'bearing_deg': 26.0, 'side': 'left', 'distance_m': 2.6, 'state': 'open_confirmed', 'width_m': 1.4},
            {'id': 'door-right', 'bearing_deg': -26.0, 'side': 'right', 'distance_m': 2.5, 'state': 'open_confirmed', 'width_m': 1.4},
        ]
        ctx = {'scene_identity': scene, 'visible_portals': doors, 'telemetry': {'stop_latched': False, 'lidar_front_m': 3.5}}

        node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=4,
            stop_requested=False,
            safety_bridge_status='ready',
            frontal_distance=3.5,
            navigation=SimpleNamespace(active=False, snapshot=lambda: {'active': False}),
            mapping=SimpleNamespace(snapshot=lambda _n=1: {'persistence': {'map_id': 'door-lab'}}),
            last_decision={},
            runtime_profile=None,
            is_continuous_motion_active=lambda: False,
            execute_motion=Mock(),
        )
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.ros_node = node
        agent.exploration = SimpleNamespace(active=False)
        agent.text_model_name = 'nara-pilot-v2-q8'
        agent.ollama_base_url = 'http://localhost:11434'
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal='navigate_to_landmark')
        agent.pending_routes = {}
        agent.pending_navigation = {}
        agent.pending_offers = {}
        agent._pending_routes_lock = threading.Lock()
        agent._pending_nav_lock = threading.Lock()
        agent._pending_offers_lock = threading.Lock()
        agent.clear_mission_proposal = Mock()
        agent._runtime_flags = lambda: (False, False)

        # 1) Exact live transcript bug: NARA asked free-text chat about esquerda/direita + vidreira WITHOUT pending_door!
        # User replies "a direita" with microphone voice prosody -> MUST NOT steer 8.1 deg right!
        live_history = [
            {'role': 'user', 'content': 'atravesse a porta'},
            {
                'role': 'assistant',
                'content': (
                    'Não consigo identificar com certeza o estado de abertura nem a direção. '
                    'Você prefere informar à esquerda ou à direita, e confirmar se a passagem é aberta ou vidreira?'
                ),
            },
        ]
        llm_resp = Mock()
        llm_resp.raise_for_status = Mock()
        llm_resp.json.return_value = {
            'done': True,
            'done_reason': 'stop',
            'message': {'content': json.dumps({'name': 'cross_door', 'arguments': {'side': 'right', 'reference_text': 'a direita'}})},
        }
        with (
            patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(ctx)),
            patch('backend.agent.intent.requests.post', return_value=llm_resp),
        ):
            out = agent.node_parse_intent({
                'conversation_id': 'live-conv',
                'user_input': 'a direita',
                'voice_prosody': {'duration_ms': 420, 'intensity_ratio': 2.0},
                'motion_epoch': 4,
                'resolved_language': 'pt-BR',
                'language_mode': 'pt-BR',
                'conversation_history': live_history,
            })
        self.assertEqual(out['action_plan'].action_type, 'cross_door')
        self.assertEqual(out['action_plan'].target_id, 'door-right')
        self.assertIsNone(out['steering_resolution'])

        # 2) pending_route active -> "direita" / "da direita" MUST NOT be hijacked as a steering turn!
        agent.pending_routes['route-conv'] = {'request': {'ordinal': 2}, 'time': time.monotonic(), 'scene': scene}
        route_resp = Mock()
        route_resp.raise_for_status = Mock()
        route_resp.json.return_value = {
            'done': True,
            'done_reason': 'stop',
            'message': {'content': json.dumps({'name': 'follow_corridor', 'arguments': {'ordinal': 2, 'side': 'right'}})},
        }
        with (
            patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(ctx)),
            patch('backend.agent.intent.requests.post', return_value=route_resp),
        ):
            out_route = agent.node_parse_intent({
                'conversation_id': 'route-conv',
                'user_input': 'a direita',
                'motion_epoch': 4,
                'resolved_language': 'pt-BR',
                'conversation_history': [],
            })
        self.assertEqual(out_route['action_plan'].action_type, 'follow_corridor')
        self.assertEqual(out_route['action_plan'].door_side, 'right')

        # 3) pending_offer with 2 left/right doors -> "a direita" resolves right option deterministically!
        agent.record_pending_offer(
            'offer-conv',
            scene,
            tool=None,
            target_id=None,
            options=[
                {'tool': 'approach_door', 'target_id': 'door-left', 'label': 'aproximar a 1,5 m da porta à esquerda'},
                {'tool': 'approach_door', 'target_id': 'door-right', 'label': 'aproximar a 1,5 m da porta à direita'},
            ],
        )
        with (
            patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(ctx)),
            patch('backend.agent.intent.requests.post', side_effect=AssertionError('Deterministic 2-option side resolve')),
        ):
            out_offer = agent.node_parse_intent({
                'conversation_id': 'offer-conv',
                'user_input': 'a direita',
                'motion_epoch': 4,
                'resolved_language': 'pt-BR',
                'conversation_history': [],
            })
        self.assertEqual(out_offer['action_plan'].action_type, 'approach_door')
        self.assertEqual(out_offer['action_plan'].target_id, 'door-right')

        # 4) displayed_doors valid (without open choice question): "a direita" is NOT hijacked,
        # while bare "esquerda" and "vai pra direita" STILL steer immediately!
        agent.door_dialogues.record_displayed('disp-conv', door_options(doors), scene)
        with (
            patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(ctx)),
            patch('backend.agent.intent.requests.post', return_value=llm_resp),
        ):
            out_prep = agent.node_parse_intent({
                'conversation_id': 'disp-conv',
                'user_input': 'a direita',
                'motion_epoch': 4,
                'resolved_language': 'pt-BR',
                'conversation_history': [],
            })
        self.assertEqual(out_prep['action_plan'].action_type, 'cross_door')
        self.assertEqual(out_prep['action_plan'].target_id, 'door-right')

        with (
            patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(ctx)),
            patch('backend.agent.intent.requests.post', side_effect=AssertionError('Direct steer must be deterministic')),
        ):
            out_bare = agent.node_parse_intent({
                'conversation_id': 'disp-conv',
                'user_input': 'esquerda',
                'motion_epoch': 4,
                'resolved_language': 'pt-BR',
                'conversation_history': [],
            })
        self.assertEqual(out_bare['action_plan'].action_type, 'turn_left')
        self.assertEqual(out_bare['action_plan'].angle_deg, DEFAULT_STEERING_ANGLE_DEG)

    def test_continuous_cruise_speed_adjustments_gentle_steer_large_turn_and_stop_transitions(self):
        from backend.agent.graph import NaraAgentSystem
        from backend.agent.state import RobotAction

        node = ContinuousCruiseNodeTests()._make_node()
        node.publish_twist = lambda vx, wz, expected_epoch=None: True
        node.stop_robot = Mock(side_effect=lambda: (node.cancel_continuous_motion(join_timeout=1.0), setattr(node, 'stop_requested', True)))
        node.mapping = SimpleNamespace(snapshot=lambda _n=1: {'persistence': {'map_id': 'm1'}})
        node.runtime_profile = None

        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.ros_node = node
        agent.exploration = SimpleNamespace(active=False, stop=Mock())
        agent.text_model_name = 'nara-pilot-v2-q8'
        agent.ollama_base_url = 'http://localhost:11434'
        agent.clear_mission_proposal = Mock()
        agent.cancel_pending_door_inspection = Mock()
        agent._runtime_flags = lambda: (False, False)

        # 1) Start continuous cruise at default 0.25 m/s
        start_state = {
            'user_input': 'ande para frente',
            'motion_epoch': 7,
            'resolved_language': 'pt-BR',
            'language_mode': 'pt-BR',
            'conversation_history': [],
        }
        with patch('backend.agent.context.observed_context', return_value={}):
            p_start = agent.node_parse_intent(start_state)
        self.assertTrue(p_start['action_plan'].continuous)
        exec_start = agent.node_motion_executor({**start_state, **p_start, 'safety_approved': True})
        self.assertTrue(exec_start['safety_approved'])
        self.assertTrue(node.is_continuous_motion_active())
        self.assertAlmostEqual(node._cruise_linear_x, DEFAULT_CRUISE_SPEED_MPS, places=2)

        try:
            # 2) "mais devagar" lowers speed smoothly in-place without stopping cruise
            with (
                patch('backend.agent.context.observed_context', return_value={}),
                patch('backend.agent.graph.parse_robot_intent', side_effect=AssertionError('Speed adj is deterministic')),
            ):
                p_slow = agent.node_parse_intent({**start_state, 'user_input': 'mais devagar'})
            self.assertEqual(p_slow['intent_source'], 'deterministic')
            self.assertIn('0.20', p_slow['action_plan'].explanation)
            self.assertTrue(node.is_continuous_motion_active())
            self.assertAlmostEqual(node._cruise_linear_x, 0.20, places=2)

            # 3) "mais rápido" increases speed cleanly and clamps strictly at actuator limit 0.35 m/s
            with (
                patch('backend.agent.context.observed_context', return_value={}),
                patch('backend.agent.graph.parse_robot_intent', side_effect=AssertionError('Speed adj is deterministic')),
            ):
                p_fast = agent.node_parse_intent({**start_state, 'user_input': 'mais rápido'})
                self.assertIn('0.25', p_fast['action_plan'].explanation)
                self.assertAlmostEqual(node._cruise_linear_x, 0.25, places=2)
                agent.node_parse_intent({**start_state, 'user_input': 'mais rápido'})
                agent.node_parse_intent({**start_state, 'user_input': 'mais rápido'})
                p_cap = agent.node_parse_intent({**start_state, 'user_input': 'mais rápido'})
            self.assertAlmostEqual(node._cruise_linear_x, MAX_CRUISE_SPEED_MPS, places=2)
            self.assertIn('0.35', p_cap['action_plan'].explanation)
            # Reset to normal before steering check
            with patch('backend.agent.context.observed_context', return_value={}):
                agent.node_parse_intent({**start_state, 'user_input': 'velocidade normal'})
            self.assertAlmostEqual(node._cruise_linear_x, DEFAULT_CRUISE_SPEED_MPS, places=2)

            # 4) Gentle steering ("esqueeerda!") during continuous cruise queues on-the-fly steer without stopping cruise
            with patch('backend.agent.context.observed_context', return_value={}):
                p_steer = agent.node_parse_intent({**start_state, 'user_input': 'esqueeerda!'})
            exec_steer = agent.node_motion_executor({**start_state, 'user_input': 'esqueeerda!', **p_steer, 'safety_approved': True})
            self.assertTrue(exec_steer['safety_approved'])
            self.assertTrue(node.is_continuous_motion_active())
            self.assertGreater(abs(node._cruise_steer_remaining_rad), 0.1)

            # 5) Explicit 180° "meia volta" cleanly cancels continuous cruise BEFORE in-place turn_by_angle
            with patch('backend.agent.motion.turn_by_angle', return_value=(True, 'Girei 180°.')) as mock_turn:
                exec_half = agent.node_motion_executor({
                    'user_input': 'meia volta',
                    'motion_epoch': 7,
                    'resolved_language': 'pt-BR',
                    'action_plan': RobotAction(action_type='turn_left', angle_deg=180.0, explanation='180'),
                    'safety_approved': True,
                })
            self.assertTrue(exec_half['safety_approved'])
            self.assertFalse(node.is_continuous_motion_active())
            mock_turn.assert_called_once()

            # 6) node_resume_navigation also cancels active continuous cruise cleanly
            with patch('backend.agent.context.observed_context', return_value={}):
                p_again = agent.node_parse_intent(start_state)
            agent.node_motion_executor({**start_state, **p_again, 'safety_approved': True})
            self.assertTrue(node.is_continuous_motion_active())
            agent.pending_navigation = {}
            agent._pending_nav_lock = threading.Lock()
            agent.node_resume_navigation({
                'conversation_id': 'c1',
                'motion_epoch': 7,
                'action_plan': RobotAction(action_type='resume_navigation', target_id='nav-1', explanation='resume'),
            })
            self.assertFalse(node.is_continuous_motion_active())

            # 7) Restart slow cruise ("ande devagar para frente") -> starts at SLOW_CRUISE_SPEED_MPS, then "pare" stops cleanly
            slow_start = {**start_state, 'user_input': 'ande devagar para frente'}
            with patch('backend.agent.context.observed_context', return_value={}):
                p_slow_start = agent.node_parse_intent(slow_start)
            agent.node_motion_executor({**slow_start, **p_slow_start, 'safety_approved': True})
            self.assertTrue(node.is_continuous_motion_active())
            self.assertAlmostEqual(node._cruise_linear_x, SLOW_CRUISE_SPEED_MPS, places=2)

            with patch('backend.agent.context.observed_context', return_value={}):
                p_stop = agent.node_parse_intent({**start_state, 'user_input': 'pare'})
            self.assertEqual(p_stop['action_plan'].action_type, 'stop')
            agent.node_motion_executor({**start_state, **p_stop, 'safety_approved': True})
            self.assertFalse(node.is_continuous_motion_active())
            node.stop_robot.assert_called_once()
        finally:
            node.cancel_continuous_motion(join_timeout=1.0)

    def test_door_inspection_offer_history_protects_prepositional_side_without_blocking_explicit_steering(self):
        pt_offer_hist = [
            {'role': 'user', 'content': 'atravesse a porta'},
            {
                'role': 'assistant',
                'content': 'A abertura dessa porta ainda não está confirmada pelos sensores. Posso me aproximar a 1,5 m da porta para verificar com a câmera e o LiDAR?',
            },
        ]
        en_offer_hist = [
            {'role': 'user', 'content': 'cross the door'},
            {
                'role': 'assistant',
                'content': 'This doorway opening is not confirmed yet. Can I approach 1.5 m in front of the door to check?',
            },
        ]
        single_door_q_hist = [
            {'role': 'user', 'content': 'a direita'},
            {
                'role': 'assistant',
                'content': 'Vejo apenas 1 porta (1: à frente, a 5.0 m (abertura ainda incerta)). Deseja se aproximar dessa porta?',
            },
        ]
        for hist in (pt_offer_hist, en_offer_hist, single_door_q_hist):
            self.assertTrue(assistant_mentioned_door_context(hist))
            for phrase in ('a esquerda', 'à esquerda', 'da esquerda', 'a direita', 'à direita', 'the left', 'on the right'):
                self.assertIsNone(
                    detect_direct_steering_command(phrase, door_or_choice_context=True, in_continuous_cruise=False),
                    phrase,
                )
            # Explicit verb / elongated steering and active continuous cruise remain responsive
            self.assertEqual(
                detect_direct_steering_command('vai pra esquerda', door_or_choice_context=True, in_continuous_cruise=False),
                'turn_left',
            )
            self.assertEqual(
                detect_direct_steering_command('esqueeerda!', door_or_choice_context=True, in_continuous_cruise=False),
                'turn_left',
            )
            self.assertEqual(
                detect_direct_steering_command('a esquerda', door_or_choice_context=True, in_continuous_cruise=True),
                'turn_left',
            )

        # Negative / completed-action replies do NOT falsely trigger door_or_choice_context
        self.assertFalse(assistant_mentioned_door_context([
            {'role': 'assistant', 'content': 'Ainda não vejo nenhuma porta localizada recentemente para atravessar.'},
        ]))
        self.assertFalse(assistant_mentioned_door_context([
            {'role': 'assistant', 'content': '🗺️ Enviei ao Nav2 uma aproximação segura para posicionar a cadeira de frente para a porta.'},
        ]))

    def test_g0b_lease_jitter_telemetry_and_instant_estop_during_inflight_chat(self):
        import asyncio
        import os
        from collections import deque
        from nara_agent_node import NaraRosNode
        import nara_web_server as web

        node = SimpleNamespace(
            lock=threading.RLock(),
            _lease_lock=threading.Lock(),
            _cmd_pub_lock=threading.Lock(),
            _lease_jitter_lock=threading.Lock(),
            _lease_gaps_ms=deque(maxlen=400),
            _lease_over_250ms=0,
            _lease_max_ms=0.0,
            _lease_tick_count=0,
            motion_epoch=2,
            stop_requested=False,
            safety_bridge_status='ready',
            safety_bridge_time=time.monotonic(),
            bridge_ack_epoch=2,
            bridge_ack_enabled=True,
            frontal_distance=3.2,
            rear_distance=2.4,
            left_distance=1.5,
            right_distance=1.5,
            odom_received=time.monotonic(),
            scan_times={'front': time.monotonic(), 'rear': time.monotonic()},
            current_x=1.0,
            current_y=0.0,
            current_yaw=0.0,
            last_decision={},
            motion_progress={'status': 'idle'},
            last_vision={},
            route_mission={},
            trajectory_points=[],
            semantic_landmarks=[],
            safety_reason='',
            navigation=SimpleNamespace(active=False, cancel=Mock(), snapshot=lambda: {}),
            exploration=SimpleNamespace(active=False, cancel_event=threading.Event()),
            _cruise_cancel=threading.Event(),
            _cruise_thread=None,
            _cruise_active=False,
            _cruise_epoch=None,
            lease_pub=Mock(),
            cmd_pub=Mock(),
        )
        node._record_lease_gap_ms = MethodType(NaraRosNode._record_lease_gap_ms, node)
        node.lease_jitter_snapshot = MethodType(NaraRosNode.lease_jitter_snapshot, node)

        for ms in (49.5, 50.1, 50.4, 51.0, 52.3, 60.0, 275.5):
            node._record_lease_gap_ms(ms)
        jitter = node.lease_jitter_snapshot()
        self.assertEqual(jitter['samples'], 7)
        self.assertEqual(jitter['count_over_250ms'], 1)
        self.assertAlmostEqual(jitter['max_ms'], 275.5, places=1)
        self.assertGreaterEqual(jitter['p99_ms'], jitter['p95_ms'])
        self.assertGreaterEqual(jitter['p95_ms'], jitter['p50_ms'])

        snap = web._build_state_snapshot(node)
        self.assertEqual(snap['safety_bridge']['lease_jitter']['samples'], 7)
        self.assertEqual(snap['safety_bridge']['lease_jitter']['count_over_250ms'], 1)
        self.assertAlmostEqual(snap['laser']['back'], 2.4, places=2)

        # Instant E-stop ("parar agora") bypasses command_lock / Ollama (< 50 ms) while chat is in flight!
        busy_lock = threading.Lock()
        busy_lock.acquire()
        fake_agent = SimpleNamespace(
            command_lock=busy_lock,
            stop_continuous_exploration=Mock(),
            cancel_pending_door_inspection=Mock(),
            clear_mission_proposal=Mock(),
            process_command=Mock(side_effect=AssertionError("Urgent E-stop must never invoke process_command/Ollama")),
        )
        node.stop_robot = Mock()
        fake_req = SimpleNamespace(headers={}, cookies={}, method="POST")
        chat_req = web.ChatRequest(message="parar agora", conversation_id="conv-estop-000001")
        prev_node = web.SHARED_STATE.get("ros_node")
        prev_agent = web.SHARED_STATE.get("agent_system")
        try:
            web.SHARED_STATE["ros_node"] = node
            web.SHARED_STATE["agent_system"] = fake_agent
            async def _noop_broadcast(*_a, **_kw):
                return None

            with (
                patch.dict(os.environ, {"NARA_AI_ENABLED": "1"}),
                patch.object(web, "broadcast_event", side_effect=_noop_broadcast),
            ):
                t0 = time.perf_counter()
                res = asyncio.run(web.send_chat(chat_req, fake_req))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertIn("Parada travada", res["reply"])
            self.assertTrue(node.stop_requested)
            node.stop_robot.assert_called_once()
            fake_agent.cancel_pending_door_inspection.assert_called_once_with("estop")
            fake_agent.clear_mission_proposal.assert_called_once()
            self.assertLess(elapsed_ms, 250.0)
        finally:
            web.SHARED_STATE["ros_node"] = prev_node
            web.SHARED_STATE["agent_system"] = prev_agent
            busy_lock.release()

    def test_g4_compound_arc_detection_reverse_kinematics_and_rear_lidar_brake(self):
        from backend.agent.voice_steering import detect_compound_arc_command
        from nara_agent_node import NaraRosNode

        # 1) Detection coverage (PT-BR & EN) + fail-closed guards
        self.assertEqual(detect_compound_arc_command("para a esquerda de ré")[:2], ("backward", "left"))
        self.assertEqual(detect_compound_arc_command("para a direita de ré")[:2], ("backward", "right"))
        self.assertEqual(detect_compound_arc_command("recua virando à esquerda")[:2], ("backward", "left"))
        self.assertEqual(detect_compound_arc_command("dá ré pra direita")[:2], ("backward", "right"))
        self.assertEqual(detect_compound_arc_command("vai para frente virando à direita")[:2], ("forward", "right"))
        self.assertEqual(detect_compound_arc_command("reverse to the left")[:2], ("backward", "left"))
        self.assertIsNone(detect_compound_arc_command("não dê ré para a esquerda"))
        self.assertIsNone(detect_compound_arc_command("pode ir para a esquerda de ré?"))
        self.assertIsNone(detect_compound_arc_command("para a esquerda de ré", choice_question_active=True))
        self.assertIsNone(detect_compound_arc_command("a esquerda"))
        self.assertIsNone(detect_compound_arc_command("ande 2 metros para a esquerda"))

        # 2) Real odometry-closed reverse-left and reverse-right arcs hit Δdist >= 0.45 m, |Δyaw| >= 20°
        #    with physically accurate curvature (reverse-left -> y > 0, reverse-right -> y < 0)!
        for turn_dir, expected_y_sign in (("left", 1.0), ("right", -1.0)):
            node = SimpleNamespace(
                lock=threading.RLock(),
                motion_epoch=9,
                stop_requested=False,
                current_x=0.0,
                current_y=0.0,
                current_yaw=0.0,
                frontal_distance=5.0,
                rear_distance=4.0,
                left_distance=3.0,
                right_distance=3.0,
                odom_received=time.monotonic(),
                scan_times={'front': time.monotonic(), 'rear': time.monotonic()},
                safety_bridge_status='ready',
                safety_bridge_time=time.monotonic(),
                last_decision={},
                motion_progress={'status': 'idle'},
                safety_reason='',
                get_logger=lambda: Mock(),
            )
            node.execute_arc_motion = MethodType(NaraRosNode.execute_arc_motion, node)

            def fake_pub(vx, wz, expected_epoch=None, _n=node):
                now = time.monotonic()
                with _n.lock:
                    _n.odom_received = now
                    _n.scan_times = {'front': now, 'rear': now}
                    _n.safety_bridge_time = now
                    dt = 0.1
                    _n.current_x += vx * dt * math.cos(_n.current_yaw)
                    _n.current_y += vx * dt * math.sin(_n.current_yaw)
                    _n.current_yaw += wz * dt
                return True

            node.publish_twist = fake_pub
            with patch('time.sleep', return_value=None):
                ok, msg = node.execute_arc_motion("backward", turn_dir, distance_m=0.75, angle_deg=35.0, expected_epoch=9)
            self.assertTrue(ok, msg)
            chord = math.hypot(node.current_x, node.current_y)
            self.assertGreaterEqual(chord, 0.45)
            self.assertGreaterEqual(abs(math.degrees(node.current_yaw)), 20.0)
            self.assertLess(node.current_x, -0.40)
            self.assertGreater(node.current_y * expected_y_sign, 0.05)

        # 3) Mandatory rear-LiDAR brake halts reverse arc immediately when rear_distance < 0.45 m!
        node_obs = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=9,
            stop_requested=False,
            current_x=0.0,
            current_y=0.0,
            current_yaw=0.0,
            frontal_distance=5.0,
            rear_distance=0.32,
            left_distance=3.0,
            right_distance=3.0,
            odom_received=time.monotonic(),
            scan_times={'front': time.monotonic(), 'rear': time.monotonic()},
            safety_bridge_status='ready',
            safety_bridge_time=time.monotonic(),
            last_decision={},
            motion_progress={'status': 'idle'},
            safety_reason='',
            get_logger=lambda: Mock(),
            publish_twist=Mock(return_value=True),
        )
        node_obs.execute_arc_motion = MethodType(NaraRosNode.execute_arc_motion, node_obs)
        with patch('time.sleep', return_value=None):
            ok_obs, msg_obs = node_obs.execute_arc_motion("backward", "left", distance_m=0.75, angle_deg=35.0, expected_epoch=9)
        self.assertFalse(ok_obs)
        self.assertIn("traseira", msg_obs.lower())
        # Must publish ONLY zero velocity stop commands (never reverse into rear obstacle)
        self.assertGreaterEqual(node_obs.publish_twist.call_count, 1)
        for call in node_obs.publish_twist.call_args_list:
            self.assertEqual(call.args[:2], (0.0, 0.0))

        # 4) Single-LiDAR 360° hard veto blocks reverse arc immediately!
        node_single = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=9,
            stop_requested=False,
            current_x=0.0,
            current_y=0.0,
            current_yaw=0.0,
            single_lidar_360=True,
            last_decision={},
            safety_reason='',
            publish_twist=Mock(return_value=True),
        )
        node_single.execute_arc_motion = MethodType(NaraRosNode.execute_arc_motion, node_single)
        ok_single, msg_single = node_single.execute_arc_motion("backward", "right", distance_m=0.75, angle_deg=35.0, expected_epoch=9)
        self.assertFalse(ok_single)
        self.assertIn("ocluid", msg_single.lower().replace("í", "i"))
        node_single.publish_twist.assert_not_called()

    def test_wave2_g0_lease_phase_diagnostics_and_g4_rear_75deg_corner_brake(self):
        from collections import deque
        import numpy as np
        from geometry_msgs.msg import TransformStamped
        from sensor_msgs.msg import LaserScan
        from nara_agent_node import NaraRosNode

        # 1) G0: per-phase lease jitter breakdown (publish, lock_wait, sleep_overshoot)
        node_j = SimpleNamespace(
            _lease_jitter_lock=threading.Lock(),
            _lease_gaps_ms=deque(maxlen=400),
            _lease_over_250ms=0,
            _lease_max_ms=0.0,
            _lease_max_publish_ms=0.0,
            _lease_max_lock_wait_ms=0.0,
            _lease_max_sleep_overshoot_ms=0.0,
            _lease_tick_count=0,
        )
        node_j._record_lease_gap_ms = MethodType(NaraRosNode._record_lease_gap_ms, node_j)
        node_j.lease_jitter_snapshot = MethodType(NaraRosNode.lease_jitter_snapshot, node_j)
        node_j._record_lease_gap_ms(41.2, publish_ms=0.4, lock_wait_ms=0.1, sleep_overshoot_ms=1.1)
        node_j._record_lease_gap_ms(42.8, publish_ms=0.9, lock_wait_ms=0.2, sleep_overshoot_ms=2.3)
        snap_j = node_j.lease_jitter_snapshot()
        self.assertAlmostEqual(snap_j["max_publish_ms"], 0.9, places=2)
        self.assertAlmostEqual(snap_j["max_lock_wait_ms"], 0.2, places=2)
        self.assertAlmostEqual(snap_j["max_sleep_overshoot_ms"], 2.3, places=2)

        # 2) G4: ±75° rear bumper/corner scan catches angled rear-left obstacle at (-0.55, +0.42) (~50° off centerline!)
        tf = TransformStamped()
        tf.transform.translation.x = -0.21
        tf.transform.translation.y = 0.0
        tf.transform.rotation.z = 1.0  # yaw = pi (rear LiDAR facing -x)
        tf.transform.rotation.w = 0.0
        node_scan = SimpleNamespace(
            lock=threading.RLock(),
            robot_codename="alfa",
            runtime_profile=None,
            single_lidar_360=False,
            obstacle_points={"front": [], "rear": []},
            safety_rays={},
            scan_times={"front": 0.0, "rear": 0.0},
            rear_distance=999.0,
            rear_left_distance=999.0,
            rear_right_distance=999.0,
            mapping=SimpleNamespace(tf=SimpleNamespace(lookup_transform=lambda *_a, **_kw: tf)),
        )
        node_scan.update_safety_scan = MethodType(NaraRosNode.update_safety_scan, node_scan)
        # In rear sensor frame (facing -x, rotated pi): point (-0.55, +0.42) in base -> (+0.34, -0.42) in rear sensor!
        ang_target = math.atan2(-0.42, 0.34)  # -51.0 deg (outside old ±45° cone!)
        dist_target = math.hypot(0.34, -0.42)
        n_rays = 181
        a_min = -math.pi / 2.0
        a_inc = math.pi / (n_rays - 1)
        ranges = [4.0] * n_rays
        idx = int(round((ang_target - a_min) / a_inc))
        for k in range(max(0, idx - 1), min(n_rays, idx + 2)):
            ranges[k] = dist_target
        msg = LaserScan()
        msg.header.frame_id = "rear_laser"
        msg.angle_min = a_min
        msg.angle_increment = a_inc
        msg.range_min = 0.05
        msg.range_max = 10.0
        msg.ranges = ranges
        self.assertTrue(node_scan.update_safety_scan(msg, "rear"))
        self.assertIsInstance(node_scan.obstacle_points["rear"], np.ndarray)
        self.assertFalse(node_scan.obstacle_points["rear"].flags.writeable)
        # Exact bumper-edge clearance from (-0.21, +0.42) to (-0.55, +0.42) is ~0.34 m (NOT 4.0 m and NOT 0.54 m!)
        self.assertLess(node_scan.rear_distance, 0.42)
        self.assertLess(node_scan.rear_left_distance, 0.42)

        # 3) Reverse-left arc brakes cleanly on swinging rear-left corner < 0.45 m even if center rear_distance is clear
        node_corner = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=12,
            stop_requested=False,
            current_x=0.0,
            current_y=0.0,
            current_yaw=0.0,
            frontal_distance=5.0,
            rear_distance=0.90,
            rear_left_distance=0.39,
            rear_right_distance=3.0,
            left_distance=3.0,
            right_distance=3.0,
            odom_received=time.monotonic(),
            scan_times={"front": time.monotonic(), "rear": time.monotonic()},
            safety_bridge_status="ready",
            safety_bridge_time=time.monotonic(),
            last_decision={},
            motion_progress={"status": "idle"},
            safety_reason="",
            get_logger=lambda: Mock(),
            publish_twist=Mock(return_value=True),
        )
        node_corner.execute_arc_motion = MethodType(NaraRosNode.execute_arc_motion, node_corner)
        with patch("time.sleep", return_value=None):
            ok_c, msg_c = node_corner.execute_arc_motion("backward", "left", distance_m=0.75, angle_deg=35.0, expected_epoch=12)
        self.assertFalse(ok_c)
        self.assertIn("canto traseiro", msg_c.lower())
        for call in node_corner.publish_twist.call_args_list:
            self.assertEqual(call.args[:2], (0.0, 0.0))

    def test_wave3_continuous_cruise_asymmetric_doorway_centering_vs_narrow_block(self):
        from nara_agent_node import NaraRosNode

        # 1) Asymmetric 1.60 m doorway (left=0.58 m tight vs right=1.02 m open):
        #    cruise applies gentle rightward centering bias (wz < 0) away from the left jamb!
        published = []
        node = SimpleNamespace(
            lock=threading.RLock(),
            motion_epoch=20,
            stop_requested=False,
            current_x=0.0,
            current_y=0.0,
            current_yaw=0.0,
            frontal_distance=3.0,
            rear_distance=3.0,
            left_distance=0.58,
            right_distance=1.02,
            odom_received=time.monotonic(),
            scan_times={"front": time.monotonic(), "rear": time.monotonic()},
            safety_bridge_status="ready",
            safety_bridge_time=time.monotonic(),
            navigation=SimpleNamespace(active=False),
            last_decision={},
            motion_progress={"status": "idle"},
            safety_reason="",
            _cruise_cancel=threading.Event(),
            _cruise_thread=None,
            _cruise_active=False,
            _cruise_epoch=None,
            get_logger=lambda: Mock(),
        )
        node.cancel_continuous_motion = MethodType(NaraRosNode.cancel_continuous_motion, node)
        node.start_continuous_motion = MethodType(NaraRosNode.start_continuous_motion, node)

        def fake_pub(vx, wz, expected_epoch=None):
            published.append((vx, wz))
            if len(published) >= 2:
                node._cruise_cancel.set()
            return True

        node.publish_twist = fake_pub
        ok, _ = node.start_continuous_motion(linear_x=0.25, angular_z=0.0, expected_epoch=20)
        self.assertTrue(ok)
        node._cruise_thread.join(timeout=2.0)
        moving_cmds = [(vx, wz) for vx, wz in published if vx > 0.0]
        self.assertGreaterEqual(len(moving_cmds), 1)
        self.assertLess(moving_cmds[0][1], -0.05)  # steered right away from tight left jamb
        self.assertLessEqual(moving_cmds[0][0], 0.18)

        # 2) Narrow doorway where BOTH sides are tight (left=0.55 m, right=0.55 m):
        #    ZERO centering bias applied (keeps straight wz=0.0 so safety_bridge blocks strictly!).
        published_narrow = []
        node.left_distance = 0.55
        node.right_distance = 0.55

        def fake_pub_narrow(vx, wz, expected_epoch=None):
            published_narrow.append((vx, wz))
            if len(published_narrow) >= 2:
                node._cruise_cancel.set()
            return True

        node.publish_twist = fake_pub_narrow
        ok_n, _ = node.start_continuous_motion(linear_x=0.25, angular_z=0.0, expected_epoch=20)
        self.assertTrue(ok_n)
        node._cruise_thread.join(timeout=2.0)
        moving_narrow = [(vx, wz) for vx, wz in published_narrow if vx > 0.0]
        self.assertGreaterEqual(len(moving_narrow), 1)
        self.assertAlmostEqual(moving_narrow[0][1], 0.0, places=4)


if __name__ == '__main__':
    unittest.main()
