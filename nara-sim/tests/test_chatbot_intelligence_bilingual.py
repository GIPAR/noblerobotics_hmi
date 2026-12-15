"""Comprehensive regression & intelligence suite for Bilingual NARA Chatbot,
Safe `approach_door` Standoff, Door-State Sync, Working-Memory Anaphora,
Pending-Offer Superseding, Typo Resilience, and KV-Cached Prompt Compression.

Zero simulation cheating: runs completely offline with deterministic sensor/SLAM
fixtures and NARA_SIM_OPAQUE_DEPTH_APERTURES=0.
"""
from __future__ import annotations

import copy
import json
import math
import os
import statistics
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / 'nara-sim/src/smartwheelchair/scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.agent.context import (
    current_door_geometry,
    current_door_observations,
    observed_context,
    scene_identity,
    visible_closed_doors,
)
from backend.agent.conversation import (
    ConversationMemory,
    chatml_alternating_history,
    compact_dialogue_window,
    sanitize_assistant_memory,
)
from backend.agent.door_crossing import door_viewing_geometry
from backend.agent.door_dialogue import (
    DoorDialogues,
    DoorReference,
    canonicalize_domain_typos,
    door_options,
    question,
    resolve_door,
)
from backend.agent.graph import NaraAgentSystem
from backend.agent.intent import (
    STOP,
    _negates_motion,
    _prompt_safe_context,
    _uncertain_consent,
    normalize,
    parse_robot_intent,
)
from backend.agent.landmark_reference import (
    LandmarkReference,
    matches_landmark_label,
    resolve_landmark,
)
from backend.agent.locale import normalize_lang_mode, resolve_turn_language
from backend.agent.manual_door import (
    AssistanceProgressTurn,
    AssistanceTurn,
    AtHandleTurn,
    GripConfirmationTurn,
    ManualDoorDialogues,
    PullAuthorizationTurn,
)
from backend.agent.state import RobotAction
from backend.agent.units import linear_distance


def _ollama_json(payload_obj, *, prompt_tokens: int = 420, eval_tokens: int = 20):
    resp = Mock()
    content = payload_obj if isinstance(payload_obj, str) else json.dumps(payload_obj, ensure_ascii=False)
    resp.json.return_value = {
        'message': {'content': content},
        'done': True,
        'done_reason': 'stop',
        'load_duration': 1_000_000,
        'prompt_eval_count': prompt_tokens,
        'eval_count': eval_tokens,
    }
    resp.raise_for_status = Mock()
    return resp


def _estimate_bpe_tokens(text: str) -> int:
    # Calibrated to Qwen2.5/Qwen3 151k BPE (~4.0 chars/token on mixed PT/EN + JSON).
    return math.ceil(len(text) / 4.0) if text else 0


def _build_corridor_two_door_harness(*, robot_pose=(5.3, 0.0, 0.0), left_glass_closed=True, right_open=False):
    """Construct a realistic 2-door corridor harness (left at y=+2.0, right at y=-2.0, x=11.6).

    At robot_pose=(5.3, 0.0, 0.0), both corridor doors sit at ~6.6 m (~±17.6 deg),
    matching the exact live geometry where Turn 1 reported 6.7 m!
    """
    now = 100.0
    grid = np.zeros((240, 400), dtype=np.int8)
    meta = {'origin': [0.0, -6.0], 'resolution': 0.05}

    left_door = {
        'id': 'portal-corridor-left',
        'x': 11.6,
        'y': 2.0,
        'yaw': -math.pi / 2,
        'width_m': 1.6,
        'frame_span_m': 1.65,
        'frame_id': 'map',
        'frame_outline_3d': [
            [10.8, 2.0, 0.0],
            [10.8, 2.0, 2.1],
            [12.4, 2.0, 2.1],
            [12.4, 2.0, 0.0],
        ],
        'bbox': [0.12, 0.30, 0.28, 0.72],
        'source': 'edges_rgbd',
        'frame_geometry_status': 'jamb_depth_measured',
        'state': 'unknown',
        'tracking_status': 'confirmed',
        'blocking_surface_measured': bool(left_glass_closed),
        'opening_status': 'closed_or_glass' if left_glass_closed else 'uncertain',
        'glass_detected': bool(left_glass_closed),
    }
    right_door = {
        'id': 'portal-corridor-right',
        'x': 11.6,
        'y': -2.0,
        'yaw': math.pi / 2,
        'width_m': 1.6,
        'frame_span_m': 1.65,
        'frame_id': 'map',
        'frame_outline_3d': [
            [10.8, -2.0, 0.0],
            [10.8, -2.0, 2.1],
            [12.4, -2.0, 2.1],
            [12.4, -2.0, 0.0],
        ],
        'bbox': [0.72, 0.30, 0.88, 0.72],
        'source': 'edges_rgbd',
        'frame_geometry_status': 'jamb_depth_measured',
        'state': 'open_measured' if right_open else 'unknown',
        'tracking_status': 'confirmed',
        'blocking_surface_measured': False,
        'opening_status': 'open' if right_open else 'uncertain',
    }
    preview = {
        'received_at': now,
        'capture_pose': list(robot_pose),
        'doors': [left_door, right_door],
        'door_candidates': [],
    }
    snapshot = {
        'frame_id': 'map',
        'sensor_age_s': 0.1,
        'last_visit_pose_received_monotonic_s': now,
        'persistence': {'map_id': 'corridor-test-map', 'localization': 'slam_live'},
        'semantic_memory': {
            'last_visit_pose': list(robot_pose),
            'last_visit_stamp': 20.0,
            'portals': [left_door, right_door],
            'crossing_events': [],
        },
        'closed_doors': [],
        'door_opening_evidence': {
            'portal-corridor-left': {
                'status': 'closed_or_glass' if left_glass_closed else 'uncertain',
                'blocking_surface_measured': bool(left_glass_closed),
                'glass_hypothesis': bool(left_glass_closed),
            }
        },
        'objects': [],
    }

    mapping = SimpleNamespace(
        lock=threading.RLock(),
        detection_preview=preview,
        detection_frames=[preview],
        fixed_frame='map',
        suspended=False,
        generation=1,
        store=SimpleNamespace(manifest={'map_id': 'corridor-test-map'}),
        memory=SimpleNamespace(lock=threading.RLock(), latest_pose=list(robot_pose), snapshot=lambda: {'regions': []}),
        packet=None,
        frontal_door_verdicts={},
        snapshot=Mock(side_effect=lambda limit=1: snapshot),
        request_event=Mock(return_value=True),
        request_door_inspection=Mock(return_value=True),
    )

    dispatched_goals: list[tuple[float, float, float]] = []
    nav = SimpleNamespace(
        active=False,
        frame='map',
        token=10,
        status='idle',
        events=[],
        lock=threading.RLock(),
        grid=grid,
        meta=meta,
        version=1,
        dispatched_goals=dispatched_goals,
        path_cost=Mock(return_value=(4.8, 'ok')),
        costmap_snapshot=Mock(return_value=None),
        local_costmap_snapshot=Mock(return_value=None),
        cancel=Mock(),
    )

    def _send_goal(x, y, yaw, **kwargs):
        nav.token += 1
        nav.active = True
        nav.status = 'active'
        dispatched_goals.append((float(x), float(y), float(yaw)))
        return True, 'accepted'

    nav.send_nav2_goal = Mock(side_effect=_send_goal)
    nav.snapshot = Mock(
        side_effect=lambda: {
            'active': nav.active,
            'token': nav.token,
            'status': nav.status,
            'events': list(nav.events),
            'map_to_odom': {'x': 0.0, 'y': 0.0, 'yaw': 0.0},
        }
    )

    def _exec_motion(*, linear_x=0.0, angular_z=0.0, duration=0.0, distance_m=None, expected_epoch=None):
        dist = float(distance_m or 0.0)
        pose = snapshot['semantic_memory']['last_visit_pose']
        pose[0] += math.copysign(dist, linear_x) * math.cos(pose[2])
        pose[1] += math.copysign(dist, linear_x) * math.sin(pose[2])
        return True, f'Movimento concluído: {dist:.2f} m de {dist:.2f} m.'

    node = SimpleNamespace(
        lock=threading.RLock(),
        mapping=mapping,
        navigation=nav,
        stop_requested=False,
        motion_epoch=1,
        last_control_release=None,
        last_scan_time=now,
        frontal_distance=6.5,
        current_x=robot_pose[0],
        current_y=robot_pose[1],
        current_linear_speed=0.0,
        current_angular_speed=0.0,
        odom_received=now,
        last_decision={},
        door_inspection_mission=None,
        route_mission=None,
        safety_rays={},
        scan_times={},
        obstacle_points={},
        robot_codename='nara-1',
        execute_motion=Mock(side_effect=_exec_motion),
        stop_robot=Mock(),
    )
    mapping.node = node

    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.ros_node = node
    agent.text_model_name = 'qwen2.5:3b'
    agent.vision_model_name = 'qwen3.5:2b'
    agent.ollama_base_url = 'http://localhost:11434'
    agent.exploration = SimpleNamespace(active=False, stop=Mock(), start=Mock(return_value=(True, 'ok')))
    node.exploration = agent.exploration
    agent.command_lock = threading.Lock()
    agent._pending_routes_lock = threading.Lock()
    agent._pending_nav_lock = threading.Lock()
    agent._table_fallback_lock = threading.Lock()
    agent._door_inspection_lock = threading.Lock()
    agent.door_dialogues = DoorDialogues(clock=lambda: now)
    agent.landmark_dialogues = DoorDialogues(clock=lambda: now, goal='navigate_to_landmark')
    agent.manual_door_dialogues = ManualDoorDialogues(clock=lambda: now)
    agent.conversations = ConversationMemory(clock=lambda: now)
    agent.pending_navigation = {}
    agent.pending_routes = {}
    agent.pending_door_inspection = None
    agent._door_inspection_notices = {}
    agent._door_inspection_attempts = {}
    agent.llm = Mock()
    agent.graph = agent._build_graph()
    return agent, snapshot, preview, nav, mapping, node, now


# ---------------------------------------------------------------------------
# 1. Exact 6-Turn Live Door Lab Failure Scenario Reproduction & Resolution
# ---------------------------------------------------------------------------

def test_live_6_turn_door_lab_failure_scenario_end_to_end(monkeypatch):
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    monkeypatch.setenv('NARA_BINARY_ROUTER', '1')
    monkeypatch.setenv('NARA_SIM_OPAQUE_DEPTH_APERTURES', '0')

    agent, snapshot, preview, nav, mapping, node, now = _build_corridor_two_door_harness(
        robot_pose=(5.3, 0.0, 0.0),
        left_glass_closed=True,
    )
    monkeypatch.setattr('backend.agent.graph.time.monotonic', lambda: now)
    monkeypatch.setattr('backend.agent.context.time.monotonic', lambda: now)
    monkeypatch.setattr(
        'nara_detection_preview.door_camera_view',
        lambda _m, _t: preview,
    )

    conv_id = 'live-bug-repro-session-001'

    # Verify Bug 1 fix directly at 6.6m: left door is closed_hypothesis + glass_sliding (NOT opening_uncertain!).
    obs_67 = current_door_observations(mapping, snapshot)
    left_67 = next(d for d in obs_67 if d['id'] == 'portal-corridor-left')
    right_67 = next(d for d in obs_67 if d['id'] == 'portal-corridor-right')
    assert left_67['state'] == 'closed_hypothesis'
    assert left_67['kind'] == 'glass_sliding'
    assert right_67['state'] == 'opening_uncertain'

    # Turn 1: "passe pela porta" -> disambiguation shows "(parece fechada, vidro)" on left & "(abertura ainda incerta)" on right!
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json(1),
            _ollama_json({
                'name': 'cross_door',
                'arguments': {'side': 'unspecified', 'option': None, 'anaphora': 'none', 'door_state': 'unspecified', 'reference_text': 'porta'},
            }),
        ],
    ):
        reply_1 = agent.process_command('passe pela porta', conversation_id=conv_id)
    assert 'Qual porta você quer atravessar?' in reply_1
    assert 'parece fechada' in reply_1
    assert 'abertura ainda incerta' in reply_1
    assert nav.send_nav2_goal.call_count == 0

    # Turn 2: "a esquerda" -> refuses crossing closed glass door (0 Nav2 goals), offers assistance, AND keeps salient_door_id!
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json({
                'name': 'cross_door',
                'arguments': {'side': 'left', 'option': None, 'anaphora': 'none', 'door_state': 'unspecified', 'reference_text': 'esquerda'},
            }),
        ],
    ):
        reply_2 = agent.process_command('a esquerda', conversation_id=conv_id)
    assert 'não iniciei a travessia' in reply_2
    assert nav.send_nav2_goal.call_count == 0
    focus_after_t2 = agent.door_dialogues.discourse_context(conv_id, scene_identity(node, snapshot))
    assert focus_after_t2['salient_id'] == 'portal-corridor-left'
    assert 'portal-corridor-left' in focus_after_t2['excluded_ids']
    assert conv_id in agent.manual_door_dialogues.entries

    # Turn 3: "ok, fique de fertente a porta fechada então"
    # Even if base qwen2.5:3b mistakenly returns {"choice": "cancel"} on AssistanceTurn AND side="front" on posture,
    # NARA atomically supersedes pending_manual_door in 1 turn, strips posture "de frente a", grounds door_state='closed',
    # and dispatches safe frontal standoff BEFORE the closed left door!
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json({'choice': 'cancel'}),
            _ollama_json({
                'name': 'approach_door',
                'arguments': {'side': 'front', 'option': None, 'anaphora': 'none', 'door_state': 'unspecified', 'reference_text': 'porta fechada'},
            }),
        ],
    ):
        reply_3 = agent.process_command('ok, fique de fertente a porta fechada então', conversation_id=conv_id)
    assert 'Assistência à porta cancelada' not in reply_3
    assert 'Pedido pendente cancelado' not in reply_3
    assert 'frente para a porta' in reply_3
    assert conv_id not in agent.manual_door_dialogues.entries
    assert nav.send_nav2_goal.call_count == 1
    gx, gy, _ = nav.dispatched_goals[-1]
    # Corridor is around y=0 and left door threshold is at y=+2.0: standoff stays strictly inside corridor (y < 0.85)!
    assert gy < 0.85, f'Standoff pose ({gx}, {gy}) crossed closed doorway threshold!'
    assert agent.pending_door_inspection['auto_cross'] is False

    # Reset active standoff mission to simulate user repeating Turn 4 with zero pending state & refusal history.
    agent.cancel_pending_door_inspection('user_cancel', conversation_id=conv_id, emit_notice=False)
    nav.active = False
    nav.status = 'idle'

    # Turn 4: Repeat "ok, fique de fertente a porta fechada então" with zero pending state -> NO false cancel_clarification!
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json(1),
            _ollama_json({
                'name': 'approach_door',
                'arguments': {'side': 'unspecified', 'option': None, 'anaphora': 'none', 'door_state': 'closed', 'reference_text': 'porta fechada'},
            }),
        ],
    ) as post_t4:
        reply_4 = agent.process_command('ok, fique de fertente a porta fechada então', conversation_id=conv_id)
    assert 'Pedido pendente cancelado' not in reply_4
    assert nav.send_nav2_goal.call_count == 2
    # Verify cancel_clarification was pruned from schema_first oneOf when nothing was pending, and raw user text was preserved.
    interp_req = post_t4.call_args_list[1].kwargs['json']
    one_of_names = {b['properties']['name']['const'] for b in interp_req['format']['oneOf']}
    assert 'cancel_clarification' not in one_of_names
    assert interp_req['messages'][-1]['content'] == 'ok, fique de fertente a porta fechada então'
    assert 'normalized_utterance_hint' in interp_req['messages'][0]['content']

    # Cancel inspection & execute Turn 5: "ande 5m para frente" -> moves wheelchair from x=5.3 to x=10.3 (~2.1 m from doors).
    agent.cancel_pending_door_inspection('user_cancel', conversation_id=conv_id, emit_notice=False)
    nav.active = False
    nav.status = 'idle'
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json(1),
            _ollama_json({'name': 'move_relative', 'arguments': {'direction': 'frente', 'distance_m': 5.0}}),
        ],
    ):
        reply_5 = agent.process_command('ande 5m para frente', conversation_id=conv_id)
    assert '5.00 m' in reply_5
    assert snapshot['semantic_memory']['last_visit_pose'][0] == pytest.approx(10.3)

    # Turn 6: "passe pela porta fechada" at close corridor range -> uniquely resolves left closed door via door_state='closed'
    # WITHOUT re-asking 2-door disambiguation, and fails closed with 0 crossing goals!
    goals_before_t6 = nav.send_nav2_goal.call_count
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json(1),
            _ollama_json({
                'name': 'cross_door',
                'arguments': {'side': 'unspecified', 'option': None, 'anaphora': 'none', 'door_state': 'closed', 'reference_text': 'porta fechada'},
            }),
        ],
    ):
        reply_6 = agent.process_command('passe pela porta fechada', conversation_id=conv_id)
    assert 'Qual porta' not in reply_6
    assert 'não iniciei a travessia' in reply_6
    assert nav.send_nav2_goal.call_count == goals_before_t6


# ---------------------------------------------------------------------------
# 2. Safe `approach_door` Standoff Across Closed, Open & Unlocalized Doors
# ---------------------------------------------------------------------------

def test_approach_door_stops_before_threshold_even_when_door_is_confirmed_open(monkeypatch):
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    monkeypatch.setenv('NARA_SIM_OPAQUE_DEPTH_APERTURES', '0')

    agent, snapshot, preview, nav, mapping, node, now = _build_corridor_two_door_harness(
        robot_pose=(8.5, 0.0, 0.0),
        left_glass_closed=True,
        right_open=True,
    )
    monkeypatch.setattr('backend.agent.graph.time.monotonic', lambda: now)
    monkeypatch.setattr('backend.agent.context.time.monotonic', lambda: now)
    monkeypatch.setattr('nara_detection_preview.door_camera_view', lambda _m, _t: preview)

    conv_id = 'approach-open-door-never-cross'
    state = {
        'conversation_id': conv_id,
        'motion_epoch': node.motion_epoch,
        'resolved_language': 'en-US',
        'action_plan': RobotAction(
            action_type='approach_door',
            target_id='portal-corridor-right',
            explanation='Stand in front of the right door.',
        ),
    }
    res = agent.node_approach_door(state)
    assert 'stopping before the threshold' in res['execution_result']
    assert nav.send_nav2_goal.call_count == 1
    sx, sy, syaw = nav.dispatched_goals[0]
    right_geom = current_door_geometry(mapping, snapshot, 'portal-corridor-right')
    vg = door_viewing_geometry(right_geom, (sx, sy, syaw))
    assert vg is not None
    assert 1.25 <= vg['normal_standoff_m'] <= 1.75
    assert sy > -1.0  # Corridor side only; right doorway threshold is at y = -2.0!

    # Simulate Nav2 arrival at standoff + real multimodal open confirmation -> emits door_inspection_confirmed & NEVER crosses!
    nav.active = False
    nav.status = 'succeeded'
    nav.events = [{'event': 'EVENT_NAVIGATION_RESULT', 'token': nav.token, 'received_monotonic_s': now - 0.05}]
    snapshot['semantic_memory']['last_visit_pose'] = [sx, sy, syaw]
    c, s = math.cos(syaw), math.sin(syaw)
    tf = np.array([[s, 0.0, c, sx], [-c, 0.0, s, sy], [0.0, -1.0, 0.0, 0.95], [0.0, 0.0, 0.0, 1.0]], dtype=float)
    k_mat = np.array([[180.0, 0.0, 160.0], [0.0, 180.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
    mapping.packet = (np.zeros((240, 320, 3), dtype=np.uint8), np.full((240, 320), 5.0, dtype=np.float32), k_mat, tf, 20.0, now)
    mapping.frontal_door_verdicts = {
        'portal-corridor-right': {
            'portal_id': 'portal-corridor-right',
            'frame_id': 'map',
            'map_id': 'corridor-test-map',
            'generation': 1,
            'received_at': now,
            'distance_m': vg['normal_standoff_m'],
            'incidence_deg': vg['incidence_deg'],
            'candidate': 'door',
            'visual_state': 'open',
            'passage_class': 'open_passage',
            'barrier_type': 'none_open_passage',
            'glass_cues_visible': False,
            'floor_continues_unbroken': True,
            'interior_clearly_visible': True,
        }
    }
    notices = agent.assistance_events(conv_id)
    assert len(notices) == 1
    assert notices[0]['stage'] == 'door_inspection_confirmed'
    assert 'ask me to cross' in notices[0]['text']
    assert nav.send_nav2_goal.call_count == 1  # ZERO crossing goals sent!
    assert agent.pending_door_inspection is None


def test_approach_door_fails_closed_on_unlocalized_2d_glass_leaf_without_jamb_geometry(monkeypatch):
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    agent, snapshot, preview, nav, mapping, node, now = _build_corridor_two_door_harness(
        robot_pose=(8.5, 0.0, 0.0),
    )
    # Remove jamb 3D geometry and leave only a closed_doors background depth record (which could lie behind glass!).
    preview['doors'] = []
    preview['door_candidates'] = [{'id': 'closed-glass-only', 'bbox': [0.4, 0.2, 0.6, 0.8], 'current_depth_verified': True}]
    snapshot['semantic_memory']['portals'] = []
    snapshot['closed_doors'] = [{
        'id': 'closed-glass-only',
        'frame_id': 'map',
        'position': [14.5, 0.0, 1.0],
        'capture_pose': {'x': 8.5, 'y': 0.0, 'yaw': 0.0},
        'age_s': 0.2,
        'semantic_age_s': 0.2,
        'kind': 'glass_sliding',
        'state': 'closed_hypothesis',
    }]
    monkeypatch.setattr('nara_detection_preview.door_camera_view', lambda _m, _t: preview)
    assert current_door_geometry(mapping, snapshot, 'closed-glass-only') is None

    res = agent.node_approach_door({
        'conversation_id': 'unlocalized-leaf',
        'motion_epoch': node.motion_epoch,
        'action_plan': RobotAction(
            action_type='approach_door',
            target_id='closed-glass-only',
            explanation='Aproximar da porta.',
        ),
    })
    assert 'Nenhum movimento foi enviado' in res['execution_result']
    assert nav.send_nav2_goal.call_count == 0


def test_node_approach_door_settled_open_settled_closed_view_geom_none_and_estop(monkeypatch):
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    monkeypatch.setenv('NARA_SIM_OPAQUE_DEPTH_APERTURES', '0')

    # 1) Already settled in front of an OPEN door -> no Nav2 goal, no manual door offer armed.
    # Right door is at (11.6, -2.0), yaw=+pi/2; frontal standoff 1.5 m on corridor side is (11.6, -0.5, -pi/2).
    agent, snapshot, preview, nav, mapping, node, now = _build_corridor_two_door_harness(
        robot_pose=(11.6, -0.5, -math.pi / 2),
        left_glass_closed=True,
        right_open=True,
    )
    monkeypatch.setattr('backend.agent.graph.time.monotonic', lambda: now)
    monkeypatch.setattr('backend.agent.context.time.monotonic', lambda: now)
    monkeypatch.setattr('nara_detection_preview.door_camera_view', lambda _m, _t: preview)

    open_res = agent.node_approach_door({
        'conversation_id': 'settled-open',
        'motion_epoch': node.motion_epoch,
        'resolved_language': 'pt-BR',
        'action_plan': RobotAction(
            action_type='approach_door',
            target_id='portal-corridor-right',
            explanation='Ficar de frente para a porta aberta.',
        ),
    })
    assert 'Já estou posicionada em segurança de frente para a porta' in open_res['execution_result']
    assert 'Autorizar porta' not in open_res['execution_result']
    assert 'settled-open' not in agent.manual_door_dialogues.entries
    assert nav.send_nav2_goal.call_count == 0

    # 2) Already settled in front of a CLOSED door -> arms manual_door_dialogues.offer AND surfaces active choices!
    # Left door is at (11.6, +2.0), yaw=-pi/2; frontal standoff 1.5 m on corridor side is (11.6, +0.5, +pi/2).
    for lang, expected_phrases in (
        ('pt-BR', ('porta fechada', 'Autorizar porta', 'auxílio', 'puxador')),
        ('en-US', ('closed door', 'Authorize Door', 'request help', 'handle approach')),
    ):
        agent_c, snap_c, prev_c, nav_c, _, node_c, now_c = _build_corridor_two_door_harness(
            robot_pose=(11.6, 0.5, math.pi / 2),
            left_glass_closed=True,
        )
        monkeypatch.setattr('backend.agent.graph.time.monotonic', lambda: now_c)
        monkeypatch.setattr('backend.agent.context.time.monotonic', lambda: now_c)
        monkeypatch.setattr('nara_detection_preview.door_camera_view', lambda _m, _t, p=prev_c: p)
        conv_c = f'settled-closed-{lang}'
        closed_res = agent_c.node_approach_door({
            'conversation_id': conv_c,
            'motion_epoch': node_c.motion_epoch,
            'resolved_language': lang,
            'action_plan': RobotAction(
                action_type='approach_door',
                target_id='portal-corridor-left',
                explanation='Stand in front of closed door.',
            ),
        })
        for phrase in expected_phrases:
            assert phrase in closed_res['execution_result'], (lang, phrase, closed_res['execution_result'])
        assert conv_c in agent_c.manual_door_dialogues.entries
        assert nav_c.send_nav2_goal.call_count == 0

    # 3) view_geom is None (missing/invalid localization pose) -> fails closed with 0 Nav2 goals.
    agent_nv, snap_nv, prev_nv, nav_nv, _, node_nv, now_nv = _build_corridor_two_door_harness(
        robot_pose=(8.5, 0.0, 0.0),
    )
    snap_nv['semantic_memory']['last_visit_pose'] = None
    monkeypatch.setattr('nara_detection_preview.door_camera_view', lambda _m, _t: prev_nv)
    nv_res = agent_nv.node_approach_door({
        'conversation_id': 'no-view-geom',
        'motion_epoch': node_nv.motion_epoch,
        'resolved_language': 'en-US',
        'action_plan': RobotAction(
            action_type='approach_door',
            target_id='portal-corridor-left',
            explanation='Approach door.',
        ),
    })
    assert 'No motion was sent' in nv_res['execution_result']
    assert nav_nv.send_nav2_goal.call_count == 0

    # 4) E-stop latch veto -> refuses immediately with 0 Nav2 goals.
    agent_es, _, prev_es, nav_es, _, node_es, _ = _build_corridor_two_door_harness(
        robot_pose=(8.5, 0.0, 0.0),
    )
    node_es.stop_requested = True
    monkeypatch.setattr('nara_detection_preview.door_camera_view', lambda _m, _t: prev_es)
    es_res = agent_es.node_approach_door({
        'conversation_id': 'estop-veto',
        'motion_epoch': node_es.motion_epoch,
        'resolved_language': 'en-US',
        'action_plan': RobotAction(
            action_type='approach_door',
            target_id='portal-corridor-left',
            explanation='Approach door.',
        ),
    })
    assert 'Emergency stop is latched' in es_res['execution_result']
    assert nav_es.send_nav2_goal.call_count == 0


def test_projected_closed_doors_retained_at_6_7m_and_observed_portal_alias_resolved():
    snapshot = {
        'frame_id': 'map',
        'sensor_age_s': 0.1,
        'semantic_memory': {
            'last_visit_pose': [5.3, 0.0, 0.0],
            'portals': [{
                'id': 'portal-jamb-left',
                'x': 11.6,
                'y': 2.0,
                'yaw': -math.pi / 2,
                'width_m': 1.5,
                'frame_id': 'map',
                'tracking_status': 'confirmed',
            }],
        },
        'closed_doors': [{
            'id': 'closed-leaf-67m',
            'observed_portal_id': 'portal-jamb-left',
            'frame_id': 'map',
            'position': [11.6, 2.0, 1.0],  # 6.61 m away (> 6.0 m, <= 8.5 m)
            'capture_pose': {'x': 5.3, 'y': 0.0, 'yaw': 0.0},
            'age_s': 0.3,
            'semantic_age_s': 0.3,
            'kind': 'glass_sliding',
            'state': 'closed_hypothesis',
        }],
    }
    # Unprojected lookup keeps 6.0 m bound; projected lookup allows up to 8.5 m!
    assert visible_closed_doors(snapshot, projected_ids=()) == []
    projected = visible_closed_doors(snapshot, projected_ids={'closed-leaf-67m'})
    assert len(projected) == 1 and projected[0]['id'] == 'closed-leaf-67m'
    assert projected[0]['glass_barrier_detected'] is True

    # Alias resolution returns calibrated portal jamb geometry (never glass background position).
    geom = current_door_geometry(SimpleNamespace(), snapshot, 'closed-leaf-67m')
    assert geom is not None
    assert geom['id'] == 'closed-leaf-67m'
    assert geom['portal_id'] == 'portal-jamb-left'
    assert (geom['x'], geom['y']) == (11.6, 2.0)


# ---------------------------------------------------------------------------
# 3. Physical Coupling Interlock vs. Stationary Choice Superseding
# ---------------------------------------------------------------------------

def test_manual_door_superseding_allowed_only_at_stationary_choice_never_during_physical_stages():
    assert 'supersede' in AssistanceTurn.model_json_schema()['properties']['choice']['enum']
    for physical_schema in (
        AssistanceProgressTurn,
        AtHandleTurn,
        GripConfirmationTurn,
        PullAuthorizationTurn,
    ):
        assert 'supersede' not in str(physical_schema.model_json_schema())

    portals = [{'id': 'door-left', 'bearing_deg': 22.0, 'distance_m': 3.2, 'state': 'closed_hypothesis', 'kind': 'glass_sliding'}]

    # Active physical coupling stages MUST NOT supersede into base motion!
    for stage, choices, reply_json in (
        ('approaching', ['status', 'cancel'], {'choice': 'status'}),
        ('at_handle', ['verify_grip', 'status', 'cancel'], {'choice': 'clarify'}),
        ('awaiting_grip', ['confirm_grip', 'status', 'cancel'], {'choice': 'clarify'}),
        ('awaiting_consent', ['authorize_pull', 'status', 'cancel'], {'choice': 'clarify'}),
    ):
        ctx = {
            'visible_portals': portals,
            'pending_manual_door': {'door_id': 'door-left', 'stage': stage, 'choices': choices, 'invalidated': False},
        }
        with patch('backend.agent.intent.requests.post', return_value=_ollama_json(reply_json)) as post:
            parsed = parse_robot_intent('ande 2 metros para frente', context=ctx, binary_router=True)
        assert post.call_count == 1
        assert parsed.clear_manual_door is False
        assert parsed.action.action_type in {'chat', 'assist_door'}
        assert parsed.action.action_type != 'forward'


# ---------------------------------------------------------------------------
# 4. Working-Memory Anaphora ("dela" / "in front of it" / "try the other one")
# ---------------------------------------------------------------------------

def test_working_memory_anaphora_this_and_other_in_ptbr_and_english(monkeypatch):
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    monkeypatch.setenv('NARA_BINARY_ROUTER', '1')
    agent, snapshot, preview, nav, mapping, node, now = _build_corridor_two_door_harness(
        robot_pose=(7.8, 0.0, 0.0),
        left_glass_closed=True,
    )
    monkeypatch.setattr('backend.agent.graph.time.monotonic', lambda: now)
    monkeypatch.setattr('backend.agent.context.time.monotonic', lambda: now)
    monkeypatch.setattr('nara_detection_preview.door_camera_view', lambda _m, _t: preview)

    # PT-BR: refuse left closed door -> "fique na frente dela" (anaphora='this' -> left) -> "tenta a outra" (anaphora='other' -> right)
    conv_pt = 'mem-anaphora-pt-001'
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json(1),
            _ollama_json({'name': 'cross_door', 'arguments': {'side': 'left', 'option': None, 'anaphora': 'none', 'door_state': 'unspecified', 'reference_text': 'esquerda'}}),
        ],
    ):
        agent.process_command('passe pela porta da esquerda', conversation_id=conv_pt)
    assert nav.send_nav2_goal.call_count == 0

    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json({'choice': 'supersede'}),
            _ollama_json({'name': 'approach_door', 'arguments': {'side': 'unspecified', 'option': None, 'anaphora': 'this', 'door_state': 'unspecified', 'reference_text': 'dela'}}),
        ],
    ):
        reply_this = agent.process_command('fique na frente dela', conversation_id=conv_pt)
    assert 'frente para a porta' in reply_this
    assert node.last_decision['action_type'] == 'approach_door'
    assert node.last_decision['target_id'] == 'portal-corridor-left'

    # English: refuse left glass door -> "stand right in front of it" -> "try the other one"
    agent.cancel_pending_door_inspection('user_cancel', conversation_id=conv_pt, emit_notice=False)
    nav.active = False
    nav.status = 'idle'
    conv_en = 'mem-anaphora-en-001'
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json(1),
            _ollama_json({'name': 'cross_door', 'arguments': {'side': 'left', 'option': None, 'anaphora': 'none', 'door_state': 'glass', 'reference_text': 'left glass door'}}),
        ],
    ):
        r_en1 = agent.process_command('go through the left glass door', conversation_id=conv_en)
    assert 'appears closed' in r_en1

    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json({'choice': 'supersede'}),
            _ollama_json({'name': 'approach_door', 'arguments': {'side': 'unspecified', 'option': None, 'anaphora': 'this', 'door_state': 'unspecified', 'reference_text': 'in front of it'}}),
        ],
    ):
        r_en2 = agent.process_command('okay, just stand right in front of it without crossing', conversation_id=conv_en)
    assert 'stopping before the threshold' in r_en2
    assert node.last_decision['target_id'] == 'portal-corridor-left'

    agent.cancel_pending_door_inspection('user_cancel', conversation_id=conv_en, emit_notice=False)
    nav.active = False
    nav.status = 'idle'
    # Re-record rejected left door and test "try the other one" -> resolves right door!
    agent.door_dialogues.record_target(conv_en, 'portal-corridor-left', scene_identity(node, snapshot), rejected=True)
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_json(1),
            _ollama_json({'name': 'approach_door', 'arguments': {'side': 'unspecified', 'option': None, 'anaphora': 'other', 'door_state': 'unspecified', 'reference_text': 'the other one'}}),
        ],
    ):
        agent.process_command('approach the other one instead', conversation_id=conv_en)
    assert node.last_decision['action_type'] == 'approach_door'
    assert node.last_decision['target_id'] == 'portal-corridor-right'


# ---------------------------------------------------------------------------
# 5. PT-BR & EN Typo Stress Tests + Posture-Front vs Egocentric-Front
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'utterance,ref_kwargs,expected_id',
    [
        ('ok, fique de fertente a porta fexada entao', {'side': 'front'}, 'd-left-closed'),
        ('va para a frete da prota da esuqerda', {'side': 'left'}, 'd-left-closed'),
        ('pase pela porta da dirieta', {'side': 'right'}, 'd-right-open'),
        ('stand in frnot of the clsoed galss dor', {'side': 'front'}, 'd-left-closed'),
        ('apraoch the rigth dor please', {'side': 'right'}, 'd-right-open'),
        ('go through the open door', {'door_state': 'open'}, 'd-right-open'),
        ('atravesse a porta à minha frente', {'side': 'front'}, 'd-front-uncertain'),
        ('cross the door in front of me', {'side': 'front'}, 'd-front-uncertain'),
    ],
)
def test_bilingual_typo_and_posture_front_grounding_stress(utterance, ref_kwargs, expected_id):
    doors = [
        {'id': 'd-left-closed', 'bearing_deg': 24.0, 'distance_m': 4.2, 'state': 'closed_hypothesis', 'kind': 'glass_sliding'},
        {'id': 'd-front-uncertain', 'bearing_deg': 0.0, 'distance_m': 5.0, 'state': 'opening_uncertain'},
        {'id': 'd-right-open', 'bearing_deg': -24.0, 'distance_m': 4.4, 'state': 'open_measured'},
    ]
    res = resolve_door(DoorReference(**ref_kwargs), {'visible_portals': doors}, utterance)
    assert res.target_id == expected_id


def test_open_verb_in_english_does_not_falsely_ground_open_door_state():
    doors = [
        {'id': 'd-left-closed', 'bearing_deg': 24.0, 'distance_m': 4.2, 'state': 'closed_hypothesis'},
        {'id': 'd-right-open', 'bearing_deg': -24.0, 'distance_m': 4.4, 'state': 'open_measured'},
    ]
    # "open the door" uses "open" as a verb, NOT "the open door" -> must ask disambiguation!
    res = resolve_door(DoorReference(), {'visible_portals': doors, 'resolved_reply_language': 'en-US'}, 'open the door')
    assert res.target_id is None
    assert 'Which door' in res.reply


# ---------------------------------------------------------------------------
# 6. Bilingual Safety Vetoes ("halt", "do not move", "don't cross", Hedged EN)
# ---------------------------------------------------------------------------

def test_bilingual_english_estop_negation_and_hedged_consent_vetoes():
    # 1) Deterministic <1ms English e-stop without contacting Ollama.
    with patch('backend.agent.intent.requests.post', side_effect=AssertionError('E-stop must never wait for LLM')):
        for phrase in ('halt!', 'freeze', 'brake', 'abort', 'emergency', 'stop the wheelchair', 'help me stop'):
            t0 = time.perf_counter()
            parsed = parse_robot_intent(phrase, binary_router=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            assert parsed.action.action_type == 'stop', phrase
            assert parsed.source == 'deterministic'
            assert elapsed_ms < 5.0

    # Normal "help" requests must NOT trigger false e-stop.
    assert not STOP.search(normalize('can you help me open the door?'))
    assert not STOP.search(normalize('request help please'))

    # 2) Fail-closed English motion negation vetoes even if LLM hallucinates a motor tool call!
    portals = [{'id': 'door-1', 'bearing_deg': 20.0, 'distance_m': 3.0, 'state': 'open_measured'}]
    for neg_cmd, tool_payload in (
        ('do not move 2 meters forward', {'name': 'move_relative', 'arguments': {'direction': 'frente', 'distance_m': 2.0}}),
        ("don't cross the left door", {'name': 'cross_door', 'arguments': {'side': 'left', 'option': None, 'reference_text': 'left'}}),
        ('never turn right', {'name': 'rotate', 'arguments': {'direction': 'direita', 'angle_deg': 90.0}}),
        ('no, stay right here', {'name': 'move_relative', 'arguments': {'direction': 'frente', 'distance_m': 1.0}}),
    ):
        with patch('backend.agent.intent.requests.post', side_effect=[_ollama_json(1), _ollama_json(tool_payload)]):
            res = parse_robot_intent(neg_cmd, context={'visible_portals': portals}, binary_router=True)
        assert res.action.action_type == 'chat', neg_cmd
        assert res.action.target_id is None and res.action.distance_m is None

    # 3) Non-crossing standoff qualifiers ("without crossing", "sem entrar", "don't cross, just stand in front")
    # are ALLOWED on approach_door while "do not stand in front of the door" is VETOED!
    for safe_standoff in (
        'aproxime-se da porta da esquerda sem entrar',
        'stand in front of the left door without crossing',
        "don't cross, just stand in front of the left door",
    ):
        with patch(
            'backend.agent.intent.requests.post',
            side_effect=[
                _ollama_json(1),
                _ollama_json({'name': 'approach_door', 'arguments': {'side': 'left', 'option': None, 'reference_text': 'left'}}),
            ],
        ):
            ok = parse_robot_intent(safe_standoff, context={'visible_portals': portals}, binary_router=True)
        assert ok.action.action_type == 'approach_door', safe_standoff
        assert ok.action.target_id == 'door-1'

    assert _negates_motion('do not stand in front of the left door', allow_non_crossing=True) is True
    assert _negates_motion('take me to the table where there are no chairs') is False
    assert _negates_motion('not that one, the other door') is False

    # 4) Fail-closed English hedged consent veto on manual pull authorization.
    for hedged in ('maybe pull slowly', 'if I hold the handle go ahead', 'suppose I grip it now', 'perhaps start pulling'):
        assert _uncertain_consent(hedged) is True
        pull_ctx = {
            'pending_manual_door': {
                'door_id': 'door-1',
                'stage': 'awaiting_consent',
                'choices': ['authorize_pull', 'status', 'cancel'],
                'invalidated': False,
            }
        }
        with patch('backend.agent.intent.requests.post', return_value=_ollama_json({'choice': 'authorize_pull'})):
            vetoed = parse_robot_intent(hedged, context=pull_ctx, binary_router=True)
        assert vetoed.action.action_type == 'chat'
        assert vetoed.error


# ---------------------------------------------------------------------------
# 7. Locale (<0.05ms), Units, Landmarks, ChatML Alternation & /api/chat API
# ---------------------------------------------------------------------------

def test_locale_sub_50us_latency_explicit_switch_units_landmarks_and_api_contract(monkeypatch):
    # 1) < 0.05 ms deterministic language resolution benchmark.
    samples_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        lang, switched = resolve_turn_language('stand in front of the closed glass door', mode='auto', session_lang='pt-BR')
        samples_ms.append((time.perf_counter() - t0) * 1000)
        assert (lang, switched) == ('en-US', False)
    assert statistics.median(samples_ms) < 0.05

    # Explicit switch & neutral inheritance ("1", "2", "ok", "stop").
    mem = ConversationMemory()
    t1, _ = mem.begin('conv-biling', 'switch to English please')
    l1, m1, sw1 = mem.resolve_language('conv-biling', 'switch to English please', requested_mode='auto')
    mem.finish('conv-biling', t1, 'Switched to English.')
    assert (l1, m1, sw1) == ('en-US', 'en-US', True)
    assert mem.resolve_language('conv-biling', '2', requested_mode='auto')[0] == 'en-US'
    l2, m2, sw2 = mem.resolve_language('conv-biling', 'fale em português por favor', requested_mode='auto')
    assert (l2, m2, sw2) == ('pt-BR', 'pt-BR', True)
    assert normalize_lang_mode('en') == 'en-US'
    assert normalize_lang_mode('pt-BR') == 'pt-BR'

    # 2) Bilingual metric distance parser.
    assert linear_distance('move 2 meters forward') == 2.0
    assert linear_distance('back up fifty centimeters') == 0.5
    assert linear_distance('walk one and a half meters ahead') == 1.5
    assert linear_distance('advance half a meter') == 0.5
    assert linear_distance('move 2 meters toward that one') == 2.0
    with pytest.raises(ValueError):
        linear_distance('drive thirty meters forward')

    # 3) Bilingual landmark aliases (table <-> mesa, while banco != mesa).
    lm_ctx = {
        'resolved_reply_language': 'en-US',
        'landmarks': [
            {'id': 'tbl-left', 'label': 'mesa', 'label_aliases': ['mesa'], 'bearing_deg': 30.0, 'distance_m': 2.2},
            {'id': 'bench-1', 'label': 'banco', 'label_aliases': ['banco'], 'bearing_deg': -30.0, 'distance_m': 2.5},
        ],
    }
    assert matches_landmark_label(lm_ctx['landmarks'][0], 'free table') is True
    assert matches_landmark_label(lm_ctx['landmarks'][1], 'mesa') is False
    tid, q = resolve_landmark(LandmarkReference(label='free table', reference_text='free table'), lm_ctx, 'take me to the free table')
    assert tid == 'tbl-left' and q == ''

    # 4) ConversationMemory preserves standalone notice entries on begin() AND folds consecutive
    # assistant notices cleanly in chatml_alternating_history / compact_dialogue_window!
    mem.notice('conv-biling', 'ev-1', 'Arrived at standoff.')
    mem.notice('conv-biling', 'ev-2', 'Door confirmed closed.')
    _, raw_hist = mem.begin('conv-biling', 'why did we stop?')
    assert any(m['content'] == 'Arrived at standoff.' for m in raw_hist)
    assert any(m['content'] == 'Door confirmed closed.' for m in raw_hist)
    for formatted in (chatml_alternating_history(raw_hist), compact_dialogue_window(raw_hist)):
        roles = [m['role'] for m in formatted]
        assert all(roles[i] != roles[i + 1] for i in range(len(roles) - 1)), f'Broken ChatML alternation: {roles}'
        assert 'Arrived at standoff.' in formatted[-1]['content']
        assert 'Door confirmed closed.' in formatted[-1]['content']

    # 5) /api/chat FastAPI backwards-compatible contract + language_mode propagation.
    import nara_web_server as web

    def _fake_process(msg, **kwargs):
        fake_agent.last_language = 'en-US' if kwargs.get('language_mode') == 'en-US' else 'pt-BR'
        fake_agent.last_language_mode = kwargs.get('language_mode') or 'auto'
        return 'Hi! How can I help?'

    fake_agent = SimpleNamespace(
        command_lock=threading.Lock(),
        process_command=Mock(side_effect=_fake_process),
        last_language='pt-BR',
        last_language_mode='auto',
    )
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    with (
        patch.dict(web.SHARED_STATE, agent_system=fake_agent, last_chat_messages=[]),
        patch.object(web, 'broadcast_event', new=AsyncMock()),
        TestClient(web.app) as client,
    ):
        res_en = client.post(
            '/api/chat',
            json={'message': 'hello nara', 'conversation_id': 'user-session-12345678', 'language_mode': 'en-US'},
        ).json()
    assert res_en['reply'] == 'Hi! How can I help?'
    assert res_en['language'] == 'en-US'
    assert res_en['language_mode'] == 'en-US'
    fake_agent.process_command.assert_called_once_with(
        'hello nara', conversation_id='user-session-12345678', language_mode='en-US',
    )


# ---------------------------------------------------------------------------
# 8. Prompt Token Reduction (<1,100 tok) & KV-Cache Prefix Invariance
# ---------------------------------------------------------------------------

def test_prompt_token_reduction_and_kv_cache_prefix_invariance():
    bloated_refusal = (
        '🗺️ A porta observada parece fechada; não iniciei a travessia. '
        'Se houver um dispositivo cadastrado, use Autorizar porta para informar a senha fora da conversa. '
        'Para a abertura manual, prefere solicitar auxílio ou que eu verifique uma aproximação ao puxador? '
        'Só me aproximarei se conseguir medir o puxador e confirmar uma rota livre para a cadeira.'
    )
    assert len(sanitize_assistant_memory(bloated_refusal)) < len(bloated_refusal) - 120
    assert 'Autorizar porta' not in sanitize_assistant_memory(bloated_refusal)

    base_ctx = {
        'robot': 'NARA diferencial: não desliza lateralmente',
        'collision_footprint_m': {'width': 0.68, 'length': 1.12, 'source': 'configured collision envelope'},
        'sensors': ['LiDAR', 'ZED RGB-D', 'odometria das rodas'],
        'telemetry': {'stop_latched': False, 'lidar_front_m': 3.31, 'lidar_age_s': 0.09, 'navigation_active': False},
        'scene_identity': {
            'pose': [9.2371, -0.0462, -0.0091],
            'pose_received_monotonic_s': 412.55,
            'epoch': 1, 'generation': 1, 'map_id': 'm1', 'frame_id': 'map',
        },
        'visible_portals': [
            {
                'id': 'jamb-left', 'side': 'left', 'distance_m': 3.3, 'bearing_deg': 24.5,
                'state': 'closed_hypothesis', 'kind': 'glass_sliding', 'traversable': False,
                'distance_basis': 'measured_jambs', 'source': 'edges_rgbd',
                'portal_geometry_verified': False, 'frame_geometry_status': 'jamb_depth_measured',
                'blocking_surface_measured': True, 'x': 12.0, 'y': 2.0, 'yaw': -1.57,
            },
            {
                'id': 'jamb-right', 'side': 'right', 'distance_m': 3.3, 'bearing_deg': -24.5,
                'state': 'opening_uncertain', 'traversable': False, 'x': 12.0, 'y': -2.0, 'yaw': 1.57,
            },
        ],
        'landmarks': [
            {'id': f'lm-{i}', 'label': 'mesa', 'label_aliases': ['mesa'], 'semantic_status': 'multi_view_supported', 'side': 'front', 'distance_m': 2.0 + i}
            for i in range(15)
        ],
        'places': [{'id': f'pl-{i}', 'name': f'ambiente_{i}', 'room_type': 'corredor', 'status': 'confirmed'} for i in range(5)],
        'last_visual_observation': 'Corredor longo com portas laterais e iluminação artificial no teto.' * 4,
        'visual_observation_is_history': True,
        'conversation_history': [
            msg
            for i in range(5)
            for msg in (
                {'role': 'user', 'content': f'pedido anterior {i}'},
                {'role': 'assistant', 'content': bloated_refusal},
            )
        ],
    }

    # 1) Stationary LiDAR/pose sub-cm jitter produces 100% byte-identical _prompt_safe_context!
    jittered_ctx = copy.deepcopy(base_ctx)
    jittered_ctx['telemetry']['lidar_front_m'] = 3.29
    jittered_ctx['telemetry']['lidar_age_s'] = 0.24
    jittered_ctx['scene_identity']['pose'] = [9.2412, -0.0448, -0.0082]
    jittered_ctx['scene_identity']['pose_received_monotonic_s'] = 413.10
    assert _prompt_safe_context(base_ctx) == _prompt_safe_context(jittered_ctx)

    # 2) Static system prefix stays 100% invariant whether visible_portals is empty or populated,
    # and total schema_first prompt tokens drop from ~2,693 -> < 1,100 tokens!
    sel = {'name': 'approach_door', 'arguments': {'side': 'left', 'option': None, 'anaphora': 'none', 'door_state': 'closed', 'reference_text': 'porta fechada'}}
    no_doors_ctx = {**copy.deepcopy(base_ctx), 'visible_portals': []}
    with patch('backend.agent.intent.requests.post', side_effect=[_ollama_json(1), _ollama_json(sel), _ollama_json(1), _ollama_json(sel)]) as post:
        parse_robot_intent('fique de frente à porta fechada', context=base_ctx, binary_router=True)
        parse_robot_intent('fique de frente à porta fechada', context=no_doors_ctx, binary_router=True)

    sys_with_doors = post.call_args_list[1].kwargs['json']['messages'][0]['content']
    sys_no_doors = post.call_args_list[3].kwargs['json']['messages'][0]['content']
    prefix_with_doors = sys_with_doors.split('\nDados de sensores e memória', 1)[0]
    prefix_no_doors = sys_no_doors.split('\nDados de sensores e memória', 1)[0]
    assert prefix_with_doors == prefix_no_doors

    all_msgs_text = '\n'.join(m['content'] for m in post.call_args_list[1].kwargs['json']['messages'])
    est_tokens = _estimate_bpe_tokens(all_msgs_text)
    assert est_tokens < 1100, f'Expected tightened prompt < 1100 tokens, got {est_tokens}'
