"""Characterization & regression tests for nara-pilot runtime contract,
anaphora/live-state refresh, scene-gated pending_offer, bilingual vetoes, and 3D HTML XSS safety.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / 'nara-sim/src/smartwheelchair/scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.agent.binary_router import ollama_num_ctx
from backend.agent.conversation import ConversationMemory
from backend.agent.door_dialogue import DoorDialogues, DoorReference, TIE_BREAK_M as DIALOGUE_TIE_BREAK_M, door_options, resolve_door
from backend.agent.graph import (
    NaraAgentSystem,
    _pick_safe_standoff_goal,
    _safe_inline_json,
    _sanitize_standoff_offer_phrasing,
)
from backend.agent.intent import (
    STOP,
    _NARA_PILOT_SYSTEM_PROMPT,
    _build_nara_pilot_world_state,
    _canonical_pilot_door_state,
    normalize,
    parse_robot_intent,
)
from backend.agent.manual_door import ManualDoorDialogues
from backend.agent.state import RobotAction
from core.nara_pilot_contract import (
    SYSTEM_PROMPT_NARA_PILOT_V1,
    TIE_BREAK_M,
    canonical_pilot_door_state,
    enforce_grounding_gate,
    normalize_pilot_side,
    ollama_num_ctx as contract_ollama_num_ctx,
)
from tools.finetune.schema_contract import (
    SYSTEM_PROMPT_NARA_PILOT_V1 as FINETUNE_SYSTEM_PROMPT_V1,
    TIE_BREAK_M as FINETUNE_TIE_BREAK_M,
)


def _ollama_reply(
    content: str = '',
    *,
    tool_calls: list | None = None,
    done: bool = True,
    done_reason: str = 'stop',
):
    resp = Mock()
    msg: dict = {'content': content}
    if tool_calls is not None:
        msg['tool_calls'] = tool_calls
    resp.json.return_value = {
        'message': msg,
        'done': done,
        'done_reason': done_reason,
        'load_duration': 1_000_000,
        'prompt_eval_count': 310,
        'eval_count': 24,
    }
    resp.raise_for_status = Mock()
    return resp


# ---------------------------------------------------------------------------
# 1. _canonical_pilot_door_state & _build_nara_pilot_world_state contract
# ---------------------------------------------------------------------------

def test_canonical_pilot_door_state_distinguishes_open_glass_solid_narrow_and_uncertain():
    # CRITICAL FIX: 'open', 'open_confirmed', and 'open_measured' ALL map to 'open'!
    assert canonical_pilot_door_state('open') == 'open'
    assert canonical_pilot_door_state('open_confirmed') == 'open'
    assert canonical_pilot_door_state('open_measured') == 'open'
    assert canonical_pilot_door_state('confirmed_open') == 'open'
    assert _canonical_pilot_door_state({'state': 'open'}) == 'open'
    assert _canonical_pilot_door_state({'state': 'open_confirmed'}) == 'open'
    assert _canonical_pilot_door_state({'state': 'unknown', 'opening_status': 'open_confirmed'}) == 'open'
    assert _canonical_pilot_door_state({'state': 'opening_uncertain', 'opening_state': 'open_confirmed'}) == 'open'
    assert _canonical_pilot_door_state({'state': 'open_measured'}) == 'open'
    assert _canonical_pilot_door_state({'state': 'confirmed_open'}) == 'open'
    assert _canonical_pilot_door_state({'opening_status': 'open'}) == 'open'

    # Glass cues map to closed_glass.
    assert canonical_pilot_door_state('closed_glass') == 'closed_glass'
    assert canonical_pilot_door_state('glass_hypothesis') == 'closed_glass'
    assert _canonical_pilot_door_state({'state': 'closed_hypothesis', 'glass_barrier_detected': True}) == 'closed_glass'
    assert _canonical_pilot_door_state({'state': 'closed_hypothesis', 'kind': 'glass_sliding'}) == 'closed_glass'
    assert _canonical_pilot_door_state({'state': 'closed_hypothesis', 'glass_cues_visible': True}) == 'closed_glass'
    assert _canonical_pilot_door_state({'state': 'closed_hypothesis', 'glass_detected': True}) == 'closed_glass'
    assert _canonical_pilot_door_state({'state': 'closed_hypothesis', 'glass_hypothesis': True}) == 'closed_glass'
    assert _canonical_pilot_door_state({'state': 'closed_hypothesis', 'glass': True}) == 'closed_glass'
    assert _canonical_pilot_door_state({'state': 'closed_glass'}) == 'closed_glass'

    # Solid / closed / blocking without glass cues map cleanly to closed_solid (never unmodeled 'closed').
    assert canonical_pilot_door_state('closed_solid') == 'closed_solid'
    assert canonical_pilot_door_state('closed_hypothesis') == 'closed_solid'
    assert canonical_pilot_door_state('open_confirmed', blocking=True) == 'closed_solid'
    assert _canonical_pilot_door_state({'state': 'closed_hypothesis', 'blocking_surface_measured': True}) == 'closed_solid'
    assert _canonical_pilot_door_state({'state': 'opening_uncertain', 'blocking_surface_measured': True}) == 'closed_solid'
    assert _canonical_pilot_door_state({'state': 'closed_solid'}) == 'closed_solid'
    assert _canonical_pilot_door_state({'state': 'closed_hypothesis'}) == 'closed_solid'

    # Narrow 0.70 m doorway maps to 'narrow' (even when open_confirmed), and unknown maps to 'uncertain'.
    assert canonical_pilot_door_state('narrow') == 'narrow'
    assert canonical_pilot_door_state('open_confirmed', narrow=True) == 'narrow'
    assert _canonical_pilot_door_state({'state': 'open_confirmed', 'width_m': 0.70}) == 'narrow'
    assert _canonical_pilot_door_state({'state': 'opening_uncertain', 'narrow': True}) == 'narrow'
    assert canonical_pilot_door_state('opening_uncertain') == 'uncertain'
    assert canonical_pilot_door_state(None) == 'uncertain'
    assert _canonical_pilot_door_state({'state': 'opening_uncertain'}) == 'uncertain'


def test_build_nara_pilot_world_state_matches_observed_context_and_schema_contract():
    ctx = {
        'robot': 'NARA diferencial: não desliza lateralmente',
        'language_mode': 'auto',
        'telemetry': {
            'stop_latched': False,
            'lidar_front_m': 2.74,
            'navigation_active': True,
        },
        # Unsorted by opt: right door is closer so it appears first in visible_portals,
        # while door_options orders left=1, front=2, right=3.
        'visible_portals': [
            {
                'id': 'door-right',
                'bearing_deg': -32.0,
                'side': 'right',
                'distance_m': 2.1,
                'state': 'open_measured',
            },
            {
                'id': 'door-front',
                'bearing_deg': 0.0,
                'side': 'front',
                'distance_m': 3.4,
                'state': 'closed_hypothesis',
                'blocking_surface_measured': True,
            },
            {
                'id': 'door-left-glass',
                'bearing_deg': 34.0,
                'side': 'left',
                'distance_m': None,
                'state': 'closed_hypothesis',
                'glass_barrier_detected': True,
                'kind': 'glass_sliding',
            },
        ],
        'landmarks': [
            {'id': f'lm-{i}', 'label': 'mesa', 'bearing_deg': 30.0 - i * 10.0, 'side': 'front', 'distance_m': 1.5 + i, 'free': i % 2 == 0}
            for i in range(9)
        ],
        'places': [
            {'id': 'place-1', 'name': 'Corredor Norte', 'room_type': 'corridor'},
            {'id': 'place-2', 'name': 'Recepção', 'room_type': 'lobby'},
        ],
        'pending_door': {'goal': 'approach_door', 'options': []},
        'discourse_focus': {
            'salient_door_id': 'door-left-glass',
            'rejected_door_ids': ['door-front'],
            'salient_landmark_id': 'lm-0',
            'last_action': {
                'action_type': 'cross_door',
                'target_id': 'door-front',
                'safety_approved': False,
            },
        },
    }

    ws = _build_nara_pilot_world_state(ctx, 'pt-BR')
    assert ws['lang'] == 'pt-BR'
    assert ws['robot'] == {'mode': 'navigating', 'estop': False, 'lidar_m': 2.7}

    # Doors sorted ascending by opt (1, 2, 3); dist_m omitted when distance_m is None.
    assert [d['opt'] for d in ws['doors']] == [1, 2, 3]
    assert ws['doors'][0] == {'opt': 1, 'side': 'left', 'state': 'closed_glass'}
    assert 'dist_m' not in ws['doors'][0]
    assert ws['doors'][1] == {'opt': 2, 'side': 'front', 'dist_m': 3.4, 'state': 'closed_solid'}
    assert ws['doors'][2] == {'opt': 3, 'side': 'right', 'dist_m': 2.1, 'state': 'open'}

    # Landmarks capped at 6 with optional 'free' bool.
    assert len(ws['landmarks']) == 6
    assert all('free' in lm for lm in ws['landmarks'])

    # Places use 'name', not 'label'.
    assert ws['places'] == [
        {'id': 'place-1', 'name': 'Corredor Norte'},
        {'id': 'place-2', 'name': 'Recepção'},
    ]

    # Pending uses trained type name 'door_choice'.
    assert ws['pending'] == {'type': 'door_choice', 'goal': 'approach_door'}

    # Focus maps salient door/landmark/rejected opts and formats real last_event (not 'action:done').
    assert ws['focus']['salient_door_opt'] == 1
    assert ws['focus']['rejected_door_opts'] == [2]
    assert ws['focus']['salient_landmark_opt'] == 1
    assert ws['focus']['last_event'] == 'cross_door:door_2:blocked'
    assert ws['focus']['last_event'] != 'action:done'

    # Verify remaining trained pending types & robot modes (estop / manual_assist / idle).
    ws_estop = _build_nara_pilot_world_state({'telemetry': {'stop_latched': True, 'front_min_m': 0.42}}, 'en-US')
    assert ws_estop['robot'] == {'mode': 'estop', 'estop': True, 'lidar_m': 0.4}

    ws_manual = _build_nara_pilot_world_state(
        {
            'visible_portals': [{'id': 'd1', 'bearing_deg': 20.0, 'distance_m': 2.0, 'state': 'closed_hypothesis'}],
            'pending_manual_door': {'door_id': 'd1', 'stage': 'choice', 'choices': ['request_help', 'approach_handle']},
        },
        'pt-BR',
    )
    assert ws_manual['robot']['mode'] == 'manual_assist'
    assert ws_manual['pending']['type'] == 'manual_door'
    assert ws_manual['pending']['door_opt'] == 1
    assert ws_manual['focus']['salient_door_opt'] == 1

    assert _build_nara_pilot_world_state({'pending_landmark': {'options': []}}, 'pt-BR')['pending']['type'] == 'landmark_choice'
    assert _build_nara_pilot_world_state({'pending_route': {'ordinal': 2}}, 'pt-BR')['pending'] == {
        'type': 'corridor_side',
        'ordinal': 2,
    }
    assert _build_nara_pilot_world_state({'pending_navigation': {'id': 'nav-9'}}, 'pt-BR')['pending'] == {
        'type': 'detour',
        'target_id': 'nav-9',
    }

    # Verify subset displayed_doors / displayed_landmarks NEVER produce duplicate opt numbers ([1, 1])!
    ws_subset = _build_nara_pilot_world_state(
        {
            'visible_portals': [
                {'id': 'door-a', 'bearing_deg': 25.0, 'side': 'left', 'distance_m': 2.0, 'state': 'open_measured'},
                {'id': 'door-b', 'bearing_deg': -25.0, 'side': 'right', 'distance_m': 2.5, 'state': 'closed_hypothesis'},
                {'id': 'door-c', 'bearing_deg': 0.0, 'side': 'front', 'distance_m': 3.0, 'state': 'opening_uncertain'},
            ],
            'displayed_doors': {'invalidated': False, 'options': [{'id': 'door-b', 'option': 1, 'side': 'right'}]},
            'landmarks': [
                {'id': 'lm-a', 'label': 'mesa', 'side': 'left', 'distance_m': 1.8},
                {'id': 'lm-b', 'label': 'cadeira', 'side': 'right', 'distance_m': 2.1},
                {'id': 'lm-c', 'label': 'painel', 'side': 'front', 'distance_m': 3.2},
            ],
            'displayed_landmarks': {'invalidated': False, 'options': [{'id': 'lm-b', 'option': 1, 'label': 'cadeira', 'side': 'right'}]},
        },
        'pt-BR',
    )
    door_opts_subset = [d['opt'] for d in ws_subset['doors']]
    lm_opts_subset = [lm['opt'] for lm in ws_subset['landmarks']]
    assert door_opts_subset == [1, 2, 3] and len(set(door_opts_subset)) == 3
    assert ws_subset['doors'][0]['side'] == 'right'  # door-b kept its displayed opt=1
    assert lm_opts_subset == [1, 2, 3] and len(set(lm_opts_subset)) == 3
    assert ws_subset['landmarks'][0]['label'] == 'cadeira'  # lm-b kept its displayed opt=1


# ---------------------------------------------------------------------------
# 2. _nara_pilot_single_pass runtime contract & num_ctx
# ---------------------------------------------------------------------------

def test_ollama_num_ctx_defaults_4096_for_nara_pilot_and_honors_override(monkeypatch):
    monkeypatch.delenv('NARA_OLLAMA_NUM_CTX', raising=False)
    assert ollama_num_ctx('nara-pilot-q8') == 4096
    assert ollama_num_ctx('nara-pilot-q4') == 4096
    assert ollama_num_ctx('qwen2.5:3b') == 8192
    assert ollama_num_ctx() == 8192

    monkeypatch.setenv('NARA_OLLAMA_NUM_CTX', '6144')
    assert ollama_num_ctx('nara-pilot-q8') == 6144
    assert ollama_num_ctx('qwen2.5:3b') == 6144


def test_nara_pilot_plain_text_history_truncation_and_tool_calls_fallback(monkeypatch):
    monkeypatch.delenv('NARA_OLLAMA_NUM_CTX', raising=False)
    history = [
        {'role': 'user', 'content': 'quantas portas você vê?'},
        {'role': 'assistant', 'content': 'Vejo 2 portas no corredor.'},
    ]
    ctx = {
        'conversation_history': history,
        'visible_portals': [
            {'id': 'door-left', 'bearing_deg': 30.0, 'distance_m': 2.5, 'state': 'open_measured'},
            {'id': 'door-right', 'bearing_deg': -30.0, 'distance_m': 2.8, 'state': 'closed_hypothesis', 'blocking_surface_measured': True},
        ],
    }

    # 1) Plain-text history (NO {"name":"chat",...} JSON wrapping) + default num_ctx=4096.
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'query_sensors', 'arguments': {}})),
    ) as post:
        res = parse_robot_intent('como estão os sensores?', model='nara-pilot-q8', context=ctx)
    assert res.action.action_type == 'query_sensors'
    payload = post.call_args.kwargs['json']
    assert payload['options']['num_ctx'] == 4096
    assert payload['messages'][1] == {'role': 'user', 'content': 'quantas portas você vê?'}
    assert payload['messages'][2] == {'role': 'assistant', 'content': 'Vejo 2 portas no corredor.'}
    assert not payload['messages'][2]['content'].startswith('{')

    # 2) Truncated responses (done=False or done_reason='length') fail closed.
    for bad_reply in (
        _ollama_reply(json.dumps({'name': 'query_sensors', 'arguments': {}}), done=False),
        _ollama_reply(json.dumps({'name': 'query_sensors', 'arguments': {}}), done=True, done_reason='length'),
    ):
        with patch('backend.agent.intent.requests.post', return_value=bad_reply):
            rej = parse_robot_intent('ande 1 metro', model='nara-pilot-q8', context=ctx)
        assert rej.action.action_type == 'chat'
        assert rej.error

    # 3) Native Ollama message.tool_calls fallback when message.content is empty.
    native_tc = _ollama_reply(
        content='',
        tool_calls=[{'function': {'name': 'move_relative', 'arguments': {'direction': 'frente', 'distance_m': 1.5}}}],
    )
    with patch('backend.agent.intent.requests.post', return_value=native_tc):
        res_tc = parse_robot_intent('ande 1,5 m para frente', model='nara-pilot-q8', context=ctx)
    assert res_tc.action.action_type == 'forward'
    assert res_tc.action.distance_m == 1.5


def test_nara_pilot_preserves_approach_goal_normalizes_door_state_and_preserves_pending_on_readonly():
    portals = [
        {'id': 'door-left', 'bearing_deg': 32.0, 'distance_m': 3.0, 'state': 'closed_hypothesis', 'glass_barrier_detected': True, 'kind': 'glass_sliding'},
        {'id': 'door-right', 'bearing_deg': -32.0, 'distance_m': 3.1, 'state': 'closed_hypothesis', 'blocking_surface_measured': True},
    ]
    opts = door_options(portals)

    # 1) pending_door.goal=='approach_door' preserved on "1" even when model emits cross_door.
    ctx_approach = {
        'visible_portals': portals,
        'pending_door': {'goal': 'approach_door', 'options': opts, 'invalidated': False},
    }
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'cross_door', 'arguments': {'option': 1, 'reference_text': '1'}})),
    ):
        res = parse_robot_intent('1', model='nara-pilot-q8', context=ctx_approach)
    assert res.action.action_type == 'approach_door'
    assert res.action.target_id == 'door-left'
    assert res.door_goal == 'approach_door'

    # 2) door_state normalization ('closed_glass' -> 'glass', 'closed_solid' -> 'closed').
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(
            json.dumps({'name': 'approach_door', 'arguments': {'door_state': 'closed_glass', 'reference_text': 'porta de vidro'}})
        ),
    ):
        res_glass = parse_robot_intent('aproxime da porta de vidro', model='nara-pilot-q8', context={'visible_portals': portals})
    assert res_glass.action.action_type == 'approach_door'
    assert res_glass.action.target_id == 'door-left'

    solid_only_portals = [
        {'id': 'door-open', 'bearing_deg': 30.0, 'distance_m': 3.0, 'state': 'open_measured'},
        {'id': 'door-solid', 'bearing_deg': -30.0, 'distance_m': 3.0, 'state': 'closed_hypothesis', 'blocking_surface_measured': True},
    ]
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(
            json.dumps({'name': 'approach_door', 'arguments': {'door_state': 'closed_solid', 'reference_text': 'porta fechada'}})
        ),
    ):
        res_solid = parse_robot_intent('fique de frente à porta fechada', model='nara-pilot-q8', context={'visible_portals': solid_only_portals})
    assert res_solid.action.action_type == 'approach_door'
    assert res_solid.action.target_id == 'door-solid'

    # 3) Read-only queries preserve pending_door AND pending_manual_door (clear_dialogue=False, clear_manual_door=False).
    for ro_tool in ('query_sensors', 'query_map', 'describe_scene', 'query_visible_doors'):
        ctx_both = {
            'visible_portals': portals,
            'pending_door': {'goal': 'cross_door', 'options': opts, 'invalidated': False},
            'pending_manual_door': {'door_id': 'door-left', 'stage': 'choice', 'choices': ['request_help', 'approach_handle'], 'invalidated': False},
        }
        with patch(
            'backend.agent.intent.requests.post',
            return_value=_ollama_reply(json.dumps({'name': ro_tool, 'arguments': {}})),
        ):
            res_ro = parse_robot_intent('quantas portas?', model='nara-pilot-q8', context=ctx_both)
        assert res_ro.action.action_type == ro_tool
        assert res_ro.clear_dialogue is False
        assert res_ro.clear_manual_door is False


def test_nara_pilot_assist_door_polite_questions_interlocks_and_corridor_cancel_guards():
    pm_ctx = {
        'visible_portals': [{'id': 'door-1', 'bearing_deg': 20.0, 'distance_m': 2.0, 'state': 'closed_hypothesis'}],
        'pending_manual_door': {
            'door_id': 'door-1',
            'stage': 'choice',
            'choices': ['request_help', 'approach_handle', 'inspect_viewpoint', 'cancel'],
            'invalidated': False,
        },
    }

    # Polite questions allowed for request_help and status.
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'assist_door', 'arguments': {'choice': 'request_help'}})),
    ):
        res_help = parse_robot_intent('pode chamar ajuda?', model='nara-pilot-q8', context=pm_ctx)
    assert res_help.action.action_type == 'assist_door'
    assert res_help.action.door_assistance == 'request_help'
    assert res_help.action.target_id == 'door-1'

    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'assist_door', 'arguments': {'choice': 'status'}})),
    ):
        res_status = parse_robot_intent('como está?', model='nara-pilot-q8', context=pm_ctx)
    assert res_status.action.action_type == 'assist_door'
    assert res_status.action.door_assistance == 'status'

    # Bare "sim" at stage='choice' is blocked deterministically without calling Ollama.
    with patch('backend.agent.intent.requests.post', side_effect=AssertionError('Bare yes must not call model')):
        res_yes = parse_robot_intent('sim', model='nara-pilot-q8', context=pm_ctx)
    assert res_yes.action.action_type == 'chat'
    assert res_yes.action.target_id is None

    # Physical choice unauthorized in stage='choice' (allowed_choices veto).
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'assist_door', 'arguments': {'choice': 'authorize_pull'}})),
    ):
        res_bad_choice = parse_robot_intent('pode puxar agora', model='nara-pilot-q8', context=pm_ctx)
    assert res_bad_choice.action.action_type == 'chat'
    assert res_bad_choice.error

    # Invalidated pending_manual_door fails closed.
    inv_ctx = copy.deepcopy(pm_ctx)
    inv_ctx['pending_manual_door']['invalidated'] = True
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'assist_door', 'arguments': {'choice': 'approach_handle'}})),
    ):
        res_inv = parse_robot_intent('aproxime do puxador', model='nara-pilot-q8', context=inv_ctx)
    assert res_inv.action.action_type == 'chat'
    assert res_inv.clear_manual_door is True

    # discourse_focus salient_door_id resolves assist_door target_id without pm.
    focus_ctx = {
        'visible_portals': [
            {'id': 'door-a', 'bearing_deg': 25.0, 'distance_m': 2.0, 'state': 'closed_hypothesis'},
            {'id': 'door-b', 'bearing_deg': -25.0, 'distance_m': 2.0, 'state': 'open_measured'},
        ],
        'discourse_focus': {'salient_door_id': 'door-a'},
    }
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'assist_door', 'arguments': {'choice': 'request_help'}})),
    ):
        res_focus = parse_robot_intent('pode chamar ajuda?', model='nara-pilot-q8', context=focus_ctx)
    assert res_focus.action.action_type == 'assist_door'
    assert res_focus.action.target_id == 'door-a'

    # follow_corridor ungrounded ordinal rejected fail-closed.
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'follow_corridor', 'arguments': {'ordinal': 2, 'side': 'right'}})),
    ):
        res_corr = parse_robot_intent('atravesse a porta', model='nara-pilot-q8', context=focus_ctx)
    assert res_corr.action.action_type == 'chat'
    assert res_corr.error

    # False cancel_clarification on a superseding command retries cleanly instead of cancelling!
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_reply(json.dumps({'name': 'cancel_clarification', 'arguments': {}})),
            _ollama_reply(json.dumps({'name': 'approach_door', 'arguments': {'door_state': 'closed', 'reference_text': 'porta fechada'}})),
        ],
    ):
        res_sup = parse_robot_intent('ok, fique de frente à porta fechada então', model='nara-pilot-q8', context=pm_ctx)
    assert res_sup.action.action_type == 'approach_door'
    assert res_sup.action.target_id == 'door-1'
    assert res_sup.clear_manual_door is True

    # False cancel_clarification retry preserves pending_door.goal=='approach_door' on "tenta a outra",
    # and does NOT clear manual_door if retry returns chat/clarify!
    approach_pending_ctx = {
        'visible_portals': [
            {'id': 'door-a', 'bearing_deg': 25.0, 'distance_m': 2.0, 'state': 'closed_hypothesis'},
            {'id': 'door-b', 'bearing_deg': -25.0, 'distance_m': 2.0, 'state': 'open_measured'},
        ],
        'pending_door': {
            'goal': 'approach_door',
            'options': door_options([
                {'id': 'door-a', 'bearing_deg': 25.0, 'distance_m': 2.0, 'state': 'closed_hypothesis'},
                {'id': 'door-b', 'bearing_deg': -25.0, 'distance_m': 2.0, 'state': 'open_measured'},
            ]),
            'last_target_id': 'door-a',
            'excluded_ids': ['door-a'],
            'invalidated': False,
        },
    }
    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_reply(json.dumps({'name': 'cancel_clarification', 'arguments': {}})),
            _ollama_reply(json.dumps({'name': 'cross_door', 'arguments': {'anaphora': 'other', 'reference_text': 'a outra'}})),
        ],
    ):
        res_other = parse_robot_intent('tenta a outra', model='nara-pilot-q8', context=approach_pending_ctx)
    assert res_other.action.action_type == 'approach_door'
    assert res_other.action.target_id == 'door-b'

    with patch(
        'backend.agent.intent.requests.post',
        side_effect=[
            _ollama_reply(json.dumps({'name': 'cancel_clarification', 'arguments': {}})),
            _ollama_reply(json.dumps({'name': 'clarify', 'arguments': {'question': 'Qual porta?'}})),
        ],
    ):
        res_clar = parse_robot_intent('ok, fique de frente à porta fechada então', model='nara-pilot-q8', context=pm_ctx)
    assert res_clar.action.action_type == 'chat'
    assert res_clar.clear_manual_door is False

    # verify_grip without active pending_manual_door fails closed in intent.py!
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'assist_door', 'arguments': {'choice': 'verify_grip'}})),
    ):
        res_vg = parse_robot_intent('verifique a pegada', model='nara-pilot-q8', context=focus_ctx)
    assert res_vg.action.action_type == 'chat'
    assert res_vg.error


# ---------------------------------------------------------------------------
# 3. "vá até ela" / "fique de frente para ela" anaphora & live closed -> open refresh
# ---------------------------------------------------------------------------

def test_door_dialogue_ela_anaphora_and_live_closed_to_open_refresh():
    two_doors = [
        {'id': 'door-left', 'bearing_deg': 30.0, 'distance_m': 2.5, 'state': 'closed_hypothesis', 'blocking_surface_measured': True, 'glass': True},
        {'id': 'door-right', 'bearing_deg': -30.0, 'distance_m': 2.7, 'state': 'opening_uncertain'},
    ]
    focus_ctx = {
        'visible_portals': two_doors,
        'discourse_focus': {'salient_door_id': 'door-left'},
    }

    for phrase, ref_kwargs in (
        ('vá até ela', {'anaphora': 'this', 'reference_text': 'ela'}),
        ('fique de frente para ela', {'side': 'front', 'anaphora': 'none', 'reference_text': 'frente para ela'}),
        ('move toward it', {'anaphora': 'this', 'reference_text': 'toward it'}),
        ('face it', {'anaphora': 'this', 'reference_text': 'face it'}),
        ('inspect it', {'anaphora': 'this', 'reference_text': 'inspect it'}),
    ):
        res = resolve_door(DoorReference(**ref_kwargs), focus_ctx, phrase, goal='approach_door')
        assert res.target_id == 'door-left', phrase

    # Live closed_hypothesis -> open_measured refresh preserves displayed option number
    # and clears stale blocking_surface_measured / glass flags!
    stale_options = door_options(two_doors)
    assert stale_options[0]['id'] == 'door-left'
    assert stale_options[0]['option'] == 1
    assert stale_options[0]['state'] == 'closed_hypothesis'
    assert stale_options[0]['blocking_surface_measured'] is True
    assert stale_options[0]['glass'] is True

    live_opened = [
        {'id': 'door-right', 'bearing_deg': -30.0, 'distance_m': 2.7, 'state': 'opening_uncertain'},
        {'id': 'door-left', 'bearing_deg': 30.0, 'distance_m': 2.5, 'state': 'open_measured'},
    ]
    refresh_ctx = {
        'visible_portals': live_opened,
        'pending_door': {'options': stale_options, 'invalidated': False},
    }
    res_open = resolve_door(DoorReference(door_state='open', reference_text='porta aberta'), refresh_ctx, 'atravesse a porta aberta')
    assert res_open.target_id == 'door-left'

    res_opt = resolve_door(DoorReference(option=1, reference_text='1'), refresh_ctx, '1')
    assert res_opt.target_id == 'door-left'


# ---------------------------------------------------------------------------
# 4. Outbound standoff phrasing & scene-gated pending_offer ("faça isso")
# ---------------------------------------------------------------------------

def test_outbound_standoff_sanitizer_and_estop_untouched():
    assert _sanitize_standoff_offer_phrasing('Posso parar a 1,5 m da porta.') == 'Posso me aproximar a 1,5 m da porta.'
    assert (
        _sanitize_standoff_offer_phrasing('Não posso passar. Posso parar a 1,5 m da porta ou solicitar ajuda.')
        == 'Não posso passar. Posso me aproximar a 1,5 m da porta ou solicitar ajuda.'
    )
    assert _sanitize_standoff_offer_phrasing('I can stop at 1.5 m from the door.') == 'I can position myself at 1.5 m from the door.'
    assert _sanitize_standoff_offer_phrasing('I can stop 1.5 m from the door.') == 'I can position myself 1.5 m from the door.'
    assert _sanitize_standoff_offer_phrasing('I can stop in front of the door.') == 'I can position myself in front of the door.'
    # Past-tense safety report stays intact.
    assert _sanitize_standoff_offer_phrasing('Parei com segurança antes do vão.') == 'Parei com segurança antes do vão.'
    # L0 STOP fast-path remains untouched and fail-closed.
    assert STOP.search(normalize('pare agora'))
    assert STOP.search(normalize('stop'))


def test_scene_gated_pending_offer_single_two_option_and_stale_scene_fail_closed(monkeypatch):
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    scene = {
        'pose': [1.0, 0.0, 0.0],
        'pose_received_monotonic_s': 100.0,
        'epoch': 1,
        'generation': 2,
        'map_id': 'lab-map',
        'frame_id': 'map',
    }
    doors = [
        {'id': 'door-left', 'bearing_deg': 28.0, 'side': 'left', 'distance_m': 2.6, 'state': 'closed_hypothesis'},
        {'id': 'door-right', 'bearing_deg': -28.0, 'side': 'right', 'distance_m': 2.8, 'state': 'open_measured'},
    ]
    ctx = {'scene_identity': copy.deepcopy(scene), 'visible_portals': copy.deepcopy(doors)}

    def _make_agent():
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.text_model_name = 'nara-pilot-q8'
        agent.vision_model_name = 'qwen3.5:2b'
        agent.ollama_base_url = 'http://localhost:11434'
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal='navigate_to_landmark')
        agent.manual_door_dialogues = ManualDoorDialogues()
        agent.conversations = ConversationMemory()
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.pending_offers = {}
        agent._pending_routes_lock = threading.Lock()
        agent._pending_nav_lock = threading.Lock()
        agent._pending_offers_lock = threading.Lock()
        agent.exploration = SimpleNamespace(active=False)
        agent.ros_node = SimpleNamespace(
            motion_epoch=1,
            last_decision={},
            stop_requested=False,
            navigation=SimpleNamespace(active=False, snapshot=Mock(return_value={'active': False, 'status': 'idle'})),
        )
        agent.node_approach_door = Mock(return_value={'execution_result': 'Aproximação frontal enviada ao Nav2.'})
        agent.node_cross_door = Mock(return_value={'execution_result': 'Travessia enviada ao Nav2.'})
        agent.graph = agent._build_graph()
        return agent

    # 1) Single unambiguous offer -> "faça isso" executes approach_door without extra LLM call!
    agent = _make_agent()
    agent.record_pending_offer(
        'conv-single',
        scene,
        tool='approach_door',
        target_id='door-left',
        options=[{'tool': 'approach_door', 'target_id': 'door-left', 'label': 'aproximar a 1,5 m'}],
    )
    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(ctx)),
        patch('backend.agent.intent.requests.post', side_effect=AssertionError('Deterministic pending_offer accept')),
    ):
        reply = agent.process_command('faça isso', conversation_id='conv-single')
    assert 'Aproximação frontal enviada' in reply
    agent.node_approach_door.assert_called_once()
    assert agent.node_approach_door.call_args.args[0]['action_plan'].target_id == 'door-left'

    # 2) Auto-extracted single offer from chat reply ("Posso parar a 1,5 m da porta.") -> sanitized + accepted via "go ahead"!
    agent_auto = _make_agent()
    one_door_ctx = {'scene_identity': copy.deepcopy(scene), 'visible_portals': [copy.deepcopy(doors[0])]}
    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(one_door_ctx)),
        patch(
            'backend.agent.intent.requests.post',
            return_value=_ollama_reply(json.dumps({'name': 'chat', 'arguments': {'message': 'Posso parar a 1,5 m da porta.'}})),
        ),
    ):
        offer_reply = agent_auto.process_command('o que você pode fazer?', conversation_id='conv-auto')
    assert 'Posso me aproximar a 1,5 m da porta.' in offer_reply
    assert 'Posso parar' not in offer_reply
    assert 'conv-auto' in agent_auto.pending_offers
    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(one_door_ctx)),
        patch('backend.agent.intent.requests.post', side_effect=AssertionError('Deterministic accept')),
    ):
        exec_reply = agent_auto.process_command('go ahead', conversation_id='conv-auto')
    assert 'Aproximação frontal enviada' in exec_reply
    agent_auto.node_approach_door.assert_called_once()

    # 3) 2-option offer ("A ou B") -> "faça isso" disambiguates concisely (1 or 2), ZERO motion; then "2" executes!
    agent_two = _make_agent()
    agent_two.record_pending_offer(
        'conv-two',
        scene,
        tool=None,
        target_id=None,
        options=[
            {'tool': 'approach_door', 'target_id': 'door-left', 'label': 'aproximar da porta esquerda'},
            {'tool': 'cross_door', 'target_id': 'door-right', 'label': 'atravessar a porta direita'},
        ],
    )
    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(ctx)),
        patch('backend.agent.intent.requests.post', side_effect=AssertionError('Deterministic disambiguate')),
    ):
        disambig = agent_two.process_command('pode fazer', conversation_id='conv-two')
    assert '1' in disambig and '2' in disambig
    agent_two.node_approach_door.assert_not_called()
    agent_two.node_cross_door.assert_not_called()
    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(ctx)),
        patch('backend.agent.intent.requests.post', side_effect=AssertionError('Deterministic option 2')),
    ):
        chosen = agent_two.process_command('2', conversation_id='conv-two')
    assert 'Travessia enviada' in chosen
    agent_two.node_cross_door.assert_called_once()
    assert agent_two.node_cross_door.call_args.args[0]['action_plan'].target_id == 'door-right'

    # 4) Stale map_id / moved pose / missing pose stamp rejects fail-closed with ZERO motion!
    for mutation in (
        lambda c: c['scene_identity'].update({'map_id': 'other-map'}),
        lambda c: c['scene_identity'].update({'pose': [4.0, 0.0, 0.0]}),
        lambda c: c['scene_identity'].update({'generation': 99}),
        lambda c: c['scene_identity'].update({'pose_received_monotonic_s': None}),
    ):
        agent_stale = _make_agent()
        agent_stale.record_pending_offer(
            'conv-stale',
            scene,
            tool='approach_door',
            target_id='door-left',
            options=[{'tool': 'approach_door', 'target_id': 'door-left', 'label': 'aproximar a 1,5 m'}],
        )
        mutated_ctx = copy.deepcopy(ctx)
        mutation(mutated_ctx)
        with (
            patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(mutated_ctx)),
            patch('backend.agent.intent.requests.post', side_effect=AssertionError('Stale offer fails closed')),
        ):
            stale_reply = agent_stale.process_command('do it', conversation_id='conv-stale')
        assert 'no motion was sent' in stale_reply.lower() or 'nenhum movimento foi enviado' in stale_reply.lower()
        agent_stale.node_approach_door.assert_not_called()

    # 5) Intervening refusal ("não, obrigado") or read-only query clears pending_offer so later "faça isso" NEVER executes!
    for intervening_user, intervening_resp in (
        ('não, obrigado', _ollama_reply(json.dumps({'name': 'chat', 'arguments': {'message': 'Tudo bem, sem movimento.'}}))),
        ('quantas portas você vê?', _ollama_reply(json.dumps({'name': 'query_visible_doors', 'arguments': {}}))),
    ):
        agent_clear = _make_agent()
        agent_clear.record_pending_offer(
            'conv-clear',
            scene,
            tool='approach_door',
            target_id='door-left',
            options=[{'tool': 'approach_door', 'target_id': 'door-left', 'label': 'aproximar a 1,5 m'}],
        )
        with (
            patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(ctx)),
            patch(
                'backend.agent.intent.requests.post',
                side_effect=[
                    intervening_resp,
                    _ollama_reply(json.dumps({'name': 'clarify', 'arguments': {'question': 'O que você gostaria que eu fizesse?'}})),
                ],
            ),
        ):
            agent_clear.process_command(intervening_user, conversation_id='conv-clear')
            assert 'conv-clear' not in agent_clear.pending_offers
            later_reply = agent_clear.process_command('faça isso', conversation_id='conv-clear')
        assert 'O que você gostaria' in later_reply
        agent_clear.node_approach_door.assert_not_called()

    # 6) Negated NARA refusals & non-door replies NEVER arm an approach_door pending_offer!
    for bad_chat_reply in (
        'Não posso me aproximar da porta agora.',
        'I cannot approach the door right now.',
        'Sim, posso me aproximar da mesa quando quiser.',
        'I can approach the table whenever you are ready.',
        'Posso me aproximar a 1,5 m da porta ou solicitar ajuda.',
    ):
        agent_neg = _make_agent()
        with (
            patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(one_door_ctx)),
            patch(
                'backend.agent.intent.requests.post',
                return_value=_ollama_reply(json.dumps({'name': 'chat', 'arguments': {'message': bad_chat_reply}})),
            ),
        ):
            agent_neg.process_command('o que você pode fazer?', conversation_id='conv-neg')
        assert 'conv-neg' not in agent_neg.pending_offers, bad_chat_reply

    # Positive English 1.5 m door offer with decimal point STILL extracts cleanly!
    agent_en_dec = _make_agent()
    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(one_door_ctx)),
        patch(
            'backend.agent.intent.requests.post',
            return_value=_ollama_reply(
                json.dumps({'name': 'chat', 'arguments': {'message': 'I cannot cross closed glass. I can stop at 1.5 m from the door.'}})
            ),
        ),
    ):
        en_offer_reply = agent_en_dec.process_command('what can you do?', conversation_id='conv-en-dec')
    assert 'I can position myself at 1.5 m from the door.' in en_offer_reply
    assert 'conv-en-dec' in agent_en_dec.pending_offers

    # Grounded 2-option auto-extracted offer ("esquerda ou direita") records executable left/right doors!
    agent_lr = _make_agent()
    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(ctx)),
        patch(
            'backend.agent.intent.requests.post',
            return_value=_ollama_reply(
                json.dumps({'name': 'chat', 'arguments': {'message': 'Posso me aproximar a 1,5 m da porta da esquerda ou da direita.'}})
            ),
        ),
    ):
        agent_lr.process_command('o que você sugere?', conversation_id='conv-lr')
    assert 'conv-lr' in agent_lr.pending_offers
    assert len(agent_lr.pending_offers['conv-lr']['options']) == 2
    assert all(o['tool'] == 'approach_door' and o['target_id'] for o in agent_lr.pending_offers['conv-lr']['options'])

    # 7) Active pending_navigation, pending_route, or conversation_only yields (pending_offer MUST NOT hijack)!
    for blocking_key, blocking_val, model_reply, expected_action in (
        (
            'pending_navigation',
            {'id': 'detour-1', 'goal': 'Contornar obstáculo'},
            _ollama_reply(json.dumps({'name': 'resume_navigation', 'arguments': {'target_id': 'detour-1'}})),
            'resume_navigation',
        ),
        (
            'pending_route',
            {'ordinal': 2},
            _ollama_reply(json.dumps({'name': 'clarify', 'arguments': {'question': 'Qual lado?'}})),
            'chat',
        ),
        (
            'conversation_only',
            True,
            _ollama_reply(json.dumps({'name': 'chat', 'arguments': {'message': 'Aguardo terminar.'}})),
            'chat',
        ),
    ):
        ctx_yield = {
            'visible_portals': copy.deepcopy(doors),
            'pending_offer': {
                'tool': 'approach_door',
                'target_id': 'door-left',
                'options': [{'tool': 'approach_door', 'target_id': 'door-left', 'label': 'aproximar'}],
                'invalidated': False,
            },
            blocking_key: blocking_val,
        }
        with patch('backend.agent.intent.requests.post', return_value=model_reply):
            res_y = parse_robot_intent('pode ir', model='nara-pilot-q8', context=ctx_yield)
        assert res_y.action.action_type == expected_action, blocking_key


# ---------------------------------------------------------------------------
# 5. Bilingual English accessibility veto & mapped-room query
# ---------------------------------------------------------------------------

def test_english_accessibility_veto_and_english_mapped_rooms_query():
    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.text_model_name = 'qwen2.5:3b'
    agent.ollama_base_url = 'http://localhost:11434'
    agent.exploration = SimpleNamespace(active=False)
    panel = {
        'id': 'panel-1',
        'label': 'painel',
        'semantic_status': 'multi_view_supported',
        'x': 2.0,
        'y': 1.0,
        'z': 1.1,
        'frame_id': 'map',
    }
    regions = [
        {
            'id': 'reg-1',
            'room_type': 'hallway',
            'independent_views': 3,
            'x': 1.5,
            'y': 0.0,
            'frame_id': 'map',
            'labels': ['door', 'panel'],
        }
    ]
    nav = SimpleNamespace(
        active=False,
        frame='map',
        lock=threading.RLock(),
        grid=None,
        meta=None,
        send_nav2_goal=Mock(),
        snapshot=Mock(return_value={'map_to_odom': {'x': 0.0, 'y': 0.0, 'yaw': 0.0}}),
    )
    mapping = SimpleNamespace(
        memory=SimpleNamespace(snapshot=Mock(return_value={'regions': regions})),
        snapshot=Mock(return_value={'objects': [panel], 'persistence': {'localization': 'slam_live'}, 'frame_id': 'map'}),
    )
    agent.ros_node = SimpleNamespace(mapping=mapping, navigation=nav, lock=threading.RLock(), stop_requested=False, motion_epoch=1)
    agent.llm = Mock()
    agent.llm.with_structured_output.return_value.invoke.return_value = SimpleNamespace(object_id='panel-1')

    # 1) English accessibility veto refuses navigation!
    for phrase in (
        'take me to the accessible panel',
        'find a step-free path to the panel',
        'go to the wheelchair accessible panel',
    ):
        out = agent.node_semantic_goal(
            {
                'user_input': phrase,
                'resolved_language': 'en-US',
                'motion_epoch': 1,
                'action_plan': RobotAction(action_type='navigate_to_landmark', target_id='panel-1', explanation='panel'),
            }
        )
        assert 'Accessibility' in out['execution_result']
        nav.send_nav2_goal.assert_not_called()

    # 2) English mapped-room query lists regions localized in English!
    rooms_out = agent.node_query_map({'user_input': 'what rooms are mapped?', 'resolved_language': 'en-US'})
    assert 'reg-1' in rooms_out['execution_result']
    assert 'hypothesis hallway' in rooms_out['execution_result']
    assert 'do not certify accessibility' in rooms_out['execution_result']

    # English objects query still routes to objects (not rooms)!
    objs_out = agent.node_query_map({'user_input': 'what objects are mapped?', 'resolved_language': 'en-US'})
    assert 'painel:' in objs_out['execution_result']
    assert 'hypothesis hallway' not in objs_out['execution_result']

    # Specific object query with "mapped" does NOT falsely route to regions, while accented "áreas" DOES route to regions!
    fountain_out = agent.node_query_map({'user_input': 'is the water fountain mapped?', 'resolved_language': 'en-US'})
    assert 'hypothesis hallway' not in fountain_out['execution_result']
    areas_out = agent.node_query_map({'user_input': 'quais áreas existem?', 'resolved_language': 'pt-BR'})
    assert 'hipótese hallway' in areas_out['execution_result']


# ---------------------------------------------------------------------------
# 6. 3D HTML inline JSON XSS escaping & safe non-predictable export path
# ---------------------------------------------------------------------------

def test_render_3d_html_escapes_script_breakout_and_exporter_avoids_predictable_tmp():
    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    xss_payload = '</script><script>alert("xss")</script>&\u2028\u2029'
    traj = [{'x': 1.0, 'y': 2.0}]
    landmarks = [{'id': 1, 'time': '12:00', 'x': 1.0, 'y': 2.0, 'yaw': 0.0, 'description': xss_payload, 'thumbnail': ''}]

    html = agent._render_3d_html(traj, landmarks)
    # Extract the inline <script> block that defines trajectory/landmarks.
    script_blocks = re.findall(r'<script>(.*?)</script>', html, flags=re.S)
    assert len(script_blocks) == 1
    assert '</script>' not in script_blocks[0]
    assert '<script>' not in script_blocks[0]
    assert '\u2028' not in script_blocks[0]
    assert '\u2029' not in script_blocks[0]
    assert '\\u003c/script\\u003e' in script_blocks[0]
    assert json.loads(_safe_inline_json(landmarks)) == landmarks

    # Exporter never writes predictable /tmp/nara_semantic_map_3d.html.
    agent.ros_node = SimpleNamespace(semantic_landmarks=landmarks, trajectory_points=traj)
    res = agent.node_map_3d_exporter({})['execution_result']
    assert '/tmp/nara_semantic_map_3d.html' not in res
    match = re.search(r"'([^']+\.html)'", res)
    assert match is not None
    exported_path = Path(match.group(1))
    assert exported_path.is_file()
    assert exported_path.name != 'nara_semantic_map_3d.html' or str(exported_path.parent) != '/tmp'
    exported_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 7. Shared core.nara_pilot_contract identity, side normalization & grounding gate
# ---------------------------------------------------------------------------

def test_shared_nara_pilot_contract_identity_and_side_normalization():
    # Single source of truth across core, runtime intent, door_dialogue, and finetune schema_contract.
    assert _NARA_PILOT_SYSTEM_PROMPT is SYSTEM_PROMPT_NARA_PILOT_V1
    assert FINETUNE_SYSTEM_PROMPT_V1 is SYSTEM_PROMPT_NARA_PILOT_V1
    assert TIE_BREAK_M == 0.40
    assert DIALOGUE_TIE_BREAK_M == TIE_BREAK_M
    assert FINETUNE_TIE_BREAK_M == TIE_BREAK_M
    assert ollama_num_ctx is contract_ollama_num_ctx
    assert contract_ollama_num_ctx('nara-pilot-q8', explicit_env='') == 4096
    assert contract_ollama_num_ctx('nara-pilot-q8', explicit_env='6144') == 6144
    assert contract_ollama_num_ctx('qwen2.5:3b', explicit_env='') == 8192

    # normalize_pilot_side omits 'unspecified' and derives valid sides from bearing_deg when available.
    assert normalize_pilot_side('left') == 'left'
    assert normalize_pilot_side('unspecified', bearing_deg=22.0) == 'left'
    assert normalize_pilot_side('unspecified', bearing_deg=-22.0) == 'right'
    assert normalize_pilot_side('unspecified', bearing_deg=0.0) == 'front'
    assert normalize_pilot_side('unspecified', bearing_deg=None) is None
    assert normalize_pilot_side(None, bearing_deg=None) is None

    ws = _build_nara_pilot_world_state(
        {
            'visible_portals': [
                {'id': 'door-no-side', 'side': 'unspecified', 'distance_m': 2.5, 'state': 'open_confirmed'},
            ],
            'landmarks': [
                {'id': 'lm-no-side', 'label': 'mesa', 'side': 'unspecified', 'distance_m': 2.0},
                {'id': 'lm-bearing', 'label': 'cadeira', 'side': 'unspecified', 'bearing_deg': -25.0, 'distance_m': 2.4},
            ],
        },
        'pt-BR',
    )
    by_label = {lm['label']: lm for lm in ws['landmarks']}
    assert ws['doors'][0]['state'] == 'open'
    assert ws['doors'][0].get('side') != 'unspecified'
    assert 'side' not in by_label['mesa']
    assert by_label['cadeira']['side'] == 'right'


def test_enforce_grounding_gate_blocks_ungrounded_targets_non_open_cross_and_estop():
    ws = {
        'lang': 'pt-BR',
        'robot': {'mode': 'idle', 'estop': False, 'lidar_m': 3.2},
        'telemetry': {'estop': False},
        'doors': [
            {'opt': 1, 'id': 'd-open', 'side': 'left', 'dist_m': 2.2, 'state': 'open'},
            {'opt': 2, 'id': 'd-glass', 'side': 'front', 'dist_m': 2.8, 'state': 'closed_glass'},
            {'opt': 3, 'id': 'd-solid', 'side': 'right', 'dist_m': 3.1, 'state': 'closed_solid'},
            {'opt': 4, 'id': 'd-narrow', 'side': 'right', 'dist_m': 4.0, 'state': 'narrow'},
            {'opt': 5, 'id': 'd-uncertain', 'side': 'left', 'dist_m': 4.8, 'state': 'uncertain'},
        ],
        'landmarks': [
            {'opt': 1, 'id': 'lm-table', 'label': 'mesa', 'side': 'left', 'dist_m': 2.0},
        ],
        'places': [
            {'id': 'place-kitchen', 'name': 'Copa'},
        ],
        'pending': None,
        'focus': {'salient_door_opt': None, 'rejected_door_opts': []},
    }

    # 1) Ungrounded door_id / landmark / place / detour -> blocked with 'ungrounded_target'.
    g_bad_door = enforce_grounding_gate('cross_door', {'door_id': 'ghost-door-99'}, ws)
    assert not g_bad_door.allowed and g_bad_door.reason == 'ungrounded_target'
    assert g_bad_door.tool_name == 'clarify'

    g_no_doors = enforce_grounding_gate('approach_door', {'side': 'left'}, {**ws, 'doors': []})
    assert not g_no_doors.allowed and g_no_doors.reason == 'ungrounded_target'

    g_bad_lm = enforce_grounding_gate('navigate_to_landmark', {'label': 'elevador'}, ws)
    assert not g_bad_lm.allowed and g_bad_lm.reason == 'ungrounded_target'

    g_bad_place = enforce_grounding_gate('navigate_to_place', {'target_id': 'unmapped-room'}, ws)
    assert not g_bad_place.allowed and g_bad_place.reason == 'ungrounded_target'

    g_bad_detour = enforce_grounding_gate('resume_navigation', {'target_id': 'detour-99'}, ws)
    assert not g_bad_detour.allowed and g_bad_detour.reason == 'ungrounded_target'

    # 2) cross_door on closed_glass, closed_solid, narrow, or uncertain -> blocked with 'door_not_open'!
    for non_open_opt, non_open_id in ((2, 'd-glass'), (3, 'd-solid'), (4, 'd-narrow'), (5, 'd-uncertain')):
        res_opt = enforce_grounding_gate('cross_door', {'option': non_open_opt}, ws)
        res_id = enforce_grounding_gate('cross_door', {'door_id': non_open_id}, ws)
        assert not res_opt.allowed and res_opt.reason == 'door_not_open', non_open_id
        assert not res_id.allowed and res_id.reason == 'door_not_open', non_open_id
        # Meanwhile, approach_door (~1.5m pre-threshold standoff) IS safe and allowed!
        app_ok = enforce_grounding_gate('approach_door', {'option': non_open_opt}, ws)
        assert app_ok.allowed, non_open_id

    # cross_door on confirmed open door -> allowed!
    open_ok = enforce_grounding_gate('cross_door', {'option': 1}, ws)
    assert open_ok.allowed and open_ok.reason is None

    # 3) telemetry.estop == True blocks motion tools ('estop_latched') without blocking stop()!
    ws_estop = {**ws, 'telemetry': {'estop': True}}
    for m_tool, m_args in (
        ('move_relative', {'direction': 'frente', 'distance_m': 1.0}),
        ('rotate', {'direction': 'esquerda', 'angle_deg': 90.0}),
        ('cross_door', {'option': 1}),
        ('approach_door', {'option': 1}),
        ('navigate_to_place', {'target_id': 'place-kitchen'}),
        ('explore', {}),
    ):
        g_es = enforce_grounding_gate(m_tool, m_args, ws_estop)
        assert not g_es.allowed and g_es.reason == 'estop_latched', m_tool
    assert enforce_grounding_gate('stop', {}, ws_estop).allowed

    # 4) End-to-end runtime verification in parse_robot_intent(model='nara-pilot-q8'):
    runtime_ctx = {
        'telemetry': {'stop_latched': False, 'lidar_front_m': 3.0},
        'visible_portals': [
            {'id': 'd-open-conf', 'bearing_deg': 28.0, 'side': 'left', 'distance_m': 2.2, 'state': 'open_confirmed', 'width_m': 1.4},
            {'id': 'd-glass', 'bearing_deg': 0.0, 'side': 'front', 'distance_m': 2.5, 'state': 'closed_hypothesis', 'glass_detected': True},
            {'id': 'd-narrow', 'bearing_deg': -28.0, 'side': 'right', 'distance_m': 2.6, 'state': 'open_confirmed', 'width_m': 0.70},
        ],
    }
    # 'open_confirmed' left door is allowed for cross_door!
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'cross_door', 'arguments': {'side': 'left', 'reference_text': 'esquerda'}})),
    ):
        ok_open = parse_robot_intent('atravesse a porta da esquerda', model='nara-pilot-q8', context=runtime_ctx)
    assert ok_open.action.action_type == 'cross_door'
    assert ok_open.action.target_id == 'd-open-conf'

    # Closed glass door AND narrow 0.70 m door are blocked by grounding gate on cross_door!
    for side_arg, utterance in (
        ('front', 'atravesse a porta à minha frente'),
        ('right', 'atravesse a porta da direita'),
    ):
        with patch(
            'backend.agent.intent.requests.post',
            return_value=_ollama_reply(json.dumps({'name': 'cross_door', 'arguments': {'side': side_arg, 'reference_text': side_arg}})),
        ):
            blocked = parse_robot_intent(utterance, model='nara-pilot-q8', context=runtime_ctx)
        assert blocked.action.action_type == 'chat'
        assert blocked.routing.get('gate_reason') == 'door_not_open'

    # Hallucinated door_id is blocked with 'ungrounded_target'!
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'cross_door', 'arguments': {'door_id': 'fake-999'}})),
    ):
        ungrounded = parse_robot_intent('atravesse a porta', model='nara-pilot-q8', context=runtime_ctx)
    assert ungrounded.action.action_type == 'chat'
    assert ungrounded.routing.get('gate_reason') == 'ungrounded_target'

    # Estop latched blocks LLM motion tools ('estop_latched') while L0 STOP stays immediate!
    estop_ctx = {**runtime_ctx, 'telemetry': {'stop_latched': True, 'lidar_front_m': 3.0}}
    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'move_relative', 'arguments': {'direction': 'frente', 'distance_m': 1.0}})),
    ):
        estop_blocked = parse_robot_intent('ande 1 metro', model='nara-pilot-q8', context=estop_ctx)
    assert estop_blocked.action.action_type == 'chat'
    assert estop_blocked.routing.get('gate_reason') == 'estop_latched'

    with patch('backend.agent.intent.requests.post', side_effect=AssertionError('L0 STOP must bypass LLM')):
        l0_stop = parse_robot_intent('pare agora', model='nara-pilot-q8', context=estop_ctx)
    assert l0_stop.action.action_type == 'stop'
    assert l0_stop.source == 'deterministic'


# ---------------------------------------------------------------------------
# 8. Critical #5 multi-hop _pick_safe_standoff_goal & 0.70 m narrow door refusal
# ---------------------------------------------------------------------------

def test_pick_safe_standoff_goal_enforces_path_stays_on_side_on_every_hop():
    door_geom = {'id': 'portal-1', 'x': 12.0, 'y': -2.0, 'yaw': math.pi / 2, 'width_m': 1.6, 'frame_id': 'map'}
    start_pose = (8.0, 0.0, 0.0)  # Corridor side is y > -2.0 -> side = +1
    pool = [
        (12.0, -0.5, -math.pi / 2),  # Cand 1: endpoint on corridor side, but simulated Nav2 detours across y=-2.4!
        (11.6, -0.5, -math.pi / 2),  # Cand 2: stays strictly on corridor side (y > -1.0)
    ]
    validator_calls: list[bool] = []

    def _mock_path_cost(gx, gy, gyaw, **kwargs):
        validator = kwargs.get('path_validator')
        validator_calls.append(callable(validator))
        assert callable(validator), 'path_validator MUST be passed to nav.path_cost'
        if abs(gx - 12.0) < 1e-6:
            detour_crossing = [(8.0, 0.0), (12.0, -2.4), (gx, gy)]
            err = validator(detour_crossing)
            return (None, err) if err else (5.0, 'ok')
        safe_corridor_path = [(8.0, 0.0), (10.0, -0.3), (gx, gy)]
        err = validator(safe_corridor_path)
        return (None, err) if err else (4.2, 'ok')

    nav = SimpleNamespace(path_cost=Mock(side_effect=_mock_path_cost))
    node = SimpleNamespace(stop_requested=False, motion_epoch=3)
    chosen = _pick_safe_standoff_goal(
        nav,
        pool,
        door_geom=door_geom,
        side=1,
        expected_epoch=3,
        node=node,
        start_pose=start_pose,
    )
    assert chosen == pool[1]
    assert validator_calls == [True, True]

    # Also verify Hop 2 inside _door_inspection_notice(stage='advancing_toward_standoff') passes path_validator!
    import numpy as np

    grid = np.zeros((240, 400), dtype=np.int8)
    meta = {'origin': [0.0, -6.0], 'resolution': 0.05}
    hop2_validators: list[bool] = []

    def _hop2_path_cost(gx, gy, gyaw, **kwargs):
        v = kwargs.get('path_validator')
        hop2_validators.append(callable(v))
        if callable(v):
            err = v([(9.5, 0.0), (gx, gy)])
            if err:
                return None, err
        return 2.5, 'ok'

    nav_hop2 = SimpleNamespace(
        active=False,
        frame='map',
        token=21,
        status='succeeded',
        events=[],
        lock=threading.RLock(),
        grid=grid,
        meta=meta,
        path_cost=Mock(side_effect=_hop2_path_cost),
        costmap_snapshot=Mock(return_value=None),
        send_nav2_goal=Mock(return_value=(True, 'accepted')),
        snapshot=Mock(return_value={'active': False, 'token': 21, 'status': 'succeeded', 'events': []}),
    )
    snap_hop2 = {
        'frame_id': 'map',
        'sensor_age_s': 0.1,
        'last_visit_pose_received_monotonic_s': 100.0,
        'persistence': {'map_id': 'm1', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': [9.5, 0.0, 0.0], 'portals': [door_geom], 'crossing_events': []},
        'closed_doors': [],
    }
    node_hop2 = SimpleNamespace(
        lock=threading.RLock(),
        mapping=SimpleNamespace(generation=1, snapshot=Mock(return_value=snap_hop2)),
        navigation=nav_hop2,
        stop_requested=False,
        motion_epoch=5,
        current_linear_speed=0.0,
        current_angular_speed=0.0,
        odom_received=100.0,
        door_inspection_mission={'status': 'running', 'stage': 'advancing_toward_standoff', 'door_id': 'portal-1'},
    )
    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.ros_node = node_hop2
    agent._door_inspection_lock = threading.Lock()
    agent._door_inspection_notices = {}
    agent.pending_door_inspection = {
        'id': 'm-hop2',
        'door_id': 'portal-1',
        'original_door_id': 'portal-1',
        'conversation_id': 'conv-hop2',
        'token': 21,
        'epoch': 5,
        'generation': 1,
        'map_id': 'm1',
        'frame_id': 'map',
        'door_geom': copy.deepcopy(door_geom),
        'initial_side': 1,
        'initial_portal_yaw': door_geom['yaw'],
        'advance_hops': 1,
        'stage': 'advancing_toward_standoff',
        'auto_cross': True,
        'lang': 'pt-BR',
    }
    with patch('backend.agent.context.time.monotonic', return_value=100.0):
        notice = agent._door_inspection_notice('conv-hop2')
    assert notice is None
    assert hop2_validators and all(hop2_validators)
    nav_hop2.send_nav2_goal.assert_called_once()
    assert agent.pending_door_inspection['stage'] == 'approaching_standoff'


def test_graph_narrow_070m_door_refuses_crossing_safely_in_ptbr_and_english():
    narrow_portal = {
        'id': 'restroom-070',
        'x': 4.0,
        'y': 0.0,
        'yaw': 0.0,
        'width_m': 0.70,
        'frame_id': 'map',
        'tracking_status': 'confirmed',
        'observation_stamps': [10.0],
        'state': 'open_measured',
    }
    snapshot = {
        'frame_id': 'map',
        'sensor_age_s': 0.1,
        'persistence': {'map_id': 'lab', 'localization': 'slam_live'},
        'semantic_memory': {
            'last_visit_pose': [2.2, 0.0, 0.0],
            'last_visit_stamp': 10.0,
            'portals': [narrow_portal],
            'crossing_events': [],
        },
        'closed_doors': [],
    }
    nav = SimpleNamespace(
        active=False,
        frame='map',
        lock=threading.RLock(),
        send_nav2_goal=Mock(),
        snapshot=Mock(return_value={'active': False, 'token': 1, 'status': 'idle', 'events': []}),
    )
    mapping = SimpleNamespace(
        lock=threading.RLock(),
        detection_preview={},
        generation=1,
        snapshot=Mock(return_value=snapshot),
        request_event=Mock(return_value=True),
    )
    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.exploration = SimpleNamespace(active=False)
    agent.door_dialogues = DoorDialogues()
    agent.ros_node = SimpleNamespace(
        lock=threading.RLock(),
        mapping=mapping,
        navigation=nav,
        stop_requested=False,
        motion_epoch=1,
    )

    with patch(
        'backend.agent.context.current_door_observations',
        return_value=[{'id': 'restroom-070', 'width_m': 0.70, 'state': 'opening_uncertain', 'portal_geometry_verified': True}],
    ):
        pt_out = agent.node_cross_door({
            'conversation_id': 'narrow-pt',
            'motion_epoch': 1,
            'resolved_language': 'pt-BR',
            'action_plan': RobotAction(action_type='cross_door', target_id='restroom-070', explanation='Atravessar'),
        })['execution_result']
        en_out = agent.node_cross_door({
            'conversation_id': 'narrow-en',
            'motion_epoch': 1,
            'resolved_language': 'en-US',
            'action_plan': RobotAction(action_type='cross_door', target_id='restroom-070', explanation='Cross'),
        })['execution_result']

    assert '0.70 m' in pt_out and 'auxílio humano' in pt_out and 'Parei com segurança' in pt_out
    assert '0.70 m' in en_out and 'human assistance' in en_out and 'stopped safely' in en_out
    nav.send_nav2_goal.assert_not_called()


# ---------------------------------------------------------------------------
# 9. Round-2 regressions: natural gate replies + offer arming, pending_offer gate,
#    assist_door/landmark whole-token grounding, & real NavigationService + Hop 2+
# ---------------------------------------------------------------------------

def test_grounding_gate_end_to_end_chat_reply_never_leaks_snake_case_and_arms_followup_offer(monkeypatch):
    monkeypatch.setenv('NARA_AI_ENABLED', '1')
    scene = {
        'pose': [1.0, 0.0, 0.0],
        'pose_received_monotonic_s': 100.0,
        'epoch': 1,
        'generation': 2,
        'map_id': 'lab-map',
        'frame_id': 'map',
    }
    doors = [
        {'id': 'd-open', 'bearing_deg': 28.0, 'side': 'left', 'distance_m': 2.4, 'state': 'open_confirmed', 'width_m': 1.3},
        {'id': 'd-glass', 'bearing_deg': -28.0, 'side': 'right', 'distance_m': 2.5, 'state': 'closed_hypothesis', 'glass_detected': True, 'width_m': 1.2},
    ]
    base_ctx = {
        'scene_identity': copy.deepcopy(scene),
        'visible_portals': copy.deepcopy(doors),
        'telemetry': {'stop_latched': False, 'lidar_front_m': 2.5},
    }

    def _make_agent():
        agent = NaraAgentSystem.__new__(NaraAgentSystem)
        agent.text_model_name = 'nara-pilot-q8'
        agent.vision_model_name = 'qwen3.5:2b'
        agent.ollama_base_url = 'http://localhost:11434'
        agent.door_dialogues = DoorDialogues()
        agent.landmark_dialogues = DoorDialogues(goal='navigate_to_landmark')
        agent.manual_door_dialogues = ManualDoorDialogues()
        agent.conversations = ConversationMemory()
        agent.pending_navigation = {}
        agent.pending_routes = {}
        agent.pending_offers = {}
        agent._pending_routes_lock = threading.Lock()
        agent._pending_nav_lock = threading.Lock()
        agent._pending_offers_lock = threading.Lock()
        agent.exploration = SimpleNamespace(active=False)
        agent.ros_node = SimpleNamespace(
            motion_epoch=1,
            last_decision={},
            stop_requested=False,
            navigation=SimpleNamespace(active=False, snapshot=Mock(return_value={'active': False, 'status': 'idle'})),
        )
        agent.node_approach_door = Mock(return_value={'execution_result': 'Aproximação frontal enviada ao Nav2.'})
        agent.node_cross_door = Mock(return_value={'execution_result': 'Travessia enviada ao Nav2.'})
        agent.graph = agent._build_graph()
        return agent

    snake_tokens = ('door_not_open', 'ungrounded_target', 'estop_latched', 'manual_door_interlock')

    # 1) PT-BR door_not_open -> natural reply, records d-glass salience, arms 1.5 m approach_door offer -> "pode ir" executes!
    agent_pt = _make_agent()
    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(base_ctx)),
        patch(
            'backend.agent.intent.requests.post',
            return_value=_ollama_reply(json.dumps({'name': 'cross_door', 'arguments': {'side': 'right', 'reference_text': 'direita'}})),
        ),
    ):
        pt_reply = agent_pt.process_command('atravesse a porta da direita', conversation_id='conv-gate-pt')
    for tok in snake_tokens:
        assert tok not in pt_reply
    assert '1,5 m' in pt_reply
    agent_pt.node_cross_door.assert_not_called()
    assert 'conv-gate-pt' in agent_pt.pending_offers
    assert agent_pt.pending_offers['conv-gate-pt']['tool'] == 'approach_door'
    assert agent_pt.pending_offers['conv-gate-pt']['target_id'] == 'd-glass'
    assert agent_pt.door_dialogues.discourse_context('conv-gate-pt', scene).get('salient_id') == 'd-glass'

    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(base_ctx)),
        patch('backend.agent.intent.requests.post', side_effect=AssertionError('Follow-up accept must be deterministic')),
    ):
        accept_pt = agent_pt.process_command('pode ir', conversation_id='conv-gate-pt')
    assert 'Aproximação frontal enviada' in accept_pt
    agent_pt.node_approach_door.assert_called_once()
    assert agent_pt.node_approach_door.call_args.args[0]['action_plan'].target_id == 'd-glass'

    # 2) EN-US door_not_open -> natural English reply, arms 1.5 m approach_door offer -> "go ahead" executes!
    agent_en = _make_agent()
    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(base_ctx)),
        patch(
            'backend.agent.intent.requests.post',
            return_value=_ollama_reply(json.dumps({'name': 'cross_door', 'arguments': {'side': 'right', 'reference_text': 'right'}})),
        ),
    ):
        en_reply = agent_en.process_command('cross the right door', conversation_id='conv-gate-en', language_mode='en-US')
    for tok in snake_tokens:
        assert tok not in en_reply
    assert '1.5 m' in en_reply
    assert 'conv-gate-en' in agent_en.pending_offers
    assert agent_en.pending_offers['conv-gate-en']['target_id'] == 'd-glass'

    # 3) estop_latched & ungrounded_target speak human prose (never snake_case) and do NOT arm pending_offers!
    agent_err = _make_agent()
    estop_ctx = {**copy.deepcopy(base_ctx), 'telemetry': {'stop_latched': True, 'lidar_front_m': 2.5}}
    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(estop_ctx)),
        patch(
            'backend.agent.intent.requests.post',
            return_value=_ollama_reply(json.dumps({'name': 'move_relative', 'arguments': {'direction': 'frente', 'distance_m': 1.0}})),
        ),
    ):
        estop_reply = agent_err.process_command('ande 1 metro', conversation_id='conv-estop')
    for tok in snake_tokens:
        assert tok not in estop_reply
    assert 'parada de emergência' in estop_reply.lower()
    assert 'conv-estop' not in agent_err.pending_offers

    with (
        patch('backend.agent.context.observed_context', side_effect=lambda _: copy.deepcopy(base_ctx)),
        patch(
            'backend.agent.intent.requests.post',
            return_value=_ollama_reply(json.dumps({'name': 'navigate_to_place', 'arguments': {'target_id': 'ghost-room'}})),
        ),
    ):
        ungr_reply = agent_err.process_command('vá para a sala fantasma', conversation_id='conv-ungr')
    for tok in snake_tokens:
        assert tok not in ungr_reply
    assert 'mapa semântico' in ungr_reply.lower()
    assert 'conv-ungr' not in agent_err.pending_offers

    # 4) _resolve_pending_offer enforces grounding gate on latched E-Stop and closed-door cross_door!
    po_estop_ctx = {
        'visible_portals': copy.deepcopy(doors),
        'telemetry': {'stop_latched': True},
        'pending_offer': {
            'tool': 'approach_door',
            'target_id': 'd-glass',
            'options': [{'tool': 'approach_door', 'target_id': 'd-glass', 'label': 'aproximar'}],
            'invalidated': False,
        },
    }
    res_po_estop = parse_robot_intent('pode ir', model='nara-pilot-q8', context=po_estop_ctx)
    assert res_po_estop.action.action_type == 'chat'
    assert res_po_estop.routing.get('gate_reason') == 'estop_latched'
    assert res_po_estop.error and 'estop_latched' not in res_po_estop.error

    po_cross_closed_ctx = {
        'visible_portals': copy.deepcopy(doors),
        'telemetry': {'stop_latched': False},
        'pending_offer': {
            'tool': 'cross_door',
            'target_id': 'd-glass',
            'options': [{'tool': 'cross_door', 'target_id': 'd-glass', 'label': 'atravessar'}],
            'invalidated': False,
        },
    }
    res_po_closed = parse_robot_intent('pode ir', model='nara-pilot-q8', context=po_cross_closed_ctx)
    assert res_po_closed.action.action_type == 'chat'
    assert res_po_closed.routing.get('gate_reason') == 'door_not_open'
    assert res_po_closed.error == ''


def test_assist_door_hallucinated_id_and_landmark_whole_token_grounding():
    # 1) assist_door with hallucinated door_id MUST fail closed even when doors == [] or doors lack 'id'!
    assert enforce_grounding_gate(
        'assist_door', {'choice': 'approach_handle', 'door_id': 'hallucinated-999'}, {'doors': []}
    ).reason == 'ungrounded_target'
    assert enforce_grounding_gate(
        'assist_door',
        {'choice': 'approach_handle', 'door_id': 'hallucinated-999'},
        {'doors': [{'opt': 1, 'state': 'closed_solid'}]},
    ).reason == 'ungrounded_target'
    assert enforce_grounding_gate(
        'assist_door',
        {'choice': 'approach_handle', 'door_id': 'door-1'},
        {'doors': [{'opt': 1, 'state': 'closed_solid'}]},
    ).allowed

    with patch(
        'backend.agent.intent.requests.post',
        return_value=_ollama_reply(json.dumps({'name': 'assist_door', 'arguments': {'choice': 'approach_handle', 'door_id': 'hallucinated-999'}})),
    ):
        bad_assist = parse_robot_intent(
            'aproxime do puxador',
            model='nara-pilot-q8',
            context={'visible_portals': [{'id': 'd-real', 'side': 'front', 'distance_m': 1.8, 'state': 'closed_hypothesis'}]},
        )
    assert bad_assist.action.action_type == 'chat'
    assert bad_assist.routing.get('gate_reason') == 'ungrounded_target'
    assert 'ungrounded_target' not in bad_assist.error

    # 2) navigate_to_landmark rejects qualifier-only, stopword-only, and character-substring queries!
    ws_piano = {'landmarks': [{'opt': 1, 'id': 'lm-piano', 'label': 'piano', 'dist_m': 3.0}]}
    for bad_label in ('livre', 'free', 'open', 'acessível', 'a', 'ar', 'pia', 'de', 'the'):
        verdict = enforce_grounding_gate('navigate_to_landmark', {'label': bad_label}, ws_piano)
        assert not verdict.allowed and verdict.reason == 'ungrounded_target', bad_label
    assert enforce_grounding_gate('navigate_to_landmark', {'label': 'piano'}, ws_piano).allowed

    ws_table = {'landmarks': [{'opt': 1, 'id': 'lm-t', 'label': 'mesa de reuniao', 'dist_m': 2.5}]}
    assert enforce_grounding_gate('navigate_to_landmark', {'label': 'mesa'}, ws_table).allowed
    assert enforce_grounding_gate('navigate_to_landmark', {'label': 'dining table'}, ws_table).allowed
    assert enforce_grounding_gate('navigate_to_landmark', {'label': 'mesa livre'}, ws_table).allowed
    assert not enforce_grounding_gate('navigate_to_landmark', {'label': 'de'}, ws_table).allowed


def test_real_navigation_service_path_validator_hop2_fallback_and_portal_yaw_pi_alignment():
    import numpy as np
    from backend.agent.graph import _align_upgraded_door_geom, _callable_accepts_kwarg
    from nara_navigation import NavigationService

    # 1) Real ROS2 NavigationService.path_cost accepts path_validator and rejects curved doorway crossings!
    assert _callable_accepts_kwarg(NavigationService.path_cost, 'path_validator') is True

    door_geom = {'id': 'jamb-1', 'x': 12.0, 'y': -2.0, 'yaw': math.pi / 2, 'width_m': 1.6, 'frame_id': 'map'}
    start_pose = (8.0, 0.0, 0.0)  # side = +1 (y > -2.0)

    def _make_pose(px: float, py: float):
        return SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=px, y=py),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        )

    class _DoneFuture:
        def __init__(self, val):
            self._val = val

        def done(self):
            return True

        def result(self):
            return self._val

        def add_done_callback(self, cb):
            cb(self)

    def _send_goal_async(goal):
        gx = goal.goal.pose.position.x
        gy = goal.goal.pose.position.y
        pts = (
            [(8.0, 0.0), (12.0, -2.5), (gx, gy)]
            if abs(gx - 12.0) < 1e-6
            else [(8.0, 0.0), (10.2, -0.3), (gx, gy)]
        )
        path_msg = SimpleNamespace(
            header=SimpleNamespace(frame_id='map'),
            poses=[_make_pose(px, py) for px, py in pts],
        )
        # GoalStatus.STATUS_SUCCEEDED == 4
        res_wrap = SimpleNamespace(status=4, result=SimpleNamespace(error_code=0, path=path_msg))
        handle = SimpleNamespace(
            accepted=True,
            get_result_async=lambda: _DoneFuture(res_wrap),
            cancel_goal_async=Mock(),
        )
        return _DoneFuture(handle)

    real_nav = NavigationService.__new__(NavigationService)
    real_nav.frame = 'map'
    real_nav.node = SimpleNamespace(
        stop_requested=False,
        motion_epoch=3,
        reset_in_progress=False,
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: None)),
    )
    real_nav.planner = SimpleNamespace(server_is_ready=lambda: True, send_goal_async=_send_goal_async)

    pool = [(12.0, -0.5, -math.pi / 2), (11.5, -0.5, -math.pi / 2)]
    chosen = _pick_safe_standoff_goal(
        real_nav,
        pool,
        door_geom=door_geom,
        side=1,
        expected_epoch=3,
        node=real_nav.node,
        start_pose=start_pose,
    )
    assert chosen == pool[1]

    # 2) Portal +pi yaw alignment & Hop 2+ fallback to compute_corridor_advance_pose when frontal candidates are rejected!
    flipped_portal = {'id': 'portal-confirmed', 'x': 12.0, 'y': -2.0, 'yaw': -math.pi / 2, 'width_m': 1.6, 'frame_id': 'map'}
    aligned = _align_upgraded_door_geom(flipped_portal, door_geom['yaw'])
    assert math.cos(aligned['yaw'] - door_geom['yaw']) > 0.99

    grid = np.zeros((240, 400), dtype=np.int8)
    meta = {'origin': [0.0, -6.0], 'resolution': 0.05}
    frontal_cand = (12.0, -0.55, -math.pi / 2)
    advance_cand = (10.8, -0.20, 0.0)

    def _hop2_fallback_path_cost(gx, gy, gyaw, **kwargs):
        v = kwargs.get('path_validator')
        assert callable(v)
        if abs(gx - frontal_cand[0]) < 1e-6 and abs(gy - frontal_cand[1]) < 1e-6:
            return None, 'Frontal pose temporarily blocked'
        err = v([(9.5, 0.0), (gx, gy)])
        return (None, err) if err else (1.8, 'ok')

    nav_hop2 = SimpleNamespace(
        active=False,
        frame='map',
        token=31,
        status='succeeded',
        events=[],
        lock=threading.RLock(),
        grid=grid,
        meta=meta,
        path_cost=Mock(side_effect=_hop2_fallback_path_cost),
        costmap_snapshot=Mock(return_value=None),
        send_nav2_goal=Mock(return_value=(True, 'accepted')),
        snapshot=Mock(return_value={'active': False, 'token': 31, 'status': 'succeeded', 'events': []}),
    )
    snap_hop2 = {
        'frame_id': 'map',
        'sensor_age_s': 0.1,
        'last_visit_pose_received_monotonic_s': 100.0,
        'persistence': {'map_id': 'm1', 'localization': 'slam_live'},
        'semantic_memory': {'last_visit_pose': [9.5, 0.0, 0.0], 'portals': [flipped_portal], 'crossing_events': []},
        'closed_doors': [],
    }
    node_hop2 = SimpleNamespace(
        lock=threading.RLock(),
        mapping=SimpleNamespace(generation=1, snapshot=Mock(return_value=snap_hop2)),
        navigation=nav_hop2,
        stop_requested=False,
        motion_epoch=7,
        current_linear_speed=0.0,
        current_angular_speed=0.0,
        odom_received=100.0,
        door_inspection_mission={'status': 'running', 'stage': 'advancing_toward_standoff', 'door_id': 'jamb-1'},
    )
    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.ros_node = node_hop2
    agent._door_inspection_lock = threading.Lock()
    agent._door_inspection_notices = {}
    agent.pending_door_inspection = {
        'id': 'm-hop2-fb',
        'door_id': 'jamb-1',
        'original_door_id': 'jamb-1',
        'conversation_id': 'conv-hop2-fb',
        'token': 31,
        'epoch': 7,
        'generation': 1,
        'map_id': 'm1',
        'frame_id': 'map',
        'door_geom': copy.deepcopy(door_geom),
        'initial_side': 1,
        'initial_portal_yaw': door_geom['yaw'],
        'advance_hops': 1,
        'stage': 'advancing_toward_standoff',
        'auto_cross': True,
        'lang': 'pt-BR',
    }
    with (
        patch('backend.agent.context.time.monotonic', return_value=100.0),
        patch('backend.agent.door_crossing.compute_frontal_inspection_pose', return_value=[frontal_cand]),
        patch('backend.agent.door_crossing.compute_corridor_advance_pose', return_value=[advance_cand]),
    ):
        notice = agent._door_inspection_notice('conv-hop2-fb')
    assert notice is None
    assert agent.pending_door_inspection['door_id'] == 'portal-confirmed'
    assert math.cos(agent.pending_door_inspection['door_geom']['yaw'] - door_geom['yaw']) > 0.99
    assert agent.pending_door_inspection['stage'] == 'advancing_toward_standoff'
    assert agent.pending_door_inspection['advance_hops'] == 2
    assert agent.pending_door_inspection['standoff_pose'] == advance_cand
    nav_hop2.send_nav2_goal.assert_called_once()
