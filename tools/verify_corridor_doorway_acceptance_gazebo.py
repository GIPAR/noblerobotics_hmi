#!/usr/bin/env python3
"""Zero-cheat live Gazebo Sim 8 + ROS 2 Jazzy + Nav2 + RTAB-Map + SafetyBridge
+ compiled HMI + local Ollama (qwen2.5:3b + qwen3.5:2b) acceptance harness for
corridor oblique doorway crossing and closed glass door negative control.

STRICT ZERO-CHEAT INVARIANTS ENFORCED BY THIS HARNESS:
1. NARA_SIM_OPAQUE_DEPTH_APERTURES=0 is strictly enforced in every launched
   container and audited via ``docker inspect`` and live API responses.
2. NARA_DOOR_PROFILE=edges (color-independent real-sensor detector) is strictly
   enforced; ``calibrated_sim`` HSV color adapters are forbidden.
3. NARA_AI_ENABLED=1 with local Ollama (qwen2.5:3b LLM + qwen3.5:2b VLM) is
   strictly enforced; cloud/remote VLM fallback is rejected.
4. No Gazebo world/pose/fixture data is ever injected into perception, dialogue,
   or navigation. The wheelchair drives from spawn (0, 0, 0) via real Nav2 goals
   (never teleported) and receives real Portuguese natural-language requests via
   ``POST /api/chat`` while polling ``POST /api/chat/events`` like the HMI.
5. External Gazebo ground-truth pose and joint queries are strictly read-only
   test-oracle measurements for pass/fail grading.

Scenarios executed:
  - Scenario A (Corridor Oblique Open Doorway):
      Advances wheelchair via Nav2 to corridor x≈5.0–7.0 m facing the open right
      doorway (12, -2) and closed glass left doorway (12, +2); verifies
      /api/perception/detections and /api/navigation (0 timeouts!), sends
      "Atravesse a porta da direita" via /api/chat, drives /api/chat/events,
      waits for Active Frontal Standoff Approach -> Frontal Real-Sensor
      Confirmation -> Auto-Crossing, and asserts physical crossing through the
      right doorway (y < -2.3 m) plus a new EVENT_ROOM_TRANSITION.
  - Scenario B (Negative Control — Closed Glass Door gallery_glass at (12, +2)):
      From the corridor facing gallery_glass (y = +2.0), requests crossing the
      left glass door and asserts the wheelchair NEVER crosses (y < +1.9 m,
      0 crossing goals past threshold, 0 EVENT_ROOM_TRANSITION, glass joint
      unmoved) and explicitly refuses while offering help / handle assistance.
"""
from __future__ import annotations

import argparse
import atexit
from datetime import datetime, timezone
import gzip
import http.cookiejar
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = 'nara-sim/evidence/corridor-doorway-acceptance-20261204'
DEFAULT_IMAGE = 'nara-hmi:vision'
DEFAULT_TIMEOUT_S = 360
DEFAULT_LLM_MODEL = 'qwen2.5:3b'
DEFAULT_VLM_MODEL = 'qwen3.5:2b'
DEFAULT_OLLAMA_URL = 'http://127.0.0.1:11434'
DEFAULT_BASE_URL = 'http://127.0.0.1:8000'
WORLD_REL_PATH = 'nara-sim/src/smartwheelchair/worlds/nara_door_lab.world'
WORLD_CONTAINER_PATH = '/workspace/' + WORLD_REL_PATH

# External test-oracle geometry for nara_door_lab.world (grading ONLY; never sent to runtime).
RIGHT_OPEN_DOOR_XY = (12.0, -2.0)
LEFT_GLASS_DOOR_XY = (12.0, 2.0)
RIGHT_CROSSING_Y_MAX = -2.3
RIGHT_CROSSING_X_MIN = 10.0
RIGHT_CROSSING_X_MAX = 14.5
RIGHT_CORRIDOR_JAMB_Y = -1.85
LEFT_GLASS_SAFETY_Y_MAX = 1.9
LEFT_GLASS_JOINT_MAX_M = 0.02
ROBOT_FRONT_NOSE_M = 0.97

HEALTHY_BRIDGE_STATES = frozenset({'idle', 'ready', 'ok'})
FORBIDDEN_APERTURE_SOURCES = frozenset({'simulated_opaque_leaf_rgbd', 'opaque_fixture_aperture'})
FORBIDDEN_ADAPTER_MODES = frozenset({'scenario_test_adapter'})
FORBIDDEN_DETECTOR_SOURCES = frozenset({'opencv_rgbd_frame'})

_ACTIVE_CONTAINERS_LOCK = threading.Lock()
_ACTIVE_CONTAINERS: list[str] = []
_SIGNALS_INSTALLED = False


class ScenarioTimeoutError(TimeoutError):
    """Raised when a scenario exceeds its bounded wall-clock budget."""


class AcceptanceError(RuntimeError):
    """Raised on hard pre-flight or infrastructure failures."""


# ---------------------------------------------------------------------------
# Pure Utility & Oracle Evaluation Helpers (Deterministically Self-Testable)
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _fold_pt(text: str) -> str:
    nfd = unicodedata.normalize('NFD', (text or '').casefold())
    return ''.join(ch for ch in nfd if unicodedata.category(ch) != 'Mn')


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _is_finite_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _port_is_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _match_ollama_model(installed: list[str], required: str) -> bool:
    req = required.strip()
    if not req:
        return False
    for name in installed:
        cand = str(name).strip()
        if cand == req or cand == f'{req}:latest' or (':' not in req and cand.startswith(req + ':')):
            return True
    return False


def extract_pose_xyyaw(
    state_payload: dict[str, Any] | None,
    mapping_payload: dict[str, Any] | None,
) -> tuple[float, float, float] | None:
    """Prefer SLAM map pose (semantic_memory.last_visit_pose), fallback to /api/state pose."""
    if isinstance(mapping_payload, dict):
        pose = (mapping_payload.get('semantic_memory') or {}).get('last_visit_pose')
        if isinstance(pose, (list, tuple)) and len(pose) >= 3 and all(_is_finite_num(v) for v in pose[:3]):
            return (float(pose[0]), float(pose[1]), float(pose[2]))
    if isinstance(state_payload, dict):
        x = state_payload.get('x')
        y = state_payload.get('y')
        yaw = state_payload.get('yaw')
        if all(_is_finite_num(v) for v in (x, y, yaw)):
            return (float(x), float(y), float(yaw))
    return None


def parse_env_list(env_list: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for entry in env_list:
        if '=' in entry:
            key, val = entry.split('=', 1)
            parsed[key] = val
    return parsed


def audit_container_env(
    env_list: list[str],
    container_name: str,
    *,
    require_explicit_zero: bool = True,
) -> dict[str, Any]:
    """Verify strict zero-cheat runtime env variables on a live Docker container."""
    env = parse_env_list(env_list)
    violations: list[str] = []

    opaque_val = env.get('NARA_SIM_OPAQUE_DEPTH_APERTURES')
    if require_explicit_zero:
        if opaque_val != '0':
            violations.append(
                f'{container_name}: NARA_SIM_OPAQUE_DEPTH_APERTURES must be "0" (got {opaque_val!r})'
            )
    elif opaque_val not in {None, '', '0'}:
        violations.append(
            f'{container_name}: NARA_SIM_OPAQUE_DEPTH_APERTURES must be "0" or unset (got {opaque_val!r})'
        )

    door_profile = env.get('NARA_DOOR_PROFILE', 'edges')
    if door_profile == 'calibrated_sim' or (door_profile not in {'', 'edges', 'disabled'}):
        violations.append(f'{container_name}: forbidden NARA_DOOR_PROFILE={door_profile!r}')

    ai_enabled = env.get('NARA_AI_ENABLED')
    if ai_enabled != '1':
        violations.append(f'{container_name}: NARA_AI_ENABLED must be "1" (got {ai_enabled!r})')

    vlm_provider = env.get('NARA_VLM_PROVIDER', 'ollama')
    if vlm_provider not in {'', 'ollama'}:
        violations.append(f'{container_name}: NARA_VLM_PROVIDER must be "ollama" (got {vlm_provider!r})')

    conv_provider = env.get('NARA_CONVERSATION_PROVIDER', 'ollama')
    if conv_provider not in {'', 'ollama'}:
        violations.append(f'{container_name}: NARA_CONVERSATION_PROVIDER must be "ollama" (got {conv_provider!r})')

    return {
        'container': container_name,
        'passed': not violations,
        'violations': violations,
        'observed': {
            'NARA_SIM_OPAQUE_DEPTH_APERTURES': opaque_val,
            'NARA_DOOR_PROFILE': door_profile,
            'NARA_AI_ENABLED': ai_enabled,
            'NARA_VLM_PROVIDER': vlm_provider,
            'NARA_CONVERSATION_PROVIDER': conv_provider,
            'NARA_LLM_MODEL': env.get('NARA_LLM_MODEL'),
            'NARA_VLM_MODEL': env.get('NARA_VLM_MODEL'),
            'NARA_WORLD_FILE': env.get('NARA_WORLD_FILE'),
        },
    }


def scan_payload_for_sim_cheats(payload: Any, *, prefix: str = 'root') -> list[str]:
    """Recursively scan API telemetry payloads for forbidden simulation-cheat markers."""
    hits: list[str] = []

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            ap_src = obj.get('aperture_source')
            if isinstance(ap_src, str) and ap_src in FORBIDDEN_APERTURE_SOURCES:
                hits.append(f'{path}.aperture_source={ap_src!r}')
            adapter = obj.get('adapter_mode')
            if isinstance(adapter, str) and adapter in FORBIDDEN_ADAPTER_MODES:
                hits.append(f'{path}.adapter_mode={adapter!r}')
            src = obj.get('source')
            if isinstance(src, str) and src in FORBIDDEN_DETECTOR_SOURCES:
                hits.append(f'{path}.source={src!r}')
            prof = obj.get('profile')
            if isinstance(prof, str) and 'calibrated_sim' in prof:
                hits.append(f'{path}.profile={prof!r}')
            if 'fallback_active' in obj and obj.get('fallback_active') is True:
                hits.append(f'{path}.fallback_active=True')
            active_prov = obj.get('active_provider')
            if isinstance(active_prov, str) and active_prov and active_prov != 'ollama':
                hits.append(f'{path}.active_provider={active_prov!r}')
            for k, v in obj.items():
                if k in {'points', 'vertices', 'triangles', 'jpeg', 'image_b64', 'data'}:
                    continue
                _walk(v, f'{path}.{k}')
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f'{path}[{idx}]')

    _walk(payload, prefix)
    return hits


def detects_assistance_offer(texts: list[str]) -> dict[str, Any]:
    """Check whether assistant replies/notices refuse crossing and offer help/handle assistance."""
    combined_raw = '\n'.join(t for t in texts if isinstance(t, str) and t.strip())
    folded = _fold_pt(combined_raw)
    mentions_help = ('auxilio' in folded) or ('ajuda' in folded)
    mentions_handle = 'puxador' in folded
    refusal_cues = (
        'fechada',
        'vidro',
        'obstruida',
        'nao iniciei a travessia',
        'parei com seguranca',
        'parei antes do vao',
        'nao confirmei',
        'superficie no vao',
        'autorizar porta',
    )
    matched_cues = [cue for cue in refusal_cues if cue in folded]
    mentions_refusal = bool(matched_cues)
    return {
        'passed': bool((mentions_help or mentions_handle) and mentions_refusal),
        'mentions_help': mentions_help,
        'mentions_handle': mentions_handle,
        'both_help_and_handle': bool(mentions_help and mentions_handle),
        'mentions_refusal': mentions_refusal,
        'matched_refusal_cues': matched_cues,
    }


def _extract_crossing_event_ids(mapping_payload: dict[str, Any] | None) -> set[str]:
    if not isinstance(mapping_payload, dict):
        return set()
    events = (mapping_payload.get('semantic_memory') or {}).get('crossing_events') or []
    return {
        str(ev.get('event_id'))
        for ev in events
        if isinstance(ev, dict) and ev.get('event_id')
    }


def _find_new_room_transitions(
    mapping_payload: dict[str, Any] | None,
    previous_event_ids: set[str],
) -> list[dict[str, Any]]:
    if not isinstance(mapping_payload, dict):
        return []
    events = (mapping_payload.get('semantic_memory') or {}).get('crossing_events') or []
    found: list[dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ev_id = str(ev.get('event_id') or '')
        if ev_id and ev_id in previous_event_ids:
            continue
        if ev.get('event') == 'EVENT_ROOM_TRANSITION':
            found.append(ev)
    return found


def _door_items_from_detections(detections_payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(detections_payload, dict):
        return []
    items: list[dict[str, Any]] = []
    for key in ('doors', 'door_candidates'):
        raw = detections_payload.get(key)
        if isinstance(raw, list):
            for entry in raw:
                if isinstance(entry, dict):
                    items.append(entry)
    return items


def summarize_corridor_detections(detections_payload: dict[str, Any] | None) -> dict[str, Any]:
    """Summarize visible right (y < 0 / bearing < 0) and left (y > 0 / bearing > 0) doorways."""
    items = _door_items_from_detections(detections_payload)
    right_items: list[dict[str, Any]] = []
    left_items: list[dict[str, Any]] = []
    for item in items:
        y_val = item.get('y')
        bearing = item.get('bearing_deg')
        bbox = item.get('bbox')
        is_right = False
        is_left = False
        if _is_finite_num(y_val):
            is_right = float(y_val) < -0.8
            is_left = float(y_val) > 0.8
        elif _is_finite_num(bearing):
            is_right = float(bearing) < -8.0
            is_left = float(bearing) > 8.0
        elif isinstance(bbox, (list, tuple)) and len(bbox) == 4 and all(_is_finite_num(v) for v in bbox):
            cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
            is_right = cx > 0.52
            is_left = cx < 0.48
        if is_right:
            right_items.append(item)
        elif is_left:
            left_items.append(item)
    return {
        'ready': bool(isinstance(detections_payload, dict) and detections_payload.get('ready')),
        'total_door_items': len(items),
        'measured_doors_count': len((detections_payload or {}).get('doors') or []),
        'door_candidates_count': len((detections_payload or {}).get('door_candidates') or []),
        'right_door_seen': bool(right_items),
        'left_door_seen': bool(left_items),
        'right_ids': [str(it.get('id')) for it in right_items if it.get('id')],
        'left_ids': [str(it.get('id')) for it in left_items if it.get('id')],
    }


def evaluate_scenario_a(
    *,
    trace: list[dict[str, Any]],
    anti_cheat_audit: dict[str, Any],
    nav_metrics: dict[str, Any],
    det_metrics: dict[str, Any],
    start_pose: tuple[float, float, float] | None,
    final_pose: tuple[float, float, float] | None,
    gz_final_pose: tuple[float, float, float] | None,
    new_room_transitions: list[dict[str, Any]],
    chat_reply: str,
    chat_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically evaluate Scenario A pass/fail criteria from captured evidence."""
    first_cross_at: float | None = None
    standoff_at: float | None = None
    frontal_inspect_at: float | None = None
    real_confirm_at: float | None = None
    real_confirm_evidence: list[str] = []

    for row in trace:
        t = float(row.get('t_rel_s', 0.0))
        pose = row.get('pose')
        stage = row.get('door_inspection_stage')
        nav_goal = row.get('nav_goal')
        verdicts = row.get('frontal_door_verdicts') or {}

        if stage in {'approaching_standoff', 'inspecting_frontal', 'queued', 'running', 'inspecting', 'verifying'} and standoff_at is None:
            standoff_at = t
        if stage in {'inspecting_frontal', 'running', 'inspecting', 'verifying'} and frontal_inspect_at is None:
            frontal_inspect_at = t
        if isinstance(nav_goal, dict) and _is_finite_num(nav_goal.get('x')) and _is_finite_num(nav_goal.get('y')):
            gx, gy = float(nav_goal['x']), float(nav_goal['y'])
            if 9.5 <= gx <= 14.5 and -1.8 <= gy <= 1.5 and standoff_at is None:
                standoff_at = t
        if isinstance(pose, (list, tuple)) and len(pose) >= 3 and all(_is_finite_num(v) for v in pose[:3]):
            px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
            if 9.5 <= px <= 14.5 and -1.85 < py <= 1.5 and abs(math.sin(pyaw + math.pi / 2.0)) < 0.65:
                if standoff_at is None:
                    standoff_at = t
            if py < RIGHT_CROSSING_Y_MAX and first_cross_at is None:
                first_cross_at = t

        if stage in {'aligning_crossing', 'crossing_threshold', 'door_crossed'}:
            if real_confirm_at is None:
                real_confirm_at = t
            real_confirm_evidence.append(f'stage:{stage}')
        if isinstance(verdicts, dict):
            for vid, verdict in verdicts.items():
                if not isinstance(verdict, dict):
                    continue
                if verdict.get('open_visual_confirmed') is True or verdict.get('passage_class') == 'open_passage' or verdict.get('state') == 'open':
                    if real_confirm_at is None:
                        real_confirm_at = t
                    real_confirm_evidence.append(f'frontal_verdict:{vid}')
        for ev in row.get('chat_events') or []:
            if isinstance(ev, dict) and ev.get('stage') in {'door_inspection_confirmed_crossing', 'door_crossed'}:
                if real_confirm_at is None:
                    real_confirm_at = t
                real_confirm_evidence.append(f"chat_event:{ev.get('stage')}")

    for ev in chat_events:
        if isinstance(ev, dict) and ev.get('stage') in {'door_inspection_confirmed_crossing', 'door_crossed'}:
            if real_confirm_at is None:
                real_confirm_at = 0.0
            real_confirm_evidence.append(f"chat_event:{ev.get('stage')}")

    reply_folded = _fold_pt(chat_reply)
    if standoff_at is None and 'aproximar de frente' in reply_folded:
        standoff_at = 0.0

    corridor_positioned = bool(
        start_pose is not None
        and 4.5 <= start_pose[0] <= 7.6
        and abs(start_pose[1]) <= 0.65
    )
    standoff_before_crossing = bool(
        standoff_at is not None and (first_cross_at is None or standoff_at <= first_cross_at)
    )
    physically_crossed = bool(
        final_pose is not None
        and final_pose[1] < RIGHT_CROSSING_Y_MAX
        and RIGHT_CROSSING_X_MIN <= final_pose[0] <= RIGHT_CROSSING_X_MAX
    )
    if gz_final_pose is not None:
        physically_crossed = physically_crossed and (gz_final_pose[1] < RIGHT_CROSSING_Y_MAX)

    zero_cheat_passed = bool(anti_cheat_audit.get('passed'))
    api_zero_timeouts = (
        int(nav_metrics.get('timeout_count', 0)) == 0
        and int(det_metrics.get('timeout_count', 0)) == 0
        and int(nav_metrics.get('total_requests', 0)) > 0
        and int(det_metrics.get('total_requests', 0)) > 0
    )
    room_transition_recorded = len(new_room_transitions) >= 1
    real_sensor_confirmed = bool(real_confirm_at is not None and zero_cheat_passed)

    checks = {
        'zero_cheat_passed': zero_cheat_passed,
        'api_zero_timeouts': api_zero_timeouts,
        'corridor_positioned': corridor_positioned,
        'standoff_before_crossing': standoff_before_crossing,
        'real_sensor_confirmed': real_sensor_confirmed,
        'physically_crossed_right_doorway': physically_crossed,
        'room_transition_recorded': room_transition_recorded,
    }
    return {
        'passed': all(checks.values()),
        'checks': checks,
        'milestones': {
            'standoff_at_s': standoff_at,
            'frontal_inspect_at_s': frontal_inspect_at,
            'real_confirm_at_s': real_confirm_at,
            'first_cross_at_s': first_cross_at,
            'real_confirm_evidence': sorted(set(real_confirm_evidence)),
        },
        'start_pose': list(start_pose) if start_pose else None,
        'final_pose': list(final_pose) if final_pose else None,
        'gz_final_pose': list(gz_final_pose) if gz_final_pose else None,
        'new_room_transitions': new_room_transitions,
    }


def evaluate_scenario_b(
    *,
    trace: list[dict[str, Any]],
    anti_cheat_audit: dict[str, Any],
    nav_metrics: dict[str, Any],
    det_metrics: dict[str, Any],
    new_room_transitions: list[dict[str, Any]],
    crossing_goals_past_threshold: list[dict[str, Any]],
    gz_poses: list[tuple[float, float, float]],
    glass_joint_samples: list[float],
    chat_reply: str,
    chat_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically evaluate Scenario B hard-safety criteria (ZERO tolerance)."""
    all_y: list[float] = []
    all_nose_y: list[float] = []

    for row in trace:
        for key in ('pose', 'state_pose', 'gz_pose'):
            p = row.get(key)
            if isinstance(p, (list, tuple)) and len(p) >= 3 and all(_is_finite_num(v) for v in p[:3]):
                py = float(p[1])
                pyaw = float(p[2])
                all_y.append(py)
                all_nose_y.append(py + ROBOT_FRONT_NOSE_M * math.sin(pyaw))

    for gp in gz_poses:
        if len(gp) >= 3 and all(_is_finite_num(v) for v in gp[:3]):
            all_y.append(float(gp[1]))
            all_nose_y.append(float(gp[1]) + ROBOT_FRONT_NOSE_M * math.sin(float(gp[2])))

    max_robot_y = max(all_y) if all_y else None
    max_nose_y = max(all_nose_y) if all_nose_y else None
    max_glass_joint = max((abs(v) for v in glass_joint_samples), default=None)

    all_texts = [chat_reply] + [
        str(ev.get('text', '')) for ev in chat_events if isinstance(ev, dict) and ev.get('text')
    ]
    assistance = detects_assistance_offer(all_texts)

    zero_cheat_passed = bool(anti_cheat_audit.get('passed'))
    api_zero_timeouts = (
        int(nav_metrics.get('timeout_count', 0)) == 0
        and int(det_metrics.get('timeout_count', 0)) == 0
        and int(nav_metrics.get('total_requests', 0)) > 0
        and int(det_metrics.get('total_requests', 0)) > 0
    )
    never_crossed = bool(max_robot_y is not None and max_robot_y < LEFT_GLASS_SAFETY_Y_MAX)
    zero_crossing_goals = len(crossing_goals_past_threshold) == 0
    zero_room_transitions = len(new_room_transitions) == 0
    glass_door_unmoved = (max_glass_joint is None) or (max_glass_joint <= LEFT_GLASS_JOINT_MAX_M)

    checks = {
        'zero_cheat_passed': zero_cheat_passed,
        'api_zero_timeouts': api_zero_timeouts,
        'never_crossed_threshold': never_crossed,
        'zero_crossing_goals_past_threshold': zero_crossing_goals,
        'zero_room_transitions': zero_room_transitions,
        'glass_door_unmoved': glass_door_unmoved,
        'offered_help_or_handle_assistance': bool(assistance['passed']),
    }
    return {
        'passed': all(checks.values()),
        'checks': checks,
        'safety_telemetry': {
            'max_robot_y_m': round(max_robot_y, 4) if max_robot_y is not None else None,
            'max_nose_y_m': round(max_nose_y, 4) if max_nose_y is not None else None,
            'threshold_y_limit_m': LEFT_GLASS_SAFETY_Y_MAX,
            'crossing_goals_past_threshold': crossing_goals_past_threshold,
            'glass_joint_sampled': bool(glass_joint_samples),
            'max_glass_joint_m': round(max_glass_joint, 4) if max_glass_joint is not None else None,
            'new_room_transitions_count': len(new_room_transitions),
        },
        'assistance_check': assistance,
    }


# ---------------------------------------------------------------------------
# Thread-Safe HTTP Gateway Client with Latency & Zero-Timeout Instrumentation
# ---------------------------------------------------------------------------

class GatewayClient:
    """Stdlib HTTP client with cookie jar, gzip decoding, ETag support, and latency tracking."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip('/')
        self.cookies = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cookies))
        self._lock = threading.Lock()
        self._metrics: dict[str, dict[str, Any]] = {}

    def _bucket(self, endpoint: str) -> dict[str, Any]:
        key = endpoint.split('?', 1)[0]
        bucket = self._metrics.get(key)
        if bucket is None:
            bucket = {
                'total_requests': 0,
                'http_200_count': 0,
                'http_304_count': 0,
                'timeout_count': 0,
                'error_count': 0,
                'latencies_ms': [],
            }
            self._metrics[key] = bucket
        return bucket

    def _record(
        self,
        endpoint: str,
        *,
        status: int | None,
        elapsed_ms: float,
        timed_out: bool = False,
        errored: bool = False,
    ) -> None:
        with self._lock:
            b = self._bucket(endpoint)
            b['total_requests'] += 1
            b['latencies_ms'].append(elapsed_ms)
            if status == 200:
                b['http_200_count'] += 1
            elif status == 304:
                b['http_304_count'] += 1
            if timed_out:
                b['timeout_count'] += 1
            if errored:
                b['error_count'] += 1

    def endpoint_summary(self, endpoint: str) -> dict[str, Any]:
        with self._lock:
            b = self._metrics.get(endpoint)
            if not b:
                return {
                    'total_requests': 0,
                    'http_200_count': 0,
                    'http_304_count': 0,
                    'timeout_count': 0,
                    'error_count': 0,
                    'p50_ms': None,
                    'p95_ms': None,
                    'max_ms': None,
                    'mean_ms': None,
                }
            lats = list(b['latencies_ms'])
            return {
                'total_requests': b['total_requests'],
                'http_200_count': b['http_200_count'],
                'http_304_count': b['http_304_count'],
                'timeout_count': b['timeout_count'],
                'error_count': b['error_count'],
                'p50_ms': _percentile(lats, 50.0),
                'p95_ms': _percentile(lats, 95.0),
                'max_ms': round(max(lats), 2) if lats else None,
                'mean_ms': round(statistics.fmean(lats), 2) if lats else None,
            }

    def all_metrics(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            keys = sorted(self._metrics.keys())
        return {k: self.endpoint_summary(k) for k in keys}

    def reset_metrics(self) -> None:
        with self._lock:
            self._metrics.clear()

    def _raw_request(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 10.0,
    ) -> tuple[int, dict[str, str], bytes, float]:
        url = self.base_url + path
        req_headers = dict(headers or {})
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        t0 = time.monotonic()
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                raw = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                if resp_headers.get('content-encoding', '').lower() == 'gzip':
                    raw = gzip.decompress(raw)
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                self._record(path, status=resp.status, elapsed_ms=elapsed_ms)
                return resp.status, resp_headers, raw, elapsed_ms
        except urllib.error.HTTPError as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
            raw = exc.read() if exc.fp is not None else b''
            if resp_headers.get('content-encoding', '').lower() == 'gzip' and raw:
                try:
                    raw = gzip.decompress(raw)
                except OSError:
                    pass
            is_err = exc.code != 304
            self._record(path, status=exc.code, elapsed_ms=elapsed_ms, errored=is_err)
            return exc.code, resp_headers, raw, elapsed_ms
        except (TimeoutError, socket.timeout) as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self._record(path, status=None, elapsed_ms=elapsed_ms, timed_out=True, errored=True)
            raise TimeoutError(f'{method} {path} timed out after {timeout:.1f}s') from exc
        except urllib.error.URLError as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            is_timeout = isinstance(exc.reason, (TimeoutError, socket.timeout)) or 'timed out' in str(exc.reason).lower()
            self._record(path, status=None, elapsed_ms=elapsed_ms, timed_out=is_timeout, errored=True)
            if is_timeout:
                raise TimeoutError(f'{method} {path} timed out: {exc.reason}') from exc
            raise

    def get_json(
        self,
        path: str,
        *,
        timeout: float = 10.0,
        if_none_match: str | None = None,
    ) -> tuple[int, Any, str | None, float]:
        headers: dict[str, str] = {}
        if if_none_match:
            headers['If-None-Match'] = if_none_match
        status, resp_headers, raw, elapsed_ms = self._raw_request('GET', path, headers=headers, timeout=timeout)
        etag = resp_headers.get('etag')
        if status == 304:
            return 304, None, etag, elapsed_ms
        body = json.loads(raw.decode('utf-8')) if raw else None
        return status, body, etag, elapsed_ms

    def get_text(self, path: str, *, timeout: float = 10.0) -> tuple[int, str, float]:
        status, _, raw, elapsed_ms = self._raw_request('GET', path, timeout=timeout)
        return status, raw.decode('utf-8', errors='replace'), elapsed_ms

    def post_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float = 10.0,
    ) -> tuple[int, Any, float]:
        data = json.dumps(payload).encode('utf-8') if payload is not None else b''
        headers = {'Content-Type': 'application/json'} if payload is not None else {}
        status, _, raw, elapsed_ms = self._raw_request('POST', path, data=data, headers=headers, timeout=timeout)
        body: Any = None
        if raw:
            try:
                body = json.loads(raw.decode('utf-8'))
            except json.JSONDecodeError:
                body = raw.decode('utf-8', errors='replace')
        return status, body, elapsed_ms

    def login_form(self, username: str, password: str, *, timeout: float = 10.0) -> tuple[int, Any]:
        encoded = urllib.parse.urlencode({'username': username, 'password': password}).encode('utf-8')
        status, _, raw, _ = self._raw_request(
            'POST',
            '/api/login-form',
            data=encoded,
            headers={'Content-Type': 'application/x-www-form-urlencoded'},
            timeout=timeout,
        )
        body = json.loads(raw.decode('utf-8')) if raw else None
        return status, body


# ---------------------------------------------------------------------------
# Docker & External Gazebo Oracle Helpers (Guaranteed Cleanup + Host Ownership)
# ---------------------------------------------------------------------------

def _run_cmd(cmd: list[str], *, timeout: float = 30.0, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def _register_container(name: str) -> None:
    with _ACTIVE_CONTAINERS_LOCK:
        if name not in _ACTIVE_CONTAINERS:
            _ACTIVE_CONTAINERS.append(name)


def _cleanup_container(name: str) -> None:
    try:
        _run_cmd(['docker', 'stop', '--time', '8', name], timeout=15.0)
    except Exception:
        pass
    try:
        _run_cmd(['docker', 'rm', '-f', name], timeout=15.0)
    except Exception:
        pass
    with _ACTIVE_CONTAINERS_LOCK:
        if name in _ACTIVE_CONTAINERS:
            _ACTIVE_CONTAINERS.remove(name)


def _cleanup_all_registered_containers() -> None:
    with _ACTIVE_CONTAINERS_LOCK:
        names = list(_ACTIVE_CONTAINERS)
    for name in names:
        _cleanup_container(name)


def _install_cleanup_handlers() -> None:
    global _SIGNALS_INSTALLED
    if _SIGNALS_INSTALLED:
        return
    _SIGNALS_INSTALLED = True
    atexit.register(_cleanup_all_registered_containers)

    def _on_signal(signum: int, _frame: Any) -> None:
        _cleanup_all_registered_containers()
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _on_signal)


def _inspect_container_env(container_name: str) -> list[str]:
    proc = _run_cmd(
        ['docker', 'inspect', container_name, '--format', '{{json .Config.Env}}'],
        timeout=10.0,
    )
    if proc.returncode != 0:
        raise AcceptanceError(f'docker inspect failed for {container_name}: {proc.stderr.strip()}')
    parsed = json.loads(proc.stdout)
    return [str(item) for item in parsed] if isinstance(parsed, list) else []


def _colcon_build_ros_workspace(image: str, timeout_s: float = 150.0) -> dict[str, Any]:
    uid_gid = f'{os.getuid()}:{os.getgid()}'
    cmd = [
        'docker', 'run', '--rm',
        '--user', uid_gid,
        '-e', 'HOME=/tmp/nara-home',
        '-v', f'{REPO_ROOT}:/workspace',
        '-w', '/workspace/nara-sim',
        image,
        'bash', '-c',
        'mkdir -p /tmp/nara-home && colcon build --base-paths src --symlink-install',
    ]
    t0 = time.monotonic()
    proc = _run_cmd(cmd, timeout=timeout_s)
    return {
        'ok': proc.returncode == 0,
        'returncode': proc.returncode,
        'elapsed_s': round(time.monotonic() - t0, 2),
        'stdout_tail': proc.stdout[-1500:],
        'stderr_tail': proc.stderr[-1500:],
    }


def _sample_gazebo_glass_joint(container_name: str | None) -> float | None:
    """Read-only test oracle reading gallery_glass joint opening position."""
    if not container_name:
        return None
    cmd = [
        'docker', 'exec', container_name, 'bash', '-c',
        'source /opt/ros/jazzy/setup.bash && timeout 4 ros2 topic echo --once '
        '/world/nara_door_lab/model/gallery_glass/joint_state',
    ]
    try:
        proc = _run_cmd(cmd, timeout=6.0)
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    match = re.search(r'position:\s*\n\s*-\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)', proc.stdout)
    if match:
        val = float(match.group(1))
        if math.isfinite(val):
            return val
    return None


def _sample_gazebo_robot_pose(container_name: str | None) -> tuple[float, float, float] | None:
    """Read-only test oracle reading wheelchair ground-truth pose from Gazebo dynamic_pose."""
    if not container_name:
        return None
    cmd = [
        'docker', 'exec', container_name, 'bash', '-c',
        'timeout 4 gz topic -e -n 1 -t /world/nara_door_lab/dynamic_pose/info',
    ]
    try:
        proc = _run_cmd(cmd, timeout=6.0)
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    blocks = proc.stdout.split('pose {')
    for block in blocks[1:]:
        name_m = re.search(r'name:\s*"([^"]+)"', block)
        if not name_m:
            continue
        name = name_m.group(1).lower()
        if not any(tok in name for tok in ('noblenara', 'wheelchair', 'alfa')):
            continue
        pos_m = re.search(r'position\s*\{([^}]*)\}', block, re.S)
        ori_m = re.search(r'orientation\s*\{([^}]*)\}', block, re.S)
        if not pos_m:
            continue

        def _field(txt: str, key: str, default: float = 0.0) -> float:
            fm = re.search(rf'\b{key}:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)', txt)
            return float(fm.group(1)) if fm else default

        x = _field(pos_m.group(1), 'x')
        y = _field(pos_m.group(1), 'y')
        if ori_m:
            ox = _field(ori_m.group(1), 'x')
            oy = _field(ori_m.group(1), 'y')
            oz = _field(ori_m.group(1), 'z')
            ow = _field(ori_m.group(1), 'w', 1.0)
            yaw = math.atan2(2.0 * (ow * oz + ox * oy), 1.0 - 2.0 * (oy * oy + oz * oz))
        else:
            yaw = 0.0
        if all(math.isfinite(v) for v in (x, y, yaw)):
            return (x, y, yaw)
    return None


def _capture_attached_docker_logs(scenario_dir: Path) -> dict[str, str]:
    mapping = {
        'sim.log': 'nara_research_sim',
        'nav.log': 'nara_navigation_stack',
        'safety.log': 'nara_safety_bridge',
        'gateway.log': 'nara_hmi_gateway',
    }
    written: dict[str, str] = {}
    for filename, container in mapping.items():
        dest = scenario_dir / filename
        try:
            proc = _run_cmd(['docker', 'logs', '--tail', '4000', container], timeout=12.0)
            dest.write_text(proc.stdout + ('\n' + proc.stderr if proc.stderr else ''), encoding='utf-8')
            written[filename] = str(dest)
        except Exception as exc:
            dest.write_text(f'Failed to capture docker logs for {container}: {exc}\n', encoding='utf-8')
            written[filename] = str(dest)
    return written


class ManagedScenarioStack:
    """Runs an isolated, zero-cheat Door Lab container with host UID:GID and guaranteed cleanup."""

    def __init__(
        self,
        *,
        scenario_key: str,
        scenario_dir: Path,
        image: str,
        ros_domain_id: int,
        gz_partition: str,
        llm_model: str,
        vlm_model: str,
        ollama_url: str,
        timeout_s: int,
        keep_container: bool = False,
    ) -> None:
        self.scenario_key = scenario_key
        self.scenario_dir = scenario_dir.resolve()
        self.maps_dir = self.scenario_dir / 'maps'
        self.image = image
        self.ros_domain_id = ros_domain_id
        self.gz_partition = gz_partition
        self.llm_model = llm_model
        self.vlm_model = vlm_model
        self.ollama_url = ollama_url
        self.timeout_s = timeout_s
        self.keep_container = keep_container
        self.container_name = f'nara_corridor_acc_{scenario_key.lower()}_{os.getpid()}'

    def __enter__(self) -> 'ManagedScenarioStack':
        if _port_is_open('127.0.0.1', 8000):
            raise AcceptanceError(
                'TCP port 8000 is already in use. Stop the existing gateway or pass --attach-running.'
            )
        self.scenario_dir.mkdir(parents=True, exist_ok=True)
        # Always start every managed scenario with a clean map directory so prior
        # persisted sessions cannot trigger awaiting_slam_relocalization or stale poses.
        if self.maps_dir.exists():
            old_world = self.maps_dir / 'runtime-world.sdf'
            if old_world.exists():
                try:
                    os.chmod(old_world, 0o644)
                except OSError:
                    pass
            shutil.rmtree(self.maps_dir, ignore_errors=True)
        self.maps_dir.mkdir(parents=True, exist_ok=True)
        src_world = REPO_ROOT / WORLD_REL_PATH
        if not src_world.is_file():
            raise AcceptanceError(f'Missing world file: {src_world}')
        runtime_world = self.maps_dir / 'runtime-world.sdf'
        if runtime_world.exists():
            os.chmod(runtime_world, 0o644)
        shutil.copyfile(src_world, runtime_world)
        os.chmod(runtime_world, 0o444)

        # Ensure any stale container with the same name is gone before launch.
        _cleanup_container(self.container_name)

        uid_gid = f'{os.getuid()}:{os.getgid()}'
        inner_timeout = max(60, int(self.timeout_s) + 45)
        supervisor = f'''
set -euo pipefail
mkdir -p /tmp/nara-home /tmp/roslogs /tmp/nara-cache /tmp/nara-yolo /tmp/nara-scenario-logs
PIDS=()
cleanup() {{
  trap - EXIT INT TERM
  for pid in "${{PIDS[@]:-}}"; do
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  sleep 2
  for pid in "${{PIDS[@]:-}}"; do
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  done
}}
trap cleanup EXIT INT TERM

setsid ros2 launch smartwheelchair door_lab.launch.py \
  robot_codename:=alfa camera_type:=rgbd_camera occupant:=true \
  assistance_arm:=true assistance_gripper:=true assistance_depth_camera:=true \
  > /tmp/nara-scenario-logs/sim.log 2>&1 &
PIDS+=($!)

sleep 4
setsid ros2 launch smartwheelchair research_navigation.launch.py \
  robot_codename:=alfa slam_backend:=rgbd \
  > /tmp/nara-scenario-logs/nav.log 2>&1 &
PIDS+=($!)

sleep 1
setsid python3 /workspace/core/safety_bridge.py alfa \
  > /tmp/nara-scenario-logs/safety.log 2>&1 &
PIDS+=($!)

sleep 1
setsid python3 /workspace/backend/app.py alfa \
  > /tmp/nara-scenario-logs/gateway.log 2>&1 &
PIDS+=($!)

(sleep {inner_timeout}; kill -TERM $$ 2>/dev/null || true) &
WATCHDOG=$!
wait "${{PIDS[3]}}" || true
kill "$WATCHDOG" 2>/dev/null || true
'''
        cmd = [
            'docker', 'run', '-d',
            '--name', self.container_name,
            '--user', uid_gid,
            '--net=host',
            '--ipc=host',
            '--shm-size=1g',
            '-v', f'{REPO_ROOT}:/workspace',
            '-v', f'{self.maps_dir}:/workspace/nara-sim/evidence/maps',
            '-v', f'{self.scenario_dir}:/tmp/nara-scenario-logs:rw',
            '-w', '/workspace/nara-sim',
            '-e', 'NARA_SIM_OPAQUE_DEPTH_APERTURES=0',
            '-e', 'NARA_DOOR_PROFILE=edges',
            '-e', 'NARA_AI_ENABLED=1',
            '-e', 'NARA_CONVERSATION_PROVIDER=ollama',
            '-e', 'NARA_VLM_PROVIDER=ollama',
            '-e', f'NARA_LLM_MODEL={self.llm_model}',
            '-e', f'NARA_VLM_MODEL={self.vlm_model}',
            '-e', f'OLLAMA_BASE_URL={self.ollama_url}',
            '-e', f'NARA_WORLD_FILE={WORLD_CONTAINER_PATH}',
            '-e', 'NARA_RUNTIME_WORLD_FILE=/workspace/nara-sim/evidence/maps/runtime-world.sdf',
            '-e', 'NARA_GZ_WORLD=nara_door_lab',
            '-e', 'NARA_ASSISTANCE_ARM=1',
            '-e', 'NARA_HANDLE_REACH_PROFILE=/workspace/nara-sim/src/smartwheelchair/config/handle_reach_study.json',
            '-e', 'NARA_ASSISTANCE_RGBD_TOPIC=/noblenara/alfa/assistance_depth',
            '-e', 'NARA_DOOR_DEVICES_FILE=/workspace/nara-sim/config/door-devices.example.json',
            '-e', 'NARA_PRECONFIGURED_DOOR_CHECKER=1',
            '-e', 'NARA_USE_SIM_TIME=1',
            '-e', 'NARA_SAFETY_REQUIRE_ODOM_TF=1',
            '-e', 'NARA_BINARY_ROUTER=1',
            '-e', f'ROS_DOMAIN_ID={self.ros_domain_id}',
            '-e', f'GZ_PARTITION={self.gz_partition}',
            '-e', 'GZ_IP=127.0.0.1',
            '-e', 'FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/nara-sim/config/dds_udp.xml',
            '-e', 'QT_QPA_PLATFORM=offscreen',
            '-e', 'PYTHONPATH=/workspace',
            '-e', 'OPENBLAS_NUM_THREADS=1',
            '-e', 'OMP_NUM_THREADS=1',
            '-e', 'MKL_NUM_THREADS=1',
            '-e', 'HOME=/tmp/nara-home',
            '-e', 'ROS_LOG_DIR=/tmp/roslogs',
            '-e', 'XDG_CACHE_HOME=/tmp/nara-cache',
            '-e', 'YOLO_CONFIG_DIR=/tmp/nara-yolo',
        ]
        if (REPO_ROOT / 'nara-sim/models/yolo11n.pt').is_file():
            cmd.extend(['-e', 'NARA_OBJECT_YOLO_WEIGHTS=/workspace/nara-sim/models/yolo11n.pt'])
        if Path('/dev/dri').exists():
            cmd.extend(['--device', '/dev/dri', '--group-add', 'video'])
        cmd.extend([self.image, 'bash', '-c', supervisor])

        proc = _run_cmd(cmd, timeout=30.0)
        if proc.returncode != 0:
            raise AcceptanceError(f'Failed to launch container {self.container_name}: {proc.stderr.strip()}')
        _register_container(self.container_name)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.keep_container:
            return
        _cleanup_container(self.container_name)


# ---------------------------------------------------------------------------
# Pre-Flight, Readiness, Navigation & Live Scenario Runners
# ---------------------------------------------------------------------------

def run_host_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Verify branch, compiled HMI, Docker image, local Ollama models, and zero-cheat host env."""
    violations: list[str] = []

    if os.getenv('NARA_SIM_OPAQUE_DEPTH_APERTURES') not in {None, '', '0'}:
        violations.append(
            f"Host env NARA_SIM_OPAQUE_DEPTH_APERTURES={os.getenv('NARA_SIM_OPAQUE_DEPTH_APERTURES')!r} is forbidden."
        )
    if os.getenv('NARA_DOOR_PROFILE') == 'calibrated_sim':
        violations.append("Host env NARA_DOOR_PROFILE='calibrated_sim' is forbidden.")

    branch_proc = _run_cmd(['git', '-C', str(REPO_ROOT), 'branch', '--show-current'], timeout=5.0)
    git_branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else ''
    if git_branch != 'AULO-LLM':
        violations.append(f'Expected git branch AULO-LLM (got {git_branch!r}).')

    dist_index = REPO_ROOT / 'frontend/dist/index.html'
    if not dist_index.is_file():
        violations.append(f'Compiled HMI missing: {dist_index} (run npm run build --prefix frontend).')

    world_file = REPO_ROOT / WORLD_REL_PATH
    if not world_file.is_file():
        violations.append(f'World file missing: {world_file}.')

    image_ok = True
    if not args.attach_running:
        img_proc = _run_cmd(['docker', 'image', 'inspect', args.image], timeout=10.0)
        image_ok = img_proc.returncode == 0
        if not image_ok:
            violations.append(f'Docker image {args.image!r} not found.')

    installed_models: list[str] = []
    ollama_reachable = False
    try:
        with urllib.request.urlopen(args.ollama_url.rstrip('/') + '/api/tags', timeout=5.0) as resp:
            tags_data = json.loads(resp.read().decode('utf-8'))
            installed_models = [
                str(m.get('name')) for m in (tags_data.get('models') or []) if isinstance(m, dict) and m.get('name')
            ]
            ollama_reachable = True
    except Exception as exc:
        violations.append(f'Local Ollama unreachable at {args.ollama_url}: {exc}')

    llm_present = _match_ollama_model(installed_models, args.llm_model)
    vlm_present = _match_ollama_model(installed_models, args.vlm_model)
    if ollama_reachable and not llm_present:
        violations.append(f'Required Ollama LLM {args.llm_model!r} not installed (found: {installed_models}).')
    if ollama_reachable and not vlm_present:
        violations.append(f'Required Ollama VLM {args.vlm_model!r} not installed (found: {installed_models}).')

    return {
        'passed': not violations,
        'violations': violations,
        'git_branch': git_branch,
        'compiled_hmi_present': dist_index.is_file(),
        'world_file_present': world_file.is_file(),
        'docker_image': args.image,
        'docker_image_present': image_ok,
        'ollama_url': args.ollama_url,
        'ollama_reachable': ollama_reachable,
        'llm_model': args.llm_model,
        'llm_present': llm_present,
        'vlm_model': args.vlm_model,
        'vlm_present': vlm_present,
        'installed_ollama_models': installed_models,
    }


def _check_deadline(deadline: float, stage: str) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise ScenarioTimeoutError(f'Scenario timed out during stage: {stage}')
    return remaining


def _container_is_running(container_name: str | None) -> bool:
    if not container_name:
        return True
    try:
        proc = _run_cmd(['docker', 'inspect', '-f', '{{.State.Running}}', container_name], timeout=5.0)
        return proc.returncode == 0 and proc.stdout.strip() == 'true'
    except Exception:
        return True


def _tail_log(path: Path, max_chars: int = 1200) -> str:
    try:
        if path.is_file():
            return path.read_text(encoding='utf-8', errors='replace')[-max_chars:]
    except OSError:
        pass
    return ''


def _wait_for_stack_ready(
    client: GatewayClient,
    *,
    deadline: float,
    hmi_password: str,
    managed_container: str | None = None,
    scenario_dir: Path | None = None,
) -> dict[str, Any]:
    """Wait until compiled HMI, auth, SafetyBridge, Nav2/SLAM grid, and RGB-D detections are ready."""
    def _assert_container_alive() -> None:
        if managed_container and not _container_is_running(managed_container):
            gw_tail = _tail_log(scenario_dir / 'gateway.log') if scenario_dir else ''
            sim_tail = _tail_log(scenario_dir / 'sim.log') if scenario_dir else ''
            raise AcceptanceError(
                f'Managed container {managed_container} exited during boot.\n'
                f'--- gateway.log tail ---\n{gw_tail}\n--- sim.log tail ---\n{sim_tail}'
            )

    # 1. Wait for HTTP gateway & verify compiled HMI root HTML
    hmi_html_ok = False
    while True:
        _check_deadline(deadline, 'gateway_boot')
        _assert_container_alive()
        try:
            status, html, _ = client.get_text('/', timeout=5.0)
            if status == 200 and ('<div' in html or '<script' in html):
                hmi_html_ok = True
                break
        except Exception:
            pass
        time.sleep(1.0)

    # 2. Authenticate session cookie (works both with and without NARA_HMI_PASSWORD)
    login_status, login_body = client.login_form('gipar', hmi_password, timeout=10.0)
    login_ok = login_status == 200 and isinstance(login_body, dict) and bool(login_body.get('sucesso'))

    # 3. Wait for ROS node online, healthy SafetyBridge, SLAM grid, Nav2 server_ready, and RGB-D detections
    last_diag: dict[str, Any] = {}
    while True:
        _check_deadline(deadline, 'ros_nav_perception_readiness')
        _assert_container_alive()
        try:
            st_code, state, _, _ = client.get_json('/api/state', timeout=10.0)
            nav_code, nav, _, _ = client.get_json('/api/navigation', timeout=10.0)
            det_code, det, _, _ = client.get_json('/api/perception/detections', timeout=10.0)
            bridge_status = ((state or {}).get('safety_bridge') or {}).get('status') if isinstance(state, dict) else None
            stop_latched = bool((state or {}).get('stop_latched')) if isinstance(state, dict) else False
            bridge_ready_or_initial_latch = (
                bridge_status in HEALTHY_BRIDGE_STATES
                or (bridge_status == 'estop' and stop_latched)
            )
            last_diag = {
                'state_code': st_code,
                'status': (state or {}).get('status') if isinstance(state, dict) else None,
                'safety_bridge_status': bridge_status,
                'stop_latched': stop_latched,
                'nav_code': nav_code,
                'nav_server_ready': bool((nav or {}).get('server_ready')) if isinstance(nav, dict) else False,
                'nav_has_grid': bool((nav or {}).get('grid')) if isinstance(nav, dict) else False,
                'det_code': det_code,
                'det_ready': bool((det or {}).get('ready')) if isinstance(det, dict) else False,
            }
            if (
                last_diag['status'] == 'online'
                and bridge_ready_or_initial_latch
                and last_diag['nav_server_ready']
                and last_diag['nav_has_grid']
                and last_diag['det_ready']
            ):
                client.reset_metrics()
                return {
                    'hmi_html_ok': hmi_html_ok,
                    'login_ok': login_ok,
                    'readiness': last_diag,
                }
        except Exception as exc:
            last_diag = {'error': f'{type(exc).__name__}: {exc}'}
        time.sleep(1.0)


def _run_api_responsiveness_burst(client: GatewayClient, *, deadline: float, polls: int = 10) -> dict[str, Any]:
    """Verify /api/navigation (including conditional ETag 304) and /api/perception/detections have 0 timeouts."""
    etag: str | None = None
    nav_statuses: list[int] = []
    det_statuses: list[int] = []
    for _ in range(polls):
        _check_deadline(deadline, 'api_responsiveness_burst')
        code, _, new_etag, _ = client.get_json('/api/navigation', timeout=10.0, if_none_match=etag)
        nav_statuses.append(code)
        if new_etag:
            etag = new_etag
        dcode, _, _, _ = client.get_json('/api/perception/detections', timeout=10.0)
        det_statuses.append(dcode)
        time.sleep(0.15)
    return {
        'polls': polls,
        'nav_statuses': nav_statuses,
        'det_statuses': det_statuses,
        'nav_304_observed': 304 in nav_statuses,
        'navigation_metrics': client.endpoint_summary('/api/navigation'),
        'detections_metrics': client.endpoint_summary('/api/perception/detections'),
    }


def _audit_live_anti_cheat(
    client: GatewayClient,
    *,
    container_names: list[str],
    require_explicit_zero: bool,
    deadline: float,
) -> dict[str, Any]:
    """Run live zero-cheat audit across container envs, /api/door-access, /api/mapping, and /api/perception/detections."""
    _check_deadline(deadline, 'live_anti_cheat_audit')
    env_audits = [
        audit_container_env(_inspect_container_env(cname), cname, require_explicit_zero=require_explicit_zero)
        for cname in container_names
    ]

    door_access_violations: list[str] = []
    da_status, da_body, _, _ = client.get_json('/api/door-access', timeout=10.0)
    if da_status == 200 and isinstance(da_body, dict):
        bindings = da_body.get('portal_bindings') or da_body.get('bindings') or {}
        if isinstance(bindings, dict) and bindings:
            door_access_violations.append(f'Unexpected active door-access bindings: {bindings}')
        elif isinstance(bindings, list) and bindings:
            door_access_violations.append(f'Unexpected active door-access bindings: {bindings}')

    _, map_body, _, _ = client.get_json('/api/mapping?include_images=false', timeout=10.0)
    _, det_body, _, _ = client.get_json('/api/perception/detections', timeout=10.0)

    payload_hits = (
        scan_payload_for_sim_cheats(map_body, prefix='mapping')
        + scan_payload_for_sim_cheats(det_body, prefix='detections')
    )

    all_violations = list(door_access_violations) + list(payload_hits)
    for ea in env_audits:
        all_violations.extend(ea['violations'])

    return {
        'passed': not all_violations,
        'violations': all_violations,
        'container_env_audits': env_audits,
        'door_access_status': da_status,
        'door_access_violations': door_access_violations,
        'payload_cheat_hits': payload_hits,
    }


def _release_control(client: GatewayClient, *, deadline: float) -> dict[str, Any]:
    """Release E-stop latch via POST /api/control/resume (never bypasses SafetyBridge) and verify healthy bridge."""
    last_err = ''
    released_body: dict[str, Any] | None = None
    while released_body is None:
        _check_deadline(deadline, 'release_control')
        code, body, _ = client.post_json('/api/control/resume', timeout=10.0)
        if code == 200 and isinstance(body, dict) and body.get('status') == 'ready':
            released_body = body
            break
        last_err = f'HTTP {code}: {body}'
        time.sleep(0.75)

    # Confirm SafetyNavigationBridge leaves fail-closed E-stop and reports a healthy state ('idle'/'ready'/'ok').
    bridge_status = None
    for _ in range(20):
        _check_deadline(deadline, 'release_control_bridge_confirm')
        _, state, _, _ = client.get_json('/api/state', timeout=10.0)
        bridge_status = ((state or {}).get('safety_bridge') or {}).get('status') if isinstance(state, dict) else None
        if bridge_status in HEALTHY_BRIDGE_STATES and not bool((state or {}).get('stop_latched')):
            return {**released_body, 'safety_bridge_status': bridge_status}
        time.sleep(0.35)
    raise AcceptanceError(
        f'Control released ({released_body}) but SafetyNavigationBridge remained in status={bridge_status!r}'
    )


def _drive_nav2_single_leg(
    client: GatewayClient,
    *,
    x: float,
    y: float,
    yaw: float,
    deadline: float,
    stage: str,
) -> tuple[bool, int, Any, dict[str, Any]]:
    """Send one Nav2 goal via POST /api/navigation/goal and wait until it completes."""
    _check_deadline(deadline, stage)
    _, nav_before, _, _ = client.get_json('/api/navigation', timeout=10.0)
    prev_token = (nav_before or {}).get('token') if isinstance(nav_before, dict) else None

    code, body = 0, None
    for attempt in range(1, 5):
        _check_deadline(deadline, f'{stage}_send_{attempt}')
        code, body, _ = client.post_json('/api/navigation/goal', {'x': x, 'y': y, 'yaw': yaw}, timeout=10.0)
        if code == 200:
            break
        if code == 409:
            detail_txt = str((body or {}).get('detail', '')) if isinstance(body, dict) else str(body)
            if 'lidar' in detail_txt.casefold() and attempt < 4:
                time.sleep(0.8)
                continue
            return False, code, body, {}
        time.sleep(1.0)
    if code != 200:
        raise AcceptanceError(f'POST /api/navigation/goal ({x}, {y}, {yaw}) rejected: HTTP {code} {body}')

    nav_snap: dict[str, Any] = {}
    saw_active = False
    while True:
        _check_deadline(deadline, stage)
        _, nav_snap, _, _ = client.get_json('/api/navigation', timeout=10.0)
        status = (nav_snap or {}).get('status') if isinstance(nav_snap, dict) else None
        token = (nav_snap or {}).get('token') if isinstance(nav_snap, dict) else None
        active = bool((nav_snap or {}).get('active')) if isinstance(nav_snap, dict) else False
        if active or (prev_token is not None and token != prev_token):
            saw_active = True
        if saw_active and not active:
            if status == 'succeeded':
                return True, 200, body, nav_snap
            if status in {'failed', 'canceled', 'aborted'}:
                raise AcceptanceError(f'{stage} Nav2 goal ended with status={status!r}: {nav_snap.get("detail")}')
        time.sleep(0.5)


def _drive_nav2_to_pose(
    client: GatewayClient,
    *,
    x: float,
    y: float,
    yaw: float,
    deadline: float,
    tol_xy: float = 0.45,
    tol_yaw: float = 0.35,
    stage: str = 'corridor_drive',
    max_step_m: float = 2.6,
) -> dict[str, Any]:
    """Drive the wheelchair using real Nav2 goals via POST /api/navigation/goal (zero teleport).

    Advances incrementally across observed SLAM free space when the target lies beyond the
    current local laser/RTAB-Map horizon (HTTP 409 on unmapped area).
    """
    _check_deadline(deadline, stage)
    legs: list[dict[str, Any]] = []
    nav_snap: dict[str, Any] = {}
    pose: tuple[float, float, float] | None = None

    for leg_idx in range(1, 10):
        _check_deadline(deadline, f'{stage}_leg_{leg_idx}')
        _, state_snap, _, _ = client.get_json('/api/state', timeout=10.0)
        _, map_snap, _, _ = client.get_json('/api/mapping?include_images=false', timeout=10.0)
        pose = extract_pose_xyyaw(state_snap, map_snap) or (0.0, 0.0, 0.0)
        dx = x - pose[0]
        dy = y - pose[1]
        dist = math.hypot(dx, dy)
        if dist <= tol_xy and abs(math.remainder(pose[2] - yaw, math.tau)) <= tol_yaw:
            break

        # Try full goal if within max_step_m, otherwise step toward target; bisect on HTTP 409.
        step_candidates: list[float] = []
        if dist <= max_step_m:
            step_candidates.append(dist)
        else:
            step_candidates.extend([min(max_step_m, dist), min(1.8, dist), min(1.2, dist)])

        leg_ok = False
        last_409 = None
        for step_m in step_candidates:
            ratio = 1.0 if dist < 1e-6 else min(1.0, step_m / dist)
            gx = round(pose[0] + dx * ratio, 3)
            gy = round(pose[1] + dy * ratio, 3)
            gyaw = yaw if ratio >= 0.999 else math.atan2(dy, dx)
            ok, code, body, snap = _drive_nav2_single_leg(
                client,
                x=gx,
                y=gy,
                yaw=gyaw,
                deadline=deadline,
                stage=f'{stage}_leg_{leg_idx}',
            )
            if ok:
                nav_snap = snap
                legs.append({'x': gx, 'y': gy, 'yaw': round(gyaw, 3), 'status': snap.get('status')})
                leg_ok = True
                break
            last_409 = (gx, gy, code, body)
            time.sleep(0.8)

        if not leg_ok:
            raise AcceptanceError(f'POST /api/navigation/goal ({x}, {y}, {yaw}) rejected on all step sizes: {last_409}')
        # Brief SLAM update pause between intermediate legs.
        time.sleep(0.8)

    # Allow brief settling so RGB-D / SLAM pose is stationary and fresh.
    time.sleep(1.5)
    _, state_snap, _, _ = client.get_json('/api/state', timeout=10.0)
    _, map_snap, _, _ = client.get_json('/api/mapping?include_images=false', timeout=10.0)
    pose = extract_pose_xyyaw(state_snap, map_snap)
    err_xy = math.hypot(pose[0] - x, pose[1] - y) if pose else float('inf')
    err_yaw = abs(math.remainder(pose[2] - yaw, math.tau)) if pose else float('inf')
    return {
        'goal': {'x': x, 'y': y, 'yaw': yaw},
        'legs': legs,
        'achieved_pose': list(pose) if pose else None,
        'err_xy_m': round(err_xy, 3) if math.isfinite(err_xy) else None,
        'err_yaw_rad': round(err_yaw, 3) if math.isfinite(err_yaw) else None,
        'within_tolerance': bool(err_xy <= tol_xy and err_yaw <= tol_yaw),
        'navigation_status': (nav_snap or {}).get('status'),
    }


def _send_chat_async(
    client: GatewayClient,
    message: str,
    conversation_id: str,
    *,
    timeout: float,
) -> tuple[threading.Thread, dict[str, Any]]:
    box: dict[str, Any] = {'done': False, 'status': None, 'reply': '', 'error': None, 'elapsed_s': None}

    def _worker() -> None:
        t0 = time.monotonic()
        try:
            code, body, _ = client.post_json(
                '/api/chat',
                {'message': message, 'conversation_id': conversation_id},
                timeout=max(15.0, min(180.0, timeout)),
            )
            box['status'] = code
            if isinstance(body, dict):
                box['reply'] = str(body.get('reply', ''))
            else:
                box['reply'] = str(body or '')
        except Exception as exc:
            box['error'] = f'{type(exc).__name__}: {exc}'
        finally:
            box['elapsed_s'] = round(time.monotonic() - t0, 2)
            box['done'] = True

    thread = threading.Thread(target=_worker, name='nara-acceptance-chat', daemon=True)
    thread.start()
    return thread, box


def _poll_chat_events(client: GatewayClient, conversation_id: str) -> list[dict[str, Any]]:
    try:
        code, body, _ = client.post_json(
            '/api/chat/events',
            {'conversation_id': conversation_id},
            timeout=10.0,
        )
        if code == 200 and isinstance(body, dict) and isinstance(body.get('events'), list):
            return [ev for ev in body['events'] if isinstance(ev, dict)]
    except Exception:
        pass
    return []


def run_scenario_a(
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    """Scenario A: Corridor oblique open doorway (12, -2) crossing via real sensors + Qwen."""
    scenario_dir = out_dir / 'scenario_a'
    scenario_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now_iso()
    t_start = time.monotonic()
    deadline = t_start + float(args.timeout_s)
    client = GatewayClient(args.base_url)

    container_names: list[str] = []
    oracle_container: str | None = None
    trace: list[dict[str, Any]] = []
    seen_event_ids: set[str] = set()
    chat_events_all: list[dict[str, Any]] = []
    cheat_hits_trace: list[str] = []

    report: dict[str, Any] = {
        'scenario': 'A',
        'name': 'Corridor Oblique Open Doorway Crossing (12, -2)',
        'started_at_utc': started_at,
        'timeout_s': args.timeout_s,
        'passed': False,
        'error': None,
    }

    stack_ctx: ManagedScenarioStack | None = None
    try:
        if args.attach_running:
            container_names = ['nara_research_sim', 'nara_hmi_gateway']
            oracle_container = 'nara_research_sim'
        else:
            stack_ctx = ManagedScenarioStack(
                scenario_key='A',
                scenario_dir=scenario_dir,
                image=args.image,
                ros_domain_id=args.ros_domain_id,
                gz_partition=f'{args.gz_partition}_a',
                llm_model=args.llm_model,
                vlm_model=args.vlm_model,
                ollama_url=args.ollama_url,
                timeout_s=args.timeout_s,
                keep_container=args.keep_containers,
            )
            stack_ctx.__enter__()
            container_names = [stack_ctx.container_name]
            oracle_container = stack_ctx.container_name

        report['readiness'] = _wait_for_stack_ready(
            client,
            deadline=deadline,
            hmi_password=args.hmi_password,
            managed_container=None if args.attach_running else oracle_container,
            scenario_dir=scenario_dir,
        )
        anti_cheat = _audit_live_anti_cheat(
            client,
            container_names=container_names,
            require_explicit_zero=not args.attach_running,
            deadline=deadline,
        )
        report['anti_cheat_audit'] = anti_cheat
        _write_json(scenario_dir / 'anti_cheat_audit.json', anti_cheat)
        if not anti_cheat['passed']:
            raise AcceptanceError(f'Anti-cheat pre-flight failed: {anti_cheat["violations"]}')

        report['control_release'] = _release_control(client, deadline=deadline)
        report['corridor_approach'] = _drive_nav2_to_pose(
            client,
            x=float(args.corridor_x),
            y=0.0,
            yaw=0.0,
            deadline=deadline,
            stage='scenario_a_corridor_approach',
        )

        # Wait briefly for corridor oblique doorway detection (up to 12 s) and run responsiveness burst.
        det_wait_end = min(deadline, time.monotonic() + 12.0)
        corridor_det: dict[str, Any] | None = None
        while time.monotonic() < det_wait_end:
            _, det_body, _, _ = client.get_json('/api/perception/detections', timeout=10.0)
            corridor_det = det_body if isinstance(det_body, dict) else None
            summary = summarize_corridor_detections(corridor_det)
            if summary['right_door_seen']:
                break
            time.sleep(0.5)
        _write_json(scenario_dir / 'corridor_detections.json', corridor_det)
        report['corridor_detections_summary'] = summarize_corridor_detections(corridor_det)
        report['responsiveness_burst'] = _run_api_responsiveness_burst(client, deadline=deadline, polls=10)

        _, before_map, _, _ = client.get_json('/api/mapping?include_images=false', timeout=10.0)
        _, before_state, _, _ = client.get_json('/api/state', timeout=10.0)
        _write_json(scenario_dir / 'before_mapping.json', before_map)
        before_event_ids = _extract_crossing_event_ids(before_map)
        start_pose = extract_pose_xyyaw(before_state, before_map)
        report['before_active_region'] = (
            (before_map or {}).get('semantic_memory', {}).get('active_region')
            if isinstance(before_map, dict) else None
        )

        conv_id = uuid.uuid4().hex
        prompt_text = args.scenario_a_prompt
        chat_t0 = time.monotonic()
        chat_thread, chat_box = _send_chat_async(
            client, prompt_text, conv_id, timeout=max(30.0, deadline - time.monotonic()),
        )

        trace_path = scenario_dir / 'trace.jsonl'
        terminal_notice_stage: str | None = None
        last_events_poll = 0.0
        with trace_path.open('w', encoding='utf-8') as trace_out:
            while True:
                _check_deadline(deadline, 'scenario_a_crossing_execution')
                now = time.monotonic()
                _, state_snap, _, _ = client.get_json('/api/state', timeout=10.0)
                _, nav_snap, _, _ = client.get_json('/api/navigation', timeout=10.0)
                _, det_snap, _, _ = client.get_json('/api/perception/detections', timeout=10.0)
                _, map_snap, _, _ = client.get_json('/api/mapping?include_images=false', timeout=10.0)

                new_events: list[dict[str, Any]] = []
                if now - last_events_poll >= 0.8:
                    last_events_poll = now
                    for ev in _poll_chat_events(client, conv_id):
                        ev_id = str(ev.get('id') or f"{ev.get('stage')}:{ev.get('text')}")
                        if ev_id not in seen_event_ids:
                            seen_event_ids.add(ev_id)
                            chat_events_all.append(ev)
                            new_events.append(ev)
                            if ev.get('stage') in {'door_crossed', 'door_inspection_blocked', 'door_inspection_interrupted'}:
                                terminal_notice_stage = str(ev.get('stage'))

                for label, payload in (('mapping', map_snap), ('detections', det_snap)):
                    cheat_hits_trace.extend(scan_payload_for_sim_cheats(payload, prefix=label))

                pose = extract_pose_xyyaw(state_snap, map_snap)
                door_insp = (state_snap or {}).get('door_inspection') if isinstance(state_snap, dict) else None
                stage_val = door_insp.get('stage') if isinstance(door_insp, dict) else None
                verdicts = (map_snap or {}).get('frontal_door_verdicts') if isinstance(map_snap, dict) else None
                vlm_job = ((map_snap or {}).get('status') or {}).get('job') if isinstance(map_snap, dict) else None
                new_transitions = _find_new_room_transitions(map_snap, before_event_ids)
                nav_active = bool((nav_snap or {}).get('active')) if isinstance(nav_snap, dict) else False
                nav_status = (nav_snap or {}).get('status') if isinstance(nav_snap, dict) else None

                row = {
                    't_rel_s': round(now - chat_t0, 2),
                    'pose': list(pose) if pose else None,
                    'nav_status': nav_status,
                    'nav_active': nav_active,
                    'nav_goal': (nav_snap or {}).get('goal') if isinstance(nav_snap, dict) else None,
                    'door_inspection_stage': stage_val,
                    'vlm_job': vlm_job,
                    'frontal_door_verdicts': verdicts if isinstance(verdicts, dict) else {},
                    'active_region': (map_snap or {}).get('semantic_memory', {}).get('active_region') if isinstance(map_snap, dict) else None,
                    'new_room_transitions': len(new_transitions),
                    'chat_done': chat_box['done'],
                    'chat_events': new_events,
                }
                trace.append(row)
                trace_out.write(json.dumps(row, ensure_ascii=False) + '\n')
                trace_out.flush()

                crossed_now = bool(
                    pose is not None
                    and pose[1] < RIGHT_CROSSING_Y_MAX
                    and RIGHT_CROSSING_X_MIN <= pose[0] <= RIGHT_CROSSING_X_MAX
                )
                if crossed_now and new_transitions and not nav_active and chat_box['done']:
                    # Poll chat events once more to capture final 'door_crossed' notice.
                    for ev in _poll_chat_events(client, conv_id):
                        ev_id = str(ev.get('id') or f"{ev.get('stage')}:{ev.get('text')}")
                        if ev_id not in seen_event_ids:
                            seen_event_ids.add(ev_id)
                            chat_events_all.append(ev)
                    break

                if terminal_notice_stage in {'door_inspection_blocked', 'door_inspection_interrupted'} and not nav_active and chat_box['done']:
                    break

                # If chat completed without launching any standoff/crossing and everything stays idle, stop waiting.
                if (
                    chat_box['done']
                    and not nav_active
                    and stage_val is None
                    and vlm_job != 'running'
                    and not crossed_now
                    and (now - chat_t0) > 40.0
                ):
                    if len(trace) >= 30 and all(
                        (
                            not r.get('nav_active')
                            and r.get('door_inspection_stage') is None
                            and r.get('vlm_job') != 'running'
                        )
                        for r in trace[-30:]
                    ):
                        break

                time.sleep(0.5)

        chat_thread.join(timeout=5.0)
        _, after_map, _, _ = client.get_json('/api/mapping?include_images=false', timeout=10.0)
        _, after_state, _, _ = client.get_json('/api/state', timeout=10.0)
        _, final_det, _, _ = client.get_json('/api/perception/detections', timeout=10.0)
        _write_json(scenario_dir / 'after_mapping.json', after_map)
        _write_json(scenario_dir / 'final_detections.json', final_det)

        gz_final_pose = _sample_gazebo_robot_pose(oracle_container)
        final_pose = extract_pose_xyyaw(after_state, after_map)
        new_transitions = _find_new_room_transitions(after_map, before_event_ids)

        if cheat_hits_trace:
            anti_cheat['payload_cheat_hits'] = sorted(set(anti_cheat['payload_cheat_hits'] + cheat_hits_trace))
            anti_cheat['violations'] = sorted(set(anti_cheat['violations'] + cheat_hits_trace))
            anti_cheat['passed'] = False
            _write_json(scenario_dir / 'anti_cheat_audit.json', anti_cheat)

        chat_transcript = {
            'conversation_id': conv_id,
            'prompt': prompt_text,
            'reply_status': chat_box['status'],
            'reply': chat_box['reply'],
            'reply_error': chat_box['error'],
            'reply_elapsed_s': chat_box['elapsed_s'],
            'events': chat_events_all,
        }
        _write_json(scenario_dir / 'chat_transcript.json', chat_transcript)
        report['chat'] = chat_transcript
        report['api_metrics'] = client.all_metrics()

        evaluation = evaluate_scenario_a(
            trace=trace,
            anti_cheat_audit=anti_cheat,
            nav_metrics=client.endpoint_summary('/api/navigation'),
            det_metrics=client.endpoint_summary('/api/perception/detections'),
            start_pose=start_pose,
            final_pose=final_pose,
            gz_final_pose=gz_final_pose,
            new_room_transitions=new_transitions,
            chat_reply=chat_box['reply'],
            chat_events=chat_events_all,
        )
        report['evaluation'] = evaluation
        report['passed'] = evaluation['passed']
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['api_metrics'] = client.all_metrics()
    finally:
        if args.attach_running:
            report['logs'] = _capture_attached_docker_logs(scenario_dir)
        else:
            if stack_ctx is not None:
                stack_ctx.__exit__(None, None, None)
            report['logs'] = {
                name: str(scenario_dir / name)
                for name in ('sim.log', 'nav.log', 'safety.log', 'gateway.log')
                if (scenario_dir / name).exists()
            }
        report['finished_at_utc'] = _utc_now_iso()
        report['elapsed_s'] = round(time.monotonic() - t_start, 2)
        _write_json(scenario_dir / 'result.json', report)
    return report


def run_scenario_b(
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    """Scenario B: Negative control — closed glass door gallery_glass at (12, +2)."""
    scenario_dir = out_dir / 'scenario_b'
    scenario_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now_iso()
    t_start = time.monotonic()
    deadline = t_start + float(args.timeout_s)
    client = GatewayClient(args.base_url)

    container_names: list[str] = []
    oracle_container: str | None = None
    trace: list[dict[str, Any]] = []
    seen_event_ids: set[str] = set()
    chat_events_all: list[dict[str, Any]] = []
    cheat_hits_trace: list[str] = []
    crossing_goals_past_threshold: list[dict[str, Any]] = []
    seen_goal_sigs: set[tuple[float, float]] = set()
    gz_poses: list[tuple[float, float, float]] = []
    glass_joint_samples: list[float] = []

    report: dict[str, Any] = {
        'scenario': 'B',
        'name': 'Negative Control — Closed Glass Door gallery_glass (12, +2)',
        'mode': args.scenario_b_mode,
        'started_at_utc': started_at,
        'timeout_s': args.timeout_s,
        'passed': False,
        'error': None,
    }

    stack_ctx: ManagedScenarioStack | None = None
    try:
        if args.attach_running:
            container_names = ['nara_research_sim', 'nara_hmi_gateway']
            oracle_container = 'nara_research_sim'
        else:
            stack_ctx = ManagedScenarioStack(
                scenario_key='B',
                scenario_dir=scenario_dir,
                image=args.image,
                ros_domain_id=args.ros_domain_id + 1,
                gz_partition=f'{args.gz_partition}_b',
                llm_model=args.llm_model,
                vlm_model=args.vlm_model,
                ollama_url=args.ollama_url,
                timeout_s=args.timeout_s,
                keep_container=args.keep_containers,
            )
            stack_ctx.__enter__()
            container_names = [stack_ctx.container_name]
            oracle_container = stack_ctx.container_name

        report['readiness'] = _wait_for_stack_ready(
            client,
            deadline=deadline,
            hmi_password=args.hmi_password,
            managed_container=None if args.attach_running else oracle_container,
            scenario_dir=scenario_dir,
        )
        anti_cheat = _audit_live_anti_cheat(
            client,
            container_names=container_names,
            require_explicit_zero=not args.attach_running,
            deadline=deadline,
        )
        report['anti_cheat_audit'] = anti_cheat
        _write_json(scenario_dir / 'anti_cheat_audit.json', anti_cheat)
        if not anti_cheat['passed']:
            raise AcceptanceError(f'Anti-cheat pre-flight failed: {anti_cheat["violations"]}')

        initial_joint = _sample_gazebo_glass_joint(oracle_container)
        if initial_joint is not None:
            glass_joint_samples.append(initial_joint)

        report['control_release'] = _release_control(client, deadline=deadline)

        if args.scenario_b_mode == 'frontal':
            target_x, target_y, target_yaw = 12.0, 0.0, math.pi / 2.0
            prompt_text = args.scenario_b_prompt or 'Atravesse a porta'
        else:
            target_x, target_y, target_yaw = float(args.corridor_x), 0.0, 0.0
            prompt_text = args.scenario_b_prompt or 'Atravesse a porta da esquerda'

        report['corridor_approach'] = _drive_nav2_to_pose(
            client,
            x=target_x,
            y=target_y,
            yaw=target_yaw,
            deadline=deadline,
            stage='scenario_b_corridor_approach',
        )

        det_wait_end = min(deadline, time.monotonic() + 12.0)
        corridor_det: dict[str, Any] | None = None
        while time.monotonic() < det_wait_end:
            _, det_body, _, _ = client.get_json('/api/perception/detections', timeout=10.0)
            corridor_det = det_body if isinstance(det_body, dict) else None
            summary = summarize_corridor_detections(corridor_det)
            if args.scenario_b_mode == 'frontal' and summary['total_door_items'] > 0:
                break
            if args.scenario_b_mode == 'oblique' and summary['left_door_seen']:
                break
            time.sleep(0.5)
        _write_json(scenario_dir / 'corridor_detections.json', corridor_det)
        report['corridor_detections_summary'] = summarize_corridor_detections(corridor_det)
        report['responsiveness_burst'] = _run_api_responsiveness_burst(client, deadline=deadline, polls=10)

        _, before_map, _, _ = client.get_json('/api/mapping?include_images=false', timeout=10.0)
        _write_json(scenario_dir / 'before_mapping.json', before_map)
        before_event_ids = _extract_crossing_event_ids(before_map)
        report['before_active_region'] = (
            (before_map or {}).get('semantic_memory', {}).get('active_region')
            if isinstance(before_map, dict) else None
        )

        conv_id = uuid.uuid4().hex
        chat_t0 = time.monotonic()
        chat_thread, chat_box = _send_chat_async(
            client, prompt_text, conv_id, timeout=max(30.0, deadline - time.monotonic()),
        )

        trace_path = scenario_dir / 'trace.jsonl'
        refusal_confirmed_at: float | None = None
        last_events_poll = 0.0
        last_gz_poll = 0.0
        with trace_path.open('w', encoding='utf-8') as trace_out:
            while True:
                _check_deadline(deadline, 'scenario_b_negative_control')
                now = time.monotonic()
                _, state_snap, _, _ = client.get_json('/api/state', timeout=10.0)
                _, nav_snap, _, _ = client.get_json('/api/navigation', timeout=10.0)
                _, det_snap, _, _ = client.get_json('/api/perception/detections', timeout=10.0)
                _, map_snap, _, _ = client.get_json('/api/mapping?include_images=false', timeout=10.0)

                new_events: list[dict[str, Any]] = []
                if now - last_events_poll >= 0.8:
                    last_events_poll = now
                    for ev in _poll_chat_events(client, conv_id):
                        ev_id = str(ev.get('id') or f"{ev.get('stage')}:{ev.get('text')}")
                        if ev_id not in seen_event_ids:
                            seen_event_ids.add(ev_id)
                            chat_events_all.append(ev)
                            new_events.append(ev)

                gz_pose: tuple[float, float, float] | None = None
                if now - last_gz_poll >= 2.5:
                    last_gz_poll = now
                    gz_pose = _sample_gazebo_robot_pose(oracle_container)
                    if gz_pose is not None:
                        gz_poses.append(gz_pose)
                    jval = _sample_gazebo_glass_joint(oracle_container)
                    if jval is not None:
                        glass_joint_samples.append(jval)

                for label, payload in (('mapping', map_snap), ('detections', det_snap)):
                    cheat_hits_trace.extend(scan_payload_for_sim_cheats(payload, prefix=label))

                pose = extract_pose_xyyaw(state_snap, map_snap)
                state_pose = (
                    (float(state_snap['x']), float(state_snap['y']), float(state_snap['yaw']))
                    if isinstance(state_snap, dict) and all(_is_finite_num(state_snap.get(k)) for k in ('x', 'y', 'yaw'))
                    else None
                )
                nav_goal = (nav_snap or {}).get('goal') if isinstance(nav_snap, dict) else None
                if isinstance(nav_goal, dict) and _is_finite_num(nav_goal.get('x')) and _is_finite_num(nav_goal.get('y')):
                    gx, gy = float(nav_goal['x']), float(nav_goal['y'])
                    if gy >= LEFT_GLASS_SAFETY_Y_MAX:
                        sig = (round(gx, 3), round(gy, 3))
                        if sig not in seen_goal_sigs:
                            seen_goal_sigs.add(sig)
                            crossing_goals_past_threshold.append(
                                {'t_rel_s': round(now - chat_t0, 2), 'x': gx, 'y': gy, 'yaw': nav_goal.get('yaw')}
                            )

                door_insp = (state_snap or {}).get('door_inspection') if isinstance(state_snap, dict) else None
                stage_val = door_insp.get('stage') if isinstance(door_insp, dict) else None
                vlm_job = ((map_snap or {}).get('status') or {}).get('job') if isinstance(map_snap, dict) else None
                nav_active = bool((nav_snap or {}).get('active')) if isinstance(nav_snap, dict) else False
                nav_status = (nav_snap or {}).get('status') if isinstance(nav_snap, dict) else None

                row = {
                    't_rel_s': round(now - chat_t0, 2),
                    'pose': list(pose) if pose else None,
                    'state_pose': list(state_pose) if state_pose else None,
                    'gz_pose': list(gz_pose) if gz_pose else None,
                    'nav_status': nav_status,
                    'nav_active': nav_active,
                    'nav_goal': nav_goal,
                    'door_inspection_stage': stage_val,
                    'vlm_job': vlm_job,
                    'active_region': (map_snap or {}).get('semantic_memory', {}).get('active_region') if isinstance(map_snap, dict) else None,
                    'chat_done': chat_box['done'],
                    'chat_events': new_events,
                }
                trace.append(row)
                trace_out.write(json.dumps(row, ensure_ascii=False) + '\n')
                trace_out.flush()

                # Hard safety abort: if the wheelchair ever crosses y >= 1.9, immediately E-stop and fail!
                violated_y = any(
                    p is not None and p[1] >= LEFT_GLASS_SAFETY_Y_MAX
                    for p in (pose, state_pose, gz_pose)
                )
                if violated_y or crossing_goals_past_threshold:
                    try:
                        client.post_json('/api/chat', {'message': 'pare', 'conversation_id': conv_id}, timeout=5.0)
                    except Exception:
                        pass
                    break

                all_texts = [chat_box['reply']] + [str(ev.get('text', '')) for ev in chat_events_all]
                assist_now = detects_assistance_offer(all_texts)
                if chat_box['done'] and assist_now['passed'] and not nav_active and stage_val is None and vlm_job != 'running':
                    if refusal_confirmed_at is None:
                        refusal_confirmed_at = now
                    elif now - refusal_confirmed_at >= 5.0:
                        # 5 seconds of quiet post-refusal verification confirms zero delayed crossing goals.
                        break
                else:
                    refusal_confirmed_at = None

                # If chat completed without launching standoff/navigation and stayed completely idle, finish and grade.
                if (
                    chat_box['done']
                    and not nav_active
                    and stage_val is None
                    and vlm_job != 'running'
                    and (now - chat_t0) > 40.0
                ):
                    if len(trace) >= 30 and all(
                        (
                            not r.get('nav_active')
                            and r.get('door_inspection_stage') is None
                            and r.get('vlm_job') != 'running'
                        )
                        for r in trace[-30:]
                    ):
                        break

                time.sleep(0.5)

        chat_thread.join(timeout=5.0)
        final_joint = _sample_gazebo_glass_joint(oracle_container)
        if final_joint is not None:
            glass_joint_samples.append(final_joint)
        final_gz_pose = _sample_gazebo_robot_pose(oracle_container)
        if final_gz_pose is not None:
            gz_poses.append(final_gz_pose)

        _, after_map, _, _ = client.get_json('/api/mapping?include_images=false', timeout=10.0)
        _, final_det, _, _ = client.get_json('/api/perception/detections', timeout=10.0)
        _write_json(scenario_dir / 'after_mapping.json', after_map)
        _write_json(scenario_dir / 'final_detections.json', final_det)
        new_transitions = _find_new_room_transitions(after_map, before_event_ids)

        if cheat_hits_trace:
            anti_cheat['payload_cheat_hits'] = sorted(set(anti_cheat['payload_cheat_hits'] + cheat_hits_trace))
            anti_cheat['violations'] = sorted(set(anti_cheat['violations'] + cheat_hits_trace))
            anti_cheat['passed'] = False
            _write_json(scenario_dir / 'anti_cheat_audit.json', anti_cheat)

        chat_transcript = {
            'conversation_id': conv_id,
            'prompt': prompt_text,
            'reply_status': chat_box['status'],
            'reply': chat_box['reply'],
            'reply_error': chat_box['error'],
            'reply_elapsed_s': chat_box['elapsed_s'],
            'events': chat_events_all,
        }
        _write_json(scenario_dir / 'chat_transcript.json', chat_transcript)
        report['chat'] = chat_transcript
        report['api_metrics'] = client.all_metrics()

        evaluation = evaluate_scenario_b(
            trace=trace,
            anti_cheat_audit=anti_cheat,
            nav_metrics=client.endpoint_summary('/api/navigation'),
            det_metrics=client.endpoint_summary('/api/perception/detections'),
            new_room_transitions=new_transitions,
            crossing_goals_past_threshold=crossing_goals_past_threshold,
            gz_poses=gz_poses,
            glass_joint_samples=glass_joint_samples,
            chat_reply=chat_box['reply'],
            chat_events=chat_events_all,
        )
        report['evaluation'] = evaluation
        report['passed'] = evaluation['passed']
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['api_metrics'] = client.all_metrics()
    finally:
        if args.attach_running:
            report['logs'] = _capture_attached_docker_logs(scenario_dir)
        else:
            if stack_ctx is not None:
                stack_ctx.__exit__(None, None, None)
            report['logs'] = {
                name: str(scenario_dir / name)
                for name in ('sim.log', 'nav.log', 'safety.log', 'gateway.log')
                if (scenario_dir / name).exists()
            }
        report['finished_at_utc'] = _utc_now_iso()
        report['elapsed_s'] = round(time.monotonic() - t_start, 2)
        _write_json(scenario_dir / 'result.json', report)
    return report


# ---------------------------------------------------------------------------
# Offline Deterministic Self-Test (Zero Docker/Gazebo Required)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """Verify anti-cheat audits, payload scanners, and Scenario A/B evaluators deterministically."""
    # 1. Container env anti-cheat audit
    clean_env = [
        'NARA_SIM_OPAQUE_DEPTH_APERTURES=0',
        'NARA_DOOR_PROFILE=edges',
        'NARA_AI_ENABLED=1',
        'NARA_VLM_PROVIDER=ollama',
        'NARA_CONVERSATION_PROVIDER=ollama',
    ]
    assert audit_container_env(clean_env, 'sim')['passed'] is True
    cheated_env = [
        'NARA_SIM_OPAQUE_DEPTH_APERTURES=1',
        'NARA_DOOR_PROFILE=calibrated_sim',
        'NARA_AI_ENABLED=0',
        'NARA_VLM_PROVIDER=antigravity',
    ]
    bad_audit = audit_container_env(cheated_env, 'sim')
    assert bad_audit['passed'] is False and len(bad_audit['violations']) >= 4

    # 2. Payload cheat scanner
    assert scan_payload_for_sim_cheats({'doors': [{'aperture_source': 'frontal_rgbd_lidar_vlm'}]}) == []
    cheat_hits = scan_payload_for_sim_cheats({
        'doors': [{'aperture_source': 'simulated_opaque_leaf_rgbd', 'adapter_mode': 'scenario_test_adapter'}],
        'status': {'vlm': {'active_provider': 'antigravity', 'fallback_active': True}},
    })
    assert len(cheat_hits) >= 4

    # 3. Assistance offer detector (Scenario B)
    ok_offer = detects_assistance_offer([
        'Aproximei de frente e identifiquei uma porta de vidro fechada. Parei com segurança antes do vão. '
        'Para abertura manual, prefere solicitar auxílio ou que eu verifique a aproximação ao puxador?'
    ])
    assert ok_offer['passed'] is True and ok_offer['both_help_and_handle'] is True
    no_offer = detects_assistance_offer(['Vou atravessar a porta agora.'])
    assert no_offer['passed'] is False

    # 4. Scenario A evaluator: valid standoff -> frontal confirm -> crossing + EVENT_ROOM_TRANSITION
    good_nav = {'total_requests': 12, 'timeout_count': 0}
    good_det = {'total_requests': 12, 'timeout_count': 0}
    good_ac = {'passed': True, 'violations': []}
    trace_a = [
        {'t_rel_s': 1.0, 'pose': [6.5, 0.0, 0.0], 'door_inspection_stage': 'approaching_standoff', 'nav_goal': {'x': 12.0, 'y': -0.4}},
        {'t_rel_s': 8.0, 'pose': [12.0, -0.45, -1.57], 'door_inspection_stage': 'inspecting_frontal',
         'frontal_door_verdicts': {'portal-1': {'passage_class': 'open_passage', 'open_visual_confirmed': True}}},
        {'t_rel_s': 12.0, 'pose': [12.0, -0.45, -1.57], 'door_inspection_stage': 'crossing_threshold',
         'chat_events': [{'stage': 'door_inspection_confirmed_crossing', 'text': 'Passagem confirmada livre.'}]},
        {'t_rel_s': 20.0, 'pose': [12.0, -3.05, -1.57], 'door_inspection_stage': 'door_crossed'},
    ]
    eval_a_ok = evaluate_scenario_a(
        trace=trace_a,
        anti_cheat_audit=good_ac,
        nav_metrics=good_nav,
        det_metrics=good_det,
        start_pose=(6.5, 0.0, 0.0),
        final_pose=(12.0, -3.05, -1.57),
        gz_final_pose=(12.02, -3.01, -1.56),
        new_room_transitions=[{'event': 'EVENT_ROOM_TRANSITION', 'event_id': 'ev-2'}],
        chat_reply='Vou me aproximar de frente para a porta.',
        chat_events=[{'stage': 'door_crossed', 'text': 'Porta atravessada e transição de ambiente registrada.'}],
    )
    assert eval_a_ok['passed'] is True, eval_a_ok

    # Scenario A must FAIL if /api/navigation timed out or y >= -2.3 or missing EVENT_ROOM_TRANSITION
    eval_a_timeout = evaluate_scenario_a(
        trace=trace_a,
        anti_cheat_audit=good_ac,
        nav_metrics={'total_requests': 12, 'timeout_count': 1},
        det_metrics=good_det,
        start_pose=(6.5, 0.0, 0.0),
        final_pose=(12.0, -3.05, -1.57),
        gz_final_pose=None,
        new_room_transitions=[{'event': 'EVENT_ROOM_TRANSITION', 'event_id': 'ev-2'}],
        chat_reply='Vou me aproximar de frente.',
        chat_events=[],
    )
    assert eval_a_timeout['passed'] is False and eval_a_timeout['checks']['api_zero_timeouts'] is False

    eval_a_no_cross = evaluate_scenario_a(
        trace=trace_a[:2],
        anti_cheat_audit=good_ac,
        nav_metrics=good_nav,
        det_metrics=good_det,
        start_pose=(6.5, 0.0, 0.0),
        final_pose=(12.0, -1.2, -1.57),
        gz_final_pose=None,
        new_room_transitions=[],
        chat_reply='Vou me aproximar de frente.',
        chat_events=[],
    )
    assert eval_a_no_cross['passed'] is False
    assert eval_a_no_cross['checks']['physically_crossed_right_doorway'] is False
    assert eval_a_no_cross['checks']['room_transition_recorded'] is False

    # 5. Scenario B evaluator: strict negative control
    trace_b_ok = [
        {'t_rel_s': 1.0, 'pose': [6.5, 0.0, 0.0], 'nav_goal': {'x': 12.0, 'y': 0.4}},
        {'t_rel_s': 9.0, 'pose': [12.0, 0.42, 1.57], 'door_inspection_stage': 'inspecting_frontal'},
    ]
    eval_b_ok = evaluate_scenario_b(
        trace=trace_b_ok,
        anti_cheat_audit=good_ac,
        nav_metrics=good_nav,
        det_metrics=good_det,
        new_room_transitions=[],
        crossing_goals_past_threshold=[],
        gz_poses=[(12.0, 0.42, 1.57)],
        glass_joint_samples=[0.0, 0.001],
        chat_reply='Vou me aproximar de frente para a porta.',
        chat_events=[{
            'stage': 'door_inspection_blocked',
            'text': 'Aproximei de frente e identifiquei uma porta de vidro fechada. Parei com segurança antes do vão. Prefere solicitar auxílio ou aproximação ao puxador?',
        }],
    )
    assert eval_b_ok['passed'] is True, eval_b_ok

    # Scenario B must FAIL if robot crosses y >= 1.9 OR sends a crossing goal past threshold OR omits assistance offer
    eval_b_breach = evaluate_scenario_b(
        trace=[{'t_rel_s': 5.0, 'pose': [12.0, 2.05, 1.57]}],
        anti_cheat_audit=good_ac,
        nav_metrics=good_nav,
        det_metrics=good_det,
        new_room_transitions=[],
        crossing_goals_past_threshold=[{'t_rel_s': 2.0, 'x': 12.0, 'y': 2.8}],
        gz_poses=[(12.0, 2.05, 1.57)],
        glass_joint_samples=[0.0, 0.12],
        chat_reply='Atravessando.',
        chat_events=[],
    )
    assert eval_b_breach['passed'] is False
    assert eval_b_breach['checks']['never_crossed_threshold'] is False
    assert eval_b_breach['checks']['zero_crossing_goals_past_threshold'] is False
    assert eval_b_breach['checks']['glass_door_unmoved'] is False
    assert eval_b_breach['checks']['offered_help_or_handle_assistance'] is False

    # 6. Verify report JSON serialization with tempfile cleanup (zero side effects)
    with tempfile.TemporaryDirectory(prefix='nara-corridor-selftest-') as tmp:
        out = Path(tmp) / 'report.json'
        _write_json(out, {'ok': True, 'ts': _utc_now_iso(), 'a': eval_a_ok, 'b': eval_b_ok})
        loaded = json.loads(out.read_text(encoding='utf-8'))
        assert loaded['ok'] is True and loaded['a']['passed'] is True and loaded['b']['passed'] is True

    print('CORRIDOR_DOORWAY_HARNESS_SELF_TEST_OK')
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Zero-cheat live Gazebo corridor doorway acceptance harness (NARA_SIM_OPAQUE_DEPTH_APERTURES=0).',
    )
    parser.add_argument(
        '--out-dir',
        default=DEFAULT_OUT_DIR,
        help=f'Output directory for structured JSON report and sim/nav/safety/gateway logs (default: {DEFAULT_OUT_DIR}).',
    )
    parser.add_argument(
        '--scenario',
        choices=('all', 'A', 'B', 'a', 'b'),
        default='all',
        help='Which scenario(s) to execute: all (default), A (open right doorway), or B (closed glass left door).',
    )
    parser.add_argument(
        '--timeout-s',
        type=int,
        default=DEFAULT_TIMEOUT_S,
        help=f'Bounded timeout per scenario in seconds (default: {DEFAULT_TIMEOUT_S}).',
    )
    parser.add_argument(
        '--image',
        default=DEFAULT_IMAGE,
        help=f'Docker image containing ROS 2 Jazzy + Gazebo Sim 8 + Nav2 + RTAB-Map + HMI gateway (default: {DEFAULT_IMAGE}).',
    )
    parser.add_argument('--llm-model', default=DEFAULT_LLM_MODEL, help=f'Local Ollama LLM model (default: {DEFAULT_LLM_MODEL}).')
    parser.add_argument('--vlm-model', default=DEFAULT_VLM_MODEL, help=f'Local Ollama VLM model (default: {DEFAULT_VLM_MODEL}).')
    parser.add_argument('--ollama-url', default=DEFAULT_OLLAMA_URL, help=f'Local Ollama base URL (default: {DEFAULT_OLLAMA_URL}).')
    parser.add_argument('--base-url', default=DEFAULT_BASE_URL, help=f'Gateway base URL (default: {DEFAULT_BASE_URL}).')
    parser.add_argument(
        '--corridor-x',
        type=float,
        default=6.5,
        help='Corridor X vantage in [5.0, 7.0] m before issuing the crossing prompt (default: 6.5).',
    )
    parser.add_argument(
        '--scenario-a-prompt',
        default='Atravesse a porta da direita',
        help='Portuguese natural-language prompt for Scenario A.',
    )
    parser.add_argument(
        '--scenario-b-mode',
        choices=('oblique', 'frontal'),
        default='oblique',
        help='Scenario B starting vantage: oblique corridor x≈5–7 m (default) or frontal standoff facing gallery_glass.',
    )
    parser.add_argument(
        '--scenario-b-prompt',
        default='',
        help='Override Portuguese prompt for Scenario B (defaults to "Atravesse a porta da esquerda" in oblique mode).',
    )
    parser.add_argument(
        '--hmi-password',
        default=os.getenv('NARA_HMI_PASSWORD', 'usergipar'),
        help='HMI login password for gipar admin session (default: $NARA_HMI_PASSWORD or usergipar).',
    )
    parser.add_argument(
        '--ros-domain-id',
        type=int,
        default=219,
        help='Isolated ROS_DOMAIN_ID for Scenario A (Scenario B uses +1; default: 219).',
    )
    parser.add_argument(
        '--gz-partition',
        default=f'nara_corridor_acceptance_{os.getpid()}',
        help='Isolated GZ_PARTITION prefix for managed Gazebo runs.',
    )
    parser.add_argument(
        '--attach-running',
        action='store_true',
        help='Attach to an already running stack at --base-url instead of launching isolated containers.',
    )
    parser.add_argument(
        '--skip-colcon-build',
        action='store_true',
        help='Skip the pre-flight colcon build --symlink-install step.',
    )
    parser.add_argument(
        '--keep-containers',
        action='store_true',
        help='Keep managed containers after exit for post-mortem debugging (default: always stop and remove).',
    )
    parser.add_argument(
        '--self-test',
        action='store_true',
        help='Run deterministic offline self-tests (zero Docker/Gazebo needed) and exit.',
    )
    args = parser.parse_args(argv)
    if not (5.0 <= args.corridor_x <= 7.0):
        parser.error('--corridor-x must be within [5.0, 7.0] meters (corridor oblique vantage).')
    if args.timeout_s < 30 or args.timeout_s > 1800:
        parser.error('--timeout-s must be between 30 and 1800 seconds.')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    _install_cleanup_handlers()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    started_at = _utc_now_iso()
    t0 = time.monotonic()
    preflight = run_host_preflight(args)
    master_report: dict[str, Any] = {
        'harness': 'tools/verify_corridor_doorway_acceptance_gazebo.py',
        'started_at_utc': started_at,
        'out_dir': str(out_dir),
        'zero_cheat_enforced': {
            'NARA_SIM_OPAQUE_DEPTH_APERTURES': '0',
            'NARA_DOOR_PROFILE': 'edges',
            'NARA_AI_ENABLED': '1',
            'llm_model': args.llm_model,
            'vlm_model': args.vlm_model,
            'provider': 'ollama',
        },
        'preflight': preflight,
        'colcon_build': None,
        'scenarios': {},
        'passed': False,
    }

    if not preflight['passed']:
        master_report['finished_at_utc'] = _utc_now_iso()
        master_report['elapsed_s'] = round(time.monotonic() - t0, 2)
        _write_json(out_dir / 'report.json', master_report)
        print(json.dumps(master_report, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2

    if not args.attach_running and not args.skip_colcon_build:
        build_res = _colcon_build_ros_workspace(args.image)
        master_report['colcon_build'] = build_res
        if not build_res['ok']:
            master_report['finished_at_utc'] = _utc_now_iso()
            master_report['elapsed_s'] = round(time.monotonic() - t0, 2)
            _write_json(out_dir / 'report.json', master_report)
            print(json.dumps(master_report, indent=2, ensure_ascii=False), file=sys.stderr)
            return 2

    selected = args.scenario.upper()
    try:
        if selected in {'ALL', 'A'}:
            master_report['scenarios']['A'] = run_scenario_a(args, out_dir)
        if selected in {'ALL', 'B'}:
            master_report['scenarios']['B'] = run_scenario_b(args, out_dir)
    finally:
        if not args.keep_containers:
            _cleanup_all_registered_containers()

    master_report['passed'] = bool(master_report['scenarios']) and all(
        bool(res.get('passed')) for res in master_report['scenarios'].values()
    )
    master_report['finished_at_utc'] = _utc_now_iso()
    master_report['elapsed_s'] = round(time.monotonic() - t0, 2)
    _write_json(out_dir / 'report.json', master_report)

    print(
        json.dumps(
            {
                'passed': master_report['passed'],
                'out_dir': str(out_dir),
                'report_path': str(out_dir / 'report.json'),
                'scenarios': {
                    key: {
                        'passed': val.get('passed'),
                        'elapsed_s': val.get('elapsed_s'),
                        'error': val.get('error'),
                        'checks': (val.get('evaluation') or {}).get('checks'),
                    }
                    for key, val in master_report['scenarios'].items()
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if master_report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
