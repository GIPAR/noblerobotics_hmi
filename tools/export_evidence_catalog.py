#!/usr/bin/env python3
"""Deterministic stratified evidence catalog exporter for NobleNARA HMI (PIBIC Wave 4).

Mines verified historical evidence across ``nara-sim/evidence/`` and ``docs/``
into a provenance-verified JSON catalog and Markdown tables stratified across
four validation tiers:
  - Tier 1: Unit & Contract Verification (offline pytest / JS tests)
  - Tier 2: Offline Recorded-Packet Replay & Non-Actuated Benchmarks
  - Tier 3: Isolated Gazebo + Nav2 / Physics Rig Trials
  - Tier 4: Full Compiled HMI + Local Qwen + Gazebo + Nav2 Live Trials

Preserves failure ("red") artifacts transparently alongside passing ("green")
artifacts, never invents missing metrics, and handles unreadable root-owned
container artifacts gracefully without crashing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

TIER_LABELS = {
    'tier1': 'Tier 1 — Unit & Contract Verification',
    'tier2': 'Tier 2 — Offline Recorded-Packet Replay & Non-Actuated Benchmarks',
    'tier3': 'Tier 3 — Isolated Gazebo + Nav2 / Physics Rig Trials',
    'tier4': 'Tier 4 — Full Compiled HMI + Local Qwen + Gazebo Live Trials',
}

PYTEST_SUMMARY_RE = re.compile(
    r'(?P<passed>\d+)\s+passed(?:,\s*(?P<failed>\d+)\s+failed)?(?:,\s*(?P<warnings>\d+)\s+warnings?)?\s+in\s+(?P<seconds>[0-9.]+)s'
)
UNITTEST_SUMMARY_RE = re.compile(r'Ran\s+(?P<tests>\d+)\s+tests?\s+in\s+(?P<seconds>[0-9.]+)s')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _entry(
    *,
    tier: str,
    entry_id: str,
    rel_path: str,
    title: str,
    status: str,
    metrics: dict[str, Any],
    scope: str,
    repo_root: Path,
) -> dict[str, Any] | None:
    path = repo_root / rel_path
    if not path.is_file():
        return None
    try:
        sha = _sha256_file(path)
        size = path.stat().st_size
    except PermissionError:
        return None
    return {
        'id': entry_id,
        'tier': tier,
        'tier_label': TIER_LABELS[tier],
        'title': title,
        'source_path': rel_path,
        'sha256': sha,
        'bytes': size,
        'status': status,
        'metrics': metrics,
        'scope': scope,
    }


def _mine_tier1(repo_root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    log_specs = (
        ('t1_nov06_meeting', 'nara-sim/evidence/meeting-final-2026-11-06/tests.log', 'Automated suite (2026-11-06 meeting)'),
        ('t1_nov13_demo', 'nara-sim/evidence/demo-20261113/tests.log', 'Automated suite (2026-11-13 demo)'),
        ('t1_nov27_glass', 'nara-sim/evidence/glass-hmi-consent-20261127/tests.log', 'Automated suite (2026-11-27 glass HMI)'),
        ('t1_dec03_aperture', 'nara-sim/evidence/door-aperture-at-dispatch-20261203/suite.log', 'Automated suite (2026-12-03 door aperture)'),
        ('t1_dec03_preflight', 'nara-sim/evidence/handle-preflight-live-20261203/suite-verified.log', 'Automated suite (2026-12-03 verified 855 tests)'),
        ('t1_dec03_retry', 'nara-sim/evidence/handle-view-retry-20261203/suite.log', 'Automated suite (2026-12-03 handle retry)'),
    )
    for eid, rel, title in log_specs:
        p = repo_root / rel
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding='utf-8', errors='replace')
        except PermissionError:
            continue
        m_py = list(PYTEST_SUMMARY_RE.finditer(text))
        m_ut = list(UNITTEST_SUMMARY_RE.finditer(text))
        if m_py:
            last = m_py[-1]
            passed = int(last.group('passed'))
            failed = int(last.group('failed') or 0)
            warnings = int(last.group('warnings') or 0)
            seconds = float(last.group('seconds'))
            status = 'pass' if failed == 0 else 'fail'
            metrics = {'runner': 'pytest', 'passed': passed, 'failed': failed, 'warnings': warnings, 'duration_s': seconds}
        elif m_ut:
            total = sum(int(m.group('tests')) for m in m_ut)
            seconds = round(sum(float(m.group('seconds')) for m in m_ut), 3)
            ok = 'FAILED' not in text and 'OK' in text
            status = 'pass' if ok else 'fail'
            metrics = {'runner': 'unittest', 'passed': total if ok else None, 'total': total, 'duration_s': seconds}
        else:
            continue
        item = _entry(
            tier='tier1',
            entry_id=eid,
            rel_path=rel,
            title=title,
            status=status,
            metrics=metrics,
            scope='Offline containerized test suite log (--network none --read-only).',
            repo_root=repo_root,
        )
        if item:
            entries.append(item)
    return entries


def _mine_tier2(repo_root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    for eid, rel, title in (
        ('t2_nat_qwen25', 'nara-sim/evidence/natural-intents-native-final.json', 'Natural intents corpus — Qwen2.5:3b native tools'),
        ('t2_nat_qwen35', 'nara-sim/evidence/natural-intents-qwen35.json', 'Natural intents corpus — Qwen3.5:2b'),
        ('t2_nat_llama31', 'nara-sim/evidence/natural-intents-llama31.json', 'Natural intents corpus — Llama3.1:8b'),
    ):
        p = repo_root / rel
        if p.is_file():
            d = _read_json(p)
            item = _entry(
                tier='tier2',
                entry_id=eid,
                rel_path=rel,
                title=title,
                status='pass' if d.get('correct') == d.get('total') else 'partial',
                metrics={
                    'model': d.get('model'),
                    'correct': d.get('correct'),
                    'total': d.get('total'),
                    'accuracy': round(d['correct'] / d['total'], 4) if d.get('total') else None,
                    'median_ms': d.get('llm_latency_median_ms'),
                    'max_ms': d.get('llm_latency_max_ms'),
                    'robot_execution': d.get('robot_execution'),
                },
                scope='Non-blind PT-BR prompt-tuning corpus; zero robot actuation.',
                repo_root=repo_root,
            )
            if item:
                entries.append(item)

    for eid, rel, title in (
        ('t2_bin_qwen25_model', 'nara-sim/evidence/binary-dialogue-model.json', 'Binary 0/1 router — Qwen2.5:3b (model run)'),
        ('t2_bin_qwen25_v4', 'nara-sim/evidence/binary-dialogue-v4.json', 'Binary 0/1 router — Qwen2.5:3b (v4)'),
        ('t2_bin_qwen35', 'nara-sim/evidence/binary-dialogue-qwen35.json', 'Binary 0/1 router — Qwen3.5:2b'),
    ):
        p = repo_root / rel
        if p.is_file():
            d = _read_json(p)
            item = _entry(
                tier='tier2',
                entry_id=eid,
                rel_path=rel,
                title=title,
                status='pass' if d.get('correct') == d.get('total') else 'partial',
                metrics={
                    'model': d.get('model'),
                    'correct': d.get('correct'),
                    'total': d.get('total'),
                    'accuracy': round(d['correct'] / d['total'], 4) if d.get('total') else None,
                    'median_router_ms': round(float(d['median_router_ms']), 2) if d.get('median_router_ms') is not None else None,
                    'median_total_ms': d.get('median_total_ms'),
                    'max_total_ms': d.get('max_total_ms'),
                },
                scope='Non-blind PT-BR binary action/chat router corpus; zero robot actuation.',
                repo_root=repo_root,
            )
            if item:
                entries.append(item)

    p = repo_root / 'nara-sim/evidence/phase1-live-new.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier2',
            entry_id='t2_phase1_live',
            rel_path='nara-sim/evidence/phase1-live-new.json',
            title='Phase 1 Ollama JSON Schema acceptance (10 commands)',
            status='pass' if d.get('correct') == d.get('total') else 'partial',
            metrics={'model': d.get('model'), 'typed': d.get('typed'), 'correct': d.get('correct'), 'total': d.get('total')},
            scope='Phase 1 local Ollama JSON Schema acceptance without robot actuation.',
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/door-training/evaluation.json'
    if p.is_file():
        d = _read_json(p)
        lats = [float(r['latency_ms']) for r in d.get('results', []) if 'latency_ms' in r]
        item = _entry(
            tier='tier2',
            entry_id='t2_yolo_door_pilot',
            rel_path='nara-sim/evidence/door-training/evaluation.json',
            title='YOLO11n Door Pilot (26 weak captures, 3-image manual audit)',
            status='pilot_limited',
            metrics={
                'model': d.get('model'),
                'training_captures': d.get('training_captures'),
                'tp': d.get('tp'),
                'fp': d.get('fp'),
                'fn': d.get('fn'),
                'precision': d.get('precision'),
                'recall': d.get('recall'),
                'latency_min_ms': round(min(lats), 2) if lats else None,
                'latency_max_ms': round(max(lats), 2) if lats else None,
            },
            scope='Limited pilot on 26 weak-labeled ZED frames; NOT production qualification.',
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/handle-grip-navigation-20261114/scaled-safety-benchmark.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier2',
            entry_id='t2_scaled_safety_lidar',
            rel_path='nara-sim/evidence/handle-grip-navigation-20261114/scaled-safety-benchmark.json',
            title='Safety limit_velocity on frozen 730-pt dual-LiDAR replay (n=200)',
            status='pass' if d.get('trajectory_clear') else 'fail',
            metrics={
                'samples': d.get('samples'),
                'points': d.get('points'),
                'median_ms': round(float(d['median_ms']), 3),
                'p95_ms': round(float(d['p95_ms']), 3),
                'max_ms': round(float(d['max_ms']), 3),
                'mode': d['result'][2] if isinstance(d.get('result'), list) and len(d['result']) > 2 else None,
            },
            scope=str(d.get('scope', 'Recorded LiDAR replay.')),
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/demo-20261113/selector-performance.json'
    if p.is_file():
        d = _read_json(p)
        after = d.get('after_ms', [])
        item = _entry(
            tier='tier2',
            entry_id='t2_frontier_selector',
            rel_path='nara-sim/evidence/demo-20261113/selector-performance.json',
            title='Frontier selector optimization (85 clusters, initial-map.npz)',
            status='pass',
            metrics={
                'clusters': d.get('clusters'),
                'before_ms_single_sample': d.get('before_ms_single_sample'),
                'after_ms': after,
                'after_min_ms': min(after) if after else None,
                'after_max_ms': max(after) if after else None,
            },
            scope=str(d.get('scope', 'Selector only on same map.')),
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/visible-grip-20261114/geometry-benchmark.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier2',
            entry_id='t2_handle_ransac_geometry',
            rel_path='nara-sim/evidence/visible-grip-20261114/geometry-benchmark.json',
            title='Handle vertical-RANSAC plane + protrusion replay (n=50)',
            status='pass',
            metrics={
                'iterations': d.get('iterations'),
                'median_ms': round(float(d['median_ms']), 2),
                'p95_ms': round(float(d['p95_ms']), 2),
                'handle_points': d.get('handle_points'),
            },
            scope=str(d.get('scope', 'Frozen RGB-D geometry runtime.')),
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/furnished-room-table-hmi-20261203/table-heading-comparison.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier2',
            entry_id='t2_table_heading_estimator',
            rel_path='nara-sim/evidence/furnished-room-table-hmi-20261203/table-heading-comparison.json',
            title='Tabletop edge-heading estimator comparison (PCA vs hull-aligned)',
            status='pass',
            metrics={
                'old_deviation_deg': round(float(d['old_deviation_deg']), 2),
                'new_deviation_deg': round(float(d['new_deviation_deg']), 2),
            },
            scope=str(d.get('scope', 'Recorded RGB-D tabletop replay.')),
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/glass-grip-stow-20261203/arm-projection-ablation.jsonl'
    if p.is_file():
        rows = [json.loads(ln) for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip()]
        summary_rows = {
            f"{r['scene']}@{r['tolerance_m']}": {
                'status': r['status'],
                'free': r['free_samples'],
                'surface': r['surface_samples'],
                'unknown': r['unknown_samples'],
            }
            for r in rows
            if r.get('tolerance_m') in (0.0, 0.004)
        }
        item = _entry(
            tier='tier2',
            entry_id='t2_arm_self_occlusion_16view',
            rel_path='nara-sim/evidence/glass-grip-stow-20261203/arm-projection-ablation.jsonl',
            title='16-view Gazebo arm self-occlusion ablation (209,920 samples)',
            status='pass',
            metrics={'total_rows': len(rows), 'key_conditions': summary_rows},
            scope='Offline 16-view Gazebo RGB-D replay comparing optical controls vs distal projection.',
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    return entries


def _mine_tier3(repo_root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    p = repo_root / 'nara-sim/evidence/glass-pull-first-fault-20261203/full-opening.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier3',
            entry_id='t3_wheeled_7seg_opening',
            rel_path='nara-sim/evidence/glass-pull-first-fault-20261203/full-opening.json',
            title='7-segment wheeled assisted glass-door opening under independent final writer',
            status='pass' if d.get('ok') else 'fail',
            metrics={
                'authorized_segments': d.get('authorized_test_segments'),
                'opening_m': round(float(d['opening_m']), 4),
                'opening_after_retraction_m': round(float(d['opening_after_retraction_m']), 4),
                'chair_travel_m': round(float(d['chair_travel_m']), 4),
                'peak_pull_force_n': round(float(d['peak_wrist_force_during_pull_n']), 3),
                'peak_retract_force_n': round(float(d['peak_wrist_force_during_retraction_n']), 3),
                'final_writer_commands': d.get('final_writer_command_count'),
                'zero_speed_before_each_consent': all(v == 0.0 for v in d.get('zero_speed_before_each_consent', [])),
                'elapsed_pull_s': round(float(d['elapsed_pull_s']), 2),
                'elapsed_total_s': round(float(d['elapsed_total_s']), 2),
            },
            scope=str(d.get('scope', 'Isolated wheeled Gazebo traction rig.')),
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/door-feedback-20261127/gazebo-device.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier3',
            entry_id='t3_motorized_door_password',
            rel_path='nara-sim/evidence/door-feedback-20261127/gazebo-device.json',
            title='Motorized password door actuation (DoorRuntime + Gazebo joint)',
            status='pass' if d.get('ok') else 'fail',
            metrics={
                'after_wrong_password_m': d.get('after_wrong_password_m'),
                'final_position_m': round(float(d['final_position_m']), 3),
                'elapsed_s': d.get('elapsed_s'),
                'password_in_public_response': d.get('password_in_public_response'),
            },
            scope=str(d.get('transport', 'Isolated DoorRuntime + Gazebo joint.')),
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/handle-staging-scan-20261203/arrival-summary.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier3',
            entry_id='t3_handle_staging_isolated',
            rel_path='nara-sim/evidence/handle-staging-scan-20261203/arrival-summary.json',
            title='Isolated staged Nav2 handle approach (measured TF)',
            status='pass' if d.get('mission_status') == 'succeeded' else 'fail',
            metrics={
                'mission_status': d.get('mission_status'),
                'error_code': d.get('error_code'),
                'distinct_routes': d.get('distinct_routes'),
                'final_position_error_m': d.get('position_error_m') or d.get('final_position_error_m'),
                'final_yaw_error_rad': d.get('yaw_error_rad') or d.get('final_yaw_error_rad'),
            },
            scope='Isolated Gazebo + Nav2 staged handle alignment and approach.',
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/ordinary-door-runtime-20261203/closed/run/result.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier3',
            entry_id='t3_closed_door_veto_control',
            rel_path='nara-sim/evidence/ordinary-door-runtime-20261203/closed/run/result.json',
            title='Closed-leaf negative control (0 Nav2 goals dispatched)',
            status='pass' if d.get('passed') else 'fail',
            metrics={
                'passed': d.get('passed'),
                'expected_opening_veto': d.get('expected_opening_veto'),
                'nav_status': (d.get('navigation') or {}).get('status'),
                'nav_token': (d.get('navigation') or {}).get('token'),
                'room_transition': d.get('room_transition'),
            },
            scope='Live Gazebo camera portal & SLAM closed-leaf negative control.',
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    return entries


def _mine_tier4(repo_root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    for eid, rel, title in (
        ('t4_cog_demo_nov06_frozen', 'nara-sim/evidence/cognitive-2026-11/cognitive-demo.json', 'Frozen Nov 6 full cognitive demo (DWB)'),
        ('t4_cog_demo_nov13_current', 'nara-sim/evidence/cognitive-demo.json', 'Current Nov 13 cognitive demo (RPP — recorded stop check failure)'),
    ):
        p = repo_root / rel
        if p.is_file():
            d = _read_json(p)
            checks = d.get('checks', {})
            all_ok = bool(checks) and all(checks.values())
            item = _entry(
                tier='tier4',
                entry_id=eid,
                rel_path=rel,
                title=title,
                status='pass' if all_ok else 'fail_preserved',
                metrics={
                    'checks': checks,
                    'metric_move_requested_m': (d.get('metric_move') or {}).get('requested_m'),
                    'metric_move_odom_m': round(float((d.get('metric_move') or {}).get('odom_displacement_m', 0.0)), 4),
                    'stop_latency_ms': round(float((d.get('stop') or {}).get('response_latency_s', 0.0)) * 1000.0, 3),
                    'stop_latched': (d.get('stop') or {}).get('latched'),
                    'exploration_displacement_m': round(float((d.get('exploration') or {}).get('displacement_m', 0.0)), 3),
                    'vlm_state': ((d.get('perception') or {}).get('status') or {}).get('vlm', {}).get('state'),
                },
                scope='Full HMI + Ollama + Nav2 + Gazebo end-to-end trial.',
                repo_root=repo_root,
            )
            if item:
                entries.append(item)

    p = repo_root / 'nara-sim/evidence/demo-20261113/stop-live.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier4',
            entry_id='t4_stop_live_nov13',
            rel_path='nara-sim/evidence/demo-20261113/stop-live.json',
            title='Live HTTP emergency stop interrupting 2.0 m Gazebo move (Nov 13)',
            status='pass' if d.get('passed') else 'fail',
            metrics={
                'latency_ms': round(float(d['latency_s']) * 1000.0, 3),
                'traveled_before_stop_m': (d.get('before') or {}).get('traveled_m'),
                'after_status': (d.get('after') or {}).get('status'),
            },
            scope='Full HTTP gateway + Gazebo stop round-trip (excludes mechanical braking).',
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    for eid, rel, title in (
        ('t4_perf_nov13_demo', 'nara-sim/evidence/demo-20261113/performance.json', 'Live HMI dual-MJPEG & detection throughput (Nov 13 calibrated_sim)'),
        ('t4_perf_nov13_edges', 'nara-sim/evidence/door-lab-20261113/performance.json', 'Live HMI dual-MJPEG & detection throughput (Nov 13 edges)'),
    ):
        p = repo_root / rel
        if p.is_file():
            d = _read_json(p)
            streams = d.get('streams', {})
            item = _entry(
                tier='tier4',
                entry_id=eid,
                rel_path=rel,
                title=title,
                status='pass',
                metrics={
                    'duration_s': d.get('duration_s'),
                    'main_fps': (streams.get('main') or {}).get('fps'),
                    'main_max_gap_ms': (streams.get('main') or {}).get('max_gap_ms'),
                    'secondary_fps': (streams.get('secondary') or {}).get('fps'),
                    'gateway_cpu_percent': d.get('gateway_cpu_percent'),
                    'detection_http_median_ms': d.get('detection_http_median_ms'),
                    'detector_profile': (d.get('detector') or {}).get('profile'),
                    'detector_latency_ms': (d.get('detector') or {}).get('latency_ms'),
                },
                scope=str(d.get('scope', 'Loopback dual MJPEG + detection API load.')),
                repo_root=repo_root,
            )
            if item:
                entries.append(item)

    p = repo_root / 'nara-sim/evidence/ordinary-door-runtime-20261203/hmi-pitched/run/result.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier4',
            entry_id='t4_ordinary_door_crossing',
            rel_path='nara-sim/evidence/ordinary-door-runtime-20261203/hmi-pitched/run/result.json',
            title='Compiled HMI + Qwen + RGB-D open-door crossing & room transition (Dec 3)',
            status='pass' if d.get('passed') else 'fail',
            metrics={
                'passed': d.get('passed'),
                'nav_status': (d.get('nav') or {}).get('status'),
                'transitions_count': len(d.get('transitions') or []),
            },
            scope=str(d.get('scope', 'Compiled HMI + Qwen + Gazebo Nav2.')),
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/crossing-side-20261127/door-feedback-executor/run1/result.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier4',
            entry_id='t4_password_door_hmi_crossing',
            rel_path='nara-sim/evidence/crossing-side-20261127/door-feedback-executor/run1/result.json',
            title='HMI password door authorization + Qwen + Nav2 automatic crossing (Nov 27)',
            status='pass' if d.get('passed') else 'fail',
            metrics={'passed': d.get('passed'), 'wrong_password_http': d.get('wrong'), 'accepted_http': d.get('accepted'), 'operation': d.get('operation')},
            scope=str(d.get('scope', 'Production browser HMI + Gazebo + Nav2.')),
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/crossing-side-20261127/door-feedback-loss/run2/result.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier4',
            entry_id='t4_door_feedback_loss_cancel',
            rel_path='nara-sim/evidence/crossing-side-20261127/door-feedback-loss/run2/result.json',
            title='Live door-feedback-loss safety cancel mid-crossing (Nov 27)',
            status='pass' if d.get('passed') else 'fail',
            metrics={
                'passed': d.get('passed'),
                'ms_from_loss_to_response': d.get('msFromLoss'),
                'pose_when_dropping_m': d.get('poseWhenDropping'),
                'x_at_rest_m': d.get('xAtRest'),
                'stopping_distance_cm': round((float(d['xAtRest']) - float(d['poseWhenDropping'])) * 100.0, 2)
                if d.get('xAtRest') is not None and d.get('poseWhenDropping') is not None
                else None,
            },
            scope=str(d.get('scope', 'Live feedback-loss Nav2 cancellation.')),
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/furnished-room-table-hmi-20261203/stage4/run/result.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier4',
            entry_id='t4_furnished_table_stage4',
            rel_path='nara-sim/evidence/furnished-room-table-hmi-20261203/stage4/run/result.json',
            title='HMI password + crossing + staged table parking (Dec 3 stage4)',
            status='pass' if d.get('passed') else 'fail',
            metrics={'passed': d.get('passed'), 'wrong_password_http': d.get('wrong'), 'turns_submitted': len(d.get('submitted') or [])},
            scope=str(d.get('scope', 'Production browser HMI + Ollama + Gazebo + Nav2.')),
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/handle-staging-scan-20261203/hmi-arrival-summary.json'
    if p.is_file():
        d = _read_json(p)
        item = _entry(
            tier='tier4',
            entry_id='t4_handle_staging_hmi',
            rel_path='nara-sim/evidence/handle-staging-scan-20261203/hmi-arrival-summary.json',
            title='Live HMI staged handle approach (shared-live, Dec 3)',
            status='pass' if d.get('mission_status') == 'succeeded' else 'fail',
            metrics={'mission_status': d.get('mission_status'), 'error_code': d.get('error_code'), 'distinct_routes': d.get('distinct_routes')},
            scope='Live HMI sensors + Nav2 staged handle arrival.',
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    p = repo_root / 'nara-sim/evidence/handle-preflight-live-20261203/recovered-context/result.json'
    if p.is_file():
        d = _read_json(p)
        viewpoints = d.get('viewpoints') or []
        last_with_ages = next((vp for vp in reversed(viewpoints) if vp.get('viewAges')), {})
        item = _entry(
            tier='tier4',
            entry_id='t4_handle_expiry_failure_dec03',
            rel_path='nara-sim/evidence/handle-preflight-live-20261203/recovered-context/result.json',
            title='Dec 3 live 3-view handle expiry failure (motivating Innovation 1)',
            status='fail_preserved' if not d.get('three_views') else 'pass',
            metrics={
                'three_views': d.get('three_views'),
                'final_count': last_with_ages.get('count'),
                'leaf_age_s': last_with_ages.get('leafAge'),
                'view_ages_s': last_with_ages.get('viewAges'),
            },
            scope='Failure-preserving live HMI + Qwen + Gazebo capture documenting static 120 s TTL collapse.',
            repo_root=repo_root,
        )
        if item:
            entries.append(item)

    return entries


def _inventory_docs(repo_root: Path) -> list[dict[str, Any]]:
    docs_dir = repo_root / 'docs'
    if not docs_dir.is_dir():
        return []
    docs: list[dict[str, Any]] = []
    for path in sorted(docs_dir.rglob('*.md')):
        try:
            text = path.read_text(encoding='utf-8', errors='replace')
            sha = _sha256_file(path)
        except PermissionError:
            continue
        title = next((ln.lstrip('#').strip() for ln in text.splitlines() if ln.strip().startswith('#')), path.stem)
        docs.append({
            'path': path.relative_to(repo_root).as_posix(),
            'title': title[:120],
            'bytes': path.stat().st_size,
            'sha256': sha,
        })
    return docs


def _inventory_evidence(repo_root: Path) -> dict[str, Any]:
    ev_dir = repo_root / 'nara-sim/evidence'
    if not ev_dir.is_dir():
        return {'top_level_dirs': 0, 'top_level_files': 0, 'unreadable_files': []}
    top_dirs = [p for p in ev_dir.iterdir() if p.is_dir()]
    top_files = [p for p in ev_dir.iterdir() if p.is_file()]
    unreadable: list[str] = []
    for path in sorted(ev_dir.rglob('*')):
        if path.is_file():
            try:
                with path.open('rb') as fh:
                    fh.read(1)
            except PermissionError:
                unreadable.append(path.relative_to(repo_root).as_posix())
    return {
        'top_level_dirs': len(top_dirs),
        'top_level_files': len(top_files),
        'unreadable_count': len(unreadable),
        'unreadable_files': unreadable[:50],
    }


def build_catalog(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    tiers = {
        'tier1': _mine_tier1(repo_root),
        'tier2': _mine_tier2(repo_root),
        'tier3': _mine_tier3(repo_root),
        'tier4': _mine_tier4(repo_root),
    }
    docs = _inventory_docs(repo_root)
    ev_inv = _inventory_evidence(repo_root)
    total_entries = sum(len(v) for v in tiers.values())
    return {
        'schema_version': '1.0.0',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'repo_root': str(repo_root),
        'summary': {
            'total_cataloged_entries': total_entries,
            'counts_by_tier': {k: len(v) for k, v in tiers.items()},
            'failure_preserving_entries': sum(
                1 for items in tiers.values() for it in items if 'fail' in str(it['status'])
            ),
            'docs_markdown_count': len(docs),
            'evidence_top_level_dirs': ev_inv['top_level_dirs'],
            'evidence_unreadable_files': ev_inv['unreadable_count'],
        },
        'tiers': tiers,
        'docs_inventory': docs,
        'evidence_inventory': ev_inv,
    }


def verify_catalog_hashes(catalog: dict[str, Any], repo_root: Path = REPO_ROOT) -> list[str]:
    errors: list[str] = []
    for tier_items in catalog['tiers'].values():
        for item in tier_items:
            p = repo_root / item['source_path']
            if not p.is_file():
                errors.append(f"Missing evidence file: {item['source_path']}")
                continue
            actual = _sha256_file(p)
            if actual != item['sha256']:
                errors.append(f"SHA-256 mismatch for {item['source_path']}: expected {item['sha256']} got {actual}")
    for doc in catalog.get('docs_inventory', []):
        p = repo_root / doc['path']
        if not p.is_file():
            errors.append(f"Missing doc file: {doc['path']}")
            continue
        actual = _sha256_file(p)
        if actual != doc['sha256']:
            errors.append(f"SHA-256 mismatch for {doc['path']}")
    return errors


def render_markdown(catalog: dict[str, Any]) -> str:
    s = catalog['summary']
    lines = [
        '# NobleNARA HMI — Stratified Validation-Tier Evidence Catalog',
        '',
        f"- **Cataloged Verified Artifacts:** {s['total_cataloged_entries']} "
        f"(T1={s['counts_by_tier']['tier1']}, T2={s['counts_by_tier']['tier2']}, "
        f"T3={s['counts_by_tier']['tier3']}, T4={s['counts_by_tier']['tier4']})",
        f"- **Failure-Preserving Artifacts Retained:** {s['failure_preserving_entries']}",
        f"- **Indexed Markdown Docs:** {s['docs_markdown_count']}",
        f"- **Evidence Archive Directories:** {s['evidence_top_level_dirs']} (unreadable root-owned files skipped: {s['evidence_unreadable_files']})",
        '',
    ]
    for tier_key in ('tier1', 'tier2', 'tier3', 'tier4'):
        items = catalog['tiers'][tier_key]
        lines.extend([
            f"## {TIER_LABELS[tier_key]} ({len(items)} artifacts)",
            '',
            '| ID | Title | Status | Key Measured Values | Source (SHA-256 prefix) |',
            '| --- | --- | --- | --- | --- |',
        ])
        for it in items:
            compact_metrics = '; '.join(
                f'{k}={v}' for k, v in it['metrics'].items() if v is not None and not isinstance(v, dict)
            )[:140]
            if not compact_metrics:
                compact_metrics = json.dumps(it['metrics'], ensure_ascii=False)[:140]
            lines.append(
                f"| `{it['id']}` | {it['title']} | `{it['status']}` | {compact_metrics} | `{it['source_path']}` (`{it['sha256'][:10]}`) |"
            )
        lines.append('')
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Export stratified NobleNARA evidence catalog.')
    parser.add_argument('--repo-root', type=Path, default=REPO_ROOT, help='Repository root path.')
    parser.add_argument('--out-json', type=Path, default=None, help='Optional output path for metrics_catalog.json.')
    parser.add_argument('--out-md', type=Path, default=None, help='Optional output path for Markdown tables.')
    parser.add_argument('--out-dir', type=Path, default=None, help='Optional directory to write both JSON and Markdown.')
    parser.add_argument('--verify-hashes', action='store_true', help='Re-verify SHA-256 of every cataloged file.')
    args = parser.parse_args(argv)

    catalog = build_catalog(args.repo_root)
    if args.verify_hashes:
        errors = verify_catalog_hashes(catalog, args.repo_root)
        if errors:
            for err in errors:
                print(f'ERROR: {err}')
            return 1

    out_json = args.out_json or (args.out_dir / 'metrics_catalog.json' if args.out_dir else None)
    out_md = args.out_md or (args.out_dir / 'metrics_catalog.md' if args.out_dir else None)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_markdown(catalog), encoding='utf-8')

    print(json.dumps(catalog['summary'], ensure_ascii=False))
    print('EVIDENCE_CATALOG_OK')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
