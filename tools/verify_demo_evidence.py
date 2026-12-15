#!/usr/bin/env python3
"""Read-only offline verifier for measured cognitive demo evidence (Gate G3).

Strictly separates offline artifact verification (default, zero side-effects,
never mutates git working tree) from explicit opt-in ``--live-ui`` execution
(frontend build + Playwright UI capture against a running gateway).

Never fakes a passing check: if ``cognitive-demo.json`` contains a recorded
failure (such as ``checks.stop=False`` or a failed local model reply), this
verifier reports every failing criterion honestly and exits non-zero so a
fresh live Gazebo capture is scheduled before closing Gate G3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEMO_FILE = REPO_ROOT / 'nara-sim/evidence/cognitive-demo.json'
DEFAULT_UI_FILE = REPO_ROOT / 'nara-sim/evidence/cognitive-ui.json'


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_demo_artifacts(
    demo_file: Path = DEFAULT_DEMO_FILE,
    ui_file: Path = DEFAULT_UI_FILE,
) -> dict[str, Any]:
    """Audit demo and UI evidence artifacts strictly read-only."""
    criteria: list[dict[str, Any]] = []
    warnings: list[str] = []
    provenance: dict[str, Any] = {
        'demo_file': str(demo_file),
        'ui_file': str(ui_file),
        'demo_sha256': None,
        'ui_sha256': None,
    }

    def _add(name: str, passed: bool, detail: str) -> None:
        criteria.append({'name': name, 'passed': bool(passed), 'detail': detail})

    if not demo_file.is_file():
        _add('demo_file_exists', False, f'Missing demo evidence file: {demo_file}')
        return {'passed': False, 'criteria': criteria, 'warnings': warnings, 'provenance': provenance}
    provenance['demo_sha256'] = _sha256_file(demo_file)

    try:
        s = json.loads(demo_file.read_text(encoding='utf-8'))
    except Exception as exc:
        _add('demo_json_valid', False, f'Invalid JSON in {demo_file}: {exc}')
        return {'passed': False, 'criteria': criteria, 'warnings': warnings, 'provenance': provenance}

    checks = s.get('checks')
    if isinstance(checks, dict) and checks:
        failed_checks = [k for k, v in checks.items() if not v]
        _add(
            'checks_all_true',
            not failed_checks,
            'All checks true' if not failed_checks else f'Failed checks in artifact: {failed_checks} ({checks})',
        )
    else:
        _add('checks_all_true', False, f'Missing or empty checks object: {checks!r}')

    mm = s.get('metric_move') or {}
    req_m = mm.get('requested_m')
    odom_m = mm.get('odom_displacement_m')
    motion_status = (mm.get('motion') or {}).get('status')
    mm_ok = (
        isinstance(req_m, (int, float))
        and isinstance(odom_m, (int, float))
        and abs(odom_m - req_m) < 0.12
        and motion_status == 'completed'
    )
    _add(
        'metric_move_accuracy',
        mm_ok,
        f'requested={req_m} m, odom={odom_m} m, motion_status={motion_status!r}',
    )

    stop = s.get('stop') or {}
    prog = stop.get('progress_before_stop_m')
    latched = stop.get('latched')
    stop_lat = stop.get('response_latency_s')
    interrupted_txt = str((stop.get('interrupted_reply') or {}).get('reply') or '')
    stop_race_detected = 'parada ativa' in interrupted_txt.casefold() and 'cancelado' not in interrupted_txt.casefold()
    stop_ok = (
        isinstance(prog, (int, float))
        and prog > 0.05
        and latched is True
        and isinstance(stop_lat, (int, float))
        and stop_lat < 2.0
        and not stop_race_detected
    )
    _add(
        'stop_interruption',
        stop_ok,
        (
            f'progress={prog} m, latched={latched}, latency={stop_lat} s'
            + ('; RACE DETECTED: interrupted_reply reported pre-latched stop instead of cancelled motion' if stop_race_detected else '')
        ),
    )

    sensors_reply = str((s.get('sensors') or {}).get('reply') or '').strip()
    sensors_failed_local = 'não consegui concluir a resposta local' in sensors_reply.casefold()
    _add(
        'sensors_reply_valid',
        bool(sensors_reply) and not sensors_failed_local,
        'Valid local sensor response' if (sensors_reply and not sensors_failed_local) else f'Invalid/fallback sensors reply: {sensors_reply!r}',
    )

    expl = s.get('exploration') or {}
    expl_disp = expl.get('displacement_m')
    nav_events = (s.get('navigation') or {}).get('events') or []
    nav_succeeded = any(isinstance(e, dict) and e.get('ros_status') == 4 for e in nav_events)
    _add(
        'exploration_and_nav2',
        isinstance(expl_disp, (int, float)) and expl_disp > 0.1 and nav_succeeded,
        f'displacement_m={expl_disp}, nav2_ros_status_4={nav_succeeded}',
    )

    vlm_state = ((s.get('perception') or {}).get('status') or {}).get('vlm', {}).get('state')
    has_vis_obs = bool((s.get('perception') or {}).get('visual_observation'))
    _add('vlm_ready', vlm_state == 'ready' and has_vis_obs, f'vlm.state={vlm_state!r}, visual_observation={has_vis_obs}')

    final_status = (s.get('final_stop') or {}).get('status')
    _add('final_stop_stopped', final_status == 'stopped', f'final_stop.status={final_status!r}')

    if not ui_file.is_file():
        _add('ui_file_exists', False, f'Missing UI evidence file: {ui_file}')
    else:
        provenance['ui_sha256'] = _sha256_file(ui_file)
        try:
            ui = json.loads(ui_file.read_text(encoding='utf-8'))
            ui_ok = (
                ui.get('passed') is True
                and not ui.get('page_errors')
                and ui.get('login') is True
                and ui.get('graph_link') is True
            )
            _add(
                'ui_evidence_passed',
                ui_ok,
                f"passed={ui.get('passed')}, login={ui.get('login')}, graph_link={ui.get('graph_link')}, page_errors={len(ui.get('page_errors') or [])}",
            )
            demo_ts = s.get('finished_at') or s.get('started_at')
            ui_ts_ms = ui.get('checked_at')
            if isinstance(demo_ts, (int, float)) and isinstance(ui_ts_ms, (int, float)):
                skew_h = abs(demo_ts - (ui_ts_ms / 1000.0)) / 3600.0
                provenance['demo_ui_timestamp_skew_hours'] = round(skew_h, 2)
                if skew_h > 24.0:
                    warnings.append(
                        f'Timestamp skew between {demo_file.name} and {ui_file.name} is {skew_h:.1f} h (>24 h; captured in separate sessions).'
                    )
        except Exception as exc:
            _add('ui_evidence_passed', False, f'Invalid JSON in {ui_file}: {exc}')

    all_passed = all(c['passed'] for c in criteria)
    remediation = None
    if not all_passed:
        remediation = (
            'Fresh live Gazebo + HMI capture required to close Gate G3: '
            'python3 tools/check_cognitive_demo.py --allow-simulated-motion '
            'and node tools/check_hmi_cognitive.cjs '
            '(note: historical frozen Nov 6 archive can be audited offline via '
            '--demo-file nara-sim/evidence/cognitive-2026-11/cognitive-demo.json '
            '--ui-file nara-sim/evidence/cognitive-2026-11/cognitive-ui.json).'
        )

    return {
        'passed': all_passed,
        'criteria': criteria,
        'warnings': warnings,
        'provenance': provenance,
        'remediation': remediation,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Verify measured cognitive demo and HMI evidence artifacts (offline read-only by default).'
    )
    parser.add_argument('--demo-file', type=Path, default=DEFAULT_DEMO_FILE, help='Path to cognitive-demo.json.')
    parser.add_argument('--ui-file', type=Path, default=DEFAULT_UI_FILE, help='Path to cognitive-ui.json.')
    parser.add_argument(
        '--offline',
        action='store_true',
        default=True,
        help='Read-only offline evidence audit (default; never builds frontend or invokes Playwright).',
    )
    parser.add_argument(
        '--live-ui',
        action='store_true',
        help='Explicitly opt in to rebuilding frontend and running live Playwright HMI check against localhost:8000.',
    )
    parser.add_argument('--json', action='store_true', help='Print structured JSON report.')
    args = parser.parse_args(argv)

    if args.live_ui:
        subprocess.run(['npm', 'run', 'build', '--prefix', 'frontend'], cwd=REPO_ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(['node', 'tools/check_hmi_cognitive.cjs'], cwd=REPO_ROOT, check=True)

    result = verify_demo_artifacts(args.demo_file, args.ui_file)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for item in result['criteria']:
            tag = 'PASS' if item['passed'] else 'FAIL'
            print(f"[{tag}] {item['name']}: {item['detail']}")
        for warn in result['warnings']:
            print(f"[WARN] {warn}")
        if result.get('remediation'):
            print(f"[ACTION] {result['remediation']}")

    if result['passed']:
        print('DEMO_EVIDENCE_OK')
        return 0
    print('DEMO_EVIDENCE_FAILED')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
