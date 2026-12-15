"""Regression tests for PIBIC benchmark suite, evidence catalog, and gate verifiers."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import export_evidence_catalog, run_pibic_benchmark, verify_demo_evidence, verify_g4_closure


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Innovation 5: PIBIC Benchmark Suite Tests
# ---------------------------------------------------------------------------

def test_pibic_benchmark_full_offline_run_and_manifest_integrity(tmp_path):
    out_dir = tmp_path / 'bench_run_1'
    report = run_pibic_benchmark.run_benchmark(
        suites=run_pibic_benchmark.ALL_SUITES,
        out_dir=out_dir,
        estop_samples=200,
        include_archived=True,
    )

    assert report['summary']['all_passed'] is True
    assert report['summary']['suites_passed'] == report['summary']['suites_total'] == 6
    assert report['provenance']['network_isolated'] is True
    assert report['provenance']['actuator_authority'] is False
    assert report['provenance']['git']['branch'] is not None

    # Verify all expected files exist and match sha256_manifest.json
    manifest_path = out_dir / 'sha256_manifest.json'
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    output_paths = {item['path'] for item in manifest['outputs']}
    expected_outputs = {
        'benchmark_report.json',
        'pibic_tables.md',
        'pibic_tables.tex',
        'csv/l0_safety_invariants.csv',
        'csv/multiview_freshness.csv',
        'csv/occlusion_controls.csv',
        'csv/table_fallback.csv',
        'csv/multiturn_veto_invariants.csv',
        'csv/archived_baselines.csv',
    }
    assert expected_outputs.issubset(output_paths)
    for item in manifest['outputs']:
        file_path = out_dir / item['path']
        assert file_path.is_file()
        assert file_path.stat().st_size == item['bytes']
        assert _sha256(file_path) == item['sha256']

    # Suite 1: L0 E-Stop & Safety Invariants
    safety = report['suites']['safety']
    assert safety['estop']['samples'] == 200
    assert safety['estop']['correct'] == 200
    assert safety['estop']['accuracy'] == 1.0
    lat = safety['estop']['latency']
    assert 0.0 < lat['min_ms'] <= lat['p50_ms'] <= lat['p95_ms'] <= lat['p99_ms'] <= lat['max_ms']
    assert safety['adversarial_veto_matrix']['false_approvals'] == 0
    assert safety['adversarial_veto_matrix']['veto_preservation_rate'] == 1.0

    # Suite 2: Multi-View Handle Freshness & Tier-0 Preemption
    mv = report['suites']['multiview']
    assert mv['dec3_timing_replay']['baseline_static_120s']['resolved_for_approach'] is False
    assert mv['dec3_timing_replay']['chain_of_custody_240s']['resolved_for_approach'] is True
    assert mv['dec3_timing_replay']['immutable_ages_preserved'] is True
    assert mv['negative_controls']['rejection_rate'] == 1.0
    assert mv['tier0_preemption']['success_rate'] == 1.0
    assert mv['tier0_preemption']['refund_rate'] == 1.0

    # Suite 3: Kinematic Self-Occlusion Masking vs Fail-Closed Controls
    occ = report['suites']['occlusion']
    assert occ['silhouette_bleed_recovery']['raw_baseline_false_surface'] > 0
    assert occ['silhouette_bleed_recovery']['self_masked_false_surface'] == 0
    assert occ['negative_controls']['false_clearance_count'] == 0
    assert occ['negative_controls']['external_veto_rate'] == 1.0
    assert occ['negative_controls']['calibration_mismatch_fail_closed'] is True

    # Suite 4: Table Free-Slot & Alternate-Edge Fallback
    tbl = report['suites']['table']
    assert tbl['rotated_free_slot_selection']['accuracy'] == 1.0
    assert tbl['rotated_free_slot_selection']['occupied_selections'] == 0
    assert tbl['rotated_free_slot_selection']['safety_margin_violations'] == 0
    assert tbl['knee_clearance_fallback']['fallback_success_rate'] == 1.0
    assert tbl['knee_clearance_fallback']['all_blocked_fail_closed'] is True

    # Suite 5: Multi-Turn Anaphora & Safety Veto Boundaries
    mt = report['suites']['multiturn']
    assert mt['anaphora']['resolution_rate'] == 1.0
    assert mt['anaphora']['stale_scene_rejection_rate'] == 1.0
    assert mt['safety_veto_boundaries']['veto_preservation_rate'] == 1.0
    assert mt['safety_veto_boundaries']['fsm_zero_preconsent_motion'] is True

    # Verify Markdown & LaTeX outputs have proper structure, scope notes, and zero NaN
    md_text = (out_dir / 'pibic_tables.md').read_text(encoding='utf-8')
    tex_text = (out_dir / 'pibic_tables.tex').read_text(encoding='utf-8')
    assert 'Scope Footnote' in md_text
    assert 'excludes physical mechanical brake' in md_text
    assert r'\begin{table}' in tex_text
    assert r'\toprule' in tex_text
    assert r'\midrule' in tex_text
    assert r'\bottomrule' in tex_text
    assert r'\end{table}' in tex_text
    assert not re.search(r'\b(?:nan|inf)\b', md_text, re.IGNORECASE)
    assert not re.search(r'\b(?:nan|inf)\b', tex_text, re.IGNORECASE)


def test_pibic_benchmark_reproducible_deterministic_csv_tables(tmp_path):
    run1 = tmp_path / 'r1'
    run2 = tmp_path / 'r2'
    run_pibic_benchmark.run_benchmark(
        suites=('multiview', 'occlusion', 'table', 'multiturn'),
        out_dir=run1,
        estop_samples=20,
        include_archived=False,
    )
    run_pibic_benchmark.run_benchmark(
        suites=('multiview', 'occlusion', 'table', 'multiturn'),
        out_dir=run2,
        estop_samples=20,
        include_archived=False,
    )
    # All deterministic invariant CSVs must be byte-identical across consecutive runs.
    for rel in (
        'csv/multiview_freshness.csv',
        'csv/occlusion_controls.csv',
        'csv/table_fallback.csv',
        'csv/multiturn_veto_invariants.csv',
    ):
        assert (run1 / rel).read_bytes() == (run2 / rel).read_bytes(), f'Non-deterministic CSV output in {rel}'
        with (run1 / rel).open('r', encoding='utf-8', newline='') as fh:
            rows = list(csv.DictReader(fh))
            assert len(rows) >= 2


def test_pibic_benchmark_cli_entrypoint_and_error_handling(tmp_path, capsys):
    rc = run_pibic_benchmark.main(['--suites', 'safety', '--estop-samples', '30', '--no-archived', '--out-dir', str(tmp_path)])
    assert rc == 0
    captured = capsys.readouterr().out
    assert 'PIBIC_BENCHMARK_OK' in captured

    with pytest.raises(ValueError, match='Unknown benchmark suites'):
        run_pibic_benchmark.run_benchmark(suites=('nonexistent_suite',), out_dir=tmp_path)


# ---------------------------------------------------------------------------
# Stratified Evidence Catalog Exporter Tests
# ---------------------------------------------------------------------------

def test_export_evidence_catalog_tiers_and_hash_verification(tmp_path):
    catalog = export_evidence_catalog.build_catalog(REPO_ROOT)
    assert catalog['summary']['total_cataloged_entries'] >= 25
    for tier_key in ('tier1', 'tier2', 'tier3', 'tier4'):
        assert catalog['summary']['counts_by_tier'][tier_key] >= 1

    errors = export_evidence_catalog.verify_catalog_hashes(catalog, REPO_ROOT)
    assert errors == []

    rc = export_evidence_catalog.main(['--verify-hashes', '--out-dir', str(tmp_path)])
    assert rc == 0
    assert (tmp_path / 'metrics_catalog.json').is_file()
    md = (tmp_path / 'metrics_catalog.md').read_text(encoding='utf-8')
    assert 'Tier 1' in md and 'Tier 2' in md and 'Tier 3' in md and 'Tier 4' in md
    assert 'fail_preserved' in md


# ---------------------------------------------------------------------------
# Offline Demo Evidence Verifier Tests (Gate G3)
# ---------------------------------------------------------------------------

def test_verify_demo_evidence_honestly_detects_failures_and_passes_clean_archive(tmp_path):
    # 1. Clean synthetic demo + UI artifact passes offline verification
    demo_ok = {
        'started_at': 1793934483.0,
        'finished_at': 1793934560.0,
        'checks': {'metric_move': True, 'stop': True, 'vlm': True, 'exploration': True},
        'metric_move': {'requested_m': 0.8, 'odom_displacement_m': 0.82, 'motion': {'status': 'completed'}},
        'stop': {
            'progress_before_stop_m': 0.35,
            'latched': True,
            'response_latency_s': 0.002,
            'interrupted_reply': {'reply': '⚠️ Movimento cancelado pela parada após 0.35 m de 2.00 m.'},
        },
        'sensors': {'reply': '🗺️ LiDAR frontal: 3.10 m.'},
        'exploration': {'displacement_m': 1.2},
        'navigation': {'events': [{'ros_status': 4}]},
        'perception': {'status': {'vlm': {'state': 'ready'}}, 'visual_observation': {'description': 'ok'}},
        'final_stop': {'status': 'stopped'},
    }
    ui_ok = {'passed': True, 'login': True, 'selected_gateway': True, 'graph_link': True, 'page_errors': [], 'checked_at': 1793934600000}
    demo_p = tmp_path / 'demo_ok.json'
    ui_p = tmp_path / 'ui_ok.json'
    demo_p.write_text(json.dumps(demo_ok), encoding='utf-8')
    ui_p.write_text(json.dumps(ui_ok), encoding='utf-8')

    res_ok = verify_demo_evidence.verify_demo_artifacts(demo_p, ui_p)
    assert res_ok['passed'] is True
    assert res_ok['warnings'] == []
    assert res_ok['provenance']['demo_sha256'] == _sha256(demo_p)

    # 2. Failed stop check + local model error MUST fail honestly (never faked!)
    demo_bad = json.loads(json.dumps(demo_ok))
    demo_bad['checks']['stop'] = False
    demo_bad['stop']['interrupted_reply'] = {'reply': '⚠️ Parada ativa; libere o controle explicitamente.'}
    demo_bad['sensors'] = {'reply': 'Não consegui concluir a resposta local. Nenhum movimento foi enviado.'}
    demo_bad_p = tmp_path / 'demo_bad.json'
    demo_bad_p.write_text(json.dumps(demo_bad), encoding='utf-8')

    res_bad = verify_demo_evidence.verify_demo_artifacts(demo_bad_p, ui_p)
    assert res_bad['passed'] is False
    failed_names = {c['name'] for c in res_bad['criteria'] if not c['passed']}
    assert {'checks_all_true', 'stop_interruption', 'sensors_reply_valid'}.issubset(failed_names)
    assert res_bad['remediation'] is not None

    # 3. Verify frozen Nov 6 archive passes offline audit cleanly
    nov6_demo = REPO_ROOT / 'nara-sim/evidence/cognitive-2026-11/cognitive-demo.json'
    nov6_ui = REPO_ROOT / 'nara-sim/evidence/cognitive-2026-11/cognitive-ui.json'
    if nov6_demo.is_file() and nov6_ui.is_file():
        assert verify_demo_evidence.verify_demo_artifacts(nov6_demo, nov6_ui)['passed'] is True


# ---------------------------------------------------------------------------
# Gate G4 Closure & Obsidian Graph Verifier Tests
# ---------------------------------------------------------------------------

def _write_g4_fixture(base: Path) -> tuple[Path, Path, Path]:
    repo = base / 'repo'
    vault_root = base / 'vault'
    (vault_root / '.obsidian').mkdir(parents=True)
    proj = vault_root / 'Projetos-IA' / 'NobleNARA-HMI'
    proj.mkdir(parents=True)
    (repo / 'docs').mkdir(parents=True)

    body_template = (
        '---\n'
        'projeto: "NobleNARA-HMI"\n'
        'tipo: documento-ic\n'
        'tags:\n  - pibic\n'
        '---\n\n'
        '# {title}\n\n'
        '## Resultados Medidos\n'
        'O sistema atingiu parada determinística em 0.005 ms (p95), erro de chegada ao puxador de 1.66 cm '
        'e 855 testes automatizados aprovados (100% de preservação de vetos).\n'
        'Consulte o roteiro de apresentação à banca e defesa em [[Projetos-IA/NobleNARA-HMI/README]].\n\n'
        '## Limitações Explícitas\n'
        'Ainda não há validação em cadeira física real nem modelo óptico calibrado de vidro transparente.\n'
        'Apenas ensaios simulados e replays auditados foram executados até esta etapa.\n'
    )
    (repo / 'docs/relatorio-ic-g4-2026-12.md').write_text(
        body_template.format(title='Relatório IC G4'), encoding='utf-8'
    )
    for name in verify_g4_closure.REQUIRED_VAULT_DOCS:
        (proj / name).write_text(body_template.format(title=name), encoding='utf-8')

    (proj / 'README.md').write_text(
        '---\nprojeto: "NobleNARA-HMI"\ntipo: moc-projeto\ntags:\n  - moc\n---\n\n'
        '# NobleNARA HMI\n'
        '- [[Projetos-IA/NobleNARA-HMI/Artigo-PIBIC-NobleNARA]]\n'
        '- [[Projetos-IA/NobleNARA-HMI/Apresentacao-IC-Banca]]\n'
        '- [[Projetos-IA/NobleNARA-HMI/Dificuldades-e-Solucoes-Engenharia]]\n',
        encoding='utf-8',
    )
    return repo, proj, vault_root


def test_verify_g4_closure_passes_complete_vault_and_rejects_defects(tmp_path, capsys):
    repo, proj, vault_root = _write_g4_fixture(tmp_path)

    rc = verify_g4_closure.main(['--repo-root', str(repo), '--vault-dir', str(proj), '--vault-root', str(vault_root)])
    assert rc == 0
    assert 'G4_CLOSURE_OK' in capsys.readouterr().out

    # Defect 1: Orphan note MUST fail verification
    (proj / 'Orphan-Note.md').write_text('# Orphan\nSem links.\n', encoding='utf-8')
    res_orphan = verify_g4_closure.verify_g4_closure(repo_root=repo, vault_dir=proj, vault_root=vault_root)
    assert res_orphan['passed'] is False
    assert res_orphan['graph_health']['orphan_notes_count'] == 1
    (proj / 'Orphan-Note.md').unlink()

    # Defect 2: Broken wikilink MUST fail verification
    art = proj / 'Artigo-PIBIC-NobleNARA.md'
    orig_art = art.read_text(encoding='utf-8')
    art.write_text(orig_art + '\nVeja [[Nota-Inexistente-Quebrada]].\n', encoding='utf-8')
    res_broken = verify_g4_closure.verify_g4_closure(repo_root=repo, vault_dir=proj, vault_root=vault_root)
    assert res_broken['passed'] is False
    assert res_broken['graph_health']['broken_wikilinks_count'] == 1
    art.write_text(orig_art, encoding='utf-8')

    # Defect 3: Missing explicit limitations section MUST fail verification
    rep_file = repo / 'docs/relatorio-ic-g4-2026-12.md'
    orig_rep = rep_file.read_text(encoding='utf-8')
    rep_file.write_text(
        '# Relatório\n\n## Resultados Medidos\n0.005 ms, 1.66 cm, 855 testes, apresentação ao professor.\n' + ('x ' * 200),
        encoding='utf-8',
    )
    res_nolim = verify_g4_closure.verify_g4_closure(repo_root=repo, vault_dir=proj, vault_root=vault_root)
    assert res_nolim['passed'] is False
    assert res_nolim['deliverables']['docs/relatorio-ic-g4-2026-12.md']['has_limitations_section'] is False
    rep_file.write_text(orig_rep, encoding='utf-8')
