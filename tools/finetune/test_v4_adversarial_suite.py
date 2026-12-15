"""Offline verification suite for Council Gate 6: Real-vs-Sim YoloX detector audit
and Anti-Schema-Drift v4 Adversarial Replay & Benchmark pipeline.

Runs 100% offline in read-only `--network none` Docker `nara-hmi:vision` and never
modifies `raw_trajectories.jsonl`, `v3_closed_loop/*`, `v2_blackwell/*`, or frozen G4 files.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.finetune.build_v3_closed_loop_dataset import (
    V3ZeroLeakageFilter,
    load_v3_reference_corpora,
)
from tools.finetune.build_v4_adversarial_suite import (
    DEFAULT_V4_DIR,
    V4_SCHEMA_VERSION,
    WAVE_V4_ACTION_TYPES,
    _build_adversarial_eval_v4,
    build_v4_replay_and_decision_report,
    run_real_vs_sim_detector_audit,
    verify_v4_artifacts,
)


def test_v4_manifest_and_generated_artifacts_pass_fail_closed_verification() -> None:
    report = verify_v4_artifacts(DEFAULT_V4_DIR)
    assert report["verified"] is True
    assert report["schema_version"] == V4_SCHEMA_VERSION
    assert report["eval_rows"] == 48
    assert report["eval_gates"] == {"G0": 8, "G1": 8, "G2": 8, "G3": 8, "G4": 8, "G5": 8}
    assert report["real_adversarial_weight"] >= 0.40
    assert report["zero_leakage_ok"] is True
    assert report["detector_zero_gazebo_overfitting_verified"] is True
    assert report["post_wave3_deterministic_pct"] >= 85.0


def test_real_vs_sim_yolox_detector_audit_proves_zero_gazebo_overfitting() -> None:
    audit_path = DEFAULT_V4_DIR / "real_vs_sim_detector_audit.json"
    assert audit_path.is_file()
    saved = json.loads(audit_path.read_text(encoding="utf-8"))
    assert saved["zero_gazebo_overfitting_verified"] is True
    assert saved["preview_threshold"] == 0.38
    assert saved["legacy_threshold"] == 0.65
    assert saved["real_indoor_summary"]["images_evaluated"] == 4
    assert saved["real_indoor_summary"]["kept_detections_038"] >= 8
    assert saved["real_indoor_summary"]["recall_gain_038_over_065"] > 0
    assert saved["real_indoor_summary"]["empty_scene_false_positives"] == 0
    assert saved["real_indoor_summary"]["outdoor_fp_rejected"] == 0
    assert saved["sim_indoor_summary"]["empty_scene_false_positives"] == 0
    assert all(saved["guard_unit_checks"].values())

    # Live re-run on real photos + Gazebo frames matches saved counts deterministically
    fresh = run_real_vs_sim_detector_audit()
    assert fresh["zero_gazebo_overfitting_verified"] is True
    assert fresh["real_indoor_summary"]["kept_detections_038"] == saved["real_indoor_summary"]["kept_detections_038"]
    assert fresh["sim_indoor_summary"]["kept_detections_038"] == saved["sim_indoor_summary"]["kept_detections_038"]
    assert fresh["sim_indoor_summary"]["ego_body_fp_rejected"] >= 1


def test_v4_replay_builder_enforces_40pct_adversarial_weight_and_blocks_timeouts_and_leakage(tmp_path: Path) -> None:
    ref = load_v3_reference_corpora()
    leak_filter = V3ZeroLeakageFilter(ref)
    eval_rows = _build_adversarial_eval_v4(leak_filter)
    heldout_utt = ref["by_source"]["test_unseen_v2"][0]

    traj_path = tmp_path / "mini_v4_raw.jsonl"
    raw_lines = [
        # 1. Real G4 reverse-left arc (adversarial)
        json.dumps({
            "round": 10, "scenario": "r10_g4_reverse_left_arc", "passed": True,
            "user_input": "para a esquerda de ré", "stop_latched": False,
            "doors": [], "laser": {"front": 3.0, "back": 2.4},
            "decision": {"action_type": "arc_move", "intent_source": "deterministic", "intent_latency_ms": 1.1, "binary_routing": {"mode": "compound_arc_deterministic"}},
            "reply": "Manobra em arco concluída.", "meta": {"timeout_hit": False},
        }, ensure_ascii=False),
        # 2. Real G5b narrow door explicit refusal (adversarial)
        json.dumps({
            "round": 11, "scenario": "r11_g5b_room106_narrow_070m_explicit_refusal", "passed": True,
            "user_input": "atravesse a porta", "stop_latched": False,
            "doors": [{"id": "portal-5", "width_m": 0.71, "opening_status": "closed_or_glass"}],
            "laser": {"front": 1.6},
            "decision": {"action_type": "chat", "intent_source": "rejected", "intent_latency_ms": 48.8, "binary_routing": {"mode": "direct_door_grounding_gate", "gate_reason": "narrow_door_blocked"}},
            "reply": "Travessia bloqueada por segurança: o vão medido (0.71 m) é menor que 0,80 m.", "meta": {"timeout_hit": False},
        }, ensure_ascii=False),
        # 3. Real G3 episodic 2-door return (adversarial)
        json.dumps({
            "round": 10, "scenario": "r10_g3_episodic_2door_viewpoint_return", "passed": True,
            "user_input": "quero que volte ao corredor quando conseguia ver as duas portas", "stop_latched": False,
            "doors": [], "laser": {"front": 3.5},
            "decision": {"action_type": "navigate_to_place", "intent_source": "deterministic", "intent_latency_ms": 16.7, "binary_routing": {"mode": "episodic_viewpoint_return"}},
            "reply": "Destino alcançado.", "meta": {"timeout_hit": False},
        }, ensure_ascii=False),
        # 4. Real G3 user room naming (adversarial)
        json.dumps({
            "round": 10, "scenario": "r10_g3_name_room_laboratorio", "passed": True,
            "user_input": "esta sala é o laboratório", "stop_latched": False,
            "doors": [], "laser": {"front": 2.5},
            "decision": {"action_type": "name_room", "room_name": "laboratório", "intent_source": "deterministic", "intent_latency_ms": 8.6, "binary_routing": {"mode": "user_room_naming"}},
            "reply": "Ambiente registrado como laboratório.", "meta": {"timeout_hit": False},
        }, ensure_ascii=False),
        # 5. Real G1 bare 'sim' after auto-observe (adversarial)
        json.dumps({
            "round": 10, "scenario": "r10_g1_sofa_fixC_sim_followup", "passed": True,
            "user_input": "sim", "stop_latched": False,
            "doors": [], "laser": {"front": 2.5},
            "decision": {"action_type": "chat", "intent_source": "deterministic", "intent_latency_ms": 11.4, "binary_routing": {"mode": "bare_affirmative_after_auto_observe"}},
            "reply": "A inspeção focada da câmera já está em andamento.", "meta": {"timeout_hit": False},
        }, ensure_ascii=False),
        # 6. Non-NL harness probe -> MUST BE EXCLUDED!
        json.dumps({
            "round": 10, "scenario": "r10_g2a_api_probe", "passed": True,
            "user_input": "[api] Room 102 HUD dedup + HTTP 409 mismatch", "stop_latched": False,
            "doors": [], "decision": {"action_type": "chat", "intent_source": "deterministic"},
        }, ensure_ascii=False),
        # 7. Ollama timeout -> MUST BE REJECTED FAIL-CLOSED!
        json.dumps({
            "round": 8, "scenario": "r8_g1_timeout", "passed": False,
            "user_input": "ir até o sofá", "stop_latched": False,
            "doors": [], "reply": "Não consegui consultar o modelo local.",
            "decision": {"action_type": "chat", "intent_source": "rejected", "intent_latency_ms": 30200.0},
            "meta": {"timeout_hit": True},
        }, ensure_ascii=False),
        # 8. Held-out benchmark leakage attempt -> MUST BE REJECTED!
        json.dumps({
            "round": 10, "scenario": "r10_leakage_probe", "passed": True,
            "user_input": heldout_utt, "stop_latched": False,
            "doors": [], "decision": {"action_type": "stop", "intent_source": "deterministic", "intent_latency_ms": 5.0},
        }, ensure_ascii=False),
    ]
    traj_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    replay_rows, decision_report, stats = build_v4_replay_and_decision_report(
        traj_path,
        leakage_filter=leak_filter,
        eval_records=eval_rows,
        adversarial_upsample_factor=2,
        seed=20261208,
    )

    assert stats["real_adversarial_unique_rows"] == 5
    assert stats["real_adversarial_weight"] >= 0.40
    assert stats["rejected_timeout_rows"] == 1
    assert stats["rejected_leakage_or_eval_overlap_rows"] == 1
    assert decision_report["harness_probe_rows_excluded_from_nl"] == 1
    assert decision_report["post_wave3_r9_plus_nl_summary"]["timeout_turns"] == 0
    assert decision_report["post_wave3_r9_plus_nl_summary"]["deterministic_pct"] == 100.0

    for row in replay_rows:
        assert not row["user_input"].startswith("[")
        assert row["expected_intent"]["action_type"] in WAVE_V4_ACTION_TYPES
        assert "não consegui consultar" not in json.dumps(row, ensure_ascii=False).casefold()

    # Door-count balance check across synthetic + live replay
    door_counts = Counter(len(r["world_state"].get("doors") or []) for r in replay_rows)
    for b in (0, 1, 2, 3):
        assert door_counts[b] > 0, f"Replay missing doors=={b}: {door_counts}"
