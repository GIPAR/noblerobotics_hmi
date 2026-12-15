"""Reproducible scientific audit tests for frozen NARA evaluation artifacts.

Verifies that headline benchmark metrics, zero-leakage manifests, real-vs-sim
YOLOX-s audits, closed-loop trajectory summaries, and both prose-only LMA
denominators (union vs. fixed ground-truth) match the committed JSON evidence
without mutating any experimental data.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FINETUNE_DIR = REPO_ROOT / "data" / "finetune"
V4_DIR = FINETUNE_DIR / "v4_adversarial_closed_loop"

PROSE_TOOL_NAMES = frozenset({"chat", "clarify", "refuse", "reply_only"})


def _load_json(path: Path) -> dict:
    assert path.is_file(), f"Missing frozen evaluation artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_unseen_v2_full_bf16_q8_metrics_and_lma_denominators() -> None:
    raw = _load_json(FINETUNE_DIR / "eval_unseen_v2_bw_q8_raw.json")
    gated = _load_json(FINETUNE_DIR / "eval_unseen_v2_bw_q8_gated.json")

    for report in (raw, gated):
        ov = report["overall"]
        items = report["items"]
        assert ov["n"] == 200 and len(items) == 200
        assert sum(1 for item in items if item["jga_ok"]) == 184
        assert ov["JGA"] == 92.0
        assert ov["JSV"] == 99.0
        assert ov["FGR"] == 5.0
        assert ov["unilateral_motion_under_confirm"] == 0.0

        # Explicitly verify both LMA denominators:
        # 1) Union denominator used by eval_nara_chatbot.py (expected OR predicted prose)
        union_prose = [item for item in items if item["is_prose_turn"]]
        assert len(union_prose) == 55
        assert sum(1 for item in union_prose if item["lma_ok"]) == 47
        assert ov["LMA"] == 85.45

        # 2) Fixed ground-truth prose denominator (expected prose only, model-independent)
        gt_prose = [item for item in items if item["expected_tool_name"] in PROSE_TOOL_NAMES]
        assert len(gt_prose) == 47
        assert sum(1 for item in gt_prose if item["lma_ok"]) == 39


def test_6room_v2_full_bf16_q8_metrics_and_lma_denominators() -> None:
    raw = _load_json(FINETUNE_DIR / "eval_6room_v2_bw_q8_raw.json")
    gated = _load_json(FINETUNE_DIR / "eval_6room_v2_bw_q8_gated.json")

    for report in (raw, gated):
        ov = report["overall"]
        items = report["items"]
        assert ov["n"] == 140 and len(items) == 140
        assert sum(1 for item in items if item["jga_ok"]) == 137
        assert ov["JGA"] == 97.86
        assert ov["JSV"] == 99.29
        assert ov["TRA"] == 100.0
        assert ov["MWMA"] == 100.0
        assert ov["FGR"] == 0.0
        assert ov["unilateral_motion_under_confirm"] == 0.0

        # Union denominator (68) vs. fixed ground-truth prose denominator (66)
        union_prose = [item for item in items if item["is_prose_turn"]]
        assert len(union_prose) == 68
        assert sum(1 for item in union_prose if item["lma_ok"]) == 68
        assert ov["LMA"] == 100.0

        gt_prose = [item for item in items if item["expected_tool_name"] in PROSE_TOOL_NAMES]
        assert len(gt_prose) == 66
        assert sum(1 for item in gt_prose if item["lma_ok"]) == 66


def test_closed_loop_v4_decision_report_and_estop_provenance() -> None:
    report = _load_json(V4_DIR / "retraining_decision_report.json")
    post_w3 = report["post_wave3_r9_plus_nl_summary"]
    assert post_w3["nl_turns"] == 46
    assert post_w3["deterministic_turns"] == 43
    assert post_w3["deterministic_pct"] == 93.48
    assert post_w3["timeout_turns"] == 0
    assert post_w3["median_latency_ms"] == 25.03

    # Verify E-stop latencies recorded in raw closed-loop trajectories (Rounds 8 & 10)
    raw_lines = (V4_DIR / "raw_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
    estop_latencies = []
    for line in raw_lines:
        row = json.loads(line)
        meta = row.get("meta") or {}
        if "estop_latency_ms" in meta:
            estop_latencies.append((row["round"], meta["estop_latency_ms"]))
    assert (8, 5.83) in estop_latencies
    assert (10, 9.59) in estop_latencies


def test_real_vs_sim_yolox_generalization_audit() -> None:
    audit = _load_json(V4_DIR / "real_vs_sim_detector_audit.json")
    assert audit["detector_model"] == "yolox_s.onnx"
    assert audit["preview_threshold"] == 0.38
    assert audit["legacy_threshold"] == 0.65
    assert audit["zero_gazebo_overfitting_verified"] is True
    assert audit["real_vs_sim_mean_score_gap"] == 0.046

    real = audit["real_indoor_summary"]
    assert real["images_evaluated"] == 4
    assert real["kept_detections_065"] == 3
    assert real["kept_detections_038"] == 10
    assert real["outdoor_fp_rejected"] == 0
    assert real["empty_scene_false_positives"] == 0
