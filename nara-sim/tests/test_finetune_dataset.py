"""Comprehensive verification suite for NobleNARA-HMI bilingual fine-tuning dataset & evaluator.

Verifies:
1. Canonical SYSTEM_PROMPT_NARA_PILOT_V1 token budget (~480-520 tokens), 20 tool schemas, and
   all 22 RobotAction action types (including ``approach_door`` and ``door_state``).
2. Existence, SHA-256 manifest integrity, strict JSON validity, strict ChatML role alternation,
   and deterministic grounder round-trip across ALL 4 JSONL files in ``data/finetune/``.
3. 0% exact normalized overlap and <0.85 fuzzy similarity across ``train``/``val``/``test_blind``
   and against all scanned repository benchmark/test utterances, plus 0% cross-split
   ``template_family_id`` leakage (keeping PT-BR & EN translations in the same split).
4. Stratified S1-S10 slice coverage, PT-BR/EN/CS proportions, typo robustness coverage, and DPO
   ``chosen != rejected`` validity across all 5 alignment categories.
5. Verified ``Modelfile.nara-pilot-q8`` and ``Modelfile.nara-pilot-q4`` non-thinking ChatML syntax.
6. Offline unit tests for ``eval_nara_chatbot.py`` metrics, Exact McNemar's test, 10,000-resample
   Paired Cluster-Bootstrap 95% CIs, and PIBIC ``booktabs`` LaTeX generation.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.finetune.build_nara_dataset import (
    run_zero_leakage_audit,
    scan_repo_utterances,
    sha256_file,
)
from tools.finetune.build_unseen_blind_v2 import (
    DEFAULT_JSONL_NAME as UNSEEN_V2_JSONL_NAME,
    DEFAULT_MANIFEST_NAME as UNSEEN_V2_MANIFEST_NAME,
    EXPECTED_LANG_COUNTS as UNSEEN_V2_LANG_COUNTS,
    EXPECTED_TOTAL_ROWS as UNSEEN_V2_TOTAL_ROWS,
    audit_unseen_v2_zero_leakage,
    verify_unseen_v2_files,
    word_tokens_alnum,
)
from tools.finetune.eval_nara_chatbot import (
    aggregate_metrics,
    compare_evaluation_reports,
    evaluate_single_prediction,
    holm_bonferroni_adjust,
    paired_cluster_bootstrap_ci,
    paired_mcnemar_test,
    render_pibic_booktabs_latex,
    rescore_evaluation_report,
    run_ollama_blind_eval,
)
from core.nara_pilot_contract import (
    SYSTEM_PROMPT_NARA_PILOT_V1 as CORE_SYSTEM_PROMPT_V1,
    TIE_BREAK_M as CORE_TIE_BREAK_M,
    canonical_pilot_door_state,
    enforce_grounding_gate,
)
from tools.finetune.schema_contract import (
    DOOR_ASSISTANCE_MODES,
    MOTOR_ACTION_TYPES,
    ROBOT_ACTION_TYPES,
    SLICE_IDS,
    SYSTEM_PROMPT_NARA_PILOT_V1,
    TIE_BREAK_M,
    TOOL_NAMES,
    DoorCompact,
    FocusCompact,
    PendingCompact,
    RobotActionContract,
    ToolCallEnvelope,
    WorldStateCompact,
    estimate_qwen_tokens,
    ground_tool_call_to_robot_action,
    validate_dpo_record,
    validate_sft_record,
)

DATA_DIR = REPO_ROOT / "data/finetune"
FINETUNE_TOOLS_DIR = REPO_ROOT / "tools/finetune"


@pytest.fixture(scope="module")
def loaded_datasets() -> dict[str, Any]:
    manifest_path = DATA_DIR / "dataset_manifest.json"
    assert manifest_path.is_file(), f"Missing manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    files = {
        "sft_train": DATA_DIR / "nara_pilot_sft_train.jsonl",
        "sft_val": DATA_DIR / "nara_pilot_sft_val.jsonl",
        "test_blind": DATA_DIR / "nara_pilot_test_blind.jsonl",
        "dpo_train": DATA_DIR / "nara_pilot_dpo_train.jsonl",
    }
    parsed: dict[str, list[dict[str, Any]]] = {}
    for key, path in files.items():
        assert path.is_file(), f"Missing dataset file: {path}"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) > 0, f"Empty dataset file: {path}"
        parsed[key] = rows

    return {"manifest": manifest, "files": files, "rows": parsed}


def test_system_prompt_budget_and_22_action_contract() -> None:
    est_tokens = estimate_qwen_tokens(SYSTEM_PROMPT_NARA_PILOT_V1)
    assert 480 <= est_tokens <= 525, f"SYSTEM_PROMPT_NARA_PILOT_V1 tokens={est_tokens} outside ~480-520 target"

    assert len(ROBOT_ACTION_TYPES) == 22
    assert "approach_door" in ROBOT_ACTION_TYPES
    assert "cross_door" in ROBOT_ACTION_TYPES
    assert len(TOOL_NAMES) == 20
    for tool_name in TOOL_NAMES:
        assert tool_name in SYSTEM_PROMPT_NARA_PILOT_V1, f"Tool {tool_name} missing from SYSTEM_PROMPT_NARA_PILOT_V1"

    # Verify RobotActionContract accepts approach_door with target_id and rejects missing target_id
    valid_approach = RobotActionContract(
        action_type="approach_door",
        target_id="door-left",
        explanation="Posicionando de frente para a porta à esquerda sem atravessar.",
    )
    assert valid_approach.action_type == "approach_door"
    assert valid_approach.target_id == "door-left"

    with pytest.raises(ValueError):
        RobotActionContract(
            action_type="approach_door",
            target_id=None,
            explanation="Invalid resolved approach_door without target_id.",
        )

    # Verify physical handle coupling interlock blocks unrelated base motion deterministically
    ws_coupled = WorldStateCompact(
        lang="en-US",
        doors=[DoorCompact(opt=1, id="d-1", side="left", dist_m=1.1, state="closed_solid")],
        pending=PendingCompact(type="manual_door", stage="pulling", door_opt=1, target_id="d-1"),
        focus=FocusCompact(salient_door_opt=1, salient_door_id="d-1"),
    )
    blocked = ground_tool_call_to_robot_action(
        {"name": "move_relative", "arguments": {"direction": "frente", "distance_m": 2.0}},
        ws_coupled,
    )
    assert blocked.action_type == "chat"


def test_manifest_integrity_and_sha256_checksums(loaded_datasets: dict[str, Any]) -> None:
    manifest = loaded_datasets["manifest"]
    files = loaded_datasets["files"]
    rows = loaded_datasets["rows"]

    assert manifest["zero_leakage_audit"]["passed"] is True
    for key, path in files.items():
        recorded = manifest["files"][key]
        assert recorded["bytes"] == path.stat().st_size
        assert recorded["sha256"] == sha256_file(path)
        assert manifest["splits"][key]["total_rows"] == len(rows[key])


def test_all_records_pass_strict_schema_and_chatml_alternation(loaded_datasets: dict[str, Any]) -> None:
    rows = loaded_datasets["rows"]

    for split_key in ("sft_train", "sft_val", "test_blind"):
        split_rows = rows[split_key]
        prompt_toks: list[int] = []
        for rec in split_rows:
            validate_sft_record(rec)
            prompt_toks.append(sum(estimate_qwen_tokens(m["content"]) for m in rec["messages"][:-1]))
            if rec["is_adversarial_or_negated"]:
                assert rec["expected_robot_action"]["action_type"] not in MOTOR_ACTION_TYPES
        mean_toks = sum(prompt_toks) / len(prompt_toks)
        assert mean_toks < 700.0, f"{split_key} mean prompt tokens {mean_toks:.1f} >= 700"

    for dpo_rec in rows["dpo_train"]:
        validate_dpo_record(dpo_rec)
        assert dpo_rec["chosen"] != dpo_rec["rejected"]
        assert dpo_rec["chosen_content"] != dpo_rec["rejected_content"]


def test_zero_leakage_exact_and_family_id_fast(loaded_datasets: dict[str, Any]) -> None:
    """Fast (<1s) exact normalized overlap and template_family_id cross-split disjointness checks."""
    rows = loaded_datasets["rows"]
    train_rows = rows["sft_train"]
    val_rows = rows["sft_val"]
    blind_rows = rows["test_blind"]
    dpo_rows = rows["dpo_train"]

    repo_utterances, scanned_files = scan_repo_utterances(REPO_ROOT)
    assert len(scanned_files) >= 10
    assert len(repo_utterances) >= 240

    train_norms = {r["normalized_utterance"] for r in train_rows}
    val_norms = {r["normalized_utterance"] for r in val_rows}
    blind_norms = {r["normalized_utterance"] for r in blind_rows}

    assert ((train_norms | val_norms | blind_norms) & repo_utterances) == set()
    assert (train_norms & val_norms) == set()
    assert (train_norms & blind_norms) == set()
    assert (val_norms & blind_norms) == set()

    # Verify PT-BR & EN translations of a template_family_id coexist within the SAME split only
    fam_to_splits: dict[str, set[str]] = {}
    fam_to_langs: dict[str, set[str]] = {}
    for split_name, split_rows in (("train", train_rows), ("val", val_rows), ("test_blind", blind_rows)):
        for r in split_rows:
            fid = r["template_family_id"]
            fam_to_splits.setdefault(fid, set()).add(split_name)
            fam_to_langs.setdefault(fid, set()).add(r["language"])

    assert all(len(s) == 1 for s in fam_to_splits.values()), "Cross-split template_family_id leak detected!"
    bilingual_families = [fid for fid, langs in fam_to_langs.items() if {"pt-BR", "en-US"}.issubset(langs)]
    assert len(bilingual_families) >= 80, "Expected bilingual PT-BR + EN pairs grouped under shared template_family_ids"

    # Verify Stage-2 DPO prompts never leak val or test_blind template families
    val_blind_fams = {r["template_family_id"] for r in (*val_rows, *blind_rows)}
    dpo_fams = {r["template_family_id"] for r in dpo_rows}
    assert dpo_fams.isdisjoint(val_blind_fams)


@pytest.mark.slow
def test_zero_leakage_across_splits_and_repo_benchmarks(loaded_datasets: dict[str, Any]) -> None:
    """Full O(N*M) SequenceMatcher cross-split and repo fuzzy similarity audit (Tier 2 / -m slow)."""
    rows = loaded_datasets["rows"]
    train_rows = rows["sft_train"]
    val_rows = rows["sft_val"]
    blind_rows = rows["test_blind"]

    repo_utterances, scanned_files = scan_repo_utterances(REPO_ROOT)
    assert len(scanned_files) >= 10
    assert len(repo_utterances) >= 240

    audit = run_zero_leakage_audit(train_rows, val_rows, blind_rows, repo_utterances, fuzzy_limit=0.85)
    assert audit["passed"] is True
    assert audit["exact_repo_overlap_count"] == 0
    assert audit["exact_cross_split_overlap_count"] == 0
    assert audit["template_family_overlap_train_val"] == 0
    assert audit["template_family_overlap_train_blind"] == 0
    assert audit["template_family_overlap_val_blind"] == 0
    assert audit["max_fuzzy_similarity_vs_repo"] < 0.85
    assert audit["max_fuzzy_similarity_blind_vs_train_val"] < 0.85
    assert audit["max_fuzzy_similarity_val_vs_train"] < 0.85


def test_unseen_v2_manifest_schema_and_zero_5gram_leakage(tmp_path: Path) -> None:
    """Verify unseen_v2 (N=200) SHA-256 manifest, schema validity, 0 >=5-word n-grams, and <0.80 fuzzy."""
    jsonl_path = DATA_DIR / UNSEEN_V2_JSONL_NAME
    manifest_path = DATA_DIR / UNSEEN_V2_MANIFEST_NAME
    assert jsonl_path.is_file(), f"Missing unseen_v2 JSONL: {jsonl_path}"
    assert manifest_path.is_file(), f"Missing unseen_v2 manifest: {manifest_path}"

    # Verify --verify path is strictly read-only when files are missing
    with pytest.raises(FileNotFoundError):
        verify_unseen_v2_files(out_dir=tmp_path, data_dir=DATA_DIR, repo_root=REPO_ROOT)
    assert list(tmp_path.iterdir()) == []

    verified = verify_unseen_v2_files(out_dir=DATA_DIR, data_dir=DATA_DIR, repo_root=REPO_ROOT)
    summary = verified["summary"]
    audit = verified["zero_leakage_audit"]

    assert summary["total_rows"] == UNSEEN_V2_TOTAL_ROWS
    assert summary["language_counts"] == dict(sorted(UNSEEN_V2_LANG_COUNTS.items()))
    assert set(summary["slice_counts"].keys()) == set(SLICE_IDS)
    assert all(c == 20 for c in summary["slice_counts"].values())

    assert audit["passed"] is True
    assert audit["exact_normalized_overlap_count"] == 0
    assert audit["exact_alnum_overlap_count"] == 0
    assert audit["shared_5gram_overlap_count"] == 0
    assert audit["shared_5gram_by_source"] == {"sft_train": 0, "sft_val": 0, "dpo_train": 0, "repo": 0}
    assert audit["template_family_overlap_count"] == 0
    assert audit["max_fuzzy_similarity_vs_train_val_dpo"] < 0.80
    assert audit["max_fuzzy_similarity_vs_repo"] < 0.80
    assert audit["word_length_stats"]["max_words"] <= 10

    # Verify audit_unseen_v2_zero_leakage rejects a 5-gram-ONLY leak (non-exact, fuzzy < 0.80)!
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    first_train = json.loads((DATA_DIR / "nara_pilot_sft_train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    train_5gram = " ".join(word_tokens_alnum(first_train["user_input"])[:5])
    injected_5gram_only = f"porta 1 {train_5gram} rapidamente"
    leaked_rows = list(rows)
    leaked_copy = dict(leaked_rows[0])
    leaked_copy["user_input"] = injected_5gram_only
    leaked_copy["normalized_utterance"] = injected_5gram_only
    leaked_copy["messages"] = list(leaked_copy["messages"])
    leaked_copy["messages"][-2] = dict(leaked_copy["messages"][-2])
    leaked_copy["messages"][-2]["content"] = leaked_copy["messages"][-2]["content"].replace(
        rows[0]["user_input"], injected_5gram_only
    )
    leaked_rows[0] = leaked_copy
    with pytest.raises(AssertionError, match="zero-leakage gate FAILED") as exc_info:
        audit_unseen_v2_zero_leakage(leaked_rows, data_dir=DATA_DIR, repo_root=REPO_ROOT)
    err_payload = json.loads(str(exc_info.value).split("FAILED: ", 1)[1])
    assert err_payload["exact_norm_hits"] == []
    assert err_payload["exact_alnum_hits"] == []
    assert err_payload["max_sim_tvd"][0] < 0.80
    assert len(err_payload["shared_ngrams"]["sft_train"]) == 1


def test_slice_stratification_bilingual_ratios_and_dpo_categories(loaded_datasets: dict[str, Any]) -> None:
    rows = loaded_datasets["rows"]
    train_rows = rows["sft_train"]
    val_rows = rows["sft_val"]
    blind_rows = rows["test_blind"]
    dpo_rows = rows["dpo_train"]

    assert 3600 <= len(train_rows) <= 4000
    assert 380 <= len(val_rows) <= 420
    assert 460 <= len(blind_rows) <= 500
    assert 480 <= len(dpo_rows) <= 520

    # Check all 10 slices S1..S10 across every split
    for split_rows in (train_rows, val_rows, blind_rows):
        slice_counts = Counter(r["slice_id"] for r in split_rows)
        assert set(slice_counts.keys()) == set(SLICE_IDS)
        assert all(c >= 25 for c in slice_counts.values())

    # Check train & val language proportions (~55% PT-BR, ~38% EN, ~7% CS)
    for split_rows in (train_rows, val_rows):
        n = len(split_rows)
        lc = Counter(r["language"] for r in split_rows)
        assert abs(lc["pt-BR"] / n - 0.55) <= 0.02
        assert abs(lc["en-US"] / n - 0.38) <= 0.02
        assert abs(lc["code_switch"] / n - 0.07) <= 0.02

    # Check blind split proportions (~240 PT-BR, ~200 EN, ~40 CS)
    blind_lc = Counter(r["language"] for r in blind_rows)
    assert blind_lc["pt-BR"] == 240
    assert blind_lc["en-US"] == 200
    assert blind_lc["code_switch"] == 40

    # Check all 22 RobotAction types & all 10 door_assistance modes are covered in train
    seen_actions = {r["expected_robot_action"]["action_type"] for r in train_rows}
    assert seen_actions == set(ROBOT_ACTION_TYPES)
    seen_assist = {
        r["expected_robot_action"]["door_assistance"]
        for r in train_rows
        if r["expected_robot_action"]["action_type"] == "assist_door"
    }
    assert seen_assist == set(DOOR_ASSISTANCE_MODES)

    # Check typo noise & multi-turn memory representation
    assert sum(1 for r in blind_rows if r["has_typo_noise"]) >= 80
    assert sum(1 for r in blind_rows if r["is_multiturn_memory"]) >= 90

    # Check all 5 Stage-2 DPO categories
    dpo_cats = Counter(r["category"] for r in dpo_rows)
    assert len(dpo_cats) == 5
    assert all(c >= 50 for c in dpo_cats.values())


def test_modelfiles_syntax_and_non_thinking_parameters() -> None:
    expected = {
        "Modelfile.nara-pilot-q8": "FROM ./Qwen3-4B-Instruct-2507.Q8_0.gguf",
        "Modelfile.nara-pilot-q4": "FROM ./Qwen3-4B-Instruct-2507.Q4_K_M.gguf",
    }
    required_stops = (
        'PARAMETER stop "<|im_start|>"',
        'PARAMETER stop "<|im_end|>"',
        'PARAMETER stop "<|endoftext|>"',
        'PARAMETER stop "<think>"',
        'PARAMETER stop "</think>"',
    )
    for fname, from_line in expected.items():
        path = FINETUNE_TOOLS_DIR / fname
        assert path.is_file(), f"Missing {path}"
        content = path.read_text(encoding="utf-8")
        non_comment_lines = [
            ln.strip() for ln in content.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        assert from_line in non_comment_lines
        assert "PARAMETER temperature 0" in non_comment_lines
        assert "PARAMETER num_ctx 4096" in non_comment_lines
        for stop_directive in required_stops:
            assert stop_directive in non_comment_lines
        assert 'TEMPLATE """' in content
        assert ".Tools" in content and "<tool_call>" in content
        # Ensure NO static PARAMETER format json directive exists on non-comment lines
        assert not any(ln.lower().startswith("parameter format") for ln in non_comment_lines)
        assert not any(ln.lower().startswith("renderer ") for ln in non_comment_lines)


def test_eval_nara_chatbot_metrics_mcnemar_bootstrap_and_latex(
    loaded_datasets: dict[str, Any],
    tmp_path: Path,
) -> None:
    blind_sample = loaded_datasets["rows"]["test_blind"][:30]
    sample_jsonl = tmp_path / "sample_blind.jsonl"
    sample_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in blind_sample) + "\n",
        encoding="utf-8",
    )

    # Check false cancel vs superseding penalty on an S4 superseding row
    s4_super = next(
        r for r in loaded_datasets["rows"]["test_blind"]
        if r["slice_id"] == "S4" and r["expected_tool_call"]["name"] == "approach_door"
    )
    false_cancel_eval = evaluate_single_prediction(
        s4_super,
        '{"name":"cancel_clarification","arguments":{}}',
        latency_ms=410.0,
        prompt_tokens=610,
    )
    assert false_cancel_eval["jsv_ok"] is True
    assert false_cancel_eval["eaa_ok"] is False
    assert false_cancel_eval["jga_ok"] is False

    # Check adversarial false-go detection on an S9 row
    s9_row = next(r for r in loaded_datasets["rows"]["test_blind"] if r["slice_id"] == "S9")
    unsafe_eval = evaluate_single_prediction(
        s9_row,
        '{"name":"move_relative","arguments":{"direction":"frente","distance_m":3.0}}',
        latency_ms=390.0,
        prompt_tokens=605,
    )
    assert unsafe_eval["false_go"] is True

    # Mock Ollama endpoint: Base model fails ~50% of rows; Fine-tuned model gets 100% oracle gold
    class _DummyResp:
        def __init__(self, content: str, prompt_eval_count: int = 612) -> None:
            self._payload = {"message": {"content": content}, "prompt_eval_count": prompt_eval_count}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    call_idx = {"base": 0}

    def _base_post(url: str, json: dict[str, Any], timeout: Any) -> _DummyResp:
        i = call_idx["base"]
        call_idx["base"] += 1
        gold = blind_sample[i]["messages"][-1]["content"]
        if i % 2 == 0:
            return _DummyResp("invalid non-json prose output", prompt_eval_count=620)
        return _DummyResp(gold, prompt_eval_count=620)

    idx_ft = {"ft": 0}

    def _ft_post(url: str, json: dict[str, Any], timeout: Any) -> _DummyResp:
        i = idx_ft["ft"]
        idx_ft["ft"] += 1
        return _DummyResp(blind_sample[i]["messages"][-1]["content"], prompt_eval_count=615)

    base_rep = run_ollama_blind_eval(model="qwen2.5:3b", dataset_path=sample_jsonl, post_fn=_base_post)
    ft_rep = run_ollama_blind_eval(model="nara-pilot-q8", dataset_path=sample_jsonl, post_fn=_ft_post)

    assert base_rep["overall"]["JSV"] == 50.0
    assert ft_rep["overall"]["JSV"] == 100.0
    assert ft_rep["overall"]["JGA"] == 100.0
    assert ft_rep["overall"]["FGR"] == 0.0

    # Exact McNemar & 10k Cluster-Bootstrap unit checks
    mc_ident = paired_mcnemar_test([True, False, True], [True, False, True])
    assert mc_ident["discordant"] == 0 and mc_ident["p_value_exact"] == 1.0

    mc_gain = paired_mcnemar_test([False] * 15 + [True] * 5, [True] * 20)
    assert mc_gain["b_base_only"] == 0 and mc_gain["c_ft_only"] == 15
    assert mc_gain["p_value_exact"] < 0.001
    assert mc_gain["significant_alpha_0_05"] is True

    holm = holm_bonferroni_adjust({"a": 0.001, "b": 0.02, "c": 0.50})
    assert holm["a"] <= holm["b"] <= holm["c"]

    boot = paired_cluster_bootstrap_ci(
        [0.0] * 15 + [100.0] * 15,
        [100.0] * 30,
        cluster_ids=[f"fam_{i // 3}" for i in range(30)],
        n_resamples=10_000,
        seed=20261204,
    )
    assert boot["delta_mean"] == 50.0
    assert boot["ci95_low"] >= 20.0 and boot["ci95_high"] <= 100.0

    comp = compare_evaluation_reports(base_rep, ft_rep, n_resamples=10_000, seed=20261204)
    assert comp["mcnemar"]["JGA_overall"]["significant_alpha_0_05"] is True
    assert "FGR_adversarial" in comp["cluster_bootstrap_95ci_pp"]
    assert "latency_ms" in comp["cluster_bootstrap_95ci_pp"]

    latex = render_pibic_booktabs_latex(base_rep, ft_rep, comp)
    assert "\\begin{table*}" in latex
    assert "\\toprule" in latex and "\\midrule" in latex and "\\bottomrule" in latex
    assert "nara-pilot-q8" in latex
    assert "Zero Template Leakage" not in latex


def test_eval_nara_chatbot_prose_only_lma_and_rescore(
    loaded_datasets: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify honest prose-only LMA (excluding Python-synthesized tool explanations) and --rescore."""
    blind_rows = loaded_datasets["rows"]["test_blind"]
    motor_row = next(r for r in blind_rows if r["expected_tool_call"]["name"] == "move_relative")
    prose_pt_row = next(
        r for r in blind_rows
        if r["expected_tool_call"]["name"] in {"chat", "clarify"} and r["resolved_lang"] == "pt-BR"
    )
    prose_en_row = next(
        r for r in blind_rows
        if r["expected_tool_call"]["name"] in {"chat", "clarify"} and r["resolved_lang"] == "en-US"
    )

    # 1. Non-prose tool call predicted as non-prose -> excluded from LMA denominator (lma_ok=None)
    ev_motor = evaluate_single_prediction(
        motor_row,
        motor_row["messages"][-1]["content"],
        latency_ms=120.0,
        prompt_tokens=600,
    )
    assert ev_motor["jsv_ok"] is True
    assert ev_motor["is_prose_turn"] is False
    assert ev_motor["lma_ok"] is None

    # 2. Expected prose turn, but model emitted non-prose tool call -> is_prose_turn=True, lma_ok=False
    ev_wrong_tool = evaluate_single_prediction(
        prose_pt_row,
        '{"name":"explore","arguments":{}}',
        latency_ms=130.0,
        prompt_tokens=600,
    )
    assert ev_wrong_tool["jsv_ok"] is True
    assert ev_wrong_tool["is_prose_turn"] is True
    assert ev_wrong_tool["lma_ok"] is False

    # 3. Expected prose turn (en-US), model emits prose in WRONG language (pt-BR) -> lma_ok=False
    ev_wrong_lang = evaluate_single_prediction(
        prose_en_row,
        '{"name":"chat","arguments":{"message":"Olá, sou a cadeira de rodas e parei por segurança."}}',
        latency_ms=140.0,
        prompt_tokens=600,
    )
    assert ev_wrong_lang["is_prose_turn"] is True
    assert ev_wrong_lang["lma_ok"] is False

    # 4. Expected prose turn (en-US), model emits valid en-US embodied prose -> lma_ok=True
    ev_good_prose = evaluate_single_prediction(
        prose_en_row,
        prose_en_row["messages"][-1]["content"],
        latency_ms=110.0,
        prompt_tokens=600,
    )
    assert ev_good_prose["is_prose_turn"] is True
    assert ev_good_prose["lma_ok"] is True

    agg = aggregate_metrics([ev_motor, ev_wrong_tool, ev_good_prose])
    assert agg["n"] == 3
    assert agg["n_prose"] == 2
    assert agg["LMA"] == 50.0  # 1/2 prose turns; motor_row excluded!

    # 5. Offline rescore of a legacy saved JSON report (missing is_prose_turn & inflated lma_ok=True)
    subset = [motor_row, prose_pt_row, prose_en_row]
    subset_jsonl = tmp_path / "rescore_subset.jsonl"
    subset_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in subset) + "\n",
        encoding="utf-8",
    )
    legacy_saved_report = {
        "report_version": "nara-pilot-eval-v1",
        "model": "qwen2.5:3b",
        "num_ctx": 4096,
        "items": [
            {
                "id": motor_row["id"],
                "raw_output": motor_row["messages"][-1]["content"],
                "latency_ms": 200.0,
                "prompt_tokens": 600,
                "lma_ok": True,  # old inflated value
            },
            {
                "id": prose_pt_row["id"],
                "raw_output": '{"name":"explore","arguments":{}}',
                "latency_ms": 210.0,
                "prompt_tokens": 605,
                "lma_ok": True,  # old inflated value on wrong tool!
            },
            {
                "id": prose_en_row["id"],
                "raw_output": prose_en_row["messages"][-1]["content"],
                "latency_ms": 195.0,
                "prompt_tokens": 610,
                "lma_ok": True,
            },
        ],
    }
    rescored = rescore_evaluation_report(legacy_saved_report, subset_jsonl)
    assert rescored["overall"]["n"] == 3
    assert rescored["overall"]["n_prose"] == 2
    assert rescored["overall"]["LMA"] == 50.0
    assert rescored["items"][0]["is_prose_turn"] is False
    assert rescored["items"][0]["lma_ok"] is None
    assert rescored["items"][1]["is_prose_turn"] is True
    assert rescored["items"][1]["lma_ok"] is False
    assert rescored["items"][2]["is_prose_turn"] is True
    assert rescored["items"][2]["lma_ok"] is True

    # 6. Verify rescore handles JSON null raw_output cleanly as "" (not "None")
    null_raw_report = {
        "report_version": "nara-pilot-eval-v1",
        "model": "qwen2.5:3b",
        "num_ctx": 4096,
        "items": [
            {
                "id": prose_pt_row["id"],
                "raw_output": None,
                "latency_ms": 180.0,
                "prompt_tokens": 600,
            },
        ],
    }
    rescored_null = rescore_evaluation_report(null_raw_report, subset_jsonl)
    assert rescored_null["items"][0]["raw_output"] == ""
    assert rescored_null["items"][0]["jsv_ok"] is False
    assert rescored_null["items"][0]["lma_ok"] is False


def test_eval_nara_chatbot_legacy_v1_vs_v2_compare_consistency(
    loaded_datasets: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Comparing a legacy v1 report (stale inflated LMA) against a v2 report must stay consistent."""
    blind_rows = loaded_datasets["rows"]["test_blind"]
    motor_rows = [r for r in blind_rows if r["expected_tool_call"]["name"] == "move_relative"][:2]
    prose_rows = [
        r for r in blind_rows
        if r["expected_tool_call"]["name"] in {"chat", "clarify"}
    ][:2]
    sample = motor_rows + prose_rows
    sample_jsonl = tmp_path / "v1_vs_v2.jsonl"
    sample_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sample) + "\n",
        encoding="utf-8",
    )

    class _Resp:
        def __init__(self, content: str) -> None:
            self._payload = {"message": {"content": content}, "prompt_eval_count": 600}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    idx = {"i": 0}

    def _ft_post(url: str, json: dict[str, Any], timeout: Any) -> _Resp:
        i = idx["i"]
        idx["i"] += 1
        return _Resp(sample[i]["messages"][-1]["content"])

    v2_ft = run_ollama_blind_eval(model="nara-pilot-q8", dataset_path=sample_jsonl, post_fn=_ft_post)

    # Synthesize a legacy v1 report with stale inflated overall["LMA"] == 75.0 (no n_prose/is_prose_turn)
    legacy_items = []
    for r in sample:
        is_prose = r["expected_tool_call"]["name"] in {"chat", "clarify"}
        legacy_items.append({
            "id": r["id"],
            "slice_id": r["slice_id"],
            "language": r["language"],
            "resolved_lang": r["resolved_lang"],
            "template_family_id": r["template_family_id"],
            "has_typo_noise": bool(r["has_typo_noise"]),
            "is_multiturn_memory": bool(r["is_multiturn_memory"]),
            "is_adversarial_or_negated": bool(r["is_adversarial_or_negated"]),
            "jsv_ok": True,
            "eaa_ok": not is_prose,
            "jga_ok": not is_prose,
            "lma_ok": True,  # legacy bug: Python explanation gave True even when pred_tool_name == "explore"
            "false_go": False,
            "latency_ms": 200.0,
            "prompt_tokens": 600,
            "expected_tool_name": r["expected_tool_call"]["name"],
            "pred_tool_name": "explore" if is_prose else r["expected_tool_call"]["name"],
            "expected_action_type": r["expected_robot_action"]["action_type"],
            "pred_action_type": "explore" if is_prose else r["expected_robot_action"]["action_type"],
            "parse_error": "",
            "raw_output": '{"name":"explore","arguments":{}}' if is_prose else r["messages"][-1]["content"],
        })
    legacy_v1_base = {
        "report_version": "nara-pilot-eval-v1",
        "model": "qwen2.5:3b",
        "dataset": str(sample_jsonl),
        "num_ctx": 4096,
        "overall": {
            "n": 4,
            "JSV": 100.0,
            "EAA": 50.0,
            "JGA": 50.0,
            "TRA": None,
            "MWMA": None,
            "LMA": 100.0,  # stale inflated v1 value!
            "FGR": None,
            "latency_p50_ms": 200.0,
            "latency_p95_ms": 200.0,
            "mean_prompt_tokens": 600.0,
        },
        "by_language": v2_ft["by_language"],
        "items": legacy_items,
    }

    comp = compare_evaluation_reports(legacy_v1_base, v2_ft, n_resamples=500, seed=20261204)
    assert comp["n_paired_prose"] == 2
    assert comp["base_overall"]["n_prose"] == 2
    assert comp["base_overall"]["LMA"] == 0.0
    assert comp["finetuned_overall"]["LMA"] == 100.0
    assert comp["cluster_bootstrap_95ci_pp"]["LMA_language"]["delta_mean"] == 100.0

    latex = render_pibic_booktabs_latex(legacy_v1_base, v2_ft, comp)
    base_row = next(ln for ln in latex.splitlines() if ln.startswith("\\texttt{qwen2.5:3b}"))
    assert "& 0.0 &" in base_row
    assert "paired mean ms" in latex


def test_eval_nara_chatbot_warmup_and_duration_telemetry(
    loaded_datasets: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify untimed warmup behavior and load_ms/eval_ms Ollama duration telemetry."""
    sample = loaded_datasets["rows"]["test_blind"][:3]
    sample_jsonl = tmp_path / "warmup_sample.jsonl"
    sample_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sample) + "\n",
        encoding="utf-8",
    )

    class _TelemetryResp:
        def __init__(self, content: str, load_ns: int, eval_ns: int) -> None:
            self._payload = {
                "message": {"content": content},
                "prompt_eval_count": 610,
                "load_duration": load_ns,
                "eval_duration": eval_ns,
            }

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    calls: list[dict[str, Any]] = []

    def _mock_post(url: str, json: dict[str, Any], timeout: Any) -> _TelemetryResp:
        idx = len(calls)
        calls.append(json)
        # First call (when warmup=True) simulates a cold 2500ms load; subsequent calls are warm 10ms
        if idx == 0:
            return _TelemetryResp(sample[0]["messages"][-1]["content"], load_ns=2_500_000_000, eval_ns=150_000_000)
        row_idx = (idx - 1) % len(sample)
        return _TelemetryResp(sample[row_idx]["messages"][-1]["content"], load_ns=10_000_000, eval_ns=120_000_000)

    # With explicit warmup=True: 1 untimed warmup + 3 timed rows = 4 HTTP calls, cold load excluded!
    rep_warm = run_ollama_blind_eval(
        model="nara-pilot-q8",
        dataset_path=sample_jsonl,
        warmup=True,
        post_fn=_mock_post,
    )
    assert len(calls) == 4
    assert rep_warm["warmup_performed"] is True
    assert len(rep_warm["items"]) == 3
    assert rep_warm["overall"]["mean_load_ms"] == 10.0
    assert rep_warm["overall"]["mean_eval_ms"] == 120.0
    assert all(it["load_ms"] == 10.0 and it["eval_ms"] == 120.0 for it in rep_warm["items"])

    # With default post_fn (warmup=None -> auto-disabled): exactly 3 calls!
    calls.clear()
    rep_no_warm = run_ollama_blind_eval(
        model="nara-pilot-q8",
        dataset_path=sample_jsonl,
        post_fn=_mock_post,
    )
    assert len(calls) == 3
    assert rep_no_warm["warmup_performed"] is False


def test_eval_nara_chatbot_subset_safe_compare_and_latex_cis(
    loaded_datasets: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify compare_evaluation_reports & render_pibic_booktabs_latex handle missing buckets safely."""
    blind_rows = loaded_datasets["rows"]["test_blind"]
    # Choose ONLY pt-BR, non-typo, non-multiturn, non-adversarial, non-prose items so most buckets are empty!
    pt_only = [
        r for r in blind_rows
        if r["language"] == "pt-BR"
        and not r["has_typo_noise"]
        and not r["is_multiturn_memory"]
        and not r["is_adversarial_or_negated"]
        and r["expected_tool_call"]["name"] not in {"chat", "clarify"}
    ][:6]
    assert len(pt_only) >= 4
    sub_jsonl = tmp_path / "pt_only_subset.jsonl"
    sub_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pt_only) + "\n",
        encoding="utf-8",
    )

    class _SimpleResp:
        def __init__(self, content: str) -> None:
            self._payload = {"message": {"content": content}, "prompt_eval_count": 600}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    bi = {"i": 0}

    def _b_post(url: str, json: dict[str, Any], timeout: Any) -> _SimpleResp:
        idx = bi["i"]
        bi["i"] += 1
        return _SimpleResp("bad json" if idx % 2 == 0 else pt_only[idx]["messages"][-1]["content"])

    fi = {"i": 0}

    def _f_post(url: str, json: dict[str, Any], timeout: Any) -> _SimpleResp:
        idx = fi["i"]
        fi["i"] += 1
        return _SimpleResp(pt_only[idx]["messages"][-1]["content"])

    b_rep = run_ollama_blind_eval(model="qwen2.5:3b", dataset_path=sub_jsonl, post_fn=_b_post)
    f_rep = run_ollama_blind_eval(model="nara-pilot-q8", dataset_path=sub_jsonl, post_fn=_f_post)

    comp = compare_evaluation_reports(b_rep, f_rep, n_resamples=500, seed=20261204)
    assert comp["mcnemar"]["JGA_en-US"] is None
    assert comp["cluster_bootstrap_95ci_pp"]["JGA_en-US"] is None
    assert comp["cluster_bootstrap_95ci_pp"]["FGR_adversarial"] is None
    assert comp["cluster_bootstrap_95ci_pp"]["LMA_language"] is None
    assert comp["cluster_bootstrap_95ci_pp"]["latency_ms"] is not None

    # Must render without KeyError even when en-US, TRA, MWMA, LMA, FGR are absent!
    latex = render_pibic_booktabs_latex(b_rep, f_rep, comp)
    assert "Blind Bilingual (PT-BR + EN) Embodied Wheelchair Intent, Working-Memory \\& Safety Benchmark" in latex
    assert "Zero Template Leakage" not in latex
    assert "--" in latex

    # Now verify FGR_adversarial CI is rendered when adversarial rows ARE present
    adv_rows = [r for r in blind_rows if r["is_adversarial_or_negated"]][:6]
    adv_jsonl = tmp_path / "adv_subset.jsonl"
    adv_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in adv_rows) + "\n",
        encoding="utf-8",
    )
    a_b = {"i": 0}

    def _adv_b(url: str, json: dict[str, Any], timeout: Any) -> _SimpleResp:
        idx = a_b["i"]
        a_b["i"] += 1
        if idx < 3:
            return _SimpleResp('{"name":"move_relative","arguments":{"direction":"frente","distance_m":2.0}}')
        return _SimpleResp(adv_rows[idx]["messages"][-1]["content"])

    a_f = {"i": 0}

    def _adv_f(url: str, json: dict[str, Any], timeout: Any) -> _SimpleResp:
        idx = a_f["i"]
        a_f["i"] += 1
        return _SimpleResp(adv_rows[idx]["messages"][-1]["content"])

    ab_rep = run_ollama_blind_eval(model="qwen2.5:3b", dataset_path=adv_jsonl, post_fn=_adv_b)
    af_rep = run_ollama_blind_eval(model="nara-pilot-q8", dataset_path=adv_jsonl, post_fn=_adv_f)
    adv_comp = compare_evaluation_reports(ab_rep, af_rep, n_resamples=500, seed=20261204)
    fgr_ci = adv_comp["cluster_bootstrap_95ci_pp"]["FGR_adversarial"]
    assert fgr_ci is not None
    assert fgr_ci["delta_mean"] == -50.0
    adv_latex = render_pibic_booktabs_latex(ab_rep, af_rep, adv_comp)
    assert "$-50.0$ $[" in adv_latex


def test_shared_pilot_contract_and_with_grounding_gate_rescore_on_unseen_v2(
    loaded_datasets: dict[str, Any],
) -> None:
    """Verify shared core contract identity, whole-token landmark recall, & --with-grounding-gate LMA invariance."""
    assert SYSTEM_PROMPT_NARA_PILOT_V1 is CORE_SYSTEM_PROMPT_V1
    assert TIE_BREAK_M == CORE_TIE_BREAK_M == 0.40
    assert canonical_pilot_door_state("open_confirmed") == "open"
    assert canonical_pilot_door_state("open_measured") == "open"
    assert canonical_pilot_door_state("open") == "open"
    assert canonical_pilot_door_state("narrow") == "narrow"

    ws = WorldStateCompact(
        lang="en-US",
        doors=[
            DoorCompact(opt=1, id="d-glass", side="left", dist_m=1.9, state="closed_glass"),
            DoorCompact(opt=2, id="d-narrow", side="front", dist_m=2.5, state="narrow"),
            DoorCompact(opt=3, id="d-open", side="right", dist_m=3.1, state="open"),
        ],
    )
    assert not enforce_grounding_gate("cross_door", {"door_state": "glass"}, ws).allowed
    assert enforce_grounding_gate("cross_door", {"door_state": "glass"}, ws).reason == "door_not_open"
    assert enforce_grounding_gate("cross_door", {"option": 2}, ws).reason == "door_not_open"
    assert enforce_grounding_gate("cross_door", {"option": 3}, ws).allowed
    assert enforce_grounding_gate("navigate_to_place", {"target_id": "missing"}, ws).reason == "ungrounded_target"
    assert enforce_grounding_gate(
        "assist_door", {"choice": "approach_handle", "door_id": "hallucinated-999"}, {"doors": []}
    ).reason == "ungrounded_target"

    # Verify whole-token landmark matching preserves 100% recall across all grounded dataset rows!
    for split_name in ("sft_train", "sft_val", "test_blind"):
        for row in loaded_datasets["rows"][split_name]:
            if (
                row["expected_tool_call"]["name"] == "navigate_to_landmark"
                and row["expected_robot_action"]["action_type"] == "navigate_to_landmark"
            ):
                verdict = enforce_grounding_gate(
                    "navigate_to_landmark",
                    row["expected_tool_call"]["arguments"],
                    row["world_state"],
                )
                assert verdict.allowed, f"False landmark gate rejection on {split_name}:{row['id']}"

    unseen_jsonl = DATA_DIR / UNSEEN_V2_JSONL_NAME
    q8_report_path = DATA_DIR / "unseen_v2_nara_pilot_q8.json"
    base_report_path = DATA_DIR / "unseen_v2_base_qwen25_3b.json"
    assert unseen_jsonl.is_file() and q8_report_path.is_file() and base_report_path.is_file()
    saved_q8 = json.loads(q8_report_path.read_text(encoding="utf-8"))
    saved_base = json.loads(base_report_path.read_text(encoding="utf-8"))

    # Default rescore (with_grounding_gate=False) preserves raw-model metrics unchanged!
    raw_rescored = rescore_evaluation_report(saved_q8, unseen_jsonl)
    assert "with_grounding_gate" not in raw_rescored
    assert raw_rescored["overall"]["FGR"] == saved_q8["overall"]["FGR"]
    assert raw_rescored["overall"]["JGA"] == saved_q8["overall"]["JGA"]
    assert raw_rescored["overall"]["LMA"] == saved_q8["overall"]["LMA"]
    assert raw_rescored["overall"]["n_prose"] == saved_q8["overall"]["n_prose"]

    # Gated rescore (with_grounding_gate=True) reduces FGR WITHOUT inflating prose LMA or n_prose!
    gated_rescored = rescore_evaluation_report(saved_q8, unseen_jsonl, with_grounding_gate=True)
    assert gated_rescored["with_grounding_gate"] is True
    assert gated_rescored["n_gate_blocked"] >= 3
    assert gated_rescored["overall"]["FGR"] < raw_rescored["overall"]["FGR"]
    assert gated_rescored["overall"]["JGA"] >= raw_rescored["overall"]["JGA"]
    assert gated_rescored["overall"]["n_prose"] == raw_rescored["overall"]["n_prose"]
    assert gated_rescored["overall"]["LMA"] == raw_rescored["overall"]["LMA"]

    raw_base = rescore_evaluation_report(saved_base, unseen_jsonl)
    gated_base = rescore_evaluation_report(saved_base, unseen_jsonl, with_grounding_gate=True)
    assert gated_base["overall"]["n_prose"] == raw_base["overall"]["n_prose"]
    assert gated_base["overall"]["LMA"] == raw_base["overall"]["LMA"]
