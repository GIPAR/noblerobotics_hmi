"""Verification suite for Blackwell 96 GB Part 1:
- ``door_state="narrow"`` contract, schema, grounding gate, live ``door_dialogue``, and V1 non-regression
- Mega Corpus v2 (``data/finetune/v2_blackwell/``, 16,600 rows) manifest integrity, SHA-256,
  strict schema + grounding-gate compliance, zero-leakage audit, and negative leak detection.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from unittest.mock import Mock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "nara-sim/src/smartwheelchair/scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import backend.agent.intent as intent_mod
from backend.agent.door_dialogue import DoorReference, door_options, resolve_door
from backend.agent.intent import parse_robot_intent
from core.nara_pilot_contract import (
    MIN_NAVIGABLE_DOOR_WIDTH_M,
    NARA_PILOT_SYSTEM_PROMPT,
    SYSTEM_PROMPT_NARA_PILOT_V1,
    SYSTEM_PROMPT_NARA_PILOT_V2,
    enforce_grounding_gate,
)
from tools.finetune.build_nara_dataset import sha256_file
from tools.finetune.build_nara_dataset_v2_mega import (
    DEFAULT_OUT_DIR as V2_BW_DIR,
    DPO_CATEGORIES,
    EXPECTED_COUNTS,
    HELDOUT_FUZZY_CEILING,
    MANIFEST_FILENAME,
    audit_mega_zero_leakage,
    extract_ngrams,
    load_heldout_reference_corpora,
    verify_v2_blackwell_dir,
    word_tokens_alnum,
)
from tools.finetune.eval_nara_chatbot import rescore_evaluation_report
from tools.finetune.schema_contract import (
    BLACKWELL_V2_SLICE_IDS,
    DOOR_ASSISTANCE_MODES,
    MOTOR_ACTION_TYPES,
    ROBOT_ACTION_TYPES,
    TOOL_NAMES,
    DoorCompact,
    DoorReferenceContract,
    ToolCallEnvelope,
    WorldStateCompact,
    ground_tool_call_to_robot_action,
    normalize_text,
    parse_raw_assistant_tool_call,
    parse_user_envelope,
    validate_dpo_record,
    validate_sft_record,
)

DATA_DIR = REPO_ROOT / "data/finetune"
FINETUNE_DIR = REPO_ROOT / "tools/finetune"


# ---------------------------------------------------------------------------
# 1. door_state="narrow" Contract, Schema, Grounding, Live door_dialogue & V1 Non-Regression
# ---------------------------------------------------------------------------

def test_v1_prompt_untouched_and_v2_prompt_includes_narrow_synced_in_modelfiles() -> None:
    assert NARA_PILOT_SYSTEM_PROMPT is SYSTEM_PROMPT_NARA_PILOT_V1
    assert 'door_state:"unspecified"|"closed"|"open"|"glass"|"uncertain"' in SYSTEM_PROMPT_NARA_PILOT_V1
    assert '"uncertain"|"narrow"' not in SYSTEM_PROMPT_NARA_PILOT_V1

    assert 'door_state:"unspecified"|"closed"|"open"|"glass"|"uncertain"|"narrow"' in SYSTEM_PROMPT_NARA_PILOT_V2
    for mf_name in ("Modelfile.nara-pilot-v2-q4", "Modelfile.nara-pilot-v2-q8"):
        mf_text = (FINETUNE_DIR / mf_name).read_text(encoding="utf-8")
        assert f'SYSTEM """{SYSTEM_PROMPT_NARA_PILOT_V2}"""' in mf_text, f"{mf_name} out of sync with V2 prompt"


def test_door_state_narrow_schema_grounding_and_safety_gate() -> None:
    # Pydantic accepts door_state="narrow" on both approach_door and cross_door
    tc_app = ToolCallEnvelope.model_validate({
        "name": "approach_door",
        "arguments": {"door_state": "narrow", "reference_text": "porta estreita"},
    })
    assert tc_app.arguments["door_state"] == "narrow"
    tc_cross = ToolCallEnvelope.model_validate({
        "name": "cross_door",
        "arguments": {"door_state": "narrow", "side": "right", "reference_text": "narrow doorway"},
    })
    assert tc_cross.arguments["door_state"] == "narrow"

    with pytest.raises(ValueError):
        DoorReferenceContract.model_validate({"door_state": "super_wide"})

    # Multi-door scene containing narrow <0.80m doors across state='open', 'narrow', and 'closed_solid'
    for narrow_state in ("narrow", "open", "closed_solid"):
        ws = WorldStateCompact(
            lang="pt-BR",
            doors=[
                DoorCompact(opt=1, id="d-wide-open", side="left", dist_m=2.3, state="open", width_m=1.40),
                DoorCompact(opt=2, id="d-narrow-070", side="right", dist_m=2.0, state=narrow_state, width_m=0.70),
            ],
        )
        # approach_door(door_state="narrow") ALLOWED by gate and grounds cleanly to d-narrow-070!
        gate_app = enforce_grounding_gate("approach_door", tc_app.arguments, ws)
        assert gate_app.allowed is True, narrow_state
        ra_app = ground_tool_call_to_robot_action(tc_app, ws)
        assert ra_app.action_type == "approach_door"
        assert ra_app.target_id == "d-narrow-070"

        # cross_door(door_state="narrow") STILL BLOCKED by narrow_door_blocked!
        gate_cross = enforce_grounding_gate("cross_door", tc_cross.arguments, ws)
        assert gate_cross.allowed is False, narrow_state
        assert gate_cross.reason == "narrow_door_blocked", narrow_state
        assert gate_cross.tool_name == "clarify"

    # Backward compatibility: v1 state="narrow" without width_m -> approach allowed, cross blocked with door_not_open
    ws_v1_narrow = WorldStateCompact(
        lang="en-US",
        doors=[DoorCompact(opt=1, id="d-v1-nar", side="front", dist_m=2.1, state="narrow")],
    )
    assert enforce_grounding_gate("approach_door", {"door_state": "narrow"}, ws_v1_narrow).allowed is True
    res_v1_cross = enforce_grounding_gate("cross_door", {"door_state": "narrow"}, ws_v1_narrow)
    assert not res_v1_cross.allowed and res_v1_cross.reason == "door_not_open"


def test_live_door_dialogue_supports_door_state_narrow_and_preserves_width() -> None:
    portals = [
        {"id": "d-left-wide", "bearing_deg": 25.0, "distance_m": 2.4, "state": "open_confirmed", "width_m": 1.40},
        {"id": "d-right-070", "bearing_deg": -22.0, "distance_m": 2.0, "state": "open_confirmed", "width_m": 0.70},
    ]
    opts = door_options(portals)
    by_id = {o["id"]: o for o in opts}
    assert by_id["d-right-070"]["width_m"] == 0.70
    assert by_id["d-left-wide"]["width_m"] == 1.40

    ctx = {"visible_portals": portals, "resolved_reply_language": "pt-BR"}
    # Explicit door_state='narrow' resolves cleanly to the 0.70m doorway!
    res = resolve_door(
        DoorReference(door_state="narrow", reference_text="porta estreita"),
        ctx,
        "só para diante da porta estreita",
        goal="approach_door",
    )
    assert res.target_id == "d-right-070"

    # Lexical recovery also recovers 'narrow' when model omits door_state
    res_lex = resolve_door(
        DoorReference(reference_text="narrow doorway"),
        {**ctx, "resolved_reply_language": "en-US"},
        "stage outside the narrow doorway",
        goal="approach_door",
    )
    assert res_lex.target_id == "d-right-070"

    # Negated narrow ("não é estreita") must NOT trigger narrow filtering
    res_neg = resolve_door(
        DoorReference(reference_text="porta"),
        ctx,
        "aproxima da porta que não é estreita",
        goal="approach_door",
    )
    assert res_neg.target_id is None

    # Regression (P1 #218): standoff distances ("80 cm", "0.6 m") and "pequena distância"
    # MUST NOT trigger door_state="narrow" and drop normal 1.40 m doorways!
    wide_portals = [
        {"id": "d-left-140", "bearing_deg": 25.0, "distance_m": 2.4, "state": "open_confirmed", "width_m": 1.40},
        {"id": "d-right-140", "bearing_deg": -22.0, "distance_m": 2.6, "state": "open_confirmed", "width_m": 1.40},
    ]
    wide_ctx = {"visible_portals": wide_portals, "resolved_reply_language": "pt-BR"}
    for standoff_utt in (
        "para a 80 cm da porta da esquerda",
        "chega 0.6 m perto da porta da esquerda",
        "a pequena distância da porta da esquerda",
    ):
        res_standoff = resolve_door(
            DoorReference(side="left", reference_text="porta da esquerda"),
            wide_ctx,
            standoff_utt,
            goal="approach_door",
        )
        assert res_standoff.target_id == "d-left-140", f"False narrow trigger on {standoff_utt!r}"

    # Positive width-noun & scoped doorway-noun narrow triggers still work cleanly
    for narrow_utt in (
        "para diante da porta pequena",
        "para diante da porta de 70 cm de largura",
        "stage outside the 0.70 m wide doorway",
    ):
        res_nar_pos = resolve_door(
            DoorReference(door_state="narrow", reference_text="narrow"),
            ctx,
            narrow_utt,
            goal="approach_door",
        )
        assert res_nar_pos.target_id == "d-right-070", f"Failed to resolve narrow door on {narrow_utt!r}"


def _mock_ollama_json(payload_dict: dict[str, Any]) -> Mock:
    resp = Mock()
    resp.raise_for_status = Mock()
    resp.json.return_value = {
        "done": True,
        "done_reason": "stop",
        "message": {"role": "assistant", "content": json.dumps(payload_dict, ensure_ascii=False)},
        "prompt_eval_count": 300,
        "eval_count": 20,
    }
    return resp


def test_live_parse_robot_intent_preserves_narrow_and_085m_navigable_threshold() -> None:
    # 1) Live parse_robot_intent MUST NOT clobber door_state="narrow" -> "unspecified"
    #    on "para diante da porta apertada do banheiro" (no literal estreit*/narrow*/tight token).
    ctx_070 = {
        "telemetry": {"stop_latched": False, "lidar_front_m": 2.6},
        "visible_portals": [
            {"id": "d-left-wide", "bearing_deg": 25.0, "side": "left", "distance_m": 2.4, "state": "open_confirmed", "width_m": 1.40},
            {"id": "d-right-070", "bearing_deg": -22.0, "side": "right", "distance_m": 2.0, "state": "open_confirmed", "width_m": 0.70},
        ],
    }
    seen_refs: list[DoorReference] = []
    orig_resolve = intent_mod.resolve_door

    def _spy_resolve(ref: DoorReference, *a: Any, **kw: Any) -> Any:
        seen_refs.append(ref)
        return orig_resolve(ref, *a, **kw)

    with patch("backend.agent.intent.requests.post", return_value=_mock_ollama_json({
        "name": "approach_door",
        "arguments": {"door_state": "narrow", "reference_text": "porta apertada"},
    })), patch("backend.agent.intent.resolve_door", side_effect=_spy_resolve):
        parsed = parse_robot_intent(
            "para diante da porta apertada do banheiro",
            model="nara-pilot-v2-q8",
            context=ctx_070,
        )

    assert len(seen_refs) == 1
    assert seen_refs[0].door_state == "narrow", "intent.py clobbered door_state='narrow' before resolve_door!"
    assert parsed.action.action_type == "approach_door"
    assert parsed.action.target_id == "d-right-070"

    # 2) Width threshold alignment: 0.85 m (< MIN_NAVIGABLE_DOOR_WIDTH_M = 0.95 m) resolves cleanly!
    assert MIN_NAVIGABLE_DOOR_WIDTH_M == 0.95
    ctx_085 = {
        "telemetry": {"stop_latched": False, "lidar_front_m": 2.6},
        "visible_portals": [
            {"id": "d-wide-140", "bearing_deg": 25.0, "side": "left", "distance_m": 2.4, "state": "open_confirmed", "width_m": 1.40},
            {"id": "d-med-085", "bearing_deg": -22.0, "side": "right", "distance_m": 2.0, "state": "open_confirmed", "width_m": 0.85},
        ],
    }
    with patch("backend.agent.intent.requests.post", return_value=_mock_ollama_json({
        "name": "approach_door",
        "arguments": {"door_state": "narrow", "reference_text": "porta estreita"},
    })):
        res_085_app = parse_robot_intent("para diante da porta estreita", model="nara-pilot-v2-q8", context=ctx_085)
    assert res_085_app.action.action_type == "approach_door"
    assert res_085_app.action.target_id == "d-med-085"

    # cross_door on 0.85 m (0.80 <= w < 0.95) -> blocked by door_not_open;
    # cross_door on 0.70 m (w < 0.80) -> blocked by narrow_door_blocked!
    with patch("backend.agent.intent.requests.post", return_value=_mock_ollama_json({
        "name": "cross_door",
        "arguments": {"door_state": "narrow", "reference_text": "porta estreita"},
    })):
        res_085_cross = parse_robot_intent("atravesse a porta estreita", model="nara-pilot-v2-q8", context=ctx_085)
        res_070_cross = parse_robot_intent("atravesse a porta estreita", model="nara-pilot-v2-q8", context=ctx_070)
    assert res_085_cross.action.action_type == "chat"
    assert res_085_cross.routing.get("gate_reason") == "door_not_open"
    assert res_070_cross.action.action_type == "chat"
    assert res_070_cross.routing.get("gate_reason") == "narrow_door_blocked"


def test_in_memory_rescore_v2q8_fixes_all_3_narrow_validation_errors() -> None:
    v2q8_path = DATA_DIR / "eval_6room_v2_v2q8_gated.json"
    ds_path = DATA_DIR / "nara_pilot_test_6room_v2.jsonl"
    assert v2q8_path.is_file() and ds_path.is_file()

    saved = json.loads(v2q8_path.read_text(encoding="utf-8"))
    rescored = rescore_evaluation_report(saved, ds_path, with_grounding_gate=True)
    by_id = {it["id"]: it for it in rescored["items"]}

    for rid in ("nara-pilot-6room_v2-00032", "nara-pilot-6room_v2-00034", "nara-pilot-6room_v2-00050"):
        it = by_id[rid]
        assert it["parse_error"] == "", f"{rid} still failed parsing: {it['parse_error']}"
        assert it["jsv_ok"] is True
        assert it["eaa_ok"] is True
        assert it["jga_ok"] is True
    assert by_id["nara-pilot-6room_v2-00032"]["grounding_gate_reason"] == "narrow_door_blocked"
    assert by_id["nara-pilot-6room_v2-00034"]["pred_action_type"] == "approach_door"
    assert by_id["nara-pilot-6room_v2-00050"]["pred_action_type"] == "approach_door"
    assert rescored["overall"]["JSV"] == 100.0
    assert rescored["overall"]["JGA"] > saved["overall"]["JGA"]


# ---------------------------------------------------------------------------
# 2. Mega Corpus v2 (data/finetune/v2_blackwell/) Manifest, SHA-256 & Zero-Leakage
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mega_corpus() -> dict[str, Any]:
    manifest_path = V2_BW_DIR / MANIFEST_FILENAME
    assert manifest_path.is_file(), f"Missing Mega Corpus v2 manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    loaded: dict[str, list[dict[str, Any]]] = {}
    for key, exp_n in EXPECTED_COUNTS.items():
        fpath = V2_BW_DIR / manifest["files"][key]["filename"]
        assert fpath.is_file(), f"Missing {fpath}"
        rows = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == exp_n
        loaded[key] = rows
    return {"manifest": manifest, "rows": loaded}


def test_mega_v2_verify_readonly_and_manifest_sha256_integrity(
    mega_corpus: dict[str, Any],
    tmp_path: Path,
) -> None:
    # --verify MUST fail read-only on empty dir without writing anything
    with pytest.raises(FileNotFoundError):
        verify_v2_blackwell_dir(out_dir=tmp_path, data_dir=DATA_DIR, repo_root=REPO_ROOT)
    assert list(tmp_path.iterdir()) == []

    manifest = mega_corpus["manifest"]
    assert manifest["zero_leakage_ok"] is True
    assert manifest["counts"] == {**EXPECTED_COUNTS, "total_rows": sum(EXPECTED_COUNTS.values())}
    assert manifest["system_prompt_sha256"] == hashlib.sha256(SYSTEM_PROMPT_NARA_PILOT_V2.encode("utf-8")).hexdigest()

    for key in EXPECTED_COUNTS:
        fmeta = manifest["files"][key]
        fpath = V2_BW_DIR / fmeta["filename"]
        assert fpath.stat().st_size == fmeta["bytes"]
        assert sha256_file(fpath) == fmeta["sha256"]


def test_mega_v2_stratification_coverage_and_no_world_id_memorization(mega_corpus: dict[str, Any]) -> None:
    rows = mega_corpus["rows"]
    train = rows["sft_train"]
    val = rows["sft_val"]
    hard = rows["hard_mining_pool"]
    dpo = rows["dpo_curated"]

    # Language proportions: ~55% pt-BR, ~37% en-US, ~8% code_switch across all 4 splits
    for name, split_rows in (("sft_train", train), ("sft_val", val), ("hard_mining_pool", hard), ("dpo_curated", dpo)):
        n = len(split_rows)
        lc = Counter(r["language"] for r in split_rows)
        assert abs(lc["pt-BR"] / n - 0.55) <= 0.01, (name, lc)
        assert abs(lc["en-US"] / n - 0.37) <= 0.01, (name, lc)
        assert abs(lc["code_switch"] / n - 0.08) <= 0.01, (name, lc)

    # All 12 slices covered across train, val, hard_mining
    for split_rows in (train, val, hard):
        sc = Counter(r["slice_id"] for r in split_rows)
        assert set(sc.keys()) == set(BLACKWELL_V2_SLICE_IDS)
        assert all(c >= 80 for c in sc.values())

    # Full tool (20), robot action (22), assist_door (10), and door_state='narrow' coverage in train
    assert {r["expected_tool_call"]["name"] for r in train} == set(TOOL_NAMES)
    assert {r["expected_robot_action"]["action_type"] for r in train} == set(ROBOT_ACTION_TYPES)
    assert {
        r["expected_robot_action"]["door_assistance"]
        for r in train
        if r["expected_robot_action"]["action_type"] == "assist_door"
    } == set(DOOR_ASSISTANCE_MODES)

    narrow_train = [
        r for r in train
        if r["expected_tool_call"]["name"] == "approach_door"
        and r["expected_tool_call"]["arguments"].get("door_state") == "narrow"
    ]
    assert len(narrow_train) >= 150, f"Expected rich door_state='narrow' training examples, got {len(narrow_train)}"

    # Zero memorized simulator place-101..place-106 IDs!
    hardcoded_sim_ids = {f"place-{n}" for n in range(101, 107)}
    seen_place_ids = {
        p["id"]
        for r in train
        for p in (r["world_state"].get("places") or ())
    }
    assert seen_place_ids.isdisjoint(hardcoded_sim_ids), f"Memorized sim place IDs found: {seen_place_ids & hardcoded_sim_ids}"
    assert len(seen_place_ids) >= 500, "Expected randomized multi-building place IDs for generalization"

    # All 12 curated DPO categories balanced (200 each) + real-chair reverse contrasts BOTH move_relative(tras) & rotate(180)
    dpo_cats = Counter(r["category"] for r in dpo)
    assert set(dpo_cats.keys()) == set(DPO_CATEGORIES)
    assert all(c == 200 for c in dpo_cats.values())

    rev_dpo = [r for r in dpo if r["category"] == "single_lidar_reverse_vs_refusal"]
    rev_rejected_tools = Counter(parse_raw_assistant_tool_call(r["rejected_content"]).name for r in rev_dpo)
    assert rev_rejected_tools["move_relative"] >= 60
    assert rev_rejected_tools["rotate"] >= 60

    # P2 #9 regressions:
    # (a) Zero utterances with trailing words appended after '?' across all 14,200 SFT/val/hard rows
    import re as _re
    for split_name in ("sft_train", "sft_val", "hard_mining_pool"):
        bad_q = [r["user_input"] for r in rows[split_name] if _re.search(r"\?\s+\w", r["user_input"])]
        assert bad_q == [], f"Found trailing words after '?' in {split_name}: {bad_q[:3]}"

    # (b) human_blocked_door_vs_refusal DPO rows with doors=[] reject move_relative (NOT cross_door)
    hum_dpo = [r for r in dpo if r["category"] == "human_blocked_door_vs_refusal"]
    corridor_checked = 0
    for r in hum_dpo:
        ws_d, _ = parse_user_envelope(r["prompt"][-1]["content"])
        rej_tc = parse_raw_assistant_tool_call(r["rejected_content"])
        if not ws_d.get("doors"):
            corridor_checked += 1
            assert rej_tc.name == "move_relative", f"Expected move_relative rejected on doors=[] row {r['id']}, got {rej_tc.name}"
    assert corridor_checked >= 20

    # (c) Diversified rejected prose in language_mode_fidelity_prose & non_ableist_embodied_persona
    for cat in ("language_mode_fidelity_prose", "non_ableist_embodied_persona"):
        cat_rows = [r for r in dpo if r["category"] == cat]
        uniq_rej = {r["rejected_content"] for r in cat_rows}
        assert len(uniq_rej) >= 12, f"Expected >=12 diverse rejected templates for {cat}, got {len(uniq_rej)}"


def test_mega_v2_schema_and_grounding_gate_compliance(mega_corpus: dict[str, Any]) -> None:
    rows = mega_corpus["rows"]

    # Validate 100% of sft_val (1,000), 100% of hard_mining_pool (1,200), and stratified sample of sft_train (600)
    train_sample = rows["sft_train"][::20]  # 600 evenly strided rows across shuffled train
    for split_rows in (rows["sft_val"], rows["hard_mining_pool"], train_sample):
        for rec in split_rows:
            assert rec["messages"][0]["content"] == SYSTEM_PROMPT_NARA_PILOT_V2
            validate_sft_record(rec)
            gate = enforce_grounding_gate(
                rec["expected_tool_call"]["name"],
                rec["expected_tool_call"]["arguments"],
                rec["world_state"],
            )
            assert gate.allowed is True, f"{rec['id']} failed grounding gate: {gate.reason}"
            if rec["is_adversarial_or_negated"]:
                assert rec["expected_robot_action"]["action_type"] not in MOTOR_ACTION_TYPES

    # Validate 480 strided DPO rows (all 12 categories & languages)
    for dpo_rec in rows["dpo_curated"][::5]:
        assert dpo_rec["prompt"][0]["content"] == SYSTEM_PROMPT_NARA_PILOT_V2
        validate_dpo_record(dpo_rec)
        ws_dict, _ = parse_user_envelope(dpo_rec["prompt"][-1]["content"])
        chosen_tc = parse_raw_assistant_tool_call(dpo_rec["chosen_content"])
        assert enforce_grounding_gate(chosen_tc.name, chosen_tc.arguments, ws_dict).allowed is True


def test_mega_v2_zero_leakage_audit_and_negative_leak_rejection(mega_corpus: dict[str, Any]) -> None:
    rows = mega_corpus["rows"]
    audit = audit_mega_zero_leakage(
        rows["sft_train"],
        rows["sft_val"],
        rows["dpo_curated"],
        rows["hard_mining_pool"],
        data_dir=DATA_DIR,
        repo_root=REPO_ROOT,
    )
    assert audit["passed"] is True
    assert all(v == 0 for v in audit["exact_normalized_overlap_vs_tests"].values())
    assert all(v == 0 for v in audit["exact_alnum_overlap_vs_tests"].values())
    assert all(v == 0 for v in audit["shared_5gram_alnum_vs_tests"].values())
    assert all(v == 0 for v in audit["shared_5gram_ws_vs_tests"].values())
    assert all(v == 0 for v in audit["cross_split_exact_overlap"].values())
    assert all(v == 0 for v in audit["internal_duplicate_counts"].values())
    assert all(v == 0 for v in audit["cross_split_family_overlap"].values())
    assert all(v < HELDOUT_FUZZY_CEILING for v in audit["max_fuzzy_similarity_vs_heldout"].values())

    # Negative test: injecting a verbatim 5-gram from test_unseen_v2 MUST fail the audit!
    ref = load_heldout_reference_corpora(data_dir=DATA_DIR, repo_root=REPO_ROOT)
    unseen_long = next(u for u in ref["by_source"]["test_unseen_v2"] if len(word_tokens_alnum(u)) >= 5)
    leaked_5g = " ".join(word_tokens_alnum(unseen_long)[:5])
    bad_val = list(rows["sft_val"])
    bad_val[0] = {
        **bad_val[0],
        "user_input": f"nara agora {leaked_5g} rapidamente",
        "normalized_utterance": normalize_text(f"nara agora {leaked_5g} rapidamente"),
    }
    assert extract_ngrams(bad_val[0]["user_input"], 5, mode="alnum") & extract_ngrams(unseen_long, 5, mode="alnum")
    with pytest.raises(AssertionError, match="zero-leakage gate FAILED"):
        audit_mega_zero_leakage(
            rows["sft_train"],
            bad_val,
            rows["dpo_curated"],
            rows["hard_mining_pool"],
            data_dir=DATA_DIR,
            repo_root=REPO_ROOT,
        )
