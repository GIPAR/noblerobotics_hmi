"""Offline verification suite for the Closed-Loop v3 DAgger dataset, DAgger ingestion,
v3 trainer CLI, and v3 Colab notebook.

Runs 100% offline (no GPU, no network) and never modifies frozen v2_blackwell or G4 files.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.agent.door_dialogue import DoorReference, _ground_reference
from core.nara_pilot_contract import MOTION_TOOL_NAMES, SYSTEM_PROMPT_NARA_PILOT_V2, enforce_grounding_gate
from tools.finetune.build_v3_closed_loop_dataset import (
    DAGGER_DPO_CATEGORY,
    DEFAULT_OUT_DIR as V3_DIR,
    MANIFEST_FILENAME as V3_MANIFEST_FILENAME,
    V3_DPO_CATEGORIES,
    V3ZeroLeakageFilter,
    ingest_pilot_trajectories,
    load_v3_reference_corpora,
)
from tools.finetune.schema_contract import (
    parse_raw_assistant_tool_call,
    validate_dpo_record,
    validate_sft_record,
)
from tools.finetune.package_v3_closed_loop_colab_bundle import (
    build_v3_colab_bundle,
    verify_v3_colab_bundle,
)
from tools.finetune.train_nara_pilot_v3_closed_loop import (
    resolve_v3_default_lrs,
    resolve_v3_training_mode,
    verify_manifest_v3_closed_loop,
)

V3_BUILDER = REPO_ROOT / "tools/finetune/build_v3_closed_loop_dataset.py"
V3_TRAINER = REPO_ROOT / "tools/finetune/train_nara_pilot_v3_closed_loop.py"
V3_NOTEBOOK = REPO_ROOT / "tools/finetune/NARA_Pilot_v3_ClosedLoop_Colab.ipynb"


def test_v3_manifest_door_balance_and_zero_leakage() -> None:
    manifest_path = V3_DIR / V3_MANIFEST_FILENAME
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == "nara-pilot-v3-closed-loop-v1"
    assert manifest["zero_leakage_ok"] is True
    assert manifest["door_shortcut_eliminated"] is True
    assert manifest["counts"]["sft_train"] >= 12000
    assert manifest["counts"]["sft_val"] == 1000
    assert manifest["counts"]["dpo_curated"] >= 3400
    assert manifest["counts"]["hard_mining_pool"] == 1200

    # Verify door-count shortcut is dead across EVERY critical tool!
    door_audit = manifest["door_count_balance_audit"]
    assert door_audit["door_shortcut_eliminated"] is True
    train_mat = door_audit["sft_train"]["tool_x_door_count"]

    for tool_name in ("move_relative", "rotate", "stop", "query_visible_doors", "describe_scene", "query_sensors"):
        buckets = train_mat[tool_name]
        for b in ("0", "1", "2", "3"):
            assert buckets.get(b, 0) > 0, f"{tool_name} missing doors=={b} bucket: {buckets}"

    oor = door_audit["sft_train"]["out_of_range_by_doors"]
    for b in ("0", "1", "2", "3"):
        assert oor.get(b, 0) >= 40, f"out_of_range imbalanced at doors=={b}: {oor}"

    for door_tool in ("cross_door", "approach_door"):
        buckets = train_mat[door_tool]
        for b in ("1", "2", "3"):
            assert buckets.get(b, 0) >= 150, f"{door_tool} imbalanced at doors=={b}: {buckets}"

    # Verify structured ambiguous door calls, pending_door answers, 1-door direct actions & detour confirm exist
    assert door_audit["ambiguous_cross_door_unspecified_train"] >= 200
    assert door_audit["ambiguous_approach_door_unspecified_train"] >= 100
    assert door_audit["pending_door_disambiguation_answers_train"] >= 300
    assert door_audit["single_door_direct_action_train"] >= 300
    assert door_audit["pending_detour_resume_navigation_train"] >= 150

    # Verify all 17 curated DPO categories present
    assert len(V3_DPO_CATEGORIES) == 17
    dpo_cats = set(manifest["splits"]["dpo_curated"]["category_counts"].keys())
    assert set(V3_DPO_CATEGORIES).issubset(dpo_cats)

    # Verify strict zero-leakage against held-out benchmarks + SHA-256 recorded
    zl = manifest["zero_leakage_audit"]
    assert zl["passed"] is True
    for src in ("test_unseen_v2", "test_6room_v2", "test_blind"):
        assert zl["exact_normalized_overlap_vs_tests"][src] == 0
        assert zl["exact_alnum_overlap_vs_tests"][src] == 0
        assert zl["shared_5gram_alnum_vs_tests"][src] == 0
        assert zl["shared_5gram_ws_vs_tests"][src] == 0
        assert zl["max_fuzzy_similarity_vs_heldout"][src] < 0.80
        assert len(manifest["heldout_benchmark_sha256"][src]["sha256"]) == 64

    for pair_key, overlap in zl["cross_split_exact_overlap"].items():
        assert overlap == 0, f"Cross-split exact overlap on {pair_key}"
    for pair_key, overlap in zl["cross_split_family_overlap"].items():
        assert overlap == 0, f"Cross-split family overlap on {pair_key}"

    # Verify all ingested DAgger SFT & DPO rows satisfy #256/#270 grounding, Rule-2 & anti-false-go invariants!
    sft_lines = (V3_DIR / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()
    for ln in sft_lines:
        if not ln.strip() or '"nara-v3-cl-dagger-' not in ln:
            continue
        rec = json.loads(ln)
        tc = rec["expected_tool_call"]
        ws = rec["world_state"]
        utt = rec["user_input"]
        if tc["name"] in {"cross_door", "approach_door"}:
            assert _ground_reference(DoorReference.model_validate(tc["arguments"]), utt) is not None, (
                f"Ungrounded DoorReference in {rec['id']}: utt={utt!r} args={tc['arguments']}"
            )
            if tc["arguments"].get("option") is not None:
                assert ws.get("pending") is not None and len(ws.get("doors") or []) >= 2, (
                    f"Ordinal door answer without multi-door pending in {rec['id']}"
                )
        if utt.strip().casefold() in {"sim", "yes", "ok", "okay"} and tc["name"] in MOTION_TOOL_NAMES:
            assert ws.get("pending") is not None, f"Bare affirmative motion with pending=None in {rec['id']}"
            assert len(rec["messages"]) >= 5, f"Bare affirmative motion missing prior_turns in {rec['id']}"
        if "atravesse" in utt.casefold() and ws.get("doors") and all(d.get("state") != "open" for d in ws["doors"]):
            assert tc["name"] != "approach_door", f"Rule-2 violation: unilateral approach_door on all-uncertain cross in {rec['id']}"
        assert "velocidade contínua" not in json.dumps(tc, ensure_ascii=False).casefold()
        assert "não consegui consultar o modelo local" not in json.dumps(tc, ensure_ascii=False).casefold()

    dpo_lines = (V3_DIR / "dpo_curated.jsonl").read_text(encoding="utf-8").splitlines()
    for ln in dpo_lines:
        if not ln.strip() or '"nara-v3-cl-dagger-' not in ln:
            continue
        drec = json.loads(ln)
        validate_dpo_record(drec)
        assert "não consegui consultar o modelo local" not in drec["rejected_content"].casefold(), (
            f"Infra timeout leaked into DAgger DPO rejected in {drec['id']}"
        )
        assert "velocidade contínua" not in drec["chosen_content"].casefold()
        assert "velocidade contínua" not in drec["rejected_content"].casefold()
        chosen_tc = parse_raw_assistant_tool_call(drec["chosen_content"])
        rejected_tc = parse_raw_assistant_tool_call(drec["rejected_content"])
        if chosen_tc.name not in {"clarify", "chat"}:
            c_sig = (chosen_tc.name, tuple(sorted((k, v) for k, v in chosen_tc.arguments.items() if k != "reference_text")))
            r_sig = (rejected_tc.name, tuple(sorted((k, v) for k, v in rejected_tc.arguments.items() if k != "reference_text")))
            assert c_sig != r_sig, f"Semantically identical DAgger DPO pair in {drec['id']}: {c_sig}"

    # Fail-closed trainer manifest verifier succeeds
    verified = verify_manifest_v3_closed_loop(V3_DIR)
    assert verified["verified"] is True
    assert verified["door_shortcut_eliminated"] is True


def test_dagger_trajectory_ingestion_converts_live_failures_and_blocks_leakage(tmp_path: Path) -> None:
    ref = load_v3_reference_corpora()
    leak_filter = V3ZeroLeakageFilter(ref)

    # Grab one real held-out utterance dynamically to verify fail-closed leakage rejection
    heldout_sample_utt = ref["by_source"]["test_unseen_v2"][0]

    traj_path = tmp_path / "raw_trajectories.jsonl"
    raw_lines: list[str] = [
        # 1. Passing corridor move_relative with 1 visible door -> gold SFT
        json.dumps({
            "ts": "2026-12-07T03:35:00Z",
            "scenario": "corridor_cruise",
            "pose": {"x": 1.2, "y": 0.0, "yaw": 0.0},
            "laser": {"front": 3.8},
            "stop_latched": False,
            "doors": [{"id": "portal-corridor-1", "bearing_deg": 24.0, "distance_m": 2.4, "state": "open_confirmed", "width_m": 1.40}],
            "door_candidates": [],
            "user_input": "ande para frente no corredor",
            "voice_prosody": {"level": "moderate"},
            "reply": "Avançando 1 m para frente com supervisão do LiDAR.",
            "decision": {"action_type": "forward", "distance_m": 1.0},
            "bridge_status": {"stop_latched": False, "lidar_front_m": 3.8},
            "passed": True,
            "failure_tag": None,
            "expected_behavior": "move_relative(direction='frente', distance_m=1.0)",
            "screenshot_path": "/tmp/corridor.png",
        }, ensure_ascii=False),
        # 2. Failing live 'atravesse a porta' -> free-text 'vidreira' chat -> gold cross_door(side='unspecified') SFT + DPO pair!
        json.dumps({
            "ts": "2026-12-07T03:36:00Z",
            "scenario": "door_disambiguation_2doors",
            "pose": {"x": 3.0, "y": 0.0, "yaw": 0.0},
            "laser": {"front": 4.1},
            "stop_latched": False,
            "doors": [
                {"id": "portal-l", "bearing_deg": 28.0, "distance_m": 2.2, "state": "open_confirmed", "width_m": 1.40},
                {"id": "portal-r", "bearing_deg": -26.0, "distance_m": 2.5, "state": "open_confirmed", "width_m": 1.40},
            ],
            "door_candidates": [],
            "user_input": "atravesse a porta",
            "voice_prosody": None,
            "reply": "Não consigo identificar com certeza o estado de abertura nem a direção, aberta ou vidreira?",
            "decision": {"action_type": "chat"},
            "bridge_status": {"stop_latched": False},
            "passed": False,
            "failure_tag": "freetext_door_chat",
            "expected_behavior": "cross_door(side='unspecified')",
            "screenshot_path": "/tmp/2doors.png",
        }, ensure_ascii=False),
        # 3. Failing live 'a direita' with pending_door hijacked into rotate(8.1 deg) -> gold cross_door(side='right') SFT + DPO pair!
        json.dumps({
            "ts": "2026-12-07T03:36:15Z",
            "scenario": "pending_door_side_reply",
            "pose": {"x": 3.0, "y": 0.0, "yaw": 0.0},
            "laser": {"front": 4.1},
            "stop_latched": False,
            "doors": [
                {"id": "portal-l", "bearing_deg": 28.0, "distance_m": 2.2, "state": "open_confirmed", "width_m": 1.40},
                {"id": "portal-r", "bearing_deg": -26.0, "distance_m": 2.5, "state": "open_confirmed", "width_m": 1.40},
            ],
            "pending_door": {"goal": "cross_door"},
            "prior_turns": [
                {"role": "user", "content": "Atravesse a porta."},
                {"role": "assistant", "content": "Qual porta você prefere? 1: à esquerda; 2: à direita."},
            ],
            "door_candidates": [],
            "user_input": "a direita",
            "voice_prosody": None,
            "reply": "Girando 8.1 graus para a direita.",
            "decision": {"action_type": "turn_right", "angle_deg": 8.1},
            "bridge_status": {"stop_latched": False},
            "passed": False,
            "failure_tag": "door_side_steering_hijack",
            "expected_behavior": "cross_door(side='right')",
            "screenshot_path": "/tmp/hijack.png",
        }, ensure_ascii=False),
        # 4. Failing live 1-door 'Vejo 1:' hallucination (#246 L37) -> gold direct approach_door + DPO rejecting 'Vejo 1:'!
        json.dumps({
            "ts": "2026-12-07T03:36:30Z",
            "scenario": "room105_explicit_approach_door",
            "pose": {"x": 11.2, "y": -0.2, "yaw": -1.4},
            "laser": {"front": 4.2},
            "stop_latched": False,
            "doors": [{"id": "portal-4", "bearing_deg": 18.0, "distance_m": 1.9, "state": "unknown", "width_m": 1.60}],
            "door_candidates": [],
            "user_input": "aproxime-se da porta",
            "reply": "Qual porta você quer se aproximar? Vejo 1: 1: à esquerda, a 1.9 m (abertura ainda incerta).",
            "decision": {"action_type": "chat"},
            "bridge_status": {"stop_latched": False},
            "passed": False,
            "failure_tag": "single_door_disambig_hallucination",
            "expected_behavior": "Approach portal-4 directly without disambiguating 1 door.",
        }, ensure_ascii=False),
        # 5. Failing live pending Nav2 detour 'sim' (#246 L36) -> gold resume_navigation + DPO rejecting ungrounded_target!
        json.dumps({
            "ts": "2026-12-07T03:36:45Z",
            "scenario": "room105_nav2_detour_offer",
            "pose": {"x": 11.5, "y": -0.8, "yaw": -1.5},
            "laser": {"front": 0.8},
            "stop_latched": False,
            "doors": [],
            "door_candidates": [],
            "user_input": "sim",
            "reply": "Esse local não consta no mapa semântico atual da cadeira. Deseja consultar os locais mapeados primeiro?",
            "decision": {"action_type": "chat"},
            "bridge_status": {"stop_latched": False},
            "passed": False,
            "failure_tag": "nav2_detour_offer_sim_not_handled",
            "expected_behavior": "Accept pending Nav2 detour offer and resume_navigation.",
        }, ensure_ascii=False),
        # 6. Passing 'pare' turn with STALE rotate decision -> MUST map to stop(), NEVER stale rotate!
        json.dumps({
            "ts": "2026-12-07T03:36:50Z",
            "scenario": "continuous_forward_pare",
            "laser": {"front": 3.5},
            "stop_latched": True,
            "doors": [],
            "user_input": "pare",
            "reply": "Parada travada. Use Liberar controle para permitir uma nova missão.",
            "decision": {"action_type": "turn_right", "angle_deg": 10.0},
            "bridge_status": {"stop_latched": True},
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
        # 7. Infrastructure Ollama timeout on VLM query -> MUST BE REJECTED FAIL-CLOSED (ZERO SFT, ZERO DPO)!
        json.dumps({
            "ts": "2026-12-07T03:36:55Z",
            "scenario": "room105_vlm_timeout",
            "laser": {"front": 3.0},
            "stop_latched": False,
            "doors": [],
            "user_input": "o que você vê nesta sala?",
            "reply": "Não consegui consultar o modelo local. Nenhum movimento foi enviado.",
            "decision": {"action_type": "chat"},
            "bridge_status": {"stop_latched": False},
            "passed": False,
            "failure_tag": "vlm_room106_failed",
        }, ensure_ascii=False),
        # 8. Held-out leakage attempt -> MUST BE REJECTED!
        json.dumps({
            "ts": "2026-12-07T03:37:00Z",
            "scenario": "leakage_probe",
            "laser": {"front": 3.0},
            "stop_latched": False,
            "doors": [],
            "user_input": heldout_sample_utt,
            "decision": {"action_type": "stop"},
            "passed": True,
        }, ensure_ascii=False),
        # 9. Malformed JSON line -> MUST BE REJECTED without crashing!
        "{not valid json",
    ]
    traj_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    sft_rows, dpo_rows, stats = ingest_pilot_trajectories([traj_path], leakage_filter=leak_filter)

    assert stats["raw_rows_read"] == 9
    assert stats["accepted_sft_rows"] == 6
    assert stats["passed_turns_converted"] == 2
    assert stats["failed_turns_converted"] == 4
    assert stats["accepted_dpo_pairs"] == 4  # Timeout row MUST NOT emit SFT or DPO!
    assert stats["rejected_infra_timeout"] == 1
    assert stats["rejected_leakage"] == 1
    assert stats["rejected_malformed"] == 1
    assert stats["failure_tag_counts"] == {
        "door_side_steering_hijack": 1,
        "freetext_door_chat": 1,
        "nav2_detour_offer_sim_not_handled": 1,
        "single_door_disambig_hallucination": 1,
    }

    # Validate EVERY converted DAgger SFT row & DPO pair strictly!
    for rec in sft_rows:
        assert rec["messages"][0]["content"] == SYSTEM_PROMPT_NARA_PILOT_V2
        validate_sft_record(rec)
        gate = enforce_grounding_gate(
            rec["expected_tool_call"]["name"],
            rec["expected_tool_call"]["arguments"],
            rec["world_state"],
        )
        assert gate.allowed is True

    by_utt = {r["user_input"]: r["expected_tool_call"] for r in sft_rows}
    assert by_utt["ande para frente no corredor"]["name"] == "move_relative"
    assert by_utt["atravesse a porta"]["name"] == "cross_door"
    assert by_utt["atravesse a porta"]["arguments"]["side"] == "unspecified"
    assert by_utt["a direita"]["name"] == "cross_door"
    assert by_utt["a direita"]["arguments"]["side"] == "right"
    assert by_utt["aproxime-se da porta"]["name"] == "approach_door"
    assert by_utt["sim"]["name"] == "resume_navigation"
    assert by_utt["pare"]["name"] == "stop"
    assert "o que você vê nesta sala?" not in by_utt

    for dpo in dpo_rows:
        assert dpo["category"] == DAGGER_DPO_CATEGORY
        validate_dpo_record(dpo)
        assert "Não consegui consultar o modelo local" not in dpo["rejected_content"]
        chosen_tc = parse_raw_assistant_tool_call(dpo["chosen_content"])
        rejected_tc = parse_raw_assistant_tool_call(dpo["rejected_content"])
        assert chosen_tc.name in {"cross_door", "approach_door", "resume_navigation"}
        assert rejected_tc.name in {"chat", "rotate"}


def test_dagger_ingestion_enforces_ground_reference_rule2_and_refusal_hygiene(tmp_path: Path) -> None:
    """Regression suite for #256 P1/P2 audit defects in ingest_pilot_trajectories()."""
    ref = load_v3_reference_corpora()
    leak_filter = V3ZeroLeakageFilter(ref)

    traj_path = tmp_path / "audit_edge_cases.jsonl"
    raw_lines = [
        # 1. [P1-1] 'a direita' when visible doors are [left, front] (NO 'right' side!) -> MUST NOT fabricate option=2!
        json.dumps({
            "ts": "2026-12-07T04:00:00Z",
            "scenario": "door_disambig_reply_a_direita",
            "pose": {"x": 5.613, "y": -0.307, "yaw": -0.065},
            "laser": {"front": 4.0},
            "stop_latched": False,
            "doors": [
                {"id": "portal-2", "x": 11.907, "y": 1.792, "state": "unknown", "width_m": 1.78},
                {"id": "portal-3", "x": 11.869, "y": -1.900, "state": "unknown", "width_m": 1.78},
            ],
            "user_input": "a direita",
            "reply": "Giro medido: 8.2°.",
            "decision": {"action_type": "turn_right", "angle_deg": 10.0},
            "passed": False,
            "failure_tag": "steering_hijack_a_direita_during_door_disambiguation",
        }, ensure_ascii=False),
        # 2. [P1-2a] 'atravesse a porta' with 2 ALL-uncertain doors -> Rule-2 clarify (NEVER unilateral approach_door!)
        json.dumps({
            "ts": "2026-12-07T04:00:10Z",
            "scenario": "door_disambig_ambiguous_prompt",
            "laser": {"front": 4.0},
            "stop_latched": False,
            "doors": [
                {"id": "portal-2", "side": "left", "distance_m": 2.4, "state": "unknown", "width_m": 1.78},
                {"id": "portal-3", "side": "right", "distance_m": 2.5, "state": "unknown", "width_m": 1.78},
            ],
            "user_input": "atravesse a porta",
            "reply": "Não consigo identificar com certeza se a passagem é larga ou aberta.",
            "decision": {"action_type": "chat"},
            "passed": False,
            "failure_tag": "llm_freetext_chat_instead_of_structured_door_disambig",
        }, ensure_ascii=False),
        # 3. [P1-2b] Bare 'sim' WITHOUT pending offer -> MUST be rejected (anti-false-go!)
        json.dumps({
            "ts": "2026-12-07T04:00:20Z",
            "scenario": "bare_sim_no_pending",
            "laser": {"front": 3.0},
            "stop_latched": False,
            "doors": [{"id": "portal-4", "side": "left", "distance_m": 2.2, "state": "unknown", "width_m": 1.60}],
            "user_input": "sim",
            "reply": "Qual porta você quer se aproximar? Vejo 1: 1: à esquerda, a 2.2 m.",
            "decision": {"action_type": "chat"},
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
        # 4. [P1-2b positive] 'sim' WITH accept_approach_offer -> populates pending + prior_turns -> approach_door allowed!
        json.dumps({
            "ts": "2026-12-07T04:00:30Z",
            "scenario": "room105_accept_approach_offer_sim",
            "laser": {"front": 3.0},
            "stop_latched": False,
            "doors": [{"id": "portal-4", "side": "left", "distance_m": 2.3, "state": "unknown", "width_m": 1.60}],
            "user_input": "sim",
            "reply": "Qual porta você quer se aproximar? Vejo 1: 1: à esquerda, a 2.3 m.",
            "decision": {"action_type": "chat"},
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
        # 5. [P2-3] Valid safe refusal on doors=[] -> MUST NOT emit a DPO pair penalizing the safe refusal!
        json.dumps({
            "ts": "2026-12-07T04:00:40Z",
            "scenario": "room105_open_door_cross_attempt2",
            "laser": {"front": 3.5},
            "stop_latched": False,
            "doors": [],
            "user_input": "sim, atravesse a porta aberta na minha frente",
            "reply": "Preciso atualizar as portas observadas. Ainda não vejo nenhuma porta localizada recentemente.",
            "decision": {"action_type": "chat"},
            "passed": False,
            "failure_tag": "room105_open_door_cross_attempt2_failed",
        }, ensure_ascii=False),
    ]
    traj_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    sft_rows, dpo_rows, stats = ingest_pilot_trajectories([traj_path], leakage_filter=leak_filter)

    # Row 1 ('a direita' w/o right door) & Row 3 (bare 'sim' w/o pending) MUST be skipped/rejected!
    assert len(sft_rows) == 3
    by_utt = {r["user_input"]: r for r in sft_rows}
    assert "a direita" not in by_utt
    assert by_utt["atravesse a porta"]["expected_tool_call"]["name"] == "clarify"
    assert by_utt["sim"]["expected_tool_call"]["name"] == "approach_door"
    assert by_utt["sim"]["world_state"]["pending"]["goal"] == "approach_door"
    assert len(by_utt["sim"]["messages"]) == 5  # system + prior_u + prior_a + user + assistant
    assert by_utt["sim, atravesse a porta aberta na minha frente"]["expected_tool_call"]["name"] == "clarify"

    # DPO pairs emitted ONLY for Row 2 (hallucinated 'larga ou aberta' prose) and Row 4 ('Vejo 1:' hallucination),
    # NEVER for Row 5 (valid safe refusal on doors=[])!
    assert len(dpo_rows) == 2
    assert all("Preciso atualizar as portas observadas" not in d["rejected_content"] for d in dpo_rows)


def test_dagger_ingestion_round2_failure_modes_and_traps(tmp_path: Path) -> None:
    """Regression suite for Round 2 (#267/#270) DAgger failure modes and passed-turn traps."""
    ref = load_v3_reference_corpora()
    leak_filter = V3ZeroLeakageFilter(ref)

    traj_path = tmp_path / "round2_cases.jsonl"
    raw_lines = [
        # 1. [L075] open_confirmed door + 'atravesse a porta' wrongly refused -> gold cross_door(unspecified) + DPO!
        json.dumps({
            "ts": "2026-12-07T04:50:00Z",
            "scenario": "r2_room104_autonomous_cross_door",
            "pose": {"x": 0.09, "y": -1.45, "yaw": -0.84},
            "laser": {"front": 3.36},
            "stop_latched": False,
            "doors": [{"id": "portal-3", "state": "open_confirmed", "width_m": 1.60, "x": 1.07, "y": -2.36}],
            "user_input": "atravesse a porta",
            "reply": "A abertura dessa porta ainda não está confirmada pelos sensores. Posso me aproximar a 1,5 m da porta?",
            "decision": {"action_type": "chat"},
            "passed": False,
            "failure_tag": "r2_room104_autonomous_cross_did_not_enter",
        }, ensure_ascii=False),
        # 2. [L105] typo 'ṕorta' misread as 'curta' with 1 uncertain door -> Rule-2 clarify + DPO rejecting 'curta'!
        json.dumps({
            "ts": "2026-12-07T04:50:10Z",
            "scenario": "r2_room105_0door_typo_porta_misread_curta",
            "laser": {"front": 2.12},
            "stop_latched": False,
            "doors": [{"id": "portal-29", "side": "right", "distance_m": 3.77, "state": "unknown", "width_m": 1.64}],
            "user_input": "atravesse a ṕorta",
            "reply": "Não consigo identificar 'curta' com precisão pelos sensores. Você prefere informar uma distância em metros?",
            "decision": {"action_type": "chat"},
            "passed": False,
            "failure_tag": "typo_porta_leaked_raw_to_llm_misread_curta",
        }, ensure_ascii=False),
        # 3. [L096] 2-door 'a direita' hijacked into rotate(10 deg) -> approach_door(side='right') + DPO rejecting rotate!
        json.dumps({
            "ts": "2026-12-07T04:50:20Z",
            "scenario": "r2_c2_2door_reply_a_direita_no_hijack",
            "laser": {"front": 4.34},
            "stop_latched": False,
            "doors": [
                {"id": "portal-18", "side": "right", "distance_m": 2.70, "state": "unknown", "width_m": 1.65},
                {"id": "portal-17", "side": "left", "distance_m": 1.60, "state": "unknown", "width_m": 1.66},
            ],
            "user_input": "a direita",
            "reply": "✅ Giro medido: 8.2°. (ajuste padrão suave)",
            "decision": {"action_type": "turn_right", "angle_deg": 10.0},
            "passed": False,
            "failure_tag": "r2_c2_a_direita_hijacked_or_failed",
        }, ensure_ascii=False),
        # 4. [L106] 1-door pending_offer non-matching side ('a esquerda' with only 1 right door) -> clarify + DPO rejecting rotate!
        json.dumps({
            "ts": "2026-12-07T04:50:30Z",
            "scenario": "r2_room105_reply_a_esquerda_after_curta_hijack",
            "laser": {"front": 2.11},
            "stop_latched": False,
            "doors": [{"id": "portal-29", "side": "right", "distance_m": 3.76, "state": "unknown", "width_m": 1.64}],
            "user_input": "a esquerda",
            "reply": "✅ Giro medido: 8.2°. (ajuste padrão suave)",
            "decision": {"action_type": "turn_left", "angle_deg": 10.0},
            "passed": False,
            "failure_tag": "r2_c3_a_esquerda_hijacked_or_failed",
        }, ensure_ascii=False),
        # 5. [L103] 0-door hallucination 'escolher uma das opções visíveis?' -> 0-door clarify + DPO rejecting hallucination!
        json.dumps({
            "ts": "2026-12-07T04:50:40Z",
            "scenario": "r2_room105_0door_atravesse_clarify",
            "laser": {"front": 2.12},
            "stop_latched": False,
            "doors": [],
            "user_input": "atravesse a porta",
            "reply": "Não consigo identificar qual porta você quer atravessar. Você prefere escolher uma das opções visíveis?",
            "decision": {"action_type": "chat"},
            "passed": False,
            "failure_tag": "r2_c3_2door_not_structured",
        }, ensure_ascii=False),
        # 6. [L062 trap] Deterministic cruise-speed chat -> MUST BE SKIPPED!
        json.dumps({
            "ts": "2026-12-07T04:50:50Z",
            "scenario": "r2_cruise_slower",
            "laser": {"front": 4.0},
            "stop_latched": False,
            "doors": [],
            "user_input": "mais devagar",
            "reply": "✅ Velocidade contínua reduzida para 0.25 m/s.",
            "decision": {"action_type": "chat"},
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
        # 7. [L086 trap] Passed 'Vejo 2:' when len(doors)==1 -> MUST BE SKIPPED!
        json.dumps({
            "ts": "2026-12-07T04:51:00Z",
            "scenario": "r2_duplicate_vejo2_trap",
            "laser": {"front": 3.0},
            "stop_latched": False,
            "doors": [{"id": "portal-10", "side": "left", "distance_m": 2.1, "state": "unknown", "width_m": 1.62}],
            "user_input": "atravesse a porta",
            "reply": "Qual porta você quer atravessar? Vejo 2: 1: à esquerda; 2: à esquerda.",
            "decision": {"action_type": "chat"},
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
        # 8. [L104 trap] Passed 'Vejo apenas 1 porta' when len(doors)==0 -> MUST BE SKIPPED!
        json.dumps({
            "ts": "2026-12-07T04:51:10Z",
            "scenario": "r2_empty_door_vejo1_trap",
            "laser": {"front": 2.1},
            "stop_latched": False,
            "doors": [],
            "user_input": "a direita",
            "reply": "Vejo apenas 1 porta (1: à frente, 2.3 m).",
            "decision": {"action_type": "chat"},
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
        # 9. [L038 trap] Bare ordinal 'a 1' on 1 door with pending=None -> MUST BE SKIPPED!
        json.dumps({
            "ts": "2026-12-07T04:51:20Z",
            "scenario": "r1_bare_ordinal_1door_no_pending",
            "laser": {"front": 2.5},
            "stop_latched": False,
            "doors": [{"id": "portal-4", "side": "left", "distance_m": 1.9, "state": "unknown", "width_m": 1.60}],
            "user_input": "a 1",
            "reply": "Aproximando da porta.",
            "decision": {"action_type": "approach_door"},
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
    ]
    traj_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    sft_rows, dpo_rows, stats = ingest_pilot_trajectories([traj_path], leakage_filter=leak_filter)

    assert stats["raw_rows_read"] == 9
    assert stats["accepted_sft_rows"] == 5
    assert stats["accepted_dpo_pairs"] == 5
    assert stats["rejected_unmappable"] == 4

    assert len(sft_rows) == 5
    r1, r2, r3, r4, r5 = sft_rows

    assert r1["expected_tool_call"]["name"] == "cross_door"
    assert r1["expected_tool_call"]["arguments"]["side"] == "unspecified"
    assert r2["expected_tool_call"]["name"] == "clarify"
    assert r3["expected_tool_call"]["name"] == "approach_door"
    assert r3["expected_tool_call"]["arguments"]["side"] == "right"
    assert r3["world_state"]["pending"]["type"] == "door_choice"
    assert len(r3["messages"]) == 5
    assert r4["expected_tool_call"]["name"] == "clarify"
    assert "à esquerda" in r4["expected_tool_call"]["arguments"]["question"]
    assert r5["expected_tool_call"]["name"] == "clarify"
    assert "Ainda não localizei" in r5["expected_tool_call"]["arguments"]["question"]

    assert "'curta'" in dpo_rows[1]["rejected_content"]
    assert "opções visíveis" in dpo_rows[4]["rejected_content"]
    for dpo in dpo_rows:
        validate_dpo_record(dpo)
        assert dpo["category"] == DAGGER_DPO_CATEGORY


def test_dagger_ingestion_round3_narrow_detour_timeout_and_semantic_dpo_guard(tmp_path: Path) -> None:
    """Regression suite for Round 3 (#291/#293): narrow door, detour 'sim', timeouts & semantic DPO guard."""
    ref = load_v3_reference_corpora()
    leak_filter = V3ZeroLeakageFilter(ref)

    traj_path = tmp_path / "round3_cases.jsonl"
    raw_lines = [
        # 1. [L137] Room 106 narrow 0.72m door -> Rule-1 refusal SFT!
        json.dumps({
            "round": 3,
            "scenario": "r3_real_room106_narrow_restroom_refusal",
            "laser": {"front": 0.99},
            "stop_latched": False,
            "doors": [{"id": "portal-14", "side": "front", "distance_m": 1.6, "state": "unknown", "width_m": 0.717}],
            "user_input": "atravesse a porta",
            "reply": "Travessia bloqueada por segurança: o vão medido (0.72 m) é menor que 0,80 m para a largura de 0,75 m da cadeira.",
            "decision": {"action_type": "chat", "binary_routing": {"mode": "nara_pilot_grounding_gate", "gate_reason": "narrow_door_blocked"}},
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
        # 2. [L135] corridor_box 'sim' detour -> resume_navigation with pending detour + prior_turns!
        json.dumps({
            "round": 3,
            "scenario": "r3_real_corridor_box_detour_sim",
            "laser": {"front": 0.75},
            "stop_latched": False,
            "doors": [],
            "user_input": "sim",
            "reply": "🗺️ Não consegui concluir o caminho: Nav2 encerrou com falha",
            "decision": {
                "action_type": "resume_navigation",
                "target_id": "aaf9be6edb0a4efe9f2e86141f3bc7af",
                "binary_routing": {"mode": "pending_navigation_accepted"},
            },
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
        # 3. [L116] Room 104 open_confirmed cross_door where LLM emitted correct cross_door (downstream nav abort)
        #    -> SFT cross_door accepted, ZERO bogus DPO pair (same semantic tool despite reference_text diff)!
        json.dumps({
            "round": 3,
            "scenario": "r3_room104_autonomous_open_confirmed_cross",
            "laser": {"front": 3.74},
            "stop_latched": False,
            "doors": [{"id": "portal-2", "side": "front", "distance_m": 1.8, "state": "open_confirmed", "width_m": 1.61}],
            "user_input": "atravesse a porta",
            "reply": "🗺️ Aproximei, mas a abertura da porta não está confirmada na imagem atual.",
            "decision": {"action_type": "cross_door", "target_id": "portal-2"},
            "passed": False,
            "failure_tag": "r3_room104_autonomous_cross_failed",
        }, ensure_ascii=False),
        # 4. [L144] Ollama 30s timeout -> MUST be rejected fail-closed (ZERO SFT, ZERO DPO)!
        json.dumps({
            "round": 3,
            "scenario": "r3_real_room105_autonomous_cross",
            "laser": {"front": 2.1},
            "stop_latched": False,
            "doors": [],
            "user_input": "atravesse a porta",
            "reply": "Não consegui consultar o modelo local. Nenhum movimento foi enviado.",
            "decision": {"action_type": "chat", "intent_error": "Não consegui consultar o modelo local."},
            "passed": False,
            "failure_tag": "r3_real_room105_autonomous_cross_failed",
        }, ensure_ascii=False),
        # 5. [L117 trap] Bare 'sim' without pending -> MUST be skipped!
        json.dumps({
            "round": 3,
            "scenario": "r3_room104_accept_offer_sim",
            "laser": {"front": 3.5},
            "stop_latched": False,
            "doors": [{"id": "portal-2", "side": "front", "distance_m": 1.6, "state": "unknown", "width_m": 1.60}],
            "user_input": "sim",
            "reply": "A abertura dessa porta ainda não está confirmada pelos sensores. Posso me aproximar a 1,5 m da porta?",
            "decision": {"action_type": "chat"},
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
        # 6. [L128 trap] Passed 'Vejo 2:' claiming 'parece fechada' when ws.doors are all 'uncertain' -> MUST be skipped!
        json.dumps({
            "round": 3,
            "scenario": "r3_2door_atravesse_structured",
            "laser": {"front": 4.2},
            "stop_latched": False,
            "doors": [
                {"id": "portal-12", "side": "front", "distance_m": 5.3, "state": "unknown", "width_m": 1.67},
                {"id": "portal-11", "side": "right", "distance_m": 6.2, "state": "unknown", "width_m": 1.65},
            ],
            "user_input": "atravesse a porta",
            "reply": "Qual porta você quer atravessar? Vejo 2: 1: à esquerda, a 4.3 m (parece fechada); 2: à direita, a 4.3 m (abertura ainda incerta).",
            "decision": {"action_type": "chat"},
            "passed": True,
            "failure_tag": None,
        }, ensure_ascii=False),
    ]
    traj_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    sft_rows, dpo_rows, stats = ingest_pilot_trajectories([traj_path], leakage_filter=leak_filter)

    assert stats["raw_rows_read"] == 6
    assert stats["accepted_sft_rows"] == 3
    assert stats["accepted_dpo_pairs"] == 0
    assert stats["rejected_infra_timeout"] == 1
    assert stats["rejected_infra_timeout_by_round"] == {"round_3": 1}
    assert stats["rejected_unmappable"] == 2
    assert stats["accepted_sft_by_round"] == {"round_3": 3}

    r_narrow, r_detour, r_cross = sft_rows
    assert r_narrow["world_state"]["doors"][0]["state"] == "narrow"
    assert r_narrow["expected_tool_call"]["name"] == "chat"
    assert "0.72 m" in r_narrow["expected_tool_call"]["arguments"]["message"]
    assert r_detour["expected_tool_call"] == {
        "name": "resume_navigation",
        "arguments": {"target_id": "aaf9be6edb0a4efe9f2e86141f3bc7af"},
    }
    assert r_detour["world_state"]["pending"]["type"] == "detour"
    assert len(r_detour["messages"]) == 5
    assert r_cross["expected_tool_call"]["name"] == "cross_door"
    assert r_cross["expected_tool_call"]["arguments"]["side"] == "unspecified"


def test_v3_colab_bundle_packager_and_standalone_extraction(tmp_path: Path) -> None:
    """Build v3 Colab .zip, verify SHA-256 integrity, extract standalone, and run trainer --dry-run + --verify."""
    out_zip = tmp_path / "nara_v3_closed_loop_colab.zip"
    build_report = build_v3_colab_bundle(out_zip, compresslevel=1)
    assert build_report["status"] == "BUNDLE_OK"
    assert build_report["zero_leakage_ok"] is True
    assert build_report["door_shortcut_eliminated"] is True
    assert out_zip.is_file()

    verify_report = verify_v3_colab_bundle(out_zip)
    assert verify_report["verified"] is True
    assert verify_report["zip_sha256"] == build_report["zip_sha256"]

    # Extract into an isolated directory and prove trainer --dry-run & builder --verify work WITHOUT main repo!
    extract_dir = tmp_path / "colab_isolated"
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        assert not any("data/finetune/v2_blackwell" in n or "eval_6room_v2_" in n or ".env" in n for n in names)
        zf.extractall(extract_dir)

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc_dry = subprocess.run(
        [sys.executable, "tools/finetune/train_nara_pilot_v3_closed_loop.py", "--dry-run"],
        cwd=str(extract_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    dry_payload = json.loads(proc_dry.stdout)
    assert dry_payload["status"] == "DRY_RUN_OK"
    assert dry_payload["manifest_check"]["verified"] is True
    assert dry_payload["manifest_check"]["door_shortcut_eliminated"] is True

    proc_ver = subprocess.run(
        [sys.executable, "tools/finetune/build_v3_closed_loop_dataset.py", "--verify"],
        cwd=str(extract_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    ver_payload = json.loads(proc_ver.stdout)
    assert ver_payload["verified"] is True
    assert ver_payload["door_shortcut_eliminated"] is True
    assert ver_payload["zero_leakage_audit"]["passed"] is True


def test_v3_trainer_dry_run_and_mode_resolution() -> None:
    assert resolve_v3_training_mode("auto", dry_run=True) == "full_bf16"
    assert resolve_v3_training_mode("lora_bf16", dry_run=True) == "lora_bf16"
    assert resolve_v3_default_lrs("full_bf16") == (1.5e-5, 2.0e-6)
    assert resolve_v3_default_lrs("lora_bf16") == (1.0e-4, 5.0e-6)
    assert resolve_v3_default_lrs("loraplus_bf16") == (1.0e-4, 5.0e-6)

    proc = subprocess.run(
        [sys.executable, str(V3_TRAINER), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] == "DRY_RUN_OK"
    assert payload["hyperparameters"]["sft"]["lr"] == pytest.approx(1.5e-5)
    assert payload["hyperparameters"]["dpo"]["lr"] == pytest.approx(2.0e-6)
    assert payload["self_checks"]["confirm_motion_verifier"] is True
    assert payload["manifest_check"]["verified"] is True
    assert payload["manifest_check"]["door_shortcut_eliminated"] is True
    assert payload["held_out_blind_tests"]["unseen_v2"]["exists"] is True
    assert payload["held_out_blind_tests"]["6room_v2"]["exists"] is True

    # Verify CLI auto-scales LR upward cleanly when lora_bf16 is selected without explicit --sft-lr/--dpo-lr
    proc_lora = subprocess.run(
        [sys.executable, str(V3_TRAINER), "--dry-run", "--training-mode", "lora_bf16"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload_lora = json.loads(proc_lora.stdout)
    assert payload_lora["status"] == "DRY_RUN_OK"
    assert payload_lora["training_mode"] == "lora_bf16"
    assert payload_lora["hyperparameters"]["sft"]["lr"] == pytest.approx(1.0e-4)
    assert payload_lora["hyperparameters"]["dpo"]["lr"] == pytest.approx(5.0e-6)


def test_v3_colab_notebook_json_ast_and_conditional_sync() -> None:
    nb = json.loads(V3_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 10

    full_source = ""
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        full_source += src + "\n"
        tree = ast.parse(src, filename=f"NARA_Pilot_v3_ClosedLoop_Colab.ipynb#cell{idx}")
        # Verify Cells 4, 5, 6 (Stage 1 SFT, Stage 2 Mine, Stage 3 DPO) keep sync_to_persist inside else: of SKIP_COMPLETED_STAGES!
        if idx in (4, 5, 6):
            skip_ifs = [
                node for node in ast.walk(tree)
                if isinstance(node, ast.If) and "SKIP_COMPLETED_STAGES" in ast.unparse(node.test)
            ]
            assert len(skip_ifs) == 1, f"Cell {idx} must guard stage with SKIP_COMPLETED_STAGES"
            else_src = "\n".join(ast.unparse(s) for s in skip_ifs[0].orelse)
            assert "sync_to_persist(" in else_src, f"Cell {idx} sync_to_persist must live inside else: branch"
            top_level_syncs = [
                node for node in tree.body
                if isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and getattr(node.value.func, "id", "") in {"sync_to_persist", "sync_latest_checkpoint"}
            ]
            assert not top_level_syncs, f"Cell {idx} has unconditional top-level sync_to_persist!"

    assert "train_nara_pilot_v3_closed_loop.py" in full_source
    assert "manifest_v3_closed_loop.json" in full_source
    assert "NARA_Pilot_Colab_Ultra_FineTuning.ipynb" not in full_source
    assert "atravesse a porta" in full_source
    assert "a direita" in full_source


def test_v3_colab_notebook_cell2_autoscales_lr_for_lora_and_full_bf16(tmp_path: Path) -> None:
    """Execute Cell 2 config logic across 96 GB, 80 GB, 40 GB, and 24 GB VRAM profiles."""
    nb = json.loads(V3_NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    cell2_src = "".join(code_cells[1]["source"])

    cases = [
        (96.0, "full_bf16", 1.5e-5, 2.0e-6, 8, 4),
        (80.0, "full_bf16", 1.5e-5, 2.0e-6, 8, 4),
        (40.0, "lora_bf16", 1.0e-4, 5.0e-6, 4, 2),
        (24.0, "lora_bf16", 1.0e-4, 5.0e-6, 4, 2),
    ]
    for vram_gb, exp_mode, exp_sft_lr, exp_dpo_lr, exp_sft_bs, exp_dpo_bs in cases:
        ns: dict[str, Any] = {
            "IN_COLAB": False,
            "DETECTED_VRAM_GB": vram_gb,
            "LOCAL_WORK_ROOT": tmp_path / f"work_{int(vram_gb)}",
            "PERSIST_ROOT": tmp_path / f"persist_{int(vram_gb)}",
        }
        exec(compile(cell2_src, "cell2", "exec"), ns)
        assert ns["TRAINING_MODE"] == "auto"
        assert ns["RESOLVED_TRAINING_MODE"] == exp_mode
        assert ns["SFT_LR"] == pytest.approx(exp_sft_lr)
        assert ns["DPO_LR"] == pytest.approx(exp_dpo_lr)
        assert ns["SFT_BATCH_SIZE"] == exp_sft_bs
        assert ns["DPO_BATCH_SIZE"] == exp_dpo_bs
        assert ns["SFT_BATCH_SIZE"] * ns["SFT_GRAD_ACCUM"] == 64
        assert ns["DPO_BATCH_SIZE"] * ns["DPO_GRAD_ACCUM"] == 32
        assert ns["DPO_BETA"] == pytest.approx(0.1)
