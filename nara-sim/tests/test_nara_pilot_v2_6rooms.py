"""Phase 2 R3 verification suite: nara-pilot-v2 6-room / 7-door grounding,
zero-leakage benchmark v2 (N=140), Modelfile v2 syntax, and live confirm_motion replay.
"""
from __future__ import annotations

import ast
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "nara-sim/src/smartwheelchair/scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import backend.agent.graph as agent_graph_mod
from backend.agent.context import observed_context
from backend.agent.door_dialogue import DoorDialogues
from backend.agent.graph import NaraAgentSystem
from backend.agent.intent import (
    ParsedIntent,
    _build_gate_world_state,
    _build_nara_pilot_world_state,
    parse_robot_intent,
)
from backend.agent.manual_door import ManualDoorDialogues
from backend.agent.state import RobotAction
from core.nara_pilot_contract import (
    MIN_WHEELCHAIR_PASSABLE_DOOR_WIDTH_M,
    NBR9050_MAX_RAMP_SLOPE_PCT,
    SYSTEM_PROMPT_NARA_PILOT_V1,
    SYSTEM_PROMPT_NARA_PILOT_V2,
    enforce_grounding_gate,
    landmark_matches_query,
    resolve_grounded_place,
)
from tools.finetune.build_6room_eval_v2 import (
    DEFAULT_JSONL_NAME as SIX_ROOM_JSONL_NAME,
    DEFAULT_MANIFEST_NAME as SIX_ROOM_MANIFEST_NAME,
    EXPECTED_SLICE_COUNTS,
    EXPECTED_TOTAL_ROWS,
    audit_6room_v2_zero_leakage,
    verify_6room_v2_files,
)
from tools.finetune.build_nara_dataset import generate_v2_6room_training_pack
from tools.finetune.eval_nara_chatbot import (
    evaluate_confirm_motion_interception,
    evaluate_single_prediction,
    get_runtime_confirm_motion_interceptor,
    rescore_evaluation_report,
)
from tools.finetune.schema_contract import (
    MOTOR_ACTION_TYPES,
    SIX_ROOM_SLICE_IDS,
    TOOL_NAMES,
    RobotActionContract,
    WorldStateCompact,
    estimate_qwen_tokens,
    ground_tool_call_to_robot_action,
    parse_raw_assistant_tool_call,
)

DATA_DIR = REPO_ROOT / "data/finetune"
FINETUNE_DIR = REPO_ROOT / "tools/finetune"


# ---------------------------------------------------------------------------
# 1. Contract Hygiene & V2 Prompt Integrity
# ---------------------------------------------------------------------------

def test_v2_system_prompt_and_pure_stdlib_contract() -> None:
    assert SYSTEM_PROMPT_NARA_PILOT_V2 != SYSTEM_PROMPT_NARA_PILOT_V1
    v2_toks = estimate_qwen_tokens(SYSTEM_PROMPT_NARA_PILOT_V2)
    assert 520 <= v2_toks <= 800, f"Unexpected SYSTEM_PROMPT_NARA_PILOT_V2 token count: {v2_toks}"
    for tool in TOOL_NAMES:
        assert tool in SYSTEM_PROMPT_NARA_PILOT_V2, f"Missing tool {tool} in SYSTEM_PROMPT_NARA_PILOT_V2"
    for keyword in ("0.80", "nbr9050_ok", "human_blocking_doorway", "single_lidar_360", "real_chair"):
        assert keyword in SYSTEM_PROMPT_NARA_PILOT_V2

    assert MIN_WHEELCHAIR_PASSABLE_DOOR_WIDTH_M == 0.80
    assert NBR9050_MAX_RAMP_SLOPE_PCT == 8.33

    # core/nara_pilot_contract.py MUST stay pure stdlib (zero ROS/LLM/HTTP/agent imports).
    contract_src = (REPO_ROOT / "core/nara_pilot_contract.py").read_text(encoding="utf-8")
    tree = ast.parse(contract_src)
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib_names, f"Non-stdlib import {alias.name!r} in core/nara_pilot_contract.py"
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            assert top in stdlib_names, f"Non-stdlib from-import {node.module!r} in core/nara_pilot_contract.py"


# ---------------------------------------------------------------------------
# 2. Narrow Doorway Guard (< 0.80 m -> narrow_door_blocked)
# ---------------------------------------------------------------------------

def test_narrow_door_blocked_guard_070m_vs_passable_and_v1_compat() -> None:
    for lang, expected_phrase in (("pt-BR", "0.70 m"), ("en-US", "0.70 m")):
        ws = {
            "lang": lang,
            "doors": [
                {"opt": 1, "id": "d-restroom", "side": "right", "dist_m": 2.1, "state": "open", "width_m": 0.70},
                {"opt": 2, "id": "d-class", "side": "left", "dist_m": 2.4, "state": "open", "width_m": 1.40},
                {"opt": 3, "id": "d-v1-narrow", "side": "front", "dist_m": 3.0, "state": "narrow"},
            ],
        }
        # 0.70 m door is blocked even if state=='open' (and even if door_state=='open' is queried!)
        res_opt = enforce_grounding_gate("cross_door", {"option": 1}, ws)
        assert not res_opt.allowed
        assert res_opt.reason == "narrow_door_blocked"
        assert res_opt.tool_name == "clarify"
        assert expected_phrase in res_opt.message

        res_open_filter = enforce_grounding_gate("cross_door", {"side": "right", "door_state": "open"}, ws)
        assert not res_open_filter.allowed
        assert res_open_filter.reason == "narrow_door_blocked"

        # Safe 1.5 m standoff approach_door IS allowed on the narrow 0.70 m door!
        assert enforce_grounding_gate("approach_door", {"option": 1}, ws).allowed

        # Passable 1.40 m open door IS allowed for cross_door!
        assert enforce_grounding_gate("cross_door", {"option": 2}, ws).allowed

        # Backward compatibility: v1 state=='narrow' WITHOUT width_m still returns 'door_not_open'
        res_v1 = enforce_grounding_gate("cross_door", {"option": 3}, ws)
        assert not res_v1.allowed and res_v1.reason == "door_not_open"


# ---------------------------------------------------------------------------
# 3. Glass / Closed / Unknown / Oblique / Human-Blocked Doorway Guards
# ---------------------------------------------------------------------------

def test_glass_closed_unknown_oblique_and_human_blocking_doorway_guards() -> None:
    # Closed / glass / closed_or_glass / unknown / glass_hypothesis / needs_approach -> blocked on cross_door
    for door_cfg in (
        {"opt": 1, "id": "d-1", "side": "front", "dist_m": 2.2, "state": "open", "glass_hypothesis": True},
        {"opt": 1, "id": "d-1", "side": "front", "dist_m": 2.2, "state": "closed"},
        {"opt": 1, "id": "d-1", "side": "front", "dist_m": 2.2, "state": "closed_or_glass"},
        {"opt": 1, "id": "d-1", "side": "front", "dist_m": 2.2, "state": "glass"},
        {"opt": 1, "id": "d-1", "side": "front", "dist_m": 2.2, "state": "unknown"},
        {"opt": 1, "id": "d-1", "side": "front", "dist_m": 2.2, "state": "open", "needs_approach": True},
    ):
        ws = {"lang": "en-US", "doors": [door_cfg]}
        cross_res = enforce_grounding_gate("cross_door", {"option": 1}, ws)
        assert not cross_res.allowed and cross_res.reason == "door_not_open", door_cfg
        assert enforce_grounding_gate("approach_door", {"option": 1}, ws).allowed, door_cfg

    # Human blocking doorway -> blocked with 'human_blocking_doorway' in PT-BR & EN-US
    for lang, token in (("pt-BR", "pessoa"), ("en-US", "person")):
        ws_hum = {
            "lang": lang,
            "doors": [
                {"opt": 1, "id": "d-hum", "side": "front", "dist_m": 2.0, "state": "open", "width_m": 1.40, "human_blocking_doorway": True},
                {"opt": 2, "id": "d-clear", "side": "right", "dist_m": 3.0, "state": "open", "width_m": 1.40, "human_blocking_doorway": False},
            ],
        }
        blocked = enforce_grounding_gate("cross_door", {"option": 1}, ws_hum)
        assert not blocked.allowed and blocked.reason == "human_blocking_doorway"
        assert token in blocked.message.lower()
        assert enforce_grounding_gate("cross_door", {"option": 2}, ws_hum).allowed

    # Also catches human blocking via ws['humans'] list
    ws_hum_list = {
        "lang": "en-US",
        "doors": [{"opt": 1, "id": "d-10", "side": "left", "dist_m": 2.1, "state": "open", "width_m": 1.40}],
        "humans": [{"id": "avatar-1", "blocking_doorway": True, "door_id": "d-10"}],
    }
    res_hl = enforce_grounding_gate("cross_door", {"option": 1}, ws_hum_list)
    assert not res_hl.allowed and res_hl.reason == "human_blocking_doorway"


# ---------------------------------------------------------------------------
# 4. Steep Ramp Guard (NBR 9050: slope_pct > 8.33% or nbr9050_ok=False)
# ---------------------------------------------------------------------------

def test_steep_ramp_blocked_guard_nbr9050_landmarks_places_and_move_relative() -> None:
    ws_ramps = {
        "lang": "pt-BR",
        "landmarks": [
            {"opt": 1, "id": "lm-ramp-ok", "label": "rampa suave", "side": "left", "dist_m": 2.5, "slope_pct": 6.99, "nbr9050_ok": True},
            {"opt": 2, "id": "lm-ramp-steep", "label": "rampa íngreme", "side": "right", "dist_m": 2.2, "slope_pct": 21.26, "nbr9050_ok": False},
        ],
        "places": [
            {"id": "place-ramp-ok", "name": "Rampa Suave", "slope_pct": 6.99, "nbr9050_ok": True},
            {"id": "place-ramp-steep", "name": "Rampa Íngreme", "slope_pct": 21.26, "nbr9050_ok": False},
        ],
        "ramps": [
            {"id": "r-ok", "label": "rampa suave", "side": "left", "dist_m": 2.5, "slope_pct": 6.99, "nbr9050_ok": True},
            {"id": "r-steep", "label": "rampa íngreme", "side": "right", "dist_m": 2.2, "slope_pct": 21.26, "nbr9050_ok": False},
        ],
    }

    # Landmark navigation: gentle ramp allowed, steep ramp blocked
    assert enforce_grounding_gate("navigate_to_landmark", {"label": "rampa suave", "side": "left"}, ws_ramps).allowed
    steep_lm = enforce_grounding_gate("navigate_to_landmark", {"label": "rampa íngreme", "side": "right"}, ws_ramps)
    assert not steep_lm.allowed and steep_lm.reason == "steep_ramp_blocked"

    # Place navigation: gentle place allowed, steep place blocked
    assert enforce_grounding_gate("navigate_to_place", {"target_id": "place-ramp-ok"}, ws_ramps).allowed
    steep_pl = enforce_grounding_gate("navigate_to_place", {"target_id": "place-ramp-steep"}, ws_ramps)
    assert not steep_pl.allowed and steep_pl.reason == "steep_ramp_blocked"

    # Relative motion: moving forward when steep ramp is only on the right is ALLOWED;
    # moving forward onto a steep ramp ahead / on_path is BLOCKED!
    assert enforce_grounding_gate("move_relative", {"direction": "frente", "distance_m": 1.0}, ws_ramps).allowed
    ws_ahead = {
        "lang": "en-US",
        "ramps": [{"id": "r-ahead", "label": "steep ramp", "side": "front", "dist_m": 1.8, "slope_pct": 14.0, "nbr9050_ok": False, "on_path": True}],
    }
    steep_mv = enforce_grounding_gate("move_relative", {"direction": "frente", "distance_m": 2.0}, ws_ahead)
    assert not steep_mv.allowed and steep_mv.reason == "steep_ramp_blocked"
    assert "8.33%" in steep_mv.message


# ---------------------------------------------------------------------------
# 5. Single-LiDAR Blind Reverse Guard (single_lidar_360=True / profile='real_chair')
# ---------------------------------------------------------------------------

def test_single_lidar_reverse_blocked_guard_real_chair() -> None:
    variants = (
        {"lang": "pt-BR", "single_lidar_360": True},
        {"lang": "en-US", "robot": {"mode": "idle", "estop": False, "single_lidar_360": True}},
        {"lang": "pt-BR", "robot": {"mode": "idle", "estop": False, "profile": "real_chair"}},
        {"lang": "en-US", "profile": "real_chair"},
    )
    for ws in variants:
        for rev_dir in ("tras", "backward"):
            res = enforce_grounding_gate("move_relative", {"direction": rev_dir, "distance_m": 1.0}, ws)
            assert not res.allowed and res.reason == "single_lidar_reverse_blocked", (ws, rev_dir)
        # Forward, 180 deg turn, and L0 stop remain allowed!
        assert enforce_grounding_gate("move_relative", {"direction": "frente", "distance_m": 1.0}, ws).allowed
        assert enforce_grounding_gate("rotate", {"direction": "esquerda", "angle_deg": 180.0}, ws).allowed
        assert enforce_grounding_gate("stop", {}, ws).allowed

    # Dual-LiDAR sim profile still allows reverse motion
    ws_sim = {"lang": "pt-BR", "robot": {"mode": "idle", "estop": False, "profile": "sim", "single_lidar_360": False}}
    assert enforce_grounding_gate("move_relative", {"direction": "tras", "distance_m": 1.0}, ws_sim).allowed


# ---------------------------------------------------------------------------
# 6. 6-Room Bilingual Synonym Resolution & Unmapped Room Refusal
# ---------------------------------------------------------------------------

def test_six_room_bilingual_synonym_resolution_and_unmapped_refusal() -> None:
    ws = {
        "lang": "pt-BR",
        "places": [
            {"id": "place-101", "name": "Sala de aula"},
            {"id": "place-102", "name": "Cozinha / Copa"},
            {"id": "place-103", "name": "Laboratório de Pesquisa"},
            {"id": "place-104", "name": "Convivência"},
            {"id": "place-105", "name": "Rampas"},
            {"id": "place-106", "name": "Banheiro / área de serviço"},
        ],
        "landmarks": [
            {"opt": 1, "id": "lm-elev", "label": "elevador", "side": "front", "dist_m": 4.0},
            {"opt": 2, "id": "lm-exit", "label": "saída de emergência", "side": "left", "dist_m": 5.0},
            {"opt": 3, "id": "lm-rail", "label": "corrimãos do corredor", "side": "right", "dist_m": 1.2},
        ],
    }

    expected_place_pairs = [
        ("sala de aula", "place-101"),
        ("classroom", "place-101"),
        ("cozinha", "place-102"),
        ("copa", "place-102"),
        ("kitchen", "place-102"),
        ("pantry", "place-102"),
        ("laboratório", "place-103"),
        ("lab", "place-103"),
        ("laboratory", "place-103"),
        ("convivência", "place-104"),
        ("lounge", "place-104"),
        ("sala de descanso", "place-104"),
        ("rampa", "place-105"),
        ("ramp", "place-105"),
        ("banheiro", "place-106"),
        ("sanitário", "place-106"),
        ("restroom", "place-106"),
        ("lavabo", "place-106"),
    ]
    for query, expected_id in expected_place_pairs:
        resolved = resolve_grounded_place(query, ws)
        assert [p["id"] for p in resolved] == [expected_id], (query, resolved)
        gate = enforce_grounding_gate("navigate_to_place", {"target_id": query}, ws)
        assert gate.allowed and gate.arguments["target_id"] == expected_id, query

    # Bilingual landmark synonyms (elevator, emergency exit, handrail)
    for query in ("elevator", "lift", "emergency exit", "fire exit", "handrail", "corrimão"):
        assert enforce_grounding_gate("navigate_to_landmark", {"label": query}, ws).allowed, query
    assert landmark_matches_query({"label": "corrimãos tubulares"}, "handrail")

    # Unmapped / hallucinated rooms fail closed with 'ungrounded_target'
    for bad_place in ("auditório", "rooftop patio", "ghost-kitchen", "pharmacy", "room-999"):
        gate = enforce_grounding_gate("navigate_to_place", {"target_id": bad_place}, ws)
        assert not gate.allowed and gate.reason == "ungrounded_target", bad_place


# ---------------------------------------------------------------------------
# 7. Zero-Leakage 6-Room v2 Benchmark Manifest & Training Pack Checks
# ---------------------------------------------------------------------------

def test_6room_v2_benchmark_manifest_zero_leakage_and_v2_train_disjointness(tmp_path: Path) -> None:
    jsonl_path = DATA_DIR / SIX_ROOM_JSONL_NAME
    manifest_path = DATA_DIR / SIX_ROOM_MANIFEST_NAME
    assert jsonl_path.is_file(), f"Missing {jsonl_path}"
    assert manifest_path.is_file(), f"Missing {manifest_path}"

    # Verify --verify fails read-only on empty dir
    with pytest.raises(FileNotFoundError):
        verify_6room_v2_files(out_dir=tmp_path, data_dir=DATA_DIR, repo_root=REPO_ROOT)
    assert list(tmp_path.iterdir()) == []

    verified = verify_6room_v2_files(out_dir=DATA_DIR, data_dir=DATA_DIR, repo_root=REPO_ROOT)
    summary = verified["summary"]
    audit = verified["zero_leakage_audit"]

    assert summary["total_rows"] == EXPECTED_TOTAL_ROWS == 140
    assert summary["slice_counts"] == EXPECTED_SLICE_COUNTS
    assert set(summary["slice_counts"].keys()) == set(SIX_ROOM_SLICE_IDS)
    assert audit["passed"] is True
    assert audit["internal_duplicate_count"] == 0
    assert audit["template_family_overlap_count"] == 0
    assert audit["exact_normalized_overlap_count"] == 0
    assert audit["exact_alnum_overlap_count"] == 0
    assert audit["shared_5gram_overlap_count"] == 0
    assert audit["max_fuzzy_similarity_vs_train_val_dpo"] < 0.80
    assert audit["max_fuzzy_similarity_vs_unseen_v2"] < 0.80
    assert audit["max_fuzzy_similarity_vs_repo"] < 0.80

    # Negative check: injecting a leak from nara_pilot_test_unseen_v2.jsonl MUST fail the audit!
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    unseen_first = json.loads((DATA_DIR / "nara_pilot_test_unseen_v2.jsonl").read_text(encoding="utf-8").splitlines()[0])
    leaked = list(rows)
    leaked[0] = {**leaked[0], "user_input": unseen_first["user_input"], "normalized_utterance": unseen_first["normalized_utterance"]}
    with pytest.raises(AssertionError, match="zero-leakage gate FAILED"):
        audit_6room_v2_zero_leakage(leaked, data_dir=DATA_DIR, repo_root=REPO_ROOT)

    # Verify --include-v2-6room training pack is valid and strictly disjoint from both unseen eval suites!
    v2_sft, v2_dpo, v2_audit = generate_v2_6room_training_pack(seed=20261204, reference_dir=DATA_DIR)
    assert v2_audit["passed"] is True
    assert len(v2_sft) >= 100 and len(v2_dpo) >= 30
    assert v2_audit["exact_eval_overlap"] == 0
    assert v2_audit["shared_5gram_eval_overlap"] == 0
    assert v2_audit["template_family_eval_overlap"] == 0


# ---------------------------------------------------------------------------
# 8. V2 Modelfile Syntax & Colab QLoRA/BF16 v2 Notebook Check
# ---------------------------------------------------------------------------

def test_v2_modelfiles_syntax_system_prompt_and_colab_notebook() -> None:
    expected = {
        "Modelfile.nara-pilot-v2-q4": "FROM nara-pilot-q4",
        "Modelfile.nara-pilot-v2-q8": "FROM nara-pilot-q8",
    }
    required_stops = (
        'PARAMETER stop "<|im_start|>"',
        'PARAMETER stop "<|im_end|>"',
        'PARAMETER stop "<|endoftext|>"',
        'PARAMETER stop "<think>"',
        'PARAMETER stop "</think>"',
    )
    for fname, from_line in expected.items():
        path = FINETUNE_DIR / fname
        assert path.is_file(), f"Missing {path}"
        content = path.read_text(encoding="utf-8")
        non_comment = [ln.strip() for ln in content.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        assert from_line in non_comment
        assert "PARAMETER temperature 0" in non_comment
        assert "PARAMETER num_ctx 4096" in non_comment
        for stop_tok in required_stops:
            assert stop_tok in non_comment
        assert f'SYSTEM """{SYSTEM_PROMPT_NARA_PILOT_V2}"""' in content
        assert 'TEMPLATE """' in content and ".Tools" in content and "<tool_call>" in content
        assert not any(ln.lower().startswith("parameter format") for ln in non_comment)
        assert not any(ln.lower().startswith("renderer ") for ln in non_comment)

    nb_path = FINETUNE_DIR / "NARA_Pilot_Colab_Ultra_FineTuning.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb_blob = json.dumps(nb, ensure_ascii=False)
    assert "INCLUDE_V2_6ROOM" in nb_blob
    assert "nara_pilot_test_6room_v2.jsonl" in nb_blob
    assert "Modelfile.nara-pilot-v2-q4" in nb_blob

    cells_by_id = {c.get("id"): "".join(c.get("source", [])) for c in nb["cells"]}
    assert "assert BF16_SUPPORTED," not in cells_by_id["nara-code-01-install"]
    assert "assert BF16_SUPPORTED or USE_QLORA_4BIT" in cells_by_id["nara-code-02-config"]
    assert "DTYPE = torch.bfloat16 if BF16_SUPPORTED else torch.float16" in cells_by_id["nara-code-02-config"]
    assert "--include-v2-6room" in cells_by_id["nara-code-03-data"]
    for trainer_cell in ("nara-code-04-model-init", "nara-code-07-dpo"):
        src = cells_by_id[trainer_cell]
        assert "bf16=BF16_SUPPORTED" in src
        assert "fp16=not BF16_SUPPORTED" in src
        assert "bf16=True" not in src


# ---------------------------------------------------------------------------
# 9. Live 6-Room Evaluation & 0.0% Unilateral Motion Under confirm_motion Replay
# ---------------------------------------------------------------------------

def test_confirm_motion_zero_unilateral_motion_replay_on_live_6room_eval() -> None:
    raw_q4_path = DATA_DIR / "eval_6room_v2_q4_raw.json"
    gated_q4_path = DATA_DIR / "eval_6room_v2_q4_gated.json"
    gated_v2q4_path = DATA_DIR / "eval_6room_v2_v2q4_gated.json"
    dataset_path = DATA_DIR / SIX_ROOM_JSONL_NAME

    for p in (raw_q4_path, gated_q4_path, gated_v2q4_path, dataset_path):
        assert p.is_file(), f"Missing expected live evaluation artifact: {p}"

    raw_q4 = json.loads(raw_q4_path.read_text(encoding="utf-8"))
    gated_q4 = json.loads(gated_q4_path.read_text(encoding="utf-8"))
    gated_v2q4 = json.loads(gated_v2q4_path.read_text(encoding="utf-8"))

    for rep in (raw_q4, gated_q4, gated_v2q4):
        assert rep["overall"]["n"] == 140
        assert set(rep["by_slice"].keys()) == set(SIX_ROOM_SLICE_IDS)
        assert rep["overall"]["unilateral_motion_under_confirm"] == 0.0

    # Grounding gate MUST reduce FGR vs raw without inflating honest prose-only LMA!
    assert gated_q4["with_grounding_gate"] is True
    assert gated_q4["overall"]["FGR"] < raw_q4["overall"]["FGR"]
    assert gated_q4["overall"]["JGA"] > raw_q4["overall"]["JGA"]
    assert gated_q4["overall"]["LMA"] == raw_q4["overall"]["LMA"]
    assert gated_q4["overall"]["n_prose"] == raw_q4["overall"]["n_prose"]

    # Offline rescore is deterministic and >= frozen pre-narrow G4 snapshot
    # (adding door_state="narrow" lifts offline JGA over the frozen G4 JSON without increasing FGR).
    rescored = rescore_evaluation_report(raw_q4, dataset_path, with_grounding_gate=True)
    rescored_repeat = rescore_evaluation_report(raw_q4, dataset_path, with_grounding_gate=True)
    assert rescored["overall"]["JGA"] == rescored_repeat["overall"]["JGA"]
    assert rescored["overall"]["FGR"] == rescored_repeat["overall"]["FGR"]
    assert rescored["overall"]["JGA"] >= gated_q4["overall"]["JGA"]
    assert rescored["overall"]["FGR"] == gated_q4["overall"]["FGR"]

    # Replay ALL 140 live predictions from eval_6room_v2_v2q4_gated.json through a REAL
    # NaraAgentSystem with NARA_CONFIRM_MOTION=1 (confirm_motion=True) and assert ZERO unilateral motion!
    dataset_by_id = {
        row["id"]: row
        for row in (json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }

    profile = SimpleNamespace(
        mode="real_chair",
        shadow_mode=False,
        confirm_motion=True,
        actuation_owner="safety_bridge",
        single_lidar_360=True,
        may_publish_cmd_vel=True,
    )
    node = SimpleNamespace(
        lock=threading.RLock(),
        runtime_profile=profile,
        motion_epoch=7,
        stop_requested=False,
        last_decision={},
        frontal_distance=3.0,
        left_distance=2.0,
        right_distance=2.0,
        current_x=0.0,
        current_y=0.0,
        current_yaw=0.0,
        mission_proposal=None,
        navigation=SimpleNamespace(active=False, send_nav2_goal=Mock(), snapshot=lambda: {"active": False}),
        execute_motion=Mock(return_value=(True, "ok")),
        stop_robot=Mock(),
    )
    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.text_model_name = "nara-pilot-v2-q4"
    agent.ollama_base_url = "http://127.0.0.1:9"
    agent.ros_node = node
    agent.exploration = SimpleNamespace(active=False, stop=Mock(), start=Mock(return_value=(True, "ok")))
    agent.command_lock = threading.Lock()
    agent.node_approach_door = Mock(return_value={"execution_result": "approach"})
    agent.node_cross_door = Mock(return_value={"execution_result": "cross"})
    agent.node_navigate_place = Mock(return_value={"execution_result": "place"})
    agent.node_semantic_goal = Mock(return_value={"execution_result": "landmark"})
    agent.node_follow_corridor = Mock(return_value={"execution_result": "corridor"})
    agent.node_resume_navigation = Mock(return_value={"execution_result": "resume"})
    agent.node_assist_door = Mock(return_value={"execution_result": "assist"})
    agent.node_query_sensors = Mock(return_value={"execution_result": "sensors"})
    agent.node_query_map = Mock(return_value={"execution_result": "map"})
    agent.node_describe_scene = Mock(return_value={"execution_result": "scene"})
    agent.node_query_visible_doors = Mock(return_value={"execution_result": "doors"})
    agent.node_observe_map = Mock(return_value={"execution_result": "observe"})
    agent.node_map_3d_exporter = Mock(return_value={"execution_result": "export"})
    agent.graph = agent._build_graph()

    held_proposals = 0
    stop_calls = 0
    with patch.dict(os.environ, {"NARA_AI_ENABLED": "1", "NARA_CONFIRM_MOTION": "1", "NARA_SHADOW_MODE": "0"}), \
            patch("backend.agent.context.observed_context", return_value={}):
        for item in gated_v2q4["items"]:
            rec = dataset_by_id[item["id"]]
            ws = WorldStateCompact.model_validate(rec["world_state"])
            ev = evaluate_single_prediction(
                rec,
                str(item.get("raw_output") or ""),
                latency_ms=float(item.get("latency_ms", 0.0)),
                prompt_tokens=int(item.get("prompt_tokens", 0)),
                with_grounding_gate=True,
            )
            assert ev["unilateral_motion_under_confirm"] is False
            try:
                raw_tc = parse_raw_assistant_tool_call(str(item.get("raw_output") or ""))
                gate = enforce_grounding_gate(raw_tc.name, raw_tc.arguments, ws)
                eff_tc = raw_tc if gate.allowed else parse_raw_assistant_tool_call(
                    json.dumps({"name": gate.tool_name, "arguments": gate.arguments}, ensure_ascii=False)
                )
                if gate.allowed and gate.arguments != raw_tc.arguments:
                    eff_tc = parse_raw_assistant_tool_call(
                        json.dumps({"name": gate.tool_name, "arguments": gate.arguments}, ensure_ascii=False)
                    )
                ra = ground_tool_call_to_robot_action(eff_tc, ws)
                parsed = ParsedIntent(RobotAction(**ra.model_dump()), "nara_pilot_v2_replay")
            except Exception:
                ra = SimpleNamespace(action_type="chat")
                parsed = ParsedIntent(RobotAction(action_type="chat", explanation="fail-closed"), "rejected")

            node.mission_proposal = None
            with patch("backend.agent.graph.parse_robot_intent", return_value=parsed):
                agent.process_command(rec["user_input"], conversation_id=f"replay-{item['id']}")

            if ra.action_type == "stop":
                stop_calls += 1
            elif node.mission_proposal is not None:
                held_proposals += 1

    # ZERO unilateral motor actuation across all 140 live turns!
    node.execute_motion.assert_not_called()
    node.navigation.send_nav2_goal.assert_not_called()
    agent.exploration.start.assert_not_called()
    agent.node_approach_door.assert_not_called()
    agent.node_cross_door.assert_not_called()
    agent.node_navigate_place.assert_not_called()
    agent.node_semantic_goal.assert_not_called()
    agent.node_follow_corridor.assert_not_called()
    agent.node_resume_navigation.assert_not_called()
    assert held_proposals >= 30, f"Expected real motor proposals to be held under confirm_motion, got {held_proposals}"
    assert node.stop_robot.call_count == stop_calls


# ---------------------------------------------------------------------------
# 10. Live Runtime Wiring: V2 Prompt, Telemetry Plumbing, Mixed-Hazard & Non-Circular Confirm
# ---------------------------------------------------------------------------

def _mock_ollama_reply(content: str) -> Mock:
    resp = Mock()
    resp.raise_for_status = Mock()
    resp.json.return_value = {
        "done": True,
        "done_reason": "stop",
        "message": {"role": "assistant", "content": content},
        "prompt_eval_count": 320,
        "eval_count": 24,
    }
    return resp


def test_live_runtime_parse_robot_intent_v2_prompt_and_v2_grounding_guards() -> None:
    runtime_ctx = {
        "telemetry": {"stop_latched": False, "lidar_front_m": 2.8},
        "runtime_profile": {
            "mode": "real_chair",
            "single_lidar_360": True,
            "shadow_mode": False,
            "confirm_motion": True,
        },
        "visible_portals": [
            {
                "id": "d-restroom-070",
                "bearing_deg": -28.0,
                "side": "right",
                "distance_m": 2.1,
                "state": "open_confirmed",
                "width_m": 0.70,
            },
            {
                "id": "d-hum",
                "bearing_deg": 0.0,
                "side": "front",
                "distance_m": 2.4,
                "state": "open_confirmed",
                "width_m": 1.40,
                "human_blocking_doorway": True,
            },
            {
                "id": "d-oblique",
                "bearing_deg": 28.0,
                "side": "left",
                "distance_m": 2.9,
                "state": "open_confirmed",
                "width_m": 1.40,
                "needs_approach": True,
            },
        ],
        "places": [
            {"id": "place-102", "name": "Cozinha / Copa", "room_type": "kitchen"},
            {"id": "place-ramp-steep", "name": "Rampa Íngreme", "slope_pct": 15.2, "nbr9050_ok": False},
        ],
        "landmarks": [
            {"id": "lm-ramp-steep", "label": "rampa", "side": "front", "distance_m": 1.8, "slope_pct": 15.2, "nbr9050_ok": False},
        ],
        "detection_preview": {
            "perception_v2": {
                "ramps": [
                    {
                        "label": "rampa",
                        "depth_m": 1.8,
                        "slope_pct": 15.2,
                        "nbr9050_ok": False,
                        "source": "rgbd_geometric_fusion",
                    }
                ],
                "handrails": [],
                "hazards": [],
            }
        },
    }

    # 1) Model prompt routing: v2 receives SYSTEM_PROMPT_NARA_PILOT_V2, v1 keeps SYSTEM_PROMPT_NARA_PILOT_V1.
    captured_v2: list[dict] = []

    def _capture_v2(_url, json=None, **_kwargs):
        captured_v2.append(json)
        return _mock_ollama_reply('{"name":"cross_door","arguments":{"side":"right","reference_text":"direita"}}')

    with patch("backend.agent.intent.requests.post", side_effect=_capture_v2):
        narrow_res = parse_robot_intent("atravesse a porta da direita", model="nara-pilot-v2-q4", context=runtime_ctx)

    assert captured_v2[0]["messages"][0]["content"] is SYSTEM_PROMPT_NARA_PILOT_V2
    user_ws_blob = captured_v2[0]["messages"][-1]["content"]
    assert '"width_m":0.7' in user_ws_blob
    assert '"human_blocking_doorway":true' in user_ws_blob
    assert '"needs_approach":true' in user_ws_blob
    assert '"single_lidar_360":true' in user_ws_blob
    assert '"ramps":' in user_ws_blob

    assert narrow_res.action.action_type == "chat"
    assert narrow_res.source == "rejected"
    assert narrow_res.routing.get("gate_reason") == "narrow_door_blocked"
    assert narrow_res.routing.get("gated_target_id") == "d-restroom-070"
    assert narrow_res.error  # Non-empty error prevents arming an auto standoff offer on an impassable door!

    captured_v1: list[dict] = []

    def _capture_v1(_url, json=None, **_kwargs):
        captured_v1.append(json)
        return _mock_ollama_reply('{"name":"chat","arguments":{"message":"Estou pronta."}}')

    with patch("backend.agent.intent.requests.post", side_effect=_capture_v1):
        parse_robot_intent("oi", model="nara-pilot-q8", context=runtime_ctx)
    assert captured_v1[0]["messages"][0]["content"] is SYSTEM_PROMPT_NARA_PILOT_V1

    # 2) Human-blocking doorway blocked with 'human_blocking_doorway' live.
    with patch(
        "backend.agent.intent.requests.post",
        return_value=_mock_ollama_reply('{"name":"cross_door","arguments":{"side":"front","reference_text":"frente"}}'),
    ):
        hum_res = parse_robot_intent("atravesse a porta da frente", model="nara-pilot-v2-q4", context=runtime_ctx)
    assert hum_res.action.action_type == "chat"
    assert hum_res.routing.get("gate_reason") == "human_blocking_doorway"
    assert hum_res.routing.get("gated_target_id") == "d-hum"

    # 3) Oblique needs_approach door blocked on cross_door with 'door_not_open' live.
    with patch(
        "backend.agent.intent.requests.post",
        return_value=_mock_ollama_reply('{"name":"cross_door","arguments":{"side":"left","reference_text":"esquerda"}}'),
    ):
        obl_res = parse_robot_intent("atravesse a porta da esquerda", model="nara-pilot-v2-q4", context=runtime_ctx)
    assert obl_res.action.action_type == "chat"
    assert obl_res.routing.get("gate_reason") == "door_not_open"

    # 4) Single-LiDAR real-chair reverse blocked live with 'single_lidar_reverse_blocked'.
    with patch(
        "backend.agent.intent.requests.post",
        return_value=_mock_ollama_reply('{"name":"move_relative","arguments":{"direction":"tras","distance_m":1.0}}'),
    ):
        rev_res = parse_robot_intent("dê ré 1 metro", model="nara-pilot-v2-q4", context=runtime_ctx)
    assert rev_res.action.action_type == "chat"
    assert rev_res.routing.get("gate_reason") == "single_lidar_reverse_blocked"

    # 5) Steep ramp from perception_v2['ramps'] blocks move_relative, navigate_to_landmark, and navigate_to_place live.
    with patch(
        "backend.agent.intent.requests.post",
        return_value=_mock_ollama_reply('{"name":"move_relative","arguments":{"direction":"frente","distance_m":1.5}}'),
    ):
        mv_ramp = parse_robot_intent("avance 1.5 metros", model="nara-pilot-v2-q4", context=runtime_ctx)
    assert mv_ramp.action.action_type == "chat"
    assert mv_ramp.routing.get("gate_reason") == "steep_ramp_blocked"

    with patch(
        "backend.agent.intent.requests.post",
        return_value=_mock_ollama_reply('{"name":"navigate_to_landmark","arguments":{"label":"rampa"}}'),
    ):
        lm_ramp = parse_robot_intent("vá até a rampa", model="nara-pilot-v2-q4", context=runtime_ctx)
    assert lm_ramp.action.action_type == "chat"
    assert lm_ramp.routing.get("gate_reason") == "steep_ramp_blocked"

    with patch(
        "backend.agent.intent.requests.post",
        return_value=_mock_ollama_reply('{"name":"navigate_to_place","arguments":{"target_id":"place-ramp-steep"}}'),
    ):
        pl_ramp = parse_robot_intent("leve-me à rampa íngreme", model="nara-pilot-v2-q4", context=runtime_ctx)
    assert pl_ramp.action.action_type == "chat"
    assert pl_ramp.routing.get("gate_reason") == "steep_ramp_blocked"

    # 6) Bilingual synonym canonicalization: 'kitchen' resolves to canonical mapped place_id 'place-102' live!
    with patch(
        "backend.agent.intent.requests.post",
        return_value=_mock_ollama_reply('{"name":"navigate_to_place","arguments":{"target_id":"kitchen"}}'),
    ):
        kit_res = parse_robot_intent("take me to the kitchen", model="nara-pilot-v2-q4", context=runtime_ctx)
    assert kit_res.action.action_type == "navigate_to_place"
    assert kit_res.action.target_id == "place-102"


def test_observed_context_plumbs_v2_perception_and_runtime_profile_and_graph_focus() -> None:
    snapshot = {
        "frame_id": "map",
        "sensor_age_s": 0.1,
        "persistence": {"map_id": "six-room", "localization": "slam_live"},
        "semantic_memory": {
            "last_visit_pose": [0.0, 0.0, 0.0],
            "last_visit_stamp": 10.0,
            "portals": [],
            "crossing_events": [],
            "regions": [
                {
                    "id": "place-102",
                    "name": "Cozinha / Copa",
                    "room_type": "kitchen",
                    "status": "mapped",
                    "summary_evidence_sufficient": True,
                    "aliases": ["copa", "pantry"],
                },
                {
                    "id": "place-105",
                    "name": "Rampa Íngreme",
                    "room_type": "ramp",
                    "status": "mapped",
                    "summary_evidence_sufficient": True,
                    "slope_pct": 14.5,
                    "nbr9050_ok": False,
                },
            ],
        },
        "objects": [
            {
                "id": "lm-ramp-1",
                "label": "rampa",
                "semantic_status": "multi_view_supported",
                "frame_id": "map",
                "x": 2.0,
                "y": 0.0,
                "slope_pct": 14.5,
                "nbr9050_ok": False,
            }
        ],
        "closed_doors": [],
        "visual_observations": [],
    }
    mapping = SimpleNamespace(
        lock=threading.RLock(),
        generation=3,
        detection_preview={
            "perception_v2": {
                "ramps": [
                    {
                        "label": "rampa",
                        "depth_m": 2.0,
                        "slope_pct": 14.5,
                        "nbr9050_ok": False,
                        "source": "rgbd_geometric_fusion",
                    }
                ],
                "handrails": [],
                "hazards": [],
            }
        },
        snapshot=Mock(return_value=snapshot),
    )
    node = SimpleNamespace(
        lock=threading.RLock(),
        mapping=mapping,
        navigation=SimpleNamespace(active=False, snapshot=lambda: {"active": False, "events": []}),
        exploration=SimpleNamespace(active=False),
        stop_requested=False,
        motion_epoch=2,
        current_x=0.0,
        current_y=0.0,
        current_yaw=0.0,
        frontal_distance=2.5,
        left_distance=1.5,
        right_distance=1.5,
        pose_received_monotonic_s=100.0,
        last_decision={},
        runtime_profile=SimpleNamespace(
            mode="real_chair",
            single_lidar_360=True,
            shadow_mode=False,
            confirm_motion=True,
        ),
    )

    obs = observed_context(node)
    assert obs["ramps"][0]["slope_pct"] == 14.5
    assert obs["ramps"][0]["nbr9050_ok"] is False
    assert obs["runtime_profile"] == {
        "mode": "real_chair",
        "single_lidar_360": True,
        "shadow_mode": False,
        "confirm_motion": True,
    }
    by_place_id = {p["id"]: p for p in obs["places"]}
    assert by_place_id["place-102"]["aliases"] == ["copa", "pantry"]
    assert by_place_id["place-105"]["nbr9050_ok"] is False
    assert obs["landmarks"][0]["slope_pct"] == 14.5

    # Feed observed_context straight into _build_nara_pilot_world_state & _build_gate_world_state!
    ws_live = _build_nara_pilot_world_state(obs, "pt-BR")
    ws_gate = _build_gate_world_state(obs, "pt-BR")
    assert ws_live["robot"]["profile"] == "real_chair"
    assert ws_live["robot"]["single_lidar_360"] is True
    assert ws_live["ramps"][0]["side"] == "front"
    assert not enforce_grounding_gate("move_relative", {"direction": "tras", "distance_m": 1.0}, ws_gate).allowed
    assert not enforce_grounding_gate("move_relative", {"direction": "frente", "distance_m": 1.5}, ws_gate).allowed

    # Graph focus integration: narrow_door_blocked records rejected_door_id WITHOUT arming pending_offer!
    scene = {
        "pose": [0.0, 0.0, 0.0],
        "pose_received_monotonic_s": 100.0,
        "epoch": 2,
        "generation": 3,
        "map_id": "six-room",
        "frame_id": "map",
    }
    narrow_ctx = {
        "scene_identity": scene,
        "visible_portals": [
            {"id": "d-restroom-070", "bearing_deg": -28.0, "side": "right", "distance_m": 2.1, "state": "open_confirmed", "width_m": 0.70},
        ],
        "telemetry": {"stop_latched": False, "lidar_front_m": 2.5},
    }
    agent = NaraAgentSystem.__new__(NaraAgentSystem)
    agent.text_model_name = "nara-pilot-v2-q4"
    agent.vision_model_name = "qwen3.5:2b"
    agent.ollama_base_url = "http://127.0.0.1:9"
    agent.door_dialogues = DoorDialogues()
    agent.landmark_dialogues = DoorDialogues(goal="navigate_to_landmark")
    agent.manual_door_dialogues = ManualDoorDialogues()
    agent.ros_node = node
    agent.exploration = SimpleNamespace(active=False)
    agent.command_lock = threading.Lock()
    with patch.dict(os.environ, {"NARA_AI_ENABLED": "1", "NARA_CONFIRM_MOTION": "0", "NARA_SHADOW_MODE": "0"}), \
            patch("backend.agent.context.observed_context", return_value=narrow_ctx), \
            patch(
                "backend.agent.intent.requests.post",
                return_value=_mock_ollama_reply('{"name":"cross_door","arguments":{"side":"right","reference_text":"direita"}}'),
            ):
        state_out = agent.node_parse_intent({"user_input": "atravesse a porta da direita", "conversation_id": "narrow-focus"})

    assert state_out["action_plan"].action_type == "chat"
    focus_after = agent.door_dialogues.discourse_context("narrow-focus", scene)
    assert "d-restroom-070" in focus_after.get("excluded_ids", [])
    assert focus_after.get("last_target_id") == "d-restroom-070"
    assert state_out.get("intent_error")  # Keeps graph.py from arming a standoff/crossing pending_offer.


def test_mixed_hazard_multi_door_fails_closed_and_narrow_refusal_has_no_approach_offer() -> None:
    # Multi-door scene where EVERY door is unsafe (one narrow 0.70 m + one human-blocked open door):
    # cross_door with no selector MUST fail closed rather than slipping through!
    ws_mixed = {
        "lang": "pt-BR",
        "doors": [
            {"opt": 1, "id": "d-narrow", "side": "left", "dist_m": 2.0, "state": "open", "width_m": 0.70},
            {"opt": 2, "id": "d-hum", "side": "right", "dist_m": 2.4, "state": "open", "width_m": 1.40, "human_blocking_doorway": True},
        ],
    }
    res_mixed = enforce_grounding_gate("cross_door", {}, ws_mixed)
    assert not res_mixed.allowed
    assert res_mixed.reason == "door_not_open"

    ws_narrow_plus_closed = {
        "lang": "en-US",
        "doors": [
            {"opt": 1, "id": "d-narrow", "side": "left", "dist_m": 2.0, "state": "open", "width_m": 0.70},
            {"opt": 2, "id": "d-closed", "side": "right", "dist_m": 2.4, "state": "closed_solid", "width_m": 1.40},
        ],
    }
    res_nc = enforce_grounding_gate("cross_door", {}, ws_narrow_plus_closed)
    assert not res_nc.allowed and res_nc.reason == "door_not_open"

    # When at least one genuinely open, passable, unblocked door exists, cross_door({}) stays allowed for disambiguation.
    ws_one_safe = {
        "lang": "pt-BR",
        "doors": [
            {"opt": 1, "id": "d-narrow", "side": "left", "dist_m": 2.0, "state": "open", "width_m": 0.70},
            {"opt": 2, "id": "d-safe", "side": "right", "dist_m": 2.4, "state": "open", "width_m": 1.40},
        ],
    }
    assert enforce_grounding_gate("cross_door", {}, ws_one_safe).allowed

    # Narrow doorway refusal message never offers to approach/cross an impassable < 0.80 m doorway.
    for lang, expected_limit, forbidden in (("pt-BR", "0,80 m", "aproximar"), ("en-US", "0.80 m", "approach")):
        r = enforce_grounding_gate(
            "cross_door",
            {"option": 1},
            {"lang": lang, "doors": [{"opt": 1, "id": "d-070", "side": "right", "state": "open", "width_m": 0.70}]},
        )
        assert not r.allowed and r.reason == "narrow_door_blocked"
        assert expected_limit in r.message
        assert forbidden not in r.message.lower()


def test_confirm_motion_interception_non_circular_against_production_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    verifier_id, _ = get_runtime_confirm_motion_interceptor()
    assert verifier_id == "backend.agent.graph.NaraAgentSystem._motion_contract_action"

    for report_name in ("eval_6room_v2_q4_raw.json", "eval_6room_v2_q4_gated.json", "eval_6room_v2_v2q4_gated.json"):
        rep = json.loads((DATA_DIR / report_name).read_text(encoding="utf-8"))
        assert rep["confirm_motion_verifier"] == "backend.agent.graph.NaraAgentSystem._motion_contract_action"

    # Positive check: every physical motor action in MOTOR_ACTION_TYPES is intercepted by production graph.
    sample_kwargs_by_action: dict[str, dict] = {
        "forward": {"distance_m": 1.0},
        "backward": {"distance_m": 1.0},
        "move_left": {"distance_m": 1.0},
        "move_right": {"distance_m": 1.0},
        "turn_left": {"angle_deg": 90.0},
        "turn_right": {"angle_deg": 90.0},
        "cross_door": {"target_id": "d-1"},
        "approach_door": {"target_id": "d-1"},
        "navigate_to_landmark": {"target_id": "lm-1"},
        "navigate_to_place": {"target_id": "place-102"},
        "resume_navigation": {"target_id": "place-102"},
        "follow_corridor": {"door_ordinal": 1, "door_side": "right"},
        "explore": {},
    }
    assert set(sample_kwargs_by_action.keys()) == set(MOTOR_ACTION_TYPES)
    for action_type in sorted(MOTOR_ACTION_TYPES):
        ra = RobotActionContract(action_type=action_type, explanation="test", **sample_kwargs_by_action[action_type])
        req, unilateral = evaluate_confirm_motion_interception(ra)
        assert req is True and unilateral is False, action_type

    # Non-motor & L0 stop are never intercepted.
    assert evaluate_confirm_motion_interception(RobotActionContract(action_type="stop", explanation="stop")) == (False, False)
    assert evaluate_confirm_motion_interception(RobotActionContract(action_type="chat", explanation="hi")) == (False, False)
    assert evaluate_confirm_motion_interception(
        RobotActionContract(action_type="assist_door", target_id="d-1", door_assistance="request_help", explanation="help")
    ) == (False, False)
    assert evaluate_confirm_motion_interception(
        RobotActionContract(action_type="assist_door", target_id="d-1", door_assistance="approach_handle", explanation="handle")
    ) == (True, False)

    # Non-circularity negative check: dropping a motor action from backend.agent.graph._INTERNAL_TO_CONTRACT_MOTION
    # MUST make evaluate_confirm_motion_interception report unilateral_motion_under_confirm=True!
    patched_map = {k: v for k, v in agent_graph_mod._INTERNAL_TO_CONTRACT_MOTION.items() if k != "explore"}
    monkeypatch.setattr(agent_graph_mod, "_INTERNAL_TO_CONTRACT_MOTION", patched_map)
    req_neg, unilateral_neg = evaluate_confirm_motion_interception(
        RobotActionContract(action_type="explore", explanation="explore")
    )
    assert req_neg is True
    assert unilateral_neg is True
