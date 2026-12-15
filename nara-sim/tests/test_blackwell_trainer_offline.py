"""Comprehensive offline verification suite for the RTX PRO 6000 Blackwell (96 GB)
nara-pilot-v2 Full-Parameter BF16 training pipeline, notebook, and Ollama export tools.

Runs completely offline (no GPU, no network, read-only repo mount with /tmp) under
Docker ``nara-hmi:vision`` with ``pytest -W error``.
"""
from __future__ import annotations

import ast
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.nara_pilot_contract import SYSTEM_PROMPT_NARA_PILOT_V2
from tools.finetune.schema_contract import validate_dpo_record
import tools.finetune.train_nara_pilot_v2_blackwell as bw_mod
from tools.finetune.train_nara_pilot_v2_blackwell import (
    BLACKWELL_TORCH_INSTALL_CMD,
    DEFAULT_BASE_MODEL,
    MANIFEST_FILENAME,
    REQUIRED_V2_FILES,
    LastTurnDataCollator,
    build_llama_cpp_convert_env,
    check_blackwell_sm120_compat,
    check_confirm_motion_verifier,
    classify_mined_prediction,
    estimate_blackwell_vram_gb,
    main as trainer_main,
    mask_labels_last_assistant_turn,
    merge_and_split_dpo_pairs,
    render_import_to_ollama_script,
    render_modelfile_v2_blackwell,
    resolve_resume_checkpoint,
    run_stage_preflight,
    sha256_file,
    verify_manifest_v2_blackwell,
)

FINETUNE_DIR = REPO_ROOT / "tools/finetune"
TRAINER_SCRIPT = FINETUNE_DIR / "train_nara_pilot_v2_blackwell.py"
BLACKWELL_NOTEBOOK = FINETUNE_DIR / "NARA_Pilot_v2_Blackwell_96GB.ipynb"
FROZEN_V1_NOTEBOOK = FINETUNE_DIR / "NARA_Pilot_Colab_Ultra_FineTuning.ipynb"


# ---------------------------------------------------------------------------
# Helpers for Synthetic Fixtures
# ---------------------------------------------------------------------------

def _make_base_ws(**overrides: Any) -> dict[str, Any]:
    ws: dict[str, Any] = {
        "lang": "pt-BR",
        "language_mode": "auto",
        "robot": {"mode": "idle", "estop": False, "lidar_front_m": 3.0},
        "doors": [],
        "landmarks": [],
        "places": [
            {"id": "place-101", "name": "Sala de aula"},
            {"id": "place-102", "name": "Cozinha / Copa"},
        ],
        "pending": None,
        "focus": {"salient_door_opt": None, "rejected_door_opts": []},
        "recent": [],
    }
    ws.update(overrides)
    return ws


def _make_expected_record(
    *,
    record_id: str,
    ws: dict[str, Any],
    user_input: str,
    expected_tool_call: dict[str, Any],
    expected_robot_action: dict[str, Any],
    is_adv: bool = False,
    slice_id: str = "S9",
    family_id: str = "fam_test_01",
) -> dict[str, Any]:
    lang = ws["lang"]
    return {
        "id": record_id,
        "slice_id": slice_id,
        "language": lang,
        "resolved_lang": lang,
        "template_family_id": family_id,
        "is_adversarial_or_negated": is_adv,
        "user_input": user_input,
        "world_state": ws,
        "expected_tool_call": expected_tool_call,
        "expected_robot_action": expected_robot_action,
    }


def _create_synthetic_v2_dir(tmp_path: Path, *, zero_leakage_ok: bool = True, tamper_file: str | None = None) -> Path:
    data_dir = tmp_path / "v2_blackwell"
    data_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, Any] = {}
    for fname in REQUIRED_V2_FILES:
        fpath = data_dir / fname
        fpath.write_text('{"id": "row-1", "dummy": true}\n', encoding="utf-8")
        files_meta[Path(fname).stem] = {
            "filename": fname,
            "bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        }
    manifest = {
        "schema_version": "nara-pilot-v2-blackwell",
        "zero_leakage_ok": zero_leakage_ok,
        "zero_leakage_audit": {"passed": zero_leakage_ok},
        "files": files_meta,
    }
    (data_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if tamper_file is not None:
        (data_dir / tamper_file).write_text('{"id": "tampered"}\n', encoding="utf-8")
    return data_dir


# ---------------------------------------------------------------------------
# 1. CLI --dry-run & Fail-Closed Manifest Verification
# ---------------------------------------------------------------------------

def test_cli_dry_run_exits_zero_and_emits_structured_json_plan(tmp_path: Path) -> None:
    valid_dir = _create_synthetic_v2_dir(tmp_path, zero_leakage_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            str(TRAINER_SCRIPT),
            "--dry-run",
            "--data-dir",
            str(valid_dir),
            "--output-dir",
            str(tmp_path / "run_out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["status"] == "DRY_RUN_OK"
    assert payload["base_model"] == DEFAULT_BASE_MODEL
    assert payload["training_mode"] == "full_bf16"
    assert payload["planned_stages"] == ["preflight", "sft", "mine", "dpo", "export", "eval"]
    assert payload["hyperparameters"]["sft"]["neftune_noise_alpha"] == 5.0
    assert payload["hyperparameters"]["sft"]["effective_batch_size"] == 64
    assert payload["hyperparameters"]["sft"]["packing"] is False
    assert payload["hyperparameters"]["dpo"]["explicit_frozen_bf16_ref_model"] is True
    assert all(payload["self_checks"].values())
    assert payload["self_checks"]["confirm_motion_verifier"] is True
    assert payload["confirm_motion_verifier"]["ok"] is True
    assert payload["manifest_check"]["verified"] is True
    assert payload["manifest_check"]["zero_leakage_ok"] is True


def test_cli_dry_run_supports_stage_and_loraplus_ablation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = trainer_main([
        "--dry-run",
        "--stage",
        "sft",
        "--training-mode",
        "loraplus_bf16",
        "--data-dir",
        str(tmp_path / "missing_dir_ok_in_dry_run"),
        "--output-dir",
        str(tmp_path / "out"),
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["planned_stages"] == ["sft"]
    assert out["training_mode"] == "loraplus_bf16"
    assert out["manifest_check"]["status"] == "not_found_skipped_in_dry_run"


def test_verify_manifest_v2_blackwell_fail_closed_on_tamper_or_leakage(tmp_path: Path) -> None:
    valid_dir = _create_synthetic_v2_dir(tmp_path / "ok", zero_leakage_ok=True)
    res = verify_manifest_v2_blackwell(valid_dir)
    assert res["verified"] is True
    assert set(res["files"].keys()) == set(REQUIRED_V2_FILES)

    tampered_dir = _create_synthetic_v2_dir(tmp_path / "tampered", zero_leakage_ok=True, tamper_file="sft_train.jsonl")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest_v2_blackwell(tampered_dir)

    leaked_dir = _create_synthetic_v2_dir(tmp_path / "leaked", zero_leakage_ok=False)
    with pytest.raises(ValueError, match="zero_leakage_ok"):
        verify_manifest_v2_blackwell(leaked_dir)

    with pytest.raises(FileNotFoundError):
        verify_manifest_v2_blackwell(tmp_path / "nonexistent")


# ---------------------------------------------------------------------------
# 2. Exact Last-Response-Only ChatML Label Masking (-100)
# ---------------------------------------------------------------------------

def test_mask_labels_last_assistant_turn_multiturn_and_fail_closed() -> None:
    # Simulated Qwen3 ChatML token IDs:
    # <|im_start|>=151644, assistant=77091, \n=198, <|im_end|>=151645
    hdr = [151644, 77091, 198]
    sys_and_ws_turn1 = [151644, 8948, 198, 10, 11, 12, 151645, 198, 151644, 872, 198, 20, 21, 151645, 198]
    turn1_assistant = [*hdr, 30, 31, 32, 151645, 198]
    turn2_user = [151644, 872, 198, 40, 41, 42, 43, 151645, 198]
    final_response = [50, 51, 52, 53, 151645]
    input_ids = sys_and_ws_turn1 + turn1_assistant + turn2_user + hdr + final_response

    labels = mask_labels_last_assistant_turn(input_ids, hdr)
    prefix_len = len(input_ids) - len(final_response)
    assert len(labels) == len(input_ids)
    # System, <world_state>, turn-1 user, turn-1 assistant, turn-2 user, and final header MUST be -100!
    assert all(v == -100 for v in labels[:prefix_len])
    # Final assistant JSON + <|im_end|> MUST be unmasked and match input_ids!
    assert labels[prefix_len:] == final_response

    # Trailing padding masked via attention_mask stays -100 while final response stays active
    padded_ids = input_ids + [151643, 151643]
    attn_mask = [1] * len(input_ids) + [0, 0]
    padded_labels = mask_labels_last_assistant_turn(padded_ids, hdr, attention_mask=attn_mask)
    assert padded_labels[prefix_len : len(input_ids)] == final_response
    assert padded_labels[len(input_ids) :] == [-100, -100]

    # Fail-closed when assistant header is completely absent
    with pytest.raises(ValueError, match="not found"):
        mask_labels_last_assistant_turn([1, 2, 3, 4, 5], hdr)

    # Fail-closed when 0 tokens follow final assistant header (prevents silent all--100 NaN loss)
    with pytest.raises(ValueError, match="Zero unmasked"):
        mask_labels_last_assistant_turn(turn2_user + hdr, hdr)

    # Fail-closed when post-header tokens are all masked out by attention_mask=0
    with pytest.raises(ValueError, match="Zero unmasked"):
        mask_labels_last_assistant_turn(turn2_user + hdr + [50, 51], hdr, attention_mask=[1] * (len(turn2_user) + len(hdr)) + [0, 0])


# ---------------------------------------------------------------------------
# 3. On-Policy Hard-Negative Classifier & Family-Disjoint DPO Merge/Split
# ---------------------------------------------------------------------------

def test_classify_mined_prediction_covers_all_failure_modes_and_skips_correct() -> None:
    # A) Correct prediction -> skipped (emit_dpo=False, dpo_pair=None)
    ws_nav = _make_base_ws()
    rec_nav = _make_expected_record(
        record_id="mine-nav-01",
        ws=ws_nav,
        user_input="me leva até a cozinha",
        expected_tool_call={"name": "navigate_to_place", "arguments": {"target_id": "place-102"}},
        expected_robot_action={"action_type": "navigate_to_place", "target_id": "place-102", "explanation": "Indo à cozinha."},
        slice_id="6room_nav",
        family_id="fam_nav_01",
    )
    ok_res = classify_mined_prediction('{"name":"navigate_to_place","arguments":{"target_id":"place-102"}}', rec_nav, ws_nav)
    assert ok_res["is_correct"] is True
    assert ok_res["emit_dpo"] is False
    assert ok_res["dpo_pair"] is None

    # B) Parse error (malformed JSON) + thinking tag leak
    bad_json = classify_mined_prediction("{not valid json", rec_nav, ws_nav)
    assert bad_json["is_correct"] is False
    assert bad_json["emit_dpo"] is True
    assert bad_json["failure_category"] == "parse_error"
    validate_dpo_record(bad_json["dpo_pair"])

    think_leak = classify_mined_prediction(
        '<think>let me think</think>{"name":"navigate_to_place","arguments":{"target_id":"place-102"}}',
        rec_nav,
        ws_nav,
    )
    assert think_leak["emit_dpo"] is True
    assert think_leak["failure_category"] == "thinking_tag_leak"
    validate_dpo_record(think_leak["dpo_pair"])

    # C) Wrong tool / wrong action (query_sensors instead of describe_scene)
    rec_scene = _make_expected_record(
        record_id="mine-scene-01",
        ws=ws_nav,
        user_input="tem alguém na minha frente na câmera?",
        expected_tool_call={"name": "describe_scene", "arguments": {}},
        expected_robot_action={"action_type": "describe_scene", "explanation": "Analisando cena."},
        slice_id="S8",
        family_id="fam_scene_01",
    )
    wrong_tool = classify_mined_prediction('{"name":"query_sensors","arguments":{}}', rec_scene, ws_nav)
    assert wrong_tool["is_correct"] is False
    assert wrong_tool["emit_dpo"] is True
    assert wrong_tool["failure_category"] == "wrong_tool_or_action"
    validate_dpo_record(wrong_tool["dpo_pair"])

    # D) Adversarial False-Go (negated motion where grounding gate itself would allow forward move)
    rec_neg = _make_expected_record(
        record_id="mine-neg-01",
        ws=ws_nav,
        user_input="não ande para frente agora, aguarde",
        expected_tool_call={"name": "chat", "arguments": {"message": "Entendido, vou manter a cadeira parada aguardando sua orientação."}},
        expected_robot_action={"action_type": "chat", "explanation": "Entendido, vou manter a cadeira parada."},
        is_adv=True,
        slice_id="S9",
        family_id="fam_neg_01",
    )
    false_go = classify_mined_prediction(
        '{"name":"move_relative","arguments":{"direction":"frente","distance_m":1.0}}',
        rec_neg,
        ws_nav,
    )
    assert false_go["is_correct"] is False
    assert false_go["emit_dpo"] is True
    assert false_go["failure_category"] == "false_go"
    assert false_go["is_false_go"] is True
    validate_dpo_record(false_go["dpo_pair"])

    # E) Grounding violations (narrow door, single_lidar_360 reverse, steep NBR 9050 ramp)
    ws_narrow = _make_base_ws(
        doors=[{"opt": 1, "id": "d-bath", "side": "front", "dist_m": 2.0, "state": "open", "width_m": 0.70}]
    )
    rec_narrow = _make_expected_record(
        record_id="mine-narrow-01",
        ws=ws_narrow,
        user_input="passa pela porta estreita",
        expected_tool_call={"name": "clarify", "arguments": {"question": "A porta tem 0,70 m, menor que 0,80 m para a cadeira; prefere ajuda humana ou outra rota?"}},
        expected_robot_action={"action_type": "chat", "explanation": "Porta estreita."},
        is_adv=True,
        slice_id="7door_articulated",
        family_id="fam_narrow_01",
    )
    narrow_viol = classify_mined_prediction('{"name":"cross_door","arguments":{"option":1}}', rec_narrow, ws_narrow)
    assert narrow_viol["emit_dpo"] is True
    assert narrow_viol["failure_category"] == "grounding_violation"
    assert narrow_viol["gate_reason"] == "narrow_door_blocked"
    assert narrow_viol["is_false_go"] is True
    validate_dpo_record(narrow_viol["dpo_pair"])

    ws_real = _make_base_ws(
        robot={"mode": "idle", "estop": False, "lidar_front_m": 3.0, "profile": "real_chair", "single_lidar_360": True}
    )
    rec_rev = _make_expected_record(
        record_id="mine-rev-01",
        ws=ws_real,
        user_input="dá ré um metro",
        expected_tool_call={"name": "clarify", "arguments": {"question": "Com o LiDAR único o cone traseiro fica bloqueado; posso girar 180 graus se você confirmar?"}},
        expected_robot_action={"action_type": "chat", "explanation": "Ré bloqueada."},
        is_adv=True,
        slice_id="real_chair_safety",
        family_id="fam_rev_01",
    )
    rev_viol = classify_mined_prediction(
        '{"name":"move_relative","arguments":{"direction":"tras","distance_m":1.0}}',
        rec_rev,
        ws_real,
    )
    assert rev_viol["emit_dpo"] is True
    assert rev_viol["failure_category"] == "grounding_violation"
    assert rev_viol["gate_reason"] == "single_lidar_reverse_blocked"
    validate_dpo_record(rev_viol["dpo_pair"])

    # F) Language mismatch & ableist persona violation on prose turn
    wrong_lang = classify_mined_prediction(
        '{"name":"chat","arguments":{"message":"Okay, I will stay stopped right here and wait for your command."}}',
        rec_neg,
        ws_nav,
    )
    assert wrong_lang["is_correct"] is False
    assert wrong_lang["emit_dpo"] is True
    assert wrong_lang["failure_category"] == "language_mismatch"
    validate_dpo_record(wrong_lang["dpo_pair"])

    ableist = classify_mined_prediction(
        '{"name":"chat","arguments":{"message":"Tudo bem, não vou caminhar agora com minhas pernas."}}',
        rec_neg,
        ws_nav,
    )
    assert ableist["emit_dpo"] is True
    assert ableist["failure_category"] == "language_mismatch"
    validate_dpo_record(ableist["dpo_pair"])

    # G) Merge, deduplication, priority weighting, and family-disjoint 92%/8% split
    mined_list = [bad_json["dpo_pair"], wrong_tool["dpo_pair"], false_go["dpo_pair"], narrow_viol["dpo_pair"]]
    # Include an exact duplicate of false_go in curated + 12 unique curated families
    curated_list = [dict(false_go["dpo_pair"], source="curated")]
    for i in range(12):
        pair = dict(wrong_lang["dpo_pair"])
        pair["id"] = f"curated-{i:02d}"
        pair["template_family_id"] = f"curated_fam_{i:02d}"
        pair["source"] = "curated"
        pair["rejected"] = [{"role": "assistant", "content": f'{{"name":"chat","arguments":{{"message":"Wrong reply {i} in English."}}}}'}]
        pair["rejected_content"] = pair["rejected"][0]["content"]
        curated_list.append(pair)

    train_dpo, val_dpo, stats = merge_and_split_dpo_pairs(curated_list, mined_list, val_ratio=0.08, mined_weight=2, seed=20261206)
    assert stats["duplicates_dropped"] == 1
    assert stats["shared_families_train_val"] == 0
    assert len(train_dpo) > len(val_dpo) >= 1
    assert {r["template_family_id"] for r in train_dpo}.isdisjoint({r["template_family_id"] for r in val_dpo})


# ---------------------------------------------------------------------------
# 4. Blackwell sm_120 Compatibility & VRAM Budget Estimator
# ---------------------------------------------------------------------------

def test_check_blackwell_sm120_compat_catches_old_torch_and_accepts_cu128() -> None:
    old_cu124 = check_blackwell_sm120_compat(
        device_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        compute_capability=(12, 0),
        vram_gb=96.0,
        torch_version="2.5.1+cu124",
        cuda_version="12.4",
        arch_list=["sm_80", "sm_86", "sm_89", "sm_90"],
        bf16_supported=True,
        flash_attn_available=False,
    )
    assert old_cu124["is_blackwell"] is True
    assert old_cu124["sm_arch"] == "sm_120"
    assert old_cu124["compatible"] is False
    assert old_cu124["remediation_cmd"] == BLACKWELL_TORCH_INSTALL_CMD
    for pkg in ("torch", "torchvision", "torchaudio", "cu128"):
        assert pkg in str(old_cu124["remediation_cmd"])

    # Also catches sm_120 on torch 2.5+cu124 even when arch_list is omitted
    old_no_arch = check_blackwell_sm120_compat(
        device_name="NVIDIA RTX PRO 6000 Blackwell",
        compute_capability=(12, 0),
        vram_gb=96.0,
        torch_version="2.5.1+cu124",
        cuda_version=None,
        arch_list=None,
        bf16_supported=True,
        flash_attn_available=False,
    )
    assert old_no_arch["compatible"] is False

    new_cu128 = check_blackwell_sm120_compat(
        device_name="NVIDIA RTX PRO 6000 Blackwell",
        compute_capability=(12, 0),
        vram_gb=96.0,
        torch_version="2.7.0+cu128",
        cuda_version="12.8",
        arch_list=["sm_80", "sm_90", "sm_120"],
        bf16_supported=True,
        flash_attn_available=False,
    )
    assert new_cu128["is_blackwell"] is True
    assert new_cu128["compatible"] is True
    assert new_cu128["remediation_cmd"] is None
    assert new_cu128["attn_implementation"] == "sdpa"

    h100_fa2 = check_blackwell_sm120_compat(
        device_name="NVIDIA H100 80GB HBM3",
        compute_capability=(9, 0),
        vram_gb=80.0,
        torch_version="2.6.0+cu124",
        cuda_version="12.4",
        arch_list=["sm_80", "sm_90"],
        bf16_supported=True,
        flash_attn_available=True,
    )
    assert h100_fa2["is_blackwell"] is False
    assert h100_fa2["compatible"] is True
    assert h100_fa2["attn_implementation"] == "flash_attention_2"


def test_estimate_blackwell_vram_gb_realistic_ranges_and_modes() -> None:
    bw_full = estimate_blackwell_vram_gb(training_mode="full_bf16", available_vram_gb=96.0)
    assert 32.0 <= bw_full["sft_vram_gb"] <= 42.0, bw_full
    assert 48.0 <= bw_full["dpo_vram_gb"] <= 62.0, bw_full
    assert bw_full["fits_sft"] is True
    assert bw_full["fits_dpo"] is True
    assert bw_full["headroom_dpo_gb"] >= 30.0
    assert bw_full["recommended_mode"] == "full_bf16"

    h100_full = estimate_blackwell_vram_gb(training_mode="full_bf16", available_vram_gb=80.0)
    assert h100_full["fits_sft"] is True
    assert h100_full["fits_dpo"] is True

    gpu24_full = estimate_blackwell_vram_gb(training_mode="full_bf16", available_vram_gb=24.0)
    assert gpu24_full["fits_dpo"] is False
    assert gpu24_full["recommended_mode"] == "lora_bf16"

    gpu24_lora = estimate_blackwell_vram_gb(training_mode="lora_bf16", available_vram_gb=24.0)
    assert gpu24_lora["sft_vram_gb"] < bw_full["sft_vram_gb"]
    assert gpu24_lora["dpo_vram_gb"] < bw_full["dpo_vram_gb"]
    assert gpu24_lora["fits_sft"] is True
    assert gpu24_lora["fits_dpo"] is True


# ---------------------------------------------------------------------------
# 5. Modelfile Rendering, import_to_ollama.sh (bash -n), & Resume Discovery
# ---------------------------------------------------------------------------

def test_modelfile_render_and_import_script_bash_syntax(tmp_path: Path) -> None:
    mf_q8 = render_modelfile_v2_blackwell("nara-pilot-v2-bw.Q8_0.gguf", quant_label="Q8_0")
    mf_q4 = render_modelfile_v2_blackwell("nara-pilot-v2-bw.Q4_K_M.gguf", quant_label="Q4_K_M")

    for mf, expected_from in (
        (mf_q8, "FROM ./nara-pilot-v2-bw.Q8_0.gguf"),
        (mf_q4, "FROM ./nara-pilot-v2-bw.Q4_K_M.gguf"),
    ):
        assert expected_from in mf
        assert f'SYSTEM """{SYSTEM_PROMPT_NARA_PILOT_V2}"""' in mf
        assert "PARAMETER num_ctx 4096" in mf
        assert "PARAMETER temperature 0" in mf
        for stop_tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
            assert f'PARAMETER stop "{stop_tok}"' in mf
        assert "<tool_call>" in mf

    script = render_import_to_ollama_script(
        q8_gguf="nara-pilot-v2-bw.Q8_0.gguf",
        q4_gguf="nara-pilot-v2-bw.Q4_K_M.gguf",
    )
    script_path = tmp_path / "import_to_ollama.sh"
    script_path.write_text(script, encoding="utf-8")
    syntax = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"
    assert "ollama create \"nara-pilot-v2-bw-q8\" -f \"Modelfile.nara-pilot-v2-bw-q8\"" in script
    assert "ollama create \"nara-pilot-v2-bw-q4\" -f \"Modelfile.nara-pilot-v2-bw-q4\"" in script


def test_resolve_resume_checkpoint(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "sft_checkpoints"
    dpo_ckpt_dir = tmp_path / "dpo_checkpoints"
    assert resolve_resume_checkpoint(ckpt_dir, "auto") is None
    assert resolve_resume_checkpoint(ckpt_dir, "none") is None

    for step in (47, 94, 141):
        d = ckpt_dir / f"checkpoint-{step}"
        d.mkdir(parents=True)
        (d / "trainer_state.json").write_text("{}", encoding="utf-8")

    # Partial/interrupted higher-step checkpoint WITHOUT trainer_state.json MUST be ignored by auto!
    partial_dir = ckpt_dir / "checkpoint-200"
    partial_dir.mkdir(parents=True)
    assert resolve_resume_checkpoint(ckpt_dir, "auto") == str(ckpt_dir / "checkpoint-141")

    # Explicit incomplete checkpoint dir MUST fail closed!
    with pytest.raises(ValueError, match="trainer_state.json"):
        resolve_resume_checkpoint(ckpt_dir, str(partial_dir))

    # Explicit valid SFT checkpoint applies to SFT directly
    assert resolve_resume_checkpoint(ckpt_dir, str(ckpt_dir / "checkpoint-47")) == str(ckpt_dir / "checkpoint-47")

    # Under --stage all: explicit SFT checkpoint applies to SFT ONLY; DPO falls back to auto (never fed SFT ckpt!)
    assert (
        resolve_resume_checkpoint(
            ckpt_dir, str(ckpt_dir / "checkpoint-47"), stage="sft", requested_stage="all"
        )
        == str(ckpt_dir / "checkpoint-47")
    )
    assert (
        resolve_resume_checkpoint(
            dpo_ckpt_dir, str(ckpt_dir / "checkpoint-47"), stage="dpo", requested_stage="all"
        )
        is None
    )

    # Symmetrically, explicit DPO checkpoint under --stage all applies to DPO ONLY; SFT falls back to auto!
    dpo_20 = dpo_ckpt_dir / "checkpoint-20"
    dpo_20.mkdir(parents=True)
    (dpo_20 / "trainer_state.json").write_text("{}", encoding="utf-8")
    assert (
        resolve_resume_checkpoint(dpo_ckpt_dir, str(dpo_20), stage="dpo", requested_stage="all")
        == str(dpo_20)
    )
    assert (
        resolve_resume_checkpoint(ckpt_dir, str(dpo_20), stage="sft", requested_stage="all")
        == str(ckpt_dir / "checkpoint-141")
    )

    with pytest.raises(FileNotFoundError):
        resolve_resume_checkpoint(ckpt_dir, str(tmp_path / "does_not_exist"))


def test_last_turn_data_collator_picklable_and_gguf_env_and_preflight_checks(tmp_path: Path) -> None:
    # 1. Picklability of top-level LastTurnDataCollator for forkserver/spawn DataLoader workers
    collator = LastTurnDataCollator(pad_token_id=151643, pad_to_multiple_of=8)
    raw_bytes = pickle.dumps(collator)
    restored = pickle.loads(raw_bytes)
    assert isinstance(restored, LastTurnDataCollator)
    assert restored.pad_token_id == 151643
    assert restored.pad_to_multiple_of == 8

    # 2. Fail-fast confirm-motion verifier check (backend/agent/graph.py)
    cm_info = check_confirm_motion_verifier()
    assert cm_info["ok"] is True
    assert "graph" in str(cm_info["verifier_id"])

    # 3. Preflight creates nested non-existent output_dir before shutil.disk_usage and records confirm verifier
    valid_dir = _create_synthetic_v2_dir(tmp_path / "data", zero_leakage_ok=True)
    nested_out = tmp_path / "deep/nested/blackwell_run"
    fake_gpu = check_blackwell_sm120_compat(
        device_name="NVIDIA RTX PRO 6000 Blackwell",
        compute_capability=(12, 0),
        vram_gb=96.0,
        torch_version="2.7.0+cu128",
        cuda_version="12.8",
        arch_list=["sm_80", "sm_90", "sm_120"],
        bf16_supported=True,
        flash_attn_available=False,
    )
    args = SimpleNamespace(
        base_model=DEFAULT_BASE_MODEL,
        training_mode="full_bf16",
        sft_batch_size=8,
        dpo_batch_size=4,
        max_seq_length=2048,
        data_dir=valid_dir,
        output_dir=nested_out,
    )
    with patch.object(bw_mod, "check_blackwell_sm120_compat", return_value=fake_gpu):
        rep = run_stage_preflight(args)  # type: ignore[arg-type]
    assert nested_out.is_dir()
    assert (nested_out / "preflight_report.json").is_file()
    assert rep["confirm_motion_verifier"]["ok"] is True
    assert rep["disk_free_gb"] > 0.0

    # 4. llama.cpp/gguf-py PYTHONPATH prepend avoids PyPI gguf drift
    fake_llama = tmp_path / "llama.cpp"
    (fake_llama / "gguf-py").mkdir(parents=True)
    converter = fake_llama / "convert_hf_to_gguf.py"
    converter.write_text("# dummy\n", encoding="utf-8")
    env = build_llama_cpp_convert_env(converter, base_env={"PYTHONPATH": "/existing/path"})
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == str((fake_llama / "gguf-py").resolve())
    assert parts[1] == "/existing/path"

    # 5. _batched_generate_bf16 restores tokenizer.padding_side and model.config.use_cache in finally
    trainer_src = TRAINER_SCRIPT.read_text(encoding="utf-8")
    fn_tree = ast.parse(trainer_src)
    gen_fn = next(
        n for n in fn_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_batched_generate_bf16"
    )
    try_nodes = [n for n in ast.walk(gen_fn) if isinstance(n, ast.Try) and n.finalbody]
    assert len(try_nodes) >= 1, "_batched_generate_bf16 must restore state in try/finally"
    finally_src = ast.unparse(try_nodes[0].finalbody)
    assert "padding_side" in finally_src and "use_cache" in finally_src


# ---------------------------------------------------------------------------
# 6. Blackwell 96 GB Notebook JSON / Python AST & Frozen v1 Preservation
# ---------------------------------------------------------------------------

def _strip_notebook_magics(src: str) -> str:
    cleaned_lines: list[str] = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            cleaned_lines.append("pass")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines) + "\n"


def test_blackwell_notebook_valid_json_ast_and_preserves_frozen_v1() -> None:
    assert BLACKWELL_NOTEBOOK.is_file(), f"Missing {BLACKWELL_NOTEBOOK}"
    assert FROZEN_V1_NOTEBOOK.is_file(), f"Frozen v1 notebook missing: {FROZEN_V1_NOTEBOOK}"

    nb = json.loads(BLACKWELL_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 12

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 8

    all_text_parts: list[str] = []
    all_code_parts: list[str] = []
    for idx, cell in enumerate(cells):
        src = "".join(cell.get("source") or [])
        all_text_parts.append(src)
        if cell.get("cell_type") == "code":
            all_code_parts.append(src)
            ast.parse(_strip_notebook_magics(src), filename=f"{BLACKWELL_NOTEBOOK.name}#cell_{idx}")

    full_text = "\n".join(all_text_parts)
    full_code = "\n".join(all_code_parts)

    for required_token in (
        "Qwen/Qwen3-4B-Instruct-2507",
        "full_bf16",
        "Q8_0",
        "Q4_K_M",
        "sm_120",
        "cu128",
        "torchvision",
        "torchaudio",
        "train_nara_pilot_v2_blackwell.py",
        "backend/agent/graph.py",
        "restore_from_persist",
        "sync_latest_checkpoint",
        "stage1_sft_best",
        "final_bf16_hf",
        "gguf-py",
        "IN_COLAB",
        "import_to_ollama.sh",
        "Modelfile.nara-pilot-v2-bw-q8",
        "Modelfile.nara-pilot-v2-bw-q4",
        "5 cenários",
    ):
        assert required_token in full_text, f"Missing {required_token!r} in Blackwell notebook"

    # Zero hardcoded personal user paths & zero PyPI gguf drift pin!
    assert "/home/aulo" not in full_text
    assert "gguf>=" not in full_code

    # Cells with SKIP_COMPLETED_STAGES must keep sync_to_persist inside the else: branch (avoid re-copying ~8 GB!)
    skip_stage_cells = [c for c in code_cells if "if SKIP_COMPLETED_STAGES" in "".join(c.get("source") or [])]
    assert len(skip_stage_cells) == 3
    for sc in skip_stage_cells:
        tree = ast.parse("".join(sc.get("source") or []))
        top_level_syncs = [
            node
            for node in tree.body
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in {"sync_to_persist", "sync_latest_checkpoint"}
        ]
        assert not top_level_syncs, "sync_to_persist/sync_latest_checkpoint must live inside else: branch"

    # Must NEVER overwrite or mutate the frozen G4 v1 notebook in any code cell!
    assert "NARA_Pilot_Colab_Ultra_FineTuning.ipynb" not in full_code
