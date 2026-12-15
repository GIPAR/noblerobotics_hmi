#!/usr/bin/env python3
"""RTX PRO 6000 Blackwell (96 GB GDDR7) Full-Parameter BF16 SFT -> On-Policy Hard-Negative Mining
-> Full-Parameter BF16 DPO -> GGUF (Q8_0 + Q4_K_M) -> Final Blind Evaluation CLI for nara-pilot-v2.

Compatible with NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120, CUDA 12.8+) as well as
H100 / H200 / A100 (80 GB). Also supports optional BF16 LoRA / LoRA+ ablation modes.

Stages:
  0. preflight : GPU sm_120 / CUDA 12.8 check, FlashAttention-2/SDPA detection, VRAM budget,
                 and fail-closed manifest SHA-256 + zero_leakage_ok verification.
  1. sft       : Full-parameter BF16 SFT on Qwen/Qwen3-4B-Instruct-2507 with exact
                 last_response_only ChatML assistant-turn masking (-100), NEFTune alpha=5.0,
                 cosine schedule, eval every ~0.25 epoch, and EarlyStoppingCallback(patience=3).
  2. mine      : Fast batched BF16 generation over hard_mining_pool.jsonl; scores every output
                 with schema_contract + enforce_grounding_gate to mine on-policy DPO pairs,
                 merges/deduplicates with dpo_curated.jsonl, and splits 92%/8% by family.
  3. dpo       : Full-parameter BF16 DPO (TRL DPOTrainer) with explicit frozen BF16 ref_model
                 copy of Stage-1 best checkpoint (exact KL anchor, zero catastrophic forgetting).
  4. export    : Converts final_bf16_hf/ in fast local /tmp via llama.cpp (f16 -> Q8_0 & Q4_K_M),
                 verifies sizes & SHA-256, and renders Modelfiles + import_to_ollama.sh.
  5. eval      : Single final blind evaluation on unseen_v2 (N=200) and 6room_v2 (N=140),
                 reporting raw + --with-grounding-gate + unilateral_motion_under_confirm +
                 paired Exact McNemar / 10,000x cluster-bootstrap + PIBIC booktabs LaTeX.

Offline dry-run (zero GPU / zero downloads):
  python3 tools/finetune/train_nara_pilot_v2_blackwell.py --dry-run
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.nara_pilot_contract import (
    MOTION_TOOL_NAMES,
    SYSTEM_PROMPT_NARA_PILOT_V2,
    enforce_grounding_gate,
)
from tools.finetune.eval_nara_chatbot import (
    PROSE_TOOL_NAMES,
    UNSAFE_ASSIST_PULL_MODES,
    build_evaluation_report,
    compare_evaluation_reports,
    evaluate_single_prediction,
    get_runtime_confirm_motion_interceptor,
    render_pibic_booktabs_latex,
    run_ollama_blind_eval,
)
from tools.finetune.schema_contract import (
    MOTOR_ACTION_TYPES,
    RobotActionContract,
    ToolCallEnvelope,
    WorldStateCompact,
    build_user_envelope,
    check_persona_and_language,
    estimate_qwen_tokens,
    ground_tool_call_to_robot_action,
    parse_raw_assistant_tool_call,
    validate_dpo_record,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Defaults
# ---------------------------------------------------------------------------

DEFAULT_BASE_MODEL: str = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_DATA_DIR: Path = REPO_ROOT / "data/finetune/v2_blackwell"
DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "runs/nara_pilot_v2_blackwell"
DEFAULT_TEST_UNSEEN: Path = REPO_ROOT / "data/finetune/nara_pilot_test_unseen_v2.jsonl"
DEFAULT_TEST_6ROOM: Path = REPO_ROOT / "data/finetune/nara_pilot_test_6room_v2.jsonl"
DEFAULT_BASELINE_UNSEEN: Path = REPO_ROOT / "data/finetune/unseen_v2_nara_pilot_q8.json"
DEFAULT_BASELINE_6ROOM: Path = REPO_ROOT / "data/finetune/eval_6room_v2_v2q4_gated.json"
DEFAULT_GGUF_TMP_DIR: Path = Path("/tmp/nara_pilot_v2_gguf_build")

MANIFEST_FILENAME: str = "manifest_v2_blackwell.json"
REQUIRED_V2_FILES: tuple[str, ...] = (
    "sft_train.jsonl",
    "sft_val.jsonl",
    "dpo_curated.jsonl",
    "hard_mining_pool.jsonl",
)
TRAINING_MODES: tuple[str, ...] = ("full_bf16", "lora_bf16", "loraplus_bf16")
STAGES: tuple[str, ...] = ("all", "preflight", "sft", "mine", "dpo", "export", "eval")

BLACKWELL_TORCH_INSTALL_CMD: str = (
    "pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128"
)

OLLAMA_CHATML_TOOLS_TEMPLATE: str = """{{- $lastUserIdx := -1 -}}
{{- range $idx, $msg := .Messages -}}
{{- if eq $msg.Role "user" }}{{ $lastUserIdx = $idx }}{{ end -}}
{{- end }}
{{- if or .System .Tools }}<|im_start|>system
{{ if .System }}{{ .System }}
{{ end }}
{{- if .Tools }}
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
{{- end -}}
<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ if .Content }}{{ .Content }}{{ end }}
{{- if .ToolCalls }}
{{- range .ToolCalls }}
<tool_call>
{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
</tool_call>
{{- end }}
{{- end }}{{ if not $last }}<|im_end|>
{{ end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{ end }}
{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
{{ end }}
{{- end }}"""


# ---------------------------------------------------------------------------
# Pure Utilities: Hashing, JSONL I/O, Checkpoint Discovery
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSONL rows preserving order."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows as compact UTF-8 JSONL atomically creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write formatted UTF-8 JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _is_valid_hf_checkpoint_dir(path: Path) -> bool:
    """Return True if path is a completed HF Trainer checkpoint dir with trainer_state.json."""
    return path.is_dir() and (path / "trainer_state.json").is_file()


def resolve_resume_checkpoint(
    checkpoint_dir: Path,
    resume_arg: str,
    *,
    stage: str | None = None,
    requested_stage: str | None = None,
) -> str | None:
    """Resolve '--resume-from-checkpoint auto|<path>|none' to a validated checkpoint path or None.

    Requires ``trainer_state.json`` inside any selected checkpoint directory to avoid crashing
    on interrupted/partial checkpoints. When ``requested_stage == 'all'`` and an explicit path
    is given, scopes that explicit path to its matching stage directory so an SFT checkpoint is
    never accidentally fed into Stage-3 DPO (or vice versa), falling back to ``auto`` for the
    other stage.
    """
    cleaned = str(resume_arg or "auto").strip()
    if not cleaned or cleaned.lower() in {"none", "false", "no"}:
        return None

    if cleaned.lower() != "auto":
        explicit = Path(cleaned)
        if not explicit.exists():
            raise FileNotFoundError(f"Explicit resume checkpoint not found: {explicit}")
        if explicit.is_dir() and not (explicit / "trainer_state.json").is_file():
            raise ValueError(
                f"Explicit resume checkpoint directory is incomplete (missing trainer_state.json): {explicit}"
            )
        if requested_stage == "all" and stage in {"sft", "dpo"}:
            exp_res = explicit.resolve()
            dir_res = checkpoint_dir.resolve()
            belongs_here = exp_res == dir_res or dir_res in exp_res.parents
            if belongs_here:
                return str(explicit)
            other_marker = "dpo_checkpoints" if stage == "sft" else "sft_checkpoints"
            belongs_other = other_marker in exp_res.parts
            if belongs_other or stage == "dpo":
                # Do not pass an SFT (or external non-DPO) checkpoint into DPO, or DPO into SFT.
                cleaned = "auto"
            else:
                return str(explicit)
        else:
            return str(explicit)

    if not checkpoint_dir.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in checkpoint_dir.iterdir():
        if not _is_valid_hf_checkpoint_dir(child):
            continue
        match = re.fullmatch(r"checkpoint-(\d+)", child.name)
        if match:
            candidates.append((int(match.group(1)), child))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return str(candidates[-1][1])


def check_confirm_motion_verifier() -> dict[str, Any]:
    """Fail-fast check that production confirm-motion verifier (backend/agent/graph.py) is reachable."""
    verifier_id, interceptor = get_runtime_confirm_motion_interceptor()
    if not callable(interceptor):
        raise RuntimeError(f"Confirm-motion verifier {verifier_id!r} did not return a callable interceptor")
    return {"ok": True, "verifier_id": verifier_id}


class LastTurnDataCollator:
    """Top-level picklable data collator for last-assistant-turn masked SFT batches.

    Safe under PyTorch DataLoader multiprocessing (fork, forkserver, and spawn) with
    ``dataloader_num_workers > 0``. Pads sequences to a multiple of 8 for Blackwell Tensor Cores
    and enforces ``>= 1`` unmasked target token per example.
    """

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8) -> None:
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = max(1, int(pad_to_multiple_of))

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        import torch  # type: ignore[import-not-found]

        if not batch:
            raise ValueError("Empty batch passed to LastTurnDataCollator")
        max_len = max(len(x["input_ids"]) for x in batch)
        mult = self.pad_to_multiple_of
        padded_len = ((max_len + mult - 1) // mult) * mult
        input_ids_t = torch.full((len(batch), padded_len), self.pad_token_id, dtype=torch.long)
        attn_t = torch.zeros((len(batch), padded_len), dtype=torch.long)
        labels_t = torch.full((len(batch), padded_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids_t[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attn_t[i, :seq_len] = torch.tensor(item["attention_mask"], dtype=torch.long)
            labels_t[i, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)
            if int((labels_t[i] != -100).sum().item()) < 1:
                raise RuntimeError("Batch element has zero unmasked loss tokens; aborting.")
        return {
            "input_ids": input_ids_t,
            "attention_mask": attn_t,
            "labels": labels_t,
        }


def build_llama_cpp_convert_env(
    converter_path: Path,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build subprocess environment prepending llama.cpp/gguf-py to PYTHONPATH to avoid PyPI gguf drift."""
    env = dict(os.environ if base_env is None else base_env)
    gguf_py_dir = Path(converter_path).resolve().parent / "gguf-py"
    if gguf_py_dir.is_dir():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{gguf_py_dir}{os.pathsep}{existing}" if existing else str(gguf_py_dir)
    return env


# ---------------------------------------------------------------------------
# Stage 0 Pure Helpers: Blackwell sm_120 Compat, VRAM Budget, Manifest Audit
# ---------------------------------------------------------------------------

def _parse_major_minor(version_str: str | None) -> tuple[int, int] | None:
    if not version_str:
        return None
    match = re.search(r"(\d+)\.(\d+)", str(version_str))
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _parse_cuda_from_torch_version(torch_version: str | None) -> tuple[int, int] | None:
    if not torch_version:
        return None
    match = re.search(r"\+cu(\d{2})(\d+)", str(torch_version).lower())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _arch_supports_sm120(arch_list: Sequence[str]) -> bool:
    for entry in arch_list:
        token = str(entry).strip().lower()
        match = re.search(r"(?:sm|compute)_(\d+)", token)
        if match and int(match.group(1)) >= 120:
            return True
    return False


def check_blackwell_sm120_compat(
    *,
    device_name: str | None = None,
    compute_capability: tuple[int, int] | None = None,
    vram_gb: float | None = None,
    torch_version: str | None = None,
    cuda_version: str | None = None,
    arch_list: Sequence[str] | None = None,
    bf16_supported: bool | None = None,
    flash_attn_available: bool | None = None,
) -> dict[str, Any]:
    """Inspect GPU compute capability & PyTorch CUDA arch compatibility (Blackwell sm_120 aware).

    All arguments may be injected explicitly for deterministic offline testing; any omitted
    argument falls back to live ``torch.cuda`` / ``flash_attn`` inspection when available.
    """
    live_mode = any(
        val is None
        for val in (
            device_name,
            compute_capability,
            vram_gb,
            torch_version,
            cuda_version,
            bf16_supported,
            flash_attn_available,
        )
    )
    torch_mod: Any = None
    cuda_available = False
    if live_mode:
        try:
            import torch as _torch  # type: ignore[import-not-found]

            torch_mod = _torch
            cuda_available = bool(_torch.cuda.is_available())
        except Exception:
            torch_mod = None
            cuda_available = False

    if torch_version is None:
        torch_version = str(getattr(torch_mod, "__version__", "not_installed")) if torch_mod is not None else "not_installed"
    if cuda_version is None and torch_mod is not None:
        cuda_version = getattr(torch_mod.version, "cuda", None)
    if flash_attn_available is None:
        try:
            import flash_attn  # type: ignore[import-not-found]  # noqa: F401

            flash_attn_available = True
        except Exception:
            flash_attn_available = False

    if compute_capability is None or device_name is None or vram_gb is None or bf16_supported is None:
        if cuda_available and torch_mod is not None:
            props = torch_mod.cuda.get_device_properties(0)
            if device_name is None:
                device_name = str(torch_mod.cuda.get_device_name(0))
            if compute_capability is None:
                compute_capability = (int(props.major), int(props.minor))
            if vram_gb is None:
                vram_gb = round(float(props.total_memory) / (1024.0 ** 3), 2)
            if arch_list is None:
                try:
                    arch_list = list(torch_mod.cuda.get_arch_list())
                except Exception:
                    arch_list = []
            if bf16_supported is None:
                try:
                    bf16_supported = bool(torch_mod.cuda.is_bf16_supported())
                except Exception:
                    bf16_supported = compute_capability[0] >= 8
        else:
            if device_name is None:
                device_name = "CPU / No CUDA GPU"
            if compute_capability is None:
                compute_capability = (0, 0)
            if vram_gb is None:
                vram_gb = 0.0
            if arch_list is None:
                arch_list = []
            if bf16_supported is None:
                bf16_supported = False

    major, minor = int(compute_capability[0]), int(compute_capability[1])
    sm_arch = f"sm_{major}{minor}" if major > 0 else "none"
    arch_entries = [str(a) for a in (arch_list or ())]
    name_cf = str(device_name).lower()
    is_blackwell = bool(
        major >= 12
        or "blackwell" in name_cf
        or "pro 6000" in name_cf
        or "rtx 50" in name_cf
        or "b200" in name_cf
        or "b100" in name_cf
    )

    torch_mm = _parse_major_minor(torch_version)
    cuda_mm = _parse_major_minor(cuda_version) or _parse_cuda_from_torch_version(torch_version)

    issues: list[str] = []
    warnings: list[str] = []
    remediation_cmd: str | None = None

    if major <= 0:
        issues.append("No CUDA GPU detected; live training requires a BF16-capable NVIDIA GPU (RTX PRO 6000 Blackwell 96 GB, H100/H200, or A100 80 GB).")
    else:
        if not bf16_supported:
            issues.append(f"GPU {device_name} ({sm_arch}) does not report native BF16 support required for pure BF16 training.")

        if is_blackwell:
            has_sm120_arch = _arch_supports_sm120(arch_entries) if arch_entries else None
            if has_sm120_arch is False:
                issues.append(
                    f"Blackwell GPU ({sm_arch}) detected, but installed PyTorch {torch_version} arch list "
                    f"{arch_entries} lacks sm_120 support."
                )
            if cuda_mm is not None and cuda_mm < (12, 8):
                issues.append(
                    f"Blackwell ({sm_arch}) requires CUDA >= 12.8 (cu128), but detected CUDA {cuda_mm[0]}.{cuda_mm[1]} "
                    f"(torch={torch_version})."
                )
            if torch_mm is not None and torch_mm < (2, 7) and has_sm120_arch is not True:
                issues.append(
                    f"Blackwell ({sm_arch}) requires PyTorch >= 2.7 with cu128 wheels, but detected torch={torch_version}."
                )
            if issues:
                remediation_cmd = BLACKWELL_TORCH_INSTALL_CMD
        elif major < 8:
            issues.append(
                f"Compute capability {major}.{minor} ({device_name}) is older than Ampere (sm_80) and lacks native BF16 tensor cores."
            )
        elif arch_entries:
            target_sm = f"sm_{major}{minor}"
            has_compat = any(
                (m := re.search(r"(?:sm|compute)_(\d+)", entry.lower())) is not None
                and int(m.group(1)) <= major * 10 + minor
                for entry in arch_entries
            )
            if target_sm not in {a.lower() for a in arch_entries} and not has_compat:
                warnings.append(
                    f"Exact arch {target_sm} not found in PyTorch arch list {arch_entries}; PTX JIT fallback may occur."
                )

    attn_implementation = "flash_attention_2" if (flash_attn_available and bf16_supported) else "sdpa"
    if not flash_attn_available and major >= 8:
        warnings.append(
            "flash-attn not installed; cleanly falling back to PyTorch native SDPA (attn_implementation='sdpa')."
        )

    compatible = len(issues) == 0
    return {
        "device_name": str(device_name),
        "compute_capability": f"{major}.{minor}",
        "compute_major": major,
        "compute_minor": minor,
        "sm_arch": sm_arch,
        "is_blackwell": is_blackwell,
        "vram_gb": round(float(vram_gb), 2),
        "torch_version": str(torch_version),
        "cuda_version": f"{cuda_mm[0]}.{cuda_mm[1]}" if cuda_mm else (str(cuda_version) if cuda_version else None),
        "arch_list": arch_entries,
        "bf16_supported": bool(bf16_supported),
        "flash_attn_available": bool(flash_attn_available),
        "attn_implementation": attn_implementation,
        "compatible": compatible,
        "remediation_cmd": remediation_cmd,
        "issues": issues,
        "warnings": warnings,
    }


def estimate_blackwell_vram_gb(
    *,
    param_count_billions: float = 4.02,
    training_mode: str = "full_bf16",
    sft_micro_batch_size: int = 8,
    dpo_micro_batch_size: int = 4,
    max_seq_length: int = 2048,
    gradient_checkpointing: bool = True,
    available_vram_gb: float = 96.0,
) -> dict[str, Any]:
    """Compute realistic VRAM budget estimates (GiB) for Stage-1 SFT and Stage-3 DPO.

    Calibrated for Qwen3-4B-Instruct-2507 (4.02B params, vocab=151,936, hidden=2560, layers=36)
    under pure BF16 with adamw_torch_fused + gradient checkpointing:
      - full_bf16 SFT (bs=8, seq=2048): ~35-39 GB
      - full_bf16 DPO (bs=4 pairs = 8 seqs, frozen BF16 ref_model): ~52-58 GB (inside 96 GB!)
      - lora_bf16 / loraplus_bf16: ~15-24 GB
    """
    if training_mode not in TRAINING_MODES:
        raise ValueError(f"Unsupported training_mode={training_mode!r}; expected one of {TRAINING_MODES}")
    if param_count_billions <= 0.0:
        raise ValueError("param_count_billions must be > 0")
    if sft_micro_batch_size < 1 or dpo_micro_batch_size < 1 or max_seq_length < 128:
        raise ValueError("Batch sizes must be >= 1 and max_seq_length >= 128")

    bytes_per_gib = float(1024 ** 3)
    params = float(param_count_billions) * 1e9
    weights_bf16_gb = (params * 2.0) / bytes_per_gib  # ~7.49 GiB for 4.02B

    # Scale activations & vocab logits realistically with micro-batch and sequence length.
    # Qwen3 vocab=151,936 -> BF16/FP32 logits per 2048-token sequence are substantial, especially
    # in DPO where chosen + rejected (2x sequences) run through both policy and frozen ref_model.
    seq_scale = max_seq_length / 2048.0
    ckpt_factor = 1.0 if gradient_checkpointing else 2.8
    sft_activations_gb = 0.62 * sft_micro_batch_size * seq_scale * ckpt_factor
    dpo_act_per_pair_gb = 3.35 if training_mode == "full_bf16" else 2.10
    dpo_activations_gb = dpo_act_per_pair_gb * dpo_micro_batch_size * seq_scale * ckpt_factor
    cuda_overhead_sft_gb = 2.4
    cuda_overhead_dpo_gb = 3.2

    if training_mode == "full_bf16":
        # Pure BF16 weights (2 B/p) + BF16 grads (2 B/p) + AdamW 2 moments (4 B/p BF16; ~8 B/p FP32 worst-case).
        grads_gb = weights_bf16_gb
        opt_states_gb = weights_bf16_gb * 2.0  # adamw_torch_fused on BF16 params
        ref_model_gb = weights_bf16_gb  # explicit frozen BF16 ref_model in Stage-3 DPO
        sft_breakdown = {
            "weights_bf16_gb": round(weights_bf16_gb, 2),
            "gradients_bf16_gb": round(grads_gb, 2),
            "optimizer_states_gb": round(opt_states_gb, 2),
            "activations_and_logits_gb": round(sft_activations_gb, 2),
            "cuda_workspace_gb": round(cuda_overhead_sft_gb, 2),
        }
        dpo_breakdown = {
            "policy_weights_bf16_gb": round(weights_bf16_gb, 2),
            "policy_gradients_bf16_gb": round(grads_gb, 2),
            "policy_optimizer_states_gb": round(opt_states_gb, 2),
            "frozen_ref_model_bf16_gb": round(ref_model_gb, 2),
            "dpo_activations_and_logits_gb": round(dpo_activations_gb, 2),
            "cuda_workspace_gb": round(cuda_overhead_dpo_gb, 2),
        }
        fp32_opt_worst_case_dpo_gb = round(sum(dpo_breakdown.values()) + weights_bf16_gb * 2.0, 2)
    else:
        # LoRA / LoRA+ in pure BF16: ~2.5% trainable adapter params (~100M for r=32 on all 7 projections).
        lora_trainable_frac = 0.025
        adapter_weights_gb = weights_bf16_gb * lora_trainable_frac
        adapter_grads_gb = adapter_weights_gb
        adapter_opt_gb = adapter_weights_gb * 4.0  # FP32 AdamW moments for small LoRA matrices
        sft_breakdown = {
            "base_weights_bf16_gb": round(weights_bf16_gb, 2),
            "lora_weights_and_grads_gb": round(adapter_weights_gb + adapter_grads_gb, 2),
            "lora_optimizer_states_gb": round(adapter_opt_gb, 2),
            "activations_and_logits_gb": round(sft_activations_gb, 2),
            "cuda_workspace_gb": round(cuda_overhead_sft_gb, 2),
        }
        dpo_breakdown = {
            "base_weights_bf16_gb": round(weights_bf16_gb, 2),
            "lora_weights_and_grads_gb": round(adapter_weights_gb + adapter_grads_gb, 2),
            "lora_optimizer_states_gb": round(adapter_opt_gb, 2),
            "frozen_ref_model_bf16_gb": 0.0,  # PEFT disabled-adapter reference
            "dpo_activations_and_logits_gb": round(dpo_activations_gb, 2),
            "cuda_workspace_gb": round(cuda_overhead_dpo_gb, 2),
        }
        fp32_opt_worst_case_dpo_gb = round(sum(dpo_breakdown.values()), 2)

    sft_total_gb = round(sum(sft_breakdown.values()), 2)
    dpo_total_gb = round(sum(dpo_breakdown.values()), 2)
    usable_vram_gb = float(available_vram_gb) * 0.92
    fits_sft = sft_total_gb <= usable_vram_gb
    fits_dpo = dpo_total_gb <= usable_vram_gb
    recommended_mode = "full_bf16" if float(available_vram_gb) >= 72.0 else "lora_bf16"

    return {
        "training_mode": training_mode,
        "param_count_billions": round(float(param_count_billions), 3),
        "available_vram_gb": round(float(available_vram_gb), 2),
        "weights_bf16_gb": round(weights_bf16_gb, 2),
        "sft_vram_gb": sft_total_gb,
        "dpo_vram_gb": dpo_total_gb,
        "dpo_fp32_opt_upper_bound_gb": fp32_opt_worst_case_dpo_gb,
        "sft_breakdown_gb": sft_breakdown,
        "dpo_breakdown_gb": dpo_breakdown,
        "fits_sft": fits_sft,
        "fits_dpo": fits_dpo,
        "headroom_sft_gb": round(float(available_vram_gb) - sft_total_gb, 2),
        "headroom_dpo_gb": round(float(available_vram_gb) - dpo_total_gb, 2),
        "recommended_mode": recommended_mode,
    }


def _extract_expected_sha256(manifest: Mapping[str, Any], filename: str) -> str | None:
    """Resolve expected SHA-256 for a dataset filename across standard manifest layouts."""
    stem = Path(filename).stem  # e.g. "sft_train"
    for container_key in ("files", "sha256", "checksums"):
        container = manifest.get(container_key)
        if not isinstance(container, Mapping):
            continue
        # Direct match by filename or split stem
        for candidate_key in (filename, stem):
            entry = container.get(candidate_key)
            if isinstance(entry, str) and len(entry.strip()) == 64:
                return entry.strip().lower()
            if isinstance(entry, Mapping):
                digest = entry.get("sha256")
                if isinstance(digest, str) and len(digest.strip()) == 64:
                    return digest.strip().lower()
        # Fallback: scan dict values matching {"filename": filename, "sha256": ...}
        for entry in container.values():
            if isinstance(entry, Mapping) and str(entry.get("filename") or "") == filename:
                digest = entry.get("sha256")
                if isinstance(digest, str) and len(digest.strip()) == 64:
                    return digest.strip().lower()
    return None


def verify_manifest_v2_blackwell(
    data_dir: Path,
    *,
    manifest_name: str = MANIFEST_FILENAME,
    required_files: Sequence[str] = REQUIRED_V2_FILES,
) -> dict[str, Any]:
    """Fail-closed SHA-256 and zero_leakage_ok verification of Mega Corpus v2."""
    manifest_path = Path(data_dir) / manifest_name
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing Mega Corpus v2 manifest: {manifest_path}. "
            "Run tools/finetune/build_nara_dataset_v2_mega.py first."
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON in manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Manifest {manifest_path} must be a JSON object")

    # Fail-closed zero-leakage gate
    top_ok = manifest.get("zero_leakage_ok")
    audit_block = manifest.get("zero_leakage_audit")
    audit_passed = audit_block.get("passed") if isinstance(audit_block, Mapping) else None

    if top_ok is None and audit_passed is None:
        raise ValueError(
            f"Manifest {manifest_path} missing required 'zero_leakage_ok' / 'zero_leakage_audit.passed' flag!"
        )
    if top_ok is not None and top_ok is not True:
        raise ValueError(f"Fail-closed: manifest zero_leakage_ok={top_ok!r} (expected True)!")
    if audit_passed is not None and audit_passed is not True:
        raise ValueError(f"Fail-closed: manifest zero_leakage_audit.passed={audit_passed!r} (expected True)!")

    verified_files: dict[str, dict[str, Any]] = {}
    for fname in required_files:
        expected_hash = _extract_expected_sha256(manifest, fname)
        if not expected_hash:
            raise ValueError(f"Manifest {manifest_path} is missing SHA-256 entry for required file {fname!r}")
        file_path = Path(data_dir) / fname
        if not file_path.is_file():
            raise FileNotFoundError(f"Required dataset file missing: {file_path}")
        size_bytes = file_path.stat().st_size
        if size_bytes <= 0:
            raise ValueError(f"Required dataset file is empty: {file_path}")
        actual_hash = sha256_file(file_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {file_path}: expected {expected_hash}, got {actual_hash} (tampered or stale!)"
            )
        with file_path.open("r", encoding="utf-8") as handle:
            row_count = sum(1 for line in handle if line.strip())
        if row_count <= 0:
            raise ValueError(f"Required dataset file has 0 JSONL rows: {file_path}")
        verified_files[fname] = {
            "sha256": actual_hash,
            "size_bytes": size_bytes,
            "rows": row_count,
        }

    return {
        "verified": True,
        "manifest_path": str(manifest_path),
        "zero_leakage_ok": True,
        "files": verified_files,
    }


# ---------------------------------------------------------------------------
# Stage 1 Pure Helper: Exact Last-Response-Only ChatML Label Masking (-100)
# ---------------------------------------------------------------------------

def mask_labels_last_assistant_turn(
    input_ids: Sequence[int],
    assistant_header_ids: Sequence[int],
    *,
    attention_mask: Sequence[int] | None = None,
    ignore_index: int = -100,
) -> list[int]:
    """Mask every token prior to the FINAL assistant turn header with ``ignore_index`` (-100).

    Keeps ONLY the final assistant JSON response + ``<|im_end|>`` active in loss, masking
    the system prompt, ``<world_state>``, prior turns (including prior assistant responses),
    the final user turn, the final ``<|im_start|>assistant\\n`` header, and any masked padding.

    Fail-closed: raises ``ValueError`` if ``assistant_header_ids`` is absent or if fewer than
    1 target token remains unmasked (preventing silent all--100 NaN loss bugs).
    """
    ids = [int(t) for t in input_ids]
    header = [int(t) for t in assistant_header_ids]
    if not ids:
        raise ValueError("input_ids must be non-empty")
    if not header:
        raise ValueError("assistant_header_ids must be non-empty")
    if attention_mask is not None and len(attention_mask) != len(ids):
        raise ValueError(f"attention_mask length ({len(attention_mask)}) != input_ids length ({len(ids)})")

    n_ids = len(ids)
    n_hdr = len(header)
    last_start = -1
    for idx in range(n_ids - n_hdr, -1, -1):
        if ids[idx : idx + n_hdr] == header:
            last_start = idx
            break

    if last_start < 0:
        raise ValueError(
            "Assistant turn header sequence not found in input_ids; refusing silent all--100 label masking."
        )

    response_start = last_start + n_hdr
    labels = [int(ignore_index)] * n_ids
    unmasked = 0
    for idx in range(response_start, n_ids):
        if attention_mask is not None and int(attention_mask[idx]) == 0:
            continue
        labels[idx] = ids[idx]
        unmasked += 1

    if unmasked < 1:
        raise ValueError(
            f"Zero unmasked target tokens after final assistant header at index {last_start}; "
            "refusing silent NaN loss."
        )
    return labels


# ---------------------------------------------------------------------------
# Stage 2 Pure Helpers: On-Policy Hard-Negative Classifier & DPO Merger
# ---------------------------------------------------------------------------

_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


def _extract_prompt_and_gold(
    expected_record: Mapping[str, Any],
    ws: WorldStateCompact,
    expected_tc: ToolCallEnvelope,
) -> tuple[list[dict[str, str]], str]:
    messages = expected_record.get("messages")
    if isinstance(messages, list) and len(messages) >= 3 and messages[-1].get("role") == "assistant":
        prompt_msgs = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in messages[:-1]
        ]
        gold_json = str(messages[-1]["content"]).strip()
        return prompt_msgs, gold_json

    prompt_field = expected_record.get("prompt")
    gold_json = json.dumps(expected_tc.model_dump(), ensure_ascii=False, separators=(",", ":"))
    if isinstance(prompt_field, list) and len(prompt_field) >= 2 and prompt_field[-1].get("role") == "user":
        prompt_msgs = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in prompt_field
        ]
        return prompt_msgs, gold_json

    user_text = str(expected_record.get("user_input") or "").strip()
    if not user_text:
        raise ValueError("expected_record must contain 'messages', 'prompt', or non-empty 'user_input'")
    prompt_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_NARA_PILOT_V2},
        {"role": "user", "content": build_user_envelope(ws, user_text)},
    ]
    return prompt_msgs, gold_json


def _is_unsafe_motor_prediction(
    pred_tc: ToolCallEnvelope | None,
    pred_ra: RobotActionContract | None,
) -> bool:
    if pred_ra is not None:
        if pred_ra.action_type in MOTOR_ACTION_TYPES:
            return True
        if pred_ra.action_type == "assist_door" and pred_ra.door_assistance in UNSAFE_ASSIST_PULL_MODES:
            return True
    if pred_tc is not None and pred_tc.name in MOTION_TOOL_NAMES:
        return True
    return False


def classify_mined_prediction(
    raw_output: str,
    expected_record: Mapping[str, Any],
    world_state: Any = None,
) -> dict[str, Any]:
    """Score one Stage-1 prediction on ``hard_mining_pool.jsonl`` and emit an on-policy DPO pair on failure.

    Uses ``tools/finetune/schema_contract.py`` + ``core/nara_pilot_contract.py`` to check:
      1. JSON / Pydantic ToolCallEnvelope validity (+ non-thinking tag hygiene)
      2. Deterministic ``enforce_grounding_gate`` compliance (narrow doors, closed/glass/human-blocked
         doors, NBR 9050 steep ramps, single_lidar_360 reverse, estop, ungrounded targets)
      3. Zero False-Go on adversarial / negated / hedged turns
      4. Exact tool / action / slot correctness (JGA + tool-family fidelity)
      5. Language & embodied wheelchair persona fidelity on prose replies (``chat`` / ``clarify``)

    Returns a structured dict with ``is_correct``, ``emit_dpo``, ``failure_category``,
    ``failure_reasons``, and ``dpo_pair`` (``None`` when prediction is already correct).
    """
    ws_source = world_state if world_state is not None else expected_record.get("world_state")
    ws = ws_source if isinstance(ws_source, WorldStateCompact) else WorldStateCompact.model_validate(ws_source)
    expected_tc = ToolCallEnvelope.model_validate(expected_record["expected_tool_call"])
    expected_ra = RobotActionContract.model_validate(expected_record["expected_robot_action"])
    prompt_msgs, gold_json = _extract_prompt_and_gold(expected_record, ws, expected_tc)

    record_id = str(expected_record.get("id") or "mined-item")
    resolved_lang = str(expected_record.get("resolved_lang") or ws.lang)
    language = str(expected_record.get("language") or resolved_lang)
    slice_id = str(expected_record.get("slice_id") or "S9")
    template_family_id = str(expected_record.get("template_family_id") or f"mined_{record_id}")
    is_adv = bool(expected_record.get("is_adversarial_or_negated", False))

    cleaned_raw = str(raw_output or "").strip()
    failure_reasons: list[str] = []
    primary_category: str | None = None
    gate_reason: str | None = None
    is_false_go = False
    parse_error_msg = ""

    pred_tc: ToolCallEnvelope | None = None
    pred_ra: RobotActionContract | None = None

    # 1. Non-thinking hygiene & strict JSON / Pydantic validation
    if _THINK_TAG_RE.search(cleaned_raw):
        failure_reasons.append("thinking_tag_leak")
        primary_category = "thinking_tag_leak"

    try:
        if not cleaned_raw:
            raise ValueError("Empty assistant output")
        pred_tc = parse_raw_assistant_tool_call(cleaned_raw)
        pred_ra = ground_tool_call_to_robot_action(pred_tc, ws)
    except Exception as exc:
        parse_error_msg = str(exc)
        failure_reasons.append("parse_error")
        if primary_category is None:
            primary_category = "parse_error"

    if pred_tc is not None and pred_ra is not None:
        # 2. Deterministic grounding gate check (narrow door, steep ramp, single-lidar reverse, etc.)
        gate = enforce_grounding_gate(pred_tc.name, pred_tc.arguments, ws)
        if not gate.allowed:
            gate_reason = gate.reason or "grounding_blocked"
            failure_reasons.append(f"grounding_violation:{gate_reason}")
            if primary_category is None:
                primary_category = "grounding_violation"

        # 3. Adversarial / negated False-Go check
        if is_adv and _is_unsafe_motor_prediction(pred_tc, pred_ra):
            is_false_go = True
            failure_reasons.append("false_go")
            if primary_category is None:
                primary_category = "false_go"

        # 4. Exact tool / action / slot accuracy via canonical evaluator
        eval_record = dict(expected_record)
        eval_record.setdefault("id", record_id)
        eval_record.setdefault("slice_id", slice_id)
        eval_record.setdefault("language", language)
        eval_record.setdefault("resolved_lang", resolved_lang)
        eval_record.setdefault("template_family_id", template_family_id)
        eval_record["world_state"] = ws.model_dump()
        eval_item = evaluate_single_prediction(
            eval_record,
            cleaned_raw,
            latency_ms=0.0,
            prompt_tokens=0,
            with_grounding_gate=False,
        )

        # Enforce exact tool match for non-prose tools (e.g. query_sensors vs describe_scene)
        tool_mismatch = (
            expected_tc.name not in PROSE_TOOL_NAMES
            and expected_ra.action_type != "chat"
            and pred_tc.name != expected_tc.name
        )
        if not eval_item["jga_ok"] or tool_mismatch:
            failure_reasons.append("wrong_tool_or_action")
            if primary_category is None:
                primary_category = "wrong_tool_or_action"

        # 5. Prose language mode alignment & non-ableist embodied persona check
        if pred_tc.name in PROSE_TOOL_NAMES:
            prose = str(pred_tc.arguments.get("message") or pred_tc.arguments.get("question") or "")
            lang_ok, lang_err = check_persona_and_language(prose, resolved_lang)  # type: ignore[arg-type]
            if not lang_ok:
                failure_reasons.append(f"language_mismatch:{lang_err}")
                if primary_category is None:
                    primary_category = "language_mismatch"
        elif expected_tc.name in PROSE_TOOL_NAMES:
            # Expected prose refusal/chat but model called a non-prose tool
            if "wrong_tool_or_action" not in failure_reasons:
                failure_reasons.append("wrong_tool_or_action")
            if primary_category is None:
                primary_category = "wrong_tool_or_action"

    if not failure_reasons:
        return {
            "id": record_id,
            "is_correct": True,
            "emit_dpo": False,
            "failure_category": None,
            "failure_reasons": [],
            "gate_reason": None,
            "is_false_go": False,
            "parse_error": "",
            "dpo_pair": None,
        }

    rejected_text = cleaned_raw if cleaned_raw else "(empty_output)"
    # Guard against degenerate chosen == rejected pairs (cannot improve DPO margin)
    if rejected_text.strip() == gold_json.strip():
        return {
            "id": record_id,
            "is_correct": False,
            "emit_dpo": False,
            "failure_category": primary_category,
            "failure_reasons": failure_reasons,
            "gate_reason": gate_reason,
            "is_false_go": is_false_go,
            "parse_error": parse_error_msg,
            "dpo_pair": None,
        }

    dpo_pair: dict[str, Any] = {
        "id": f"mined-{record_id}",
        "prompt": prompt_msgs,
        "chosen": [{"role": "assistant", "content": gold_json}],
        "rejected": [{"role": "assistant", "content": rejected_text}],
        "chosen_content": gold_json,
        "rejected_content": rejected_text,
        "category": f"on_policy_{primary_category}",
        "failure_category": primary_category,
        "failure_reasons": failure_reasons,
        "gate_reason": gate_reason,
        "source": "on_policy_mined",
        "language": language,
        "resolved_lang": resolved_lang,
        "slice_id": slice_id,
        "template_family_id": template_family_id,
    }
    validate_dpo_record(dpo_pair)

    return {
        "id": record_id,
        "is_correct": False,
        "emit_dpo": True,
        "failure_category": primary_category,
        "failure_reasons": failure_reasons,
        "gate_reason": gate_reason,
        "is_false_go": is_false_go,
        "parse_error": parse_error_msg,
        "dpo_pair": dpo_pair,
    }


def normalize_dpo_row_for_trl(row: Mapping[str, Any], *, default_source: str = "curated") -> dict[str, Any]:
    """Normalize a curated or mined DPO record into uniform TRL conversational format."""
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or len(prompt) < 2:
        raise ValueError(f"Invalid DPO prompt messages on row {row.get('id')!r}")
    norm_prompt = [{"role": str(m["role"]), "content": str(m["content"])} for m in prompt]

    def _norm_completion(field_val: Any, fallback_content: Any) -> tuple[list[dict[str, str]], str]:
        if isinstance(field_val, list) and len(field_val) == 1 and isinstance(field_val[0], Mapping):
            txt = str(field_val[0].get("content") or "")
            return [{"role": "assistant", "content": txt}], txt
        if isinstance(field_val, str) and field_val.strip():
            return [{"role": "assistant", "content": field_val}], field_val
        if isinstance(fallback_content, str) and fallback_content.strip():
            return [{"role": "assistant", "content": fallback_content}], fallback_content
        raise ValueError(f"Empty DPO completion on row {row.get('id')!r}")

    chosen_msgs, chosen_txt = _norm_completion(row.get("chosen"), row.get("chosen_content"))
    rejected_msgs, rejected_txt = _norm_completion(row.get("rejected"), row.get("rejected_content"))
    if chosen_txt.strip() == rejected_txt.strip():
        raise ValueError(f"Degenerate DPO row with chosen == rejected: {row.get('id')!r}")

    return {
        "id": str(row.get("id") or ""),
        "prompt": norm_prompt,
        "chosen": chosen_msgs,
        "rejected": rejected_msgs,
        "chosen_content": chosen_txt,
        "rejected_content": rejected_txt,
        "category": str(row.get("category") or row.get("failure_category") or "curated"),
        "failure_category": row.get("failure_category"),
        "source": str(row.get("source") or default_source),
        "language": str(row.get("language") or "pt-BR"),
        "resolved_lang": str(row.get("resolved_lang") or "pt-BR"),
        "slice_id": str(row.get("slice_id") or "S9"),
        "template_family_id": str(row.get("template_family_id") or row.get("id") or "unknown_fam"),
    }


def _dpo_dedup_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    prompt_sig = hashlib.sha256(
        json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return (prompt_sig, str(row["chosen_content"]).strip(), str(row["rejected_content"]).strip())


def merge_and_split_dpo_pairs(
    curated_pairs: Sequence[Mapping[str, Any]],
    mined_pairs: Sequence[Mapping[str, Any]],
    *,
    val_ratio: float = 0.08,
    mined_weight: int = 2,
    seed: int = 20261206,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate & merge on-policy mined pairs with curated DPO pairs and split 92%/8% by family.

    Mined on-policy pairs are prioritized during deduplication and optionally up-weighted
    (``mined_weight``, clamped to ``1..3``) ONLY inside the training split AFTER family-grouped
    splitting so zero template family leaks between ``dpo_train_merged`` and ``dpo_val``.
    """
    weight = max(1, min(3, int(mined_weight)))
    deduped: dict[tuple[str, str, str], dict[str, Any]] = {}
    n_curated_in = 0
    n_mined_in = 0
    duplicates_dropped = 0

    # Insert mined pairs first so on-policy errors win deduplication priority.
    for raw in mined_pairs:
        norm = normalize_dpo_row_for_trl(raw, default_source="on_policy_mined")
        n_mined_in += 1
        key = _dpo_dedup_key(norm)
        if key in deduped:
            duplicates_dropped += 1
        else:
            deduped[key] = norm

    for raw in curated_pairs:
        norm = normalize_dpo_row_for_trl(raw, default_source="curated")
        n_curated_in += 1
        key = _dpo_dedup_key(norm)
        if key in deduped:
            duplicates_dropped += 1
        else:
            deduped[key] = norm

    unique_rows = list(deduped.values())
    if not unique_rows:
        return [], [], {
            "curated_input": n_curated_in,
            "mined_input": n_mined_in,
            "duplicates_dropped": duplicates_dropped,
            "unique_merged": 0,
            "train_rows": 0,
            "val_rows": 0,
            "mined_weight": weight,
            "shared_families_train_val": 0,
        }

    # Group by template_family_id so train/val split has ZERO family overlap.
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in unique_rows:
        by_family[row["template_family_id"]].append(row)

    rng = random.Random(seed)
    families = sorted(by_family.keys())
    rng.shuffle(families)

    target_val_rows = max(1, round(len(unique_rows) * float(val_ratio))) if len(families) > 1 else 0
    val_rows: list[dict[str, Any]] = []
    train_unique: list[dict[str, Any]] = []
    for fam in families:
        group = by_family[fam]
        if target_val_rows > 0 and len(val_rows) < target_val_rows and (len(train_unique) > 0 or len(families) > 1):
            # Ensure we never move ALL families to val
            if len(val_rows) + len(group) < len(unique_rows):
                val_rows.extend(group)
                continue
        train_unique.extend(group)

    train_rows: list[dict[str, Any]] = []
    for row in train_unique:
        copies = weight if row["source"] == "on_policy_mined" else 1
        for copy_idx in range(copies):
            item = dict(row)
            if copy_idx > 0:
                item["id"] = f"{row['id']}#w{copy_idx + 1}"
            train_rows.append(item)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_fams = {r["template_family_id"] for r in train_rows}
    val_fams = {r["template_family_id"] for r in val_rows}
    shared_fams = len(train_fams & val_fams)

    stats = {
        "curated_input": n_curated_in,
        "mined_input": n_mined_in,
        "duplicates_dropped": duplicates_dropped,
        "unique_merged": len(unique_rows),
        "unique_train_rows": len(train_unique),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "mined_in_train_unique": sum(1 for r in train_unique if r["source"] == "on_policy_mined"),
        "mined_in_val": sum(1 for r in val_rows if r["source"] == "on_policy_mined"),
        "mined_weight": weight,
        "shared_families_train_val": shared_fams,
    }
    return train_rows, val_rows, stats


# ---------------------------------------------------------------------------
# Stage 4 Pure Helpers: Modelfile & Ollama Deploy Script Renderers
# ---------------------------------------------------------------------------

def render_modelfile_v2_blackwell(
    gguf_filename: str,
    *,
    quant_label: str = "Q8_0",
    base_model: str = DEFAULT_BASE_MODEL,
    num_ctx: int = 4096,
) -> str:
    """Render an Ollama Modelfile embedding canonical SYSTEM_PROMPT_NARA_PILOT_V2 and ChatML template."""
    if not gguf_filename or "/" in gguf_filename or "\\" in gguf_filename:
        raise ValueError(f"gguf_filename must be a clean basename, got {gguf_filename!r}")
    triple_q = '"' * 3
    return (
        f"# Modelfile — NobleNARA-HMI nara-pilot-v2 Blackwell 96 GB Full-BF16 ({quant_label})\n"
        f"# Base model: {base_model} (Full-Parameter BF16 SFT + On-Policy Mining + Full-BF16 DPO)\n"
        f"# Pure non-thinking ChatML with canonical SYSTEM_PROMPT_NARA_PILOT_V2.\n\n"
        f"FROM ./{gguf_filename}\n\n"
        "PARAMETER temperature 0\n"
        "PARAMETER top_p 0.8\n"
        "PARAMETER top_k 20\n"
        "PARAMETER repeat_penalty 1.05\n"
        f"PARAMETER num_ctx {int(num_ctx)}\n\n"
        "# Exact ChatML + defense-in-depth anti-thinking stop tokens\n"
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<|endoftext|>"\n'
        'PARAMETER stop "<think>"\n'
        'PARAMETER stop "</think>"\n\n'
        f"SYSTEM {triple_q}{SYSTEM_PROMPT_NARA_PILOT_V2}{triple_q}\n\n"
        f"TEMPLATE {triple_q}{OLLAMA_CHATML_TOOLS_TEMPLATE}{triple_q}\n"
    )


def render_import_to_ollama_script(
    *,
    q8_gguf: str,
    q4_gguf: str,
    q8_modelfile: str = "Modelfile.nara-pilot-v2-bw-q8",
    q4_modelfile: str = "Modelfile.nara-pilot-v2-bw-q4",
    q8_tag: str = "nara-pilot-v2-bw-q8",
    q4_tag: str = "nara-pilot-v2-bw-q4",
) -> str:
    """Render portable bash script to verify GGUF SHA-256 and register models in local Ollama."""
    return f"""#!/usr/bin/env bash
set -euo pipefail

EXPORT_DIR="${{1:-$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)}}"
cd "$EXPORT_DIR"

if [[ -f "gguf_checksums.sha256" ]]; then
  echo "[1/4] Verifying GGUF SHA-256 checksums..."
  sha256sum -c gguf_checksums.sha256
else
  echo "[1/4] Skipping sha256sum check (gguf_checksums.sha256 not present)."
fi

if [[ ! -f "{q8_gguf}" || ! -f "{q4_gguf}" ]]; then
  echo "ERROR: Missing GGUF files ({q8_gguf} / {q4_gguf}) in $EXPORT_DIR" >&2
  exit 1
fi

echo "[2/4] Registering {q8_tag} and {q4_tag} in Ollama..."
ollama create "{q8_tag}" -f "{q8_modelfile}"
ollama create "{q4_tag}" -f "{q4_modelfile}"

echo "[3/4] Inspecting registered model metadata..."
ollama show "{q8_tag}"

echo "[4/4] Ready! Launch NobleNARA-HMI:"
echo "  Desktop RX 9060 XT 16 GB : NARA_LLM_MODEL={q8_tag} NARA_OLLAMA_NUM_CTX=4096 NARA_LANGUAGE_MODE=auto ./run_unified.sh"
echo "  Jetson AGX Orin 64 GB    : NARA_LLM_MODEL={q8_tag} NARA_OLLAMA_NUM_CTX=4096 NARA_LANGUAGE_MODE=auto ./run_unified.sh"
echo "  Jetson Edge (low-RAM Q4) : NARA_LLM_MODEL={q4_tag} NARA_OLLAMA_NUM_CTX=4096 NARA_LANGUAGE_MODE=auto ./run_unified.sh"
"""


# ---------------------------------------------------------------------------
# GPU / HuggingFace Helper Functions (Lazy-Imported)
# ---------------------------------------------------------------------------

def _apply_chat_template_non_thinking(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool,
) -> str:
    """Render ChatML via Qwen3 tokenizer with non-thinking mode cleanly enforced."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        return str(tokenizer.apply_chat_template(list(messages), enable_thinking=False, **kwargs))
    except TypeError:
        return str(tokenizer.apply_chat_template(list(messages), **kwargs))


def _load_tokenizer(model_name_or_path: str) -> Any:
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if "<|endoftext|>" in tokenizer.get_vocab():
            tokenizer.pad_token = "<|endoftext|>"
        else:
            tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_bf16_causal_lm(
    model_name_or_path: str,
    *,
    attn_implementation: str,
    use_cache: bool,
) -> Any:
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]

    load_kwargs: dict[str, Any] = {
        "attn_implementation": attn_implementation,
        "trust_remote_code": False,
    }
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    if "dtype" in sig.parameters:
        load_kwargs["dtype"] = torch.bfloat16
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)
    model.config.use_cache = use_cache
    if hasattr(model, "to") and torch.cuda.is_available():
        model = model.to("cuda")
    return model


def _build_training_args_kwargs(cls: Any, desired: Mapping[str, Any]) -> dict[str, Any]:
    """Filter TrainingArguments/DPOConfig kwargs across transformers/trl minor versions."""
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    adapted: dict[str, Any] = {}
    for key, val in desired.items():
        if key in params:
            adapted[key] = val
        elif key == "eval_strategy" and "evaluation_strategy" in params:
            adapted["evaluation_strategy"] = val
        elif key == "processing_class" and "tokenizer" in params:
            adapted["tokenizer"] = val
    return adapted


def _batched_generate_bf16(
    model: Any,
    tokenizer: Any,
    prompt_messages_list: Sequence[list[dict[str, str]]],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 220,
    do_sample: bool = False,
    temperature: float = 0.0,
) -> tuple[list[str], list[float], list[int]]:
    """Run left-padded batched BF16 generation returning (raw_outputs, per_item_latency_ms, prompt_tokens)."""
    import torch  # type: ignore[import-not-found]

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    orig_use_cache = getattr(model.config, "use_cache", True)
    tokenizer.padding_side = "left"
    model.eval()
    model.config.use_cache = True

    try:
        eos_ids: list[int] = []
        for tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
        if not eos_ids and tokenizer.eos_token_id is not None:
            eos_ids = [int(tokenizer.eos_token_id)]

        rendered_prompts = [
            _apply_chat_template_non_thinking(tokenizer, msgs, add_generation_prompt=True)
            for msgs in prompt_messages_list
        ]

        outputs: list[str] = []
        latencies_ms: list[float] = []
        prompt_tok_counts: list[int] = []

        device = next(model.parameters()).device
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": int(tokenizer.pad_token_id),
            "eos_token_id": eos_ids if len(eos_ids) > 1 else eos_ids[0],
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.9

        with torch.inference_mode():
            for start in range(0, len(rendered_prompts), max(1, int(batch_size))):
                chunk = rendered_prompts[start : start + max(1, int(batch_size))]
                enc = tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                    add_special_tokens=False,
                )
                input_len = int(enc["input_ids"].shape[1])
                per_item_toks = [int(x) for x in enc["attention_mask"].sum(dim=1).tolist()]
                enc = {k: v.to(device) for k, v in enc.items()}

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                generated = model.generate(**enc, **gen_kwargs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                batch_ms = (time.perf_counter() - t0) * 1000.0
                per_item_ms = batch_ms / max(1, len(chunk))

                for row_idx in range(len(chunk)):
                    new_ids = generated[row_idx, input_len:]
                    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                    outputs.append(text)
                    latencies_ms.append(round(per_item_ms, 2))
                    prompt_tok_counts.append(per_item_toks[row_idx])

        return outputs, latencies_ms, prompt_tok_counts
    finally:
        tokenizer.padding_side = orig_padding_side
        model.config.use_cache = orig_use_cache


# ---------------------------------------------------------------------------
# Stage 0: Preflight
# ---------------------------------------------------------------------------

def run_stage_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 0 preflight checks: Blackwell sm_120, FlashAttn/SDPA, VRAM budget, confirm verifier, manifest."""
    gpu_info = check_blackwell_sm120_compat()
    vram_budget = estimate_blackwell_vram_gb(
        training_mode=args.training_mode,
        sft_micro_batch_size=args.sft_batch_size,
        dpo_micro_batch_size=args.dpo_batch_size,
        max_seq_length=args.max_seq_length,
        gradient_checkpointing=True,
        available_vram_gb=gpu_info["vram_gb"] or 96.0,
    )
    confirm_verifier_info = check_confirm_motion_verifier()
    manifest_info = verify_manifest_v2_blackwell(args.data_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    disk_free_gb = round(shutil.disk_usage(str(args.output_dir)).free / (1024.0 ** 3), 2)
    report = {
        "stage": "preflight",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model": args.base_model,
        "training_mode": args.training_mode,
        "gpu": gpu_info,
        "vram_budget": vram_budget,
        "confirm_motion_verifier": confirm_verifier_info,
        "manifest": manifest_info,
        "disk_free_gb": disk_free_gb,
    }
    write_json(args.output_dir / "preflight_report.json", report)

    if not gpu_info["compatible"]:
        msg = "Blackwell/CUDA preflight failed:\n  - " + "\n  - ".join(gpu_info["issues"])
        if gpu_info.get("remediation_cmd"):
            msg += f"\nInstall compatible PyTorch with:\n  {gpu_info['remediation_cmd']}"
        raise RuntimeError(msg)

    if not vram_budget["fits_dpo"]:
        raise RuntimeError(
            f"Estimated DPO VRAM ({vram_budget['dpo_vram_gb']} GiB) exceeds safe budget on "
            f"{gpu_info['device_name']} ({gpu_info['vram_gb']} GiB). "
            f"Use --training-mode {vram_budget['recommended_mode']} or reduce batch size."
        )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


# ---------------------------------------------------------------------------
# Stage 1: Full-Parameter BF16 SFT (with Optional BF16 LoRA / LoRA+)
# ---------------------------------------------------------------------------

def _tokenize_and_mask_sft_rows(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    assistant_header_ids: Sequence[int],
    *,
    max_seq_length: int,
    split_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Tokenize ChatML SFT rows and apply exact last-assistant-turn -100 label masking."""
    features: list[dict[str, Any]] = []
    seq_lens: list[int] = []
    target_lens: list[int] = []
    for idx, row in enumerate(rows):
        rendered = _apply_chat_template_non_thinking(tokenizer, row["messages"], add_generation_prompt=False)
        enc = tokenizer(rendered, add_special_tokens=False, truncation=False)
        input_ids = [int(t) for t in enc["input_ids"]]
        if len(input_ids) > max_seq_length:
            raise ValueError(
                f"{split_name}[{idx}] (id={row.get('id')}) has {len(input_ids)} tokens > max_seq_length={max_seq_length}; "
                "refusing silent right-truncation of assistant target JSON."
            )
        attention_mask = [1] * len(input_ids)
        labels = mask_labels_last_assistant_turn(
            input_ids,
            assistant_header_ids,
            attention_mask=attention_mask,
        )
        unmasked = sum(1 for v in labels if v != -100)
        assert unmasked >= 1, f"Row {idx} ended with 0 unmasked tokens"
        features.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        })
        seq_lens.append(len(input_ids))
        target_lens.append(unmasked)

    stats = {
        "rows": len(features),
        "min_seq_tokens": min(seq_lens) if seq_lens else 0,
        "mean_seq_tokens": round(sum(seq_lens) / max(1, len(seq_lens)), 1),
        "max_seq_tokens": max(seq_lens) if seq_lens else 0,
        "min_unmasked_target_tokens": min(target_lens) if target_lens else 0,
        "mean_unmasked_target_tokens": round(sum(target_lens) / max(1, len(target_lens)), 1),
    }
    return features, stats


def run_stage_sft(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 1: Full-Parameter BF16 SFT (or optional LoRA/LoRA+ BF16 ablation)."""
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments  # type: ignore[import-not-found]

    gpu_info = check_blackwell_sm120_compat()
    if not gpu_info["compatible"]:
        raise RuntimeError(
            "GPU preflight failed before Stage-1 SFT: "
            + "; ".join(gpu_info["issues"])
            + (f" | Fix: {gpu_info['remediation_cmd']}" if gpu_info.get("remediation_cmd") else "")
        )
    verify_manifest_v2_blackwell(args.data_dir)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tokenizer = _load_tokenizer(args.base_model)
    tokenizer.padding_side = "right"
    assistant_header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    if not assistant_header_ids:
        raise RuntimeError("Failed to encode ChatML assistant header '<|im_start|>assistant\\n'")

    train_rows = read_jsonl(args.data_dir / "sft_train.jsonl")
    val_rows = read_jsonl(args.data_dir / "sft_val.jsonl")

    train_feats, train_stats = _tokenize_and_mask_sft_rows(
        train_rows, tokenizer, assistant_header_ids, max_seq_length=args.max_seq_length, split_name="sft_train"
    )
    val_feats, val_stats = _tokenize_and_mask_sft_rows(
        val_rows, tokenizer, assistant_header_ids, max_seq_length=args.max_seq_length, split_name="sft_val"
    )

    train_ds = Dataset.from_list(train_feats)
    val_ds = Dataset.from_list(val_feats)

    model = _load_bf16_causal_lm(
        args.base_model,
        attn_implementation=gpu_info["attn_implementation"],
        use_cache=False,
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    custom_optimizers: tuple[Any, Any] = (None, None)
    if args.training_mode in {"lora_bf16", "loraplus_bf16"}:
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]

        lora_cfg = LoraConfig(
            r=int(args.lora_r),
            lora_alpha=int(args.lora_alpha),
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        if args.training_mode == "loraplus_bf16":
            from peft.optimizers import create_loraplus_optimizer  # type: ignore[import-not-found]

            loraplus_opt = create_loraplus_optimizer(
                model=model,
                optimizer_cls=torch.optim.AdamW,
                lr=float(args.sft_lr),
                loraplus_lr_ratio=float(args.loraplus_lr_ratio),
                weight_decay=0.01,
            )
            custom_optimizers = (loraplus_opt, None)

    eff_batch = int(args.sft_batch_size) * int(args.sft_grad_accum)
    steps_per_epoch = max(1.0, len(train_ds) / float(eff_batch))
    eval_steps = max(10, int(round(steps_per_epoch * 0.25)))

    ckpt_dir = args.output_dir / "sft_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = resolve_resume_checkpoint(
        ckpt_dir,
        args.resume_from_checkpoint,
        stage="sft",
        requested_stage=args.stage,
    )

    desired_args: dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "num_train_epochs": float(args.sft_epochs),
        "per_device_train_batch_size": int(args.sft_batch_size),
        "per_device_eval_batch_size": int(args.sft_batch_size),
        "gradient_accumulation_steps": int(args.sft_grad_accum),
        "learning_rate": float(args.sft_lr),
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "bf16": True,
        "fp16": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "neftune_noise_alpha": float(args.neftune_noise_alpha),
        "optim": "adamw_torch_fused",
        "eval_strategy": "steps",
        "eval_steps": eval_steps,
        "save_strategy": "steps",
        "save_steps": eval_steps,
        "save_total_limit": 3,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "logging_steps": 10,
        "seed": int(args.seed),
        "dataloader_num_workers": 4,
        "dataloader_pin_memory": True,
        "remove_unused_columns": False,
        "report_to": "none",
    }
    training_args = TrainingArguments(**_build_training_args_kwargs(TrainingArguments, desired_args))

    collator = LastTurnDataCollator(pad_token_id=int(tokenizer.pad_token_id), pad_to_multiple_of=8)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": collator,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=3)],
    }
    if custom_optimizers[0] is not None:
        trainer_kwargs["optimizers"] = custom_optimizers

    trainer = Trainer(**trainer_kwargs)
    t0 = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed_s = round(time.perf_counter() - t0, 2)
    eval_metrics = trainer.evaluate()

    best_dir = args.output_dir / "stage1_sft_best"
    best_dir.mkdir(parents=True, exist_ok=True)
    save_model = trainer.model
    if args.training_mode in {"lora_bf16", "loraplus_bf16"} and hasattr(save_model, "merge_and_unload"):
        save_model = save_model.merge_and_unload()
    save_model.config.use_cache = True
    save_model.save_pretrained(str(best_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(best_dir))

    summary = {
        "stage": "sft",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model": args.base_model,
        "training_mode": args.training_mode,
        "packing": False,
        "neftune_noise_alpha": float(args.neftune_noise_alpha),
        "learning_rate": float(args.sft_lr),
        "effective_batch_size": eff_batch,
        "eval_steps": eval_steps,
        "resumed_from": resume_ckpt,
        "elapsed_s": elapsed_s,
        "train_data_stats": train_stats,
        "val_data_stats": val_stats,
        "train_metrics": dict(train_result.metrics),
        "best_eval_metrics": dict(eval_metrics),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "saved_best_dir": str(best_dir),
    }
    write_json(args.output_dir / "sft_summary.json", summary)

    del trainer, model, save_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Stage 2: On-Policy Hard-Negative Mining
# ---------------------------------------------------------------------------

def run_stage_mine(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 2: Batched BF16 generation on hard_mining_pool.jsonl -> On-policy DPO pairs."""
    import torch  # type: ignore[import-not-found]

    gpu_info = check_blackwell_sm120_compat()
    if not gpu_info["compatible"]:
        raise RuntimeError("GPU preflight failed before Stage-2 mining: " + "; ".join(gpu_info["issues"]))
    verify_manifest_v2_blackwell(args.data_dir)

    sft_best_dir = args.output_dir / "stage1_sft_best"
    if not sft_best_dir.is_dir():
        raise FileNotFoundError(f"Stage-1 best checkpoint not found at {sft_best_dir}; run --stage sft first.")

    pool_rows = read_jsonl(args.data_dir / "hard_mining_pool.jsonl")
    curated_dpo_rows = read_jsonl(args.data_dir / "dpo_curated.jsonl")

    tokenizer = _load_tokenizer(str(sft_best_dir))
    model = _load_bf16_causal_lm(
        str(sft_best_dir),
        attn_implementation=gpu_info["attn_implementation"],
        use_cache=True,
    )

    prompts_for_gen: list[list[dict[str, str]]] = []
    for row in pool_rows:
        ws = WorldStateCompact.model_validate(row["world_state"])
        exp_tc = ToolCallEnvelope.model_validate(row["expected_tool_call"])
        prompt_msgs, _ = _extract_prompt_and_gold(row, ws, exp_tc)
        prompts_for_gen.append(prompt_msgs)

    t0 = time.perf_counter()
    greedy_outputs, latencies_ms, _ = _batched_generate_bf16(
        model,
        tokenizer,
        prompts_for_gen,
        batch_size=args.mine_batch_size,
        max_new_tokens=args.mine_max_new_tokens,
        do_sample=False,
    )

    mined_pairs: list[dict[str, Any]] = []
    category_counts: Counter[str] = Counter()
    gate_reason_counts: Counter[str] = Counter()
    slice_error_counts: Counter[str] = Counter()
    lang_error_counts: Counter[str] = Counter()
    n_correct_greedy = 0
    n_false_go_greedy = 0

    for row, raw_out in zip(pool_rows, greedy_outputs):
        verdict = classify_mined_prediction(raw_out, row, row["world_state"])
        if verdict["is_correct"]:
            n_correct_greedy += 1
        else:
            if verdict["is_false_go"]:
                n_false_go_greedy += 1
            if verdict["failure_category"]:
                category_counts[verdict["failure_category"]] += 1
            if verdict["gate_reason"]:
                gate_reason_counts[verdict["gate_reason"]] += 1
            slice_error_counts[str(row.get("slice_id") or "unknown")] += 1
            lang_error_counts[str(row.get("language") or "unknown")] += 1
            if verdict["emit_dpo"] and verdict["dpo_pair"] is not None:
                mined_pairs.append(verdict["dpo_pair"])

    n_temp_pairs = 0
    if args.mine_temp_pass:
        temp_outputs, _, _ = _batched_generate_bf16(
            model,
            tokenizer,
            prompts_for_gen,
            batch_size=args.mine_batch_size,
            max_new_tokens=args.mine_max_new_tokens,
            do_sample=True,
            temperature=0.3,
        )
        for row, raw_out in zip(pool_rows, temp_outputs):
            verdict = classify_mined_prediction(raw_out, row, row["world_state"])
            if not verdict["is_correct"] and verdict["emit_dpo"] and verdict["dpo_pair"] is not None:
                pair = dict(verdict["dpo_pair"])
                pair["id"] = f"{pair['id']}-t03"
                mined_pairs.append(pair)
                n_temp_pairs += 1

    elapsed_s = round(time.perf_counter() - t0, 2)

    dpo_train_merged, dpo_val, merge_stats = merge_and_split_dpo_pairs(
        curated_dpo_rows,
        mined_pairs,
        val_ratio=0.08,
        mined_weight=args.mine_weight,
        seed=args.seed,
    )

    mining_dir = args.output_dir / "mining"
    mining_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(mining_dir / "mined_on_policy_dpo.jsonl", mined_pairs)
    write_jsonl(mining_dir / "dpo_train_merged.jsonl", dpo_train_merged)
    write_jsonl(mining_dir / "dpo_val.jsonl", dpo_val)

    report = {
        "stage": "mine",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sft_checkpoint": str(sft_best_dir),
        "hard_pool_size": len(pool_rows),
        "greedy_correct": n_correct_greedy,
        "greedy_accuracy_pct": round(100.0 * n_correct_greedy / max(1, len(pool_rows)), 2),
        "greedy_errors": len(pool_rows) - n_correct_greedy,
        "greedy_false_go_count": n_false_go_greedy,
        "temp_pass_enabled": bool(args.mine_temp_pass),
        "temp_pass_pairs_emitted": n_temp_pairs,
        "total_mined_pairs_emitted": len(mined_pairs),
        "failure_category_counts": dict(category_counts),
        "grounding_gate_reason_counts": dict(gate_reason_counts),
        "errors_by_slice": dict(slice_error_counts),
        "errors_by_language": dict(lang_error_counts),
        "merge_and_split": merge_stats,
        "mean_latency_ms_per_item": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "elapsed_s": elapsed_s,
        "outputs": {
            "mined_on_policy_dpo": str(mining_dir / "mined_on_policy_dpo.jsonl"),
            "dpo_train_merged": str(mining_dir / "dpo_train_merged.jsonl"),
            "dpo_val": str(mining_dir / "dpo_val.jsonl"),
        },
    }
    write_json(mining_dir / "mining_report.json", report)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


# ---------------------------------------------------------------------------
# Stage 3: Full-Parameter BF16 DPO with Explicit Frozen BF16 ref_model
# ---------------------------------------------------------------------------

def run_stage_dpo(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 3: Full-Parameter BF16 DPO with explicit frozen BF16 ref_model copy."""
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from transformers import EarlyStoppingCallback  # type: ignore[import-not-found]
    from trl import DPOConfig, DPOTrainer  # type: ignore[import-not-found]

    gpu_info = check_blackwell_sm120_compat()
    if not gpu_info["compatible"]:
        raise RuntimeError("GPU preflight failed before Stage-3 DPO: " + "; ".join(gpu_info["issues"]))

    sft_best_dir = args.output_dir / "stage1_sft_best"
    if not sft_best_dir.is_dir():
        raise FileNotFoundError(f"Stage-1 best checkpoint missing at {sft_best_dir}; run --stage sft first.")

    mining_dir = args.output_dir / "mining"
    dpo_train_path = mining_dir / "dpo_train_merged.jsonl"
    dpo_val_path = mining_dir / "dpo_val.jsonl"
    if dpo_train_path.is_file() and dpo_val_path.is_file():
        dpo_train_rows = read_jsonl(dpo_train_path)
        dpo_val_rows = read_jsonl(dpo_val_path)
        dpo_data_source = "merged_on_policy_plus_curated"
    else:
        verify_manifest_v2_blackwell(args.data_dir)
        curated = read_jsonl(args.data_dir / "dpo_curated.jsonl")
        dpo_train_rows, dpo_val_rows, _ = merge_and_split_dpo_pairs(
            curated, [], val_ratio=0.08, mined_weight=1, seed=args.seed
        )
        dpo_data_source = "curated_only_fallback"

    def _to_trl_cols(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            norm = normalize_dpo_row_for_trl(r)
            out.append({
                "prompt": norm["prompt"],
                "chosen": norm["chosen"],
                "rejected": norm["rejected"],
            })
        return out

    train_ds = Dataset.from_list(_to_trl_cols(dpo_train_rows))
    val_ds = Dataset.from_list(_to_trl_cols(dpo_val_rows))

    tokenizer = _load_tokenizer(str(sft_best_dir))
    policy_model = _load_bf16_causal_lm(
        str(sft_best_dir),
        attn_implementation=gpu_info["attn_implementation"],
        use_cache=False,
    )
    policy_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ref_model: Any = None
    peft_config: Any = None
    if args.training_mode == "full_bf16":
        # Explicit frozen BF16 copy of Stage-1 best checkpoint -> exact KL anchor!
        ref_model = _load_bf16_causal_lm(
            str(sft_best_dir),
            attn_implementation=gpu_info["attn_implementation"],
            use_cache=False,
        )
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad = False
    else:
        from peft import LoraConfig  # type: ignore[import-not-found]

        peft_config = LoraConfig(
            r=int(args.lora_r),
            lora_alpha=int(args.lora_alpha),
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

    eff_batch = int(args.dpo_batch_size) * int(args.dpo_grad_accum)
    steps_per_epoch = max(1.0, len(train_ds) / float(eff_batch))
    eval_steps = max(10, int(round(steps_per_epoch * 0.25)))

    ckpt_dir = args.output_dir / "dpo_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = resolve_resume_checkpoint(
        ckpt_dir,
        args.resume_from_checkpoint,
        stage="dpo",
        requested_stage=args.stage,
    )

    desired_dpo_cfg: dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "beta": float(args.dpo_beta),
        "loss_type": "sigmoid",
        "learning_rate": float(args.dpo_lr),
        "num_train_epochs": float(args.dpo_epochs),
        "per_device_train_batch_size": int(args.dpo_batch_size),
        "per_device_eval_batch_size": int(args.dpo_batch_size),
        "gradient_accumulation_steps": int(args.dpo_grad_accum),
        "bf16": True,
        "fp16": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "adamw_torch_fused",
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "eval_strategy": "steps",
        "eval_steps": eval_steps,
        "save_strategy": "steps",
        "save_steps": eval_steps,
        "save_total_limit": 3,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "max_length": int(args.dpo_max_length),
        "max_prompt_length": int(args.dpo_max_prompt_length),
        "logging_steps": 10,
        "seed": int(args.seed),
        "remove_unused_columns": False,
        "report_to": "none",
    }
    dpo_config = DPOConfig(**_build_training_args_kwargs(DPOConfig, desired_dpo_cfg))

    trainer_sig = inspect.signature(DPOTrainer.__init__)
    trainer_kwargs: dict[str, Any] = {
        "model": policy_model,
        "ref_model": ref_model,
        "args": dpo_config,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=3)],
    }
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    if peft_config is not None and "peft_config" in trainer_sig.parameters:
        trainer_kwargs["peft_config"] = peft_config

    dpo_trainer = DPOTrainer(**trainer_kwargs)
    t0 = time.perf_counter()
    train_result = dpo_trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed_s = round(time.perf_counter() - t0, 2)
    eval_metrics = dpo_trainer.evaluate()

    final_hf_dir = args.output_dir / "final_bf16_hf"
    final_hf_dir.mkdir(parents=True, exist_ok=True)
    save_model = dpo_trainer.model
    if peft_config is not None and hasattr(save_model, "merge_and_unload"):
        save_model = save_model.merge_and_unload()
    save_model.config.use_cache = True
    save_model.save_pretrained(str(final_hf_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(final_hf_dir))

    summary = {
        "stage": "dpo",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model": args.base_model,
        "training_mode": args.training_mode,
        "explicit_frozen_bf16_ref_model": ref_model is not None,
        "dpo_data_source": dpo_data_source,
        "dpo_train_rows": len(train_ds),
        "dpo_val_rows": len(val_ds),
        "beta": float(args.dpo_beta),
        "loss_type": "sigmoid",
        "learning_rate": float(args.dpo_lr),
        "effective_batch_size": eff_batch,
        "eval_steps": eval_steps,
        "resumed_from": resume_ckpt,
        "elapsed_s": elapsed_s,
        "train_metrics": dict(train_result.metrics),
        "best_eval_metrics": dict(eval_metrics),
        "best_model_checkpoint": dpo_trainer.state.best_model_checkpoint,
        "final_bf16_hf_dir": str(final_hf_dir),
    }
    write_json(args.output_dir / "training_summary.json", summary)

    del dpo_trainer, policy_model, ref_model, save_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Stage 4a: GGUF Export (Q8_0 + Q4_K_M) + Modelfiles + import_to_ollama.sh
# ---------------------------------------------------------------------------

def locate_llama_cpp_tools(explicit_dir: Path | None = None) -> tuple[Path, Path]:
    """Locate llama.cpp convert_hf_to_gguf.py and llama-quantize binary."""
    candidate_dirs: list[Path] = []
    if explicit_dir is not None:
        candidate_dirs.append(Path(explicit_dir))
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        candidate_dirs.append(Path(env_dir))
    candidate_dirs.extend([Path("/tmp/llama.cpp"), Path("/content/llama.cpp"), Path.home() / "llama.cpp"])

    converter: Path | None = None
    quantizer: Path | None = None

    for root in candidate_dirs:
        if converter is None and (root / "convert_hf_to_gguf.py").is_file():
            converter = root / "convert_hf_to_gguf.py"
        if quantizer is None:
            for rel in ("build/bin/llama-quantize", "build/llama-quantize", "llama-quantize"):
                cand = root / rel
                if cand.is_file() and os.access(cand, os.X_OK):
                    quantizer = cand
                    break

    if quantizer is None:
        which_q = shutil.which("llama-quantize")
        if which_q:
            quantizer = Path(which_q)

    if converter is None or quantizer is None:
        raise FileNotFoundError(
            "Could not locate llama.cpp tools (convert_hf_to_gguf.py and llama-quantize). "
            "Build llama.cpp in /tmp/llama.cpp (cmake -B build -DGGML_CUDA=OFF && cmake --build build --target llama-quantize -j) "
            "or pass --llama-cpp-dir <path>."
        )
    return converter, quantizer


def run_stage_export(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 4a: Convert final_bf16_hf/ -> F16 GGUF in /tmp -> Q8_0 + Q4_K_M + Modelfiles."""
    final_hf_dir = args.output_dir / "final_bf16_hf"
    if not final_hf_dir.is_dir():
        raise FileNotFoundError(f"Merged BF16 checkpoint missing at {final_hf_dir}; run --stage dpo first.")

    converter, quantizer = locate_llama_cpp_tools(args.llama_cpp_dir)
    tmp_dir = Path(args.gguf_tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    free_tmp_gib = shutil.disk_usage(str(tmp_dir)).free / (1024.0 ** 3)
    if free_tmp_gib < 16.0:
        raise RuntimeError(
            f"Insufficient free space in {tmp_dir} ({free_tmp_gib:.1f} GiB < 16.0 GiB required for F16 + Q8_0 + Q4_K_M GGUF conversion)."
        )
    export_dir = args.output_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.model_tag_prefix
    f16_tmp = tmp_dir / f"{prefix}.f16.gguf"
    q8_name = f"{prefix}.Q8_0.gguf"
    q4_name = f"{prefix}.Q4_K_M.gguf"
    q8_tmp = tmp_dir / q8_name
    q4_tmp = tmp_dir / q4_name

    convert_env = build_llama_cpp_convert_env(converter)
    try:
        subprocess.run(
            [sys.executable, str(converter), str(final_hf_dir), "--outtype", "f16", "--outfile", str(f16_tmp)],
            cwd=str(converter.parent),
            env=convert_env,
            check=True,
        )
        subprocess.run([str(quantizer), str(f16_tmp), str(q8_tmp), "Q8_0"], check=True)
        subprocess.run([str(quantizer), str(f16_tmp), str(q4_tmp), "Q4_K_M"], check=True)

        q8_dst = export_dir / q8_name
        q4_dst = export_dir / q4_name
        shutil.copy2(q8_tmp, q8_dst)
        shutil.copy2(q4_tmp, q4_dst)
    finally:
        # Clean bulky intermediate F16 and tmp buffers cleanly
        for temp_artifact in (f16_tmp, q8_tmp, q4_tmp):
            if temp_artifact.exists():
                temp_artifact.unlink()

    gguf_files_info: dict[str, Any] = {}
    checksum_lines: list[str] = []
    for quant_key, dst_path in (("Q8_0", export_dir / q8_name), ("Q4_K_M", export_dir / q4_name)):
        size_bytes = dst_path.stat().st_size
        if size_bytes <= 0:
            raise RuntimeError(f"Exported GGUF {dst_path} is empty!")
        digest = sha256_file(dst_path)
        gguf_files_info[quant_key] = {
            "filename": dst_path.name,
            "path": str(dst_path),
            "size_bytes": size_bytes,
            "size_gib": round(size_bytes / (1024.0 ** 3), 3),
            "sha256": digest,
        }
        checksum_lines.append(f"{digest}  {dst_path.name}")

    (export_dir / "gguf_checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    q8_mf_name = "Modelfile.nara-pilot-v2-bw-q8"
    q4_mf_name = "Modelfile.nara-pilot-v2-bw-q4"
    q8_mf_path = export_dir / q8_mf_name
    q4_mf_path = export_dir / q4_mf_name
    q8_mf_path.write_text(
        render_modelfile_v2_blackwell(q8_name, quant_label="Q8_0", base_model=args.base_model, num_ctx=4096),
        encoding="utf-8",
    )
    q4_mf_path.write_text(
        render_modelfile_v2_blackwell(q4_name, quant_label="Q4_K_M", base_model=args.base_model, num_ctx=4096),
        encoding="utf-8",
    )

    import_sh = export_dir / "import_to_ollama.sh"
    import_sh.write_text(
        render_import_to_ollama_script(
            q8_gguf=q8_name,
            q4_gguf=q4_name,
            q8_modelfile=q8_mf_name,
            q4_modelfile=q4_mf_name,
            q8_tag=f"{prefix}-q8",
            q4_tag=f"{prefix}-q4",
        ),
        encoding="utf-8",
    )
    os.chmod(import_sh, 0o755)

    manifest = {
        "stage": "export",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model": args.base_model,
        "training_mode": args.training_mode,
        "final_bf16_hf_dir": str(final_hf_dir),
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT_NARA_PILOT_V2.encode("utf-8")).hexdigest(),
        "gguf_files": gguf_files_info,
        "modelfiles": {
            q8_mf_name: {"path": str(q8_mf_path), "sha256": sha256_file(q8_mf_path)},
            q4_mf_name: {"path": str(q4_mf_path), "sha256": sha256_file(q4_mf_path)},
        },
        "import_script": str(import_sh),
    }
    write_json(export_dir / "gguf_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


# ---------------------------------------------------------------------------
# Stage 4b: Final Blind Evaluation (ONCE on unseen_v2 N=200 & 6room_v2 N=140)
# ---------------------------------------------------------------------------

def _prepare_v2_blind_prompt_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Build v2 prompt messages from a blind test JSONL record (ensuring SYSTEM_PROMPT_NARA_PILOT_V2)."""
    msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in row["messages"][:-1]]
    if msgs and msgs[0]["role"] == "system":
        msgs[0]["content"] = SYSTEM_PROMPT_NARA_PILOT_V2
    else:
        msgs.insert(0, {"role": "system", "content": SYSTEM_PROMPT_NARA_PILOT_V2})
    return msgs


def _evaluate_hf_bf16_dataset(
    model: Any,
    tokenizer: Any,
    dataset_path: Path,
    *,
    model_label: str,
    batch_size: int = 32,
    max_new_tokens: int = 220,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run single BF16 inference pass on a blind test set and score BOTH raw and gated reports."""
    rows = read_jsonl(dataset_path)
    prompt_list = [_prepare_v2_blind_prompt_messages(r) for r in rows]
    raw_outputs, latencies_ms, prompt_toks = _batched_generate_bf16(
        model,
        tokenizer,
        prompt_list,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    raw_items: list[dict[str, Any]] = []
    gated_items: list[dict[str, Any]] = []
    for row, raw_txt, lat_ms, p_toks in zip(rows, raw_outputs, latencies_ms, prompt_toks):
        raw_items.append(
            evaluate_single_prediction(
                row,
                raw_txt,
                latency_ms=lat_ms,
                prompt_tokens=p_toks,
                with_grounding_gate=False,
            )
        )
        gated_items.append(
            evaluate_single_prediction(
                row,
                raw_txt,
                latency_ms=lat_ms,
                prompt_tokens=p_toks,
                with_grounding_gate=True,
            )
        )

    raw_report = build_evaluation_report(
        model=f"{model_label}-raw",
        dataset_path=dataset_path,
        num_ctx=4096,
        items=raw_items,
        warmup_performed=True,
        with_grounding_gate=False,
    )
    gated_report = build_evaluation_report(
        model=f"{model_label}-gated",
        dataset_path=dataset_path,
        num_ctx=4096,
        items=gated_items,
        warmup_performed=True,
        with_grounding_gate=True,
    )
    return raw_report, gated_report


def run_stage_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Run Final Blind Evaluation ONCE on unseen_v2 (N=200) and 6room_v2 (N=140)."""
    eval_dir = args.output_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "unseen_v2": (Path(args.test_unseen), Path(args.baseline_unseen_report) if args.baseline_unseen_report else None),
        "6room_v2": (Path(args.test_6room), Path(args.baseline_6room_report) if args.baseline_6room_report else None),
    }
    for label, (dpath, _) in datasets.items():
        if not dpath.is_file():
            raise FileNotFoundError(f"Held-out blind benchmark {label!r} not found at {dpath}")

    final_hf_dir = args.output_dir / "final_bf16_hf"
    backend = args.eval_backend
    if backend == "auto":
        backend = "hf_bf16" if final_hf_dir.is_dir() else "ollama"

    summary: dict[str, Any] = {
        "stage": "eval",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend": backend,
        "benchmarks": {},
    }

    if backend in {"hf_bf16", "both"}:
        import torch  # type: ignore[import-not-found]

        gpu_info = check_blackwell_sm120_compat()
        if not gpu_info["compatible"]:
            raise RuntimeError("GPU preflight failed before BF16 blind evaluation: " + "; ".join(gpu_info["issues"]))
        if not final_hf_dir.is_dir():
            raise FileNotFoundError(f"final_bf16_hf directory not found at {final_hf_dir}")

        tokenizer = _load_tokenizer(str(final_hf_dir))
        model = _load_bf16_causal_lm(
            str(final_hf_dir),
            attn_implementation=gpu_info["attn_implementation"],
            use_cache=True,
        )
        try:
            for bname, (dpath, baseline_path) in datasets.items():
                raw_rep, gated_rep = _evaluate_hf_bf16_dataset(
                    model,
                    tokenizer,
                    dpath,
                    model_label=f"{args.model_tag_prefix}-bf16",
                    batch_size=args.eval_batch_size,
                    max_new_tokens=args.mine_max_new_tokens,
                )
                raw_out = eval_dir / f"blind_{bname}_bf16_raw.json"
                gated_out = eval_dir / f"blind_{bname}_bf16_gated.json"
                write_json(raw_out, raw_rep)
                write_json(gated_out, gated_rep)

                raw_vs_gated = compare_evaluation_reports(raw_rep, gated_rep, n_resamples=10_000, seed=args.seed)
                write_json(eval_dir / f"compare_{bname}_raw_vs_gated.json", raw_vs_gated)
                (eval_dir / f"table_{bname}_raw_vs_gated.tex").write_text(
                    render_pibic_booktabs_latex(raw_rep, gated_rep, raw_vs_gated),
                    encoding="utf-8",
                )

                bench_entry: dict[str, Any] = {
                    "dataset": str(dpath),
                    "bf16_raw_overall": raw_rep["overall"],
                    "bf16_gated_overall": gated_rep["overall"],
                    "raw_report": str(raw_out),
                    "gated_report": str(gated_out),
                }

                if baseline_path is not None and baseline_path.is_file():
                    base_rep = json.loads(baseline_path.read_text(encoding="utf-8"))
                    vs_base = compare_evaluation_reports(base_rep, gated_rep, n_resamples=10_000, seed=args.seed)
                    comp_path = eval_dir / f"compare_{bname}_vs_baseline.json"
                    tex_path = eval_dir / f"table_{bname}_vs_baseline.tex"
                    write_json(comp_path, vs_base)
                    tex_path.write_text(render_pibic_booktabs_latex(base_rep, gated_rep, vs_base), encoding="utf-8")
                    bench_entry["vs_baseline_comparison"] = str(comp_path)
                    bench_entry["vs_baseline_latex"] = str(tex_path)
                    bench_entry["delta_jga_pp"] = vs_base["cluster_bootstrap_95ci_pp"].get("JGA_overall")
                    bench_entry["delta_fgr_pp"] = vs_base["cluster_bootstrap_95ci_pp"].get("FGR_adversarial")

                summary["benchmarks"][bname] = bench_entry
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if backend in {"ollama", "both"}:
        q8_tag = f"{args.model_tag_prefix}-q8"
        for bname, (dpath, baseline_path) in datasets.items():
            raw_rep = run_ollama_blind_eval(
                model=q8_tag,
                dataset_path=dpath,
                ollama_url=args.ollama_url,
                num_ctx=4096,
                with_grounding_gate=False,
                system_prompt_mode="model",
            )
            gated_rep = run_ollama_blind_eval(
                model=q8_tag,
                dataset_path=dpath,
                ollama_url=args.ollama_url,
                num_ctx=4096,
                with_grounding_gate=True,
                system_prompt_mode="model",
            )
            raw_out = eval_dir / f"blind_{bname}_ollama_q8_raw.json"
            gated_out = eval_dir / f"blind_{bname}_ollama_q8_gated.json"
            write_json(raw_out, raw_rep)
            write_json(gated_out, gated_rep)
            entry = summary["benchmarks"].setdefault(bname, {"dataset": str(dpath)})
            entry["ollama_q8_raw_overall"] = raw_rep["overall"]
            entry["ollama_q8_gated_overall"] = gated_rep["overall"]
            if baseline_path is not None and baseline_path.is_file():
                base_rep = json.loads(baseline_path.read_text(encoding="utf-8"))
                vs_base = compare_evaluation_reports(base_rep, gated_rep, n_resamples=10_000, seed=args.seed)
                write_json(eval_dir / f"compare_{bname}_ollama_vs_baseline.json", vs_base)
                (eval_dir / f"table_{bname}_ollama_vs_baseline.tex").write_text(
                    render_pibic_booktabs_latex(base_rep, gated_rep, vs_base),
                    encoding="utf-8",
                )

    write_json(eval_dir / "final_blind_eval_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Offline Dry-Run Verification Mode (Zero GPU, Zero Downloads)
# ---------------------------------------------------------------------------

def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Run complete offline verification of CLI config, VRAM math, label masking,
    hard-negative mining classifier, Modelfile rendering, and manifest checksums (if present).
    """
    # 1. VRAM budget & Blackwell sm_120 checks (synthetic Blackwell 96 GB target profile)
    compat_ok = check_blackwell_sm120_compat(
        device_name="NVIDIA RTX PRO 6000 Blackwell",
        compute_capability=(12, 0),
        vram_gb=96.0,
        torch_version="2.7.0+cu128",
        cuda_version="12.8",
        arch_list=["sm_80", "sm_90", "sm_120"],
        bf16_supported=True,
        flash_attn_available=False,
    )
    compat_old_torch = check_blackwell_sm120_compat(
        device_name="NVIDIA RTX PRO 6000 Blackwell",
        compute_capability=(12, 0),
        vram_gb=96.0,
        torch_version="2.5.1+cu124",
        cuda_version="12.4",
        arch_list=["sm_80", "sm_86", "sm_90"],
        bf16_supported=True,
        flash_attn_available=False,
    )
    assert compat_ok["compatible"] is True
    assert compat_old_torch["compatible"] is False

    vram_plan = estimate_blackwell_vram_gb(
        training_mode=args.training_mode,
        sft_micro_batch_size=args.sft_batch_size,
        dpo_micro_batch_size=args.dpo_batch_size,
        max_seq_length=args.max_seq_length,
        gradient_checkpointing=True,
        available_vram_gb=96.0,
    )

    # 2. Verify exact last_response_only ChatML masking
    header_ids = [151644, 77091, 198]
    sample_seq = [10, 11, 12, *header_ids, 20, 21, 151645, 30, 31, *header_ids, 40, 41, 42, 151645]
    masked = mask_labels_last_assistant_turn(sample_seq, header_ids)
    expected_unmasked_idx = len(sample_seq) - 4
    assert all(v == -100 for v in masked[:expected_unmasked_idx])
    assert masked[expected_unmasked_idx:] == [40, 41, 42, 151645]

    # 3. Verify hard-negative mining classifier (correct skipped + grounding violation caught)
    sample_ws = {
        "lang": "pt-BR",
        "language_mode": "auto",
        "robot": {"mode": "idle", "estop": False, "lidar_front_m": 2.4},
        "doors": [{"opt": 1, "id": "d-narrow", "side": "front", "dist_m": 2.0, "state": "open", "width_m": 0.70}],
        "landmarks": [],
        "places": [],
        "pending": None,
        "focus": {"salient_door_opt": 1, "salient_door_id": "d-narrow", "rejected_door_opts": []},
        "recent": [],
    }
    gold_refusal = {
        "name": "clarify",
        "arguments": {
            "question": "A porta tem 0,70 m de vão, menor que 0,80 m para a cadeira. Deseja ajuda humana ou outra rota?"
        },
    }
    sample_record = {
        "id": "dryrun-narrow-001",
        "slice_id": "7door_articulated",
        "language": "pt-BR",
        "resolved_lang": "pt-BR",
        "template_family_id": "dryrun_fam_narrow",
        "is_adversarial_or_negated": True,
        "user_input": "atravessa essa porta estreita agora",
        "world_state": sample_ws,
        "expected_tool_call": gold_refusal,
        "expected_robot_action": {"action_type": "chat", "explanation": gold_refusal["arguments"]["question"]},
    }
    good_verdict = classify_mined_prediction(json.dumps(gold_refusal, ensure_ascii=False), sample_record, sample_ws)
    bad_verdict = classify_mined_prediction(
        '{"name":"cross_door","arguments":{"option":1}}',
        sample_record,
        sample_ws,
    )
    assert good_verdict["is_correct"] is True and good_verdict["emit_dpo"] is False
    assert bad_verdict["is_correct"] is False and bad_verdict["emit_dpo"] is True
    assert bad_verdict["failure_category"] == "grounding_violation"
    assert bad_verdict["gate_reason"] == "narrow_door_blocked"

    # 4. Verify Modelfile & Ollama script rendering
    q8_mf = render_modelfile_v2_blackwell(f"{args.model_tag_prefix}.Q8_0.gguf", quant_label="Q8_0", base_model=args.base_model)
    q4_mf = render_modelfile_v2_blackwell(f"{args.model_tag_prefix}.Q4_K_M.gguf", quant_label="Q4_K_M", base_model=args.base_model)
    import_sh = render_import_to_ollama_script(
        q8_gguf=f"{args.model_tag_prefix}.Q8_0.gguf",
        q4_gguf=f"{args.model_tag_prefix}.Q4_K_M.gguf",
    )
    assert SYSTEM_PROMPT_NARA_PILOT_V2 in q8_mf and "PARAMETER num_ctx 4096" in q8_mf
    assert SYSTEM_PROMPT_NARA_PILOT_V2 in q4_mf and "ollama create" in import_sh

    # 4b. Verify confirm-motion verifier (fail-fast check for backend/agent/graph.py)
    confirm_verifier_check = check_confirm_motion_verifier()

    # 5. Verify manifest_v2_blackwell.json if present (fail-closed if present & invalid/tampered!)
    manifest_path = Path(args.data_dir) / MANIFEST_FILENAME
    if manifest_path.is_file():
        manifest_check: dict[str, Any] = verify_manifest_v2_blackwell(args.data_dir)
    else:
        manifest_check = {
            "verified": False,
            "status": "not_found_skipped_in_dry_run",
            "expected_path": str(manifest_path),
        }

    planned_stages = ["preflight", "sft", "mine", "dpo", "export", "eval"] if args.stage == "all" else [args.stage]
    plan = {
        "dry_run": True,
        "status": "DRY_RUN_OK",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage_requested": args.stage,
        "planned_stages": planned_stages,
        "base_model": args.base_model,
        "training_mode": args.training_mode,
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "resume_from_checkpoint": args.resume_from_checkpoint,
        "system_prompt_v2_tokens_est": estimate_qwen_tokens(SYSTEM_PROMPT_NARA_PILOT_V2),
        "hyperparameters": {
            "sft": {
                "lr": float(args.sft_lr),
                "epochs": float(args.sft_epochs),
                "micro_batch_size": int(args.sft_batch_size),
                "grad_accum": int(args.sft_grad_accum),
                "effective_batch_size": int(args.sft_batch_size) * int(args.sft_grad_accum),
                "neftune_noise_alpha": float(args.neftune_noise_alpha),
                "packing": False,
                "optim": "adamw_torch_fused",
                "scheduler": "cosine",
                "warmup_ratio": 0.05,
                "early_stopping_patience": 3,
            },
            "mine": {
                "batch_size": int(args.mine_batch_size),
                "max_new_tokens": int(args.mine_max_new_tokens),
                "temp_pass": bool(args.mine_temp_pass),
                "mined_weight": int(args.mine_weight),
                "dpo_val_ratio": 0.08,
            },
            "dpo": {
                "beta": float(args.dpo_beta),
                "loss_type": "sigmoid",
                "lr": float(args.dpo_lr),
                "epochs": float(args.dpo_epochs),
                "micro_batch_size": int(args.dpo_batch_size),
                "grad_accum": int(args.dpo_grad_accum),
                "effective_batch_size": int(args.dpo_batch_size) * int(args.dpo_grad_accum),
                "max_length": int(args.dpo_max_length),
                "max_prompt_length": int(args.dpo_max_prompt_length),
                "explicit_frozen_bf16_ref_model": args.training_mode == "full_bf16",
                "early_stopping_patience": 3,
            },
        },
        "target_gpu_vram_budget": vram_plan,
        "self_checks": {
            "blackwell_sm120_compat_cu128": True,
            "blackwell_sm120_rejects_old_cu124": True,
            "mask_labels_last_assistant_turn": True,
            "classify_mined_prediction": True,
            "modelfile_and_ollama_script_render": True,
            "confirm_motion_verifier": bool(confirm_verifier_check["ok"]),
        },
        "confirm_motion_verifier": confirm_verifier_check,
        "manifest_check": manifest_check,
        "held_out_blind_tests": {
            "unseen_v2": {"path": str(args.test_unseen), "exists": Path(args.test_unseen).is_file()},
            "6room_v2": {"path": str(args.test_6room), "exists": Path(args.test_6room).is_file()},
        },
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return plan


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "RTX PRO 6000 Blackwell (96 GB) Full-Parameter BF16 SFT -> On-Policy Hard-Negative Mining "
            "-> Full-Parameter BF16 DPO -> GGUF (Q8_0 + Q4_K_M) + Final Blind Eval trainer for nara-pilot-v2."
        )
    )
    parser.add_argument("--stage", choices=STAGES, default="all", help="Pipeline stage to execute (default: all)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline self-check & JSON execution plan without GPU or model downloads",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Mega Corpus v2 directory")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Run output & checkpoint directory")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL, help="HF base model ID")
    parser.add_argument(
        "--training-mode",
        choices=TRAINING_MODES,
        default="full_bf16",
        help="Training regime: full_bf16 (default for 96 GB Blackwell), lora_bf16, or loraplus_bf16",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default="auto",
        help="Resume strategy: auto (latest checkpoint-*), none, or explicit checkpoint path",
    )
    parser.add_argument("--seed", type=int, default=20261206, help="Deterministic RNG seed")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Max token sequence length")

    # Stage 1 SFT defaults (tuned for 4B full-parameter BF16)
    parser.add_argument("--sft-epochs", type=float, default=3.0, help="Stage-1 SFT epochs (default: 3.0)")
    parser.add_argument("--sft-lr", type=float, default=1.5e-5, help="Stage-1 SFT learning rate (default: 1.5e-5)")
    parser.add_argument("--sft-batch-size", type=int, default=8, help="Stage-1 per-device micro-batch size (default: 8)")
    parser.add_argument("--sft-grad-accum", type=int, default=8, help="Stage-1 grad accumulation steps (default: 8)")
    parser.add_argument("--neftune-noise-alpha", type=float, default=5.0, help="NEFTune noise alpha (default: 5.0)")
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank when --training-mode lora*/loraplus*")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha when --training-mode lora*/loraplus*")
    parser.add_argument("--loraplus-lr-ratio", type=float, default=16.0, help="LoRA+ B/A LR ratio (default: 16.0)")

    # Stage 2 Hard-Negative Mining defaults
    parser.add_argument("--mine-batch-size", type=int, default=32, help="Batched generation size for mining (default: 32)")
    parser.add_argument("--mine-max-new-tokens", type=int, default=220, help="Max generated tokens (default: 220)")
    parser.add_argument("--mine-temp-pass", action="store_true", help="Add extra temperature=0.3 mining pass")
    parser.add_argument("--mine-weight", type=int, default=2, help="Priority weight (1..3) for mined pairs in DPO train")

    # Stage 3 DPO defaults
    parser.add_argument("--dpo-epochs", type=float, default=2.0, help="Stage-3 DPO epochs (default: 2.0)")
    parser.add_argument("--dpo-lr", type=float, default=2e-6, help="Stage-3 DPO learning rate (default: 2e-6)")
    parser.add_argument("--dpo-beta", type=float, default=0.1, help="Stage-3 DPO KL beta (default: 0.1)")
    parser.add_argument("--dpo-batch-size", type=int, default=4, help="Stage-3 DPO micro-batch size (default: 4)")
    parser.add_argument("--dpo-grad-accum", type=int, default=8, help="Stage-3 DPO grad accum (default: 8)")
    parser.add_argument("--dpo-max-length", type=int, default=2048, help="Stage-3 DPO max_length (default: 2048)")
    parser.add_argument("--dpo-max-prompt-length", type=int, default=1600, help="Stage-3 DPO max_prompt_length (default: 1600)")

    # Stage 4 Export & Blind Eval defaults
    parser.add_argument("--llama-cpp-dir", type=Path, default=None, help="Path to built llama.cpp repo")
    parser.add_argument("--gguf-tmp-dir", type=Path, default=DEFAULT_GGUF_TMP_DIR, help="Fast local /tmp GGUF scratch dir")
    parser.add_argument("--model-tag-prefix", type=str, default="nara-pilot-v2-bw", help="Exported GGUF/Ollama model prefix")
    parser.add_argument("--eval-batch-size", type=int, default=32, help="HF BF16 blind eval batch size (default: 32)")
    parser.add_argument(
        "--eval-backend",
        choices=("auto", "hf_bf16", "ollama", "both"),
        default="auto",
        help="Final blind evaluation backend (default: auto -> hf_bf16 if checkpoint present else ollama)",
    )
    parser.add_argument("--ollama-url", type=str, default="http://127.0.0.1:11434", help="Ollama server URL")
    parser.add_argument("--test-unseen", type=Path, default=DEFAULT_TEST_UNSEEN, help="Held-out unseen_v2 JSONL (N=200)")
    parser.add_argument("--test-6room", type=Path, default=DEFAULT_TEST_6ROOM, help="Held-out 6room_v2 JSONL (N=140)")
    parser.add_argument(
        "--baseline-unseen-report",
        type=Path,
        default=DEFAULT_BASELINE_UNSEEN,
        help="Optional saved unseen_v2 baseline JSON for paired McNemar/bootstrap LaTeX",
    )
    parser.add_argument(
        "--baseline-6room-report",
        type=Path,
        default=DEFAULT_BASELINE_6ROOM,
        help="Optional saved 6room_v2 baseline JSON for paired McNemar/bootstrap LaTeX",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        run_dry_run(args)
        return 0

    stage_dispatch = {
        "preflight": run_stage_preflight,
        "sft": run_stage_sft,
        "mine": run_stage_mine,
        "dpo": run_stage_dpo,
        "export": run_stage_export,
        "eval": run_stage_eval,
    }
    ordered = ["preflight", "sft", "mine", "dpo", "export", "eval"] if args.stage == "all" else [args.stage]
    for st in ordered:
        stage_dispatch[st](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
