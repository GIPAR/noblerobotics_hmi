#!/usr/bin/env python3
"""Closed-Loop v3 DAgger Trainer CLI for NobleNARA-HMI (Blackwell 96 GB / H100 / A100 / L4).

Reuses the proven pure PyTorch + HuggingFace + TRL Full-BF16 / LoRA-BF16 5-stage engine
from ``tools/finetune/train_nara_pilot_v2_blackwell.py`` (READ-ONLY) while binding cleanly
to ``data/finetune/v3_closed_loop/`` and ``manifest_v3_closed_loop.json``:
- Fail-closed verification of SHA-256 checksums, ``zero_leakage_ok == True``,
  ``door_shortcut_eliminated == True``, and held-out benchmark SHA-256 digests.
- Supports ``--training-mode auto|full_bf16|lora_bf16|loraplus_bf16`` (``auto`` picks
  ``full_bf16`` on >=72 GiB GPUs like RTX PRO 6000 Blackwell 96 GB / H100 / A100 80 GB,
  and ``lora_bf16`` on A100 40 GB / L4 24 GB).
- Exports ``nara-pilot-v3-cl-{q8,q4}`` GGUFs + Modelfiles + ``import_to_ollama.sh``.

Offline dry-run (zero GPU / zero downloads):
    python3 tools/finetune/train_nara_pilot_v3_closed_loop.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.finetune import train_nara_pilot_v2_blackwell as v2_trainer

_ORIG_VERIFY_MANIFEST_V2 = v2_trainer.verify_manifest_v2_blackwell

DEFAULT_DATA_DIR: Path = REPO_ROOT / "data/finetune/v3_closed_loop"
DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "runs/nara_pilot_v3_closed_loop"
DEFAULT_GGUF_TMP_DIR: Path = Path("/tmp/nara_pilot_v3_gguf_build")
MANIFEST_FILENAME: str = "manifest_v3_closed_loop.json"
DEFAULT_MODEL_TAG_PREFIX: str = "nara-pilot-v3-cl"
DEFAULT_SEED: int = 20261207
V3_TRAINING_MODES: tuple[str, ...] = ("auto", *v2_trainer.TRAINING_MODES)

DEFAULT_LR_BY_MODE: dict[str, tuple[float, float]] = {
    "full_bf16": (1.5e-5, 2.0e-6),
    "lora_bf16": (1.0e-4, 5.0e-6),
    "loraplus_bf16": (1.0e-4, 5.0e-6),
}


def resolve_v3_default_lrs(training_mode: str) -> tuple[float, float]:
    """Return canonical (sft_lr, dpo_lr) defaults for resolved training_mode."""
    if training_mode not in DEFAULT_LR_BY_MODE:
        raise ValueError(f"Unsupported resolved training mode: {training_mode!r}")
    return DEFAULT_LR_BY_MODE[training_mode]


def resolve_v3_training_mode(requested_mode: str, *, dry_run: bool = False) -> str:
    """Resolve 'auto' to 'full_bf16' (>=72 GiB VRAM) or 'lora_bf16' (<72 GiB VRAM)."""
    if requested_mode != "auto":
        if requested_mode not in v2_trainer.TRAINING_MODES:
            raise ValueError(f"Unsupported training mode: {requested_mode!r}")
        return requested_mode
    if dry_run:
        return "full_bf16"
    compat = v2_trainer.check_blackwell_sm120_compat()
    vram_gb = float(compat.get("vram_gb") or 0.0)
    return "full_bf16" if vram_gb >= 72.0 else "lora_bf16"


def verify_manifest_v3_closed_loop(
    data_dir: Path,
    *,
    manifest_name: str = MANIFEST_FILENAME,
    required_files: Sequence[str] = v2_trainer.REQUIRED_V2_FILES,
) -> dict[str, Any]:
    """Fail-closed SHA-256, zero_leakage_ok, and door_shortcut_eliminated check for v3."""
    base_res = _ORIG_VERIFY_MANIFEST_V2(
        data_dir,
        manifest_name=manifest_name,
        required_files=required_files,
    )
    manifest_path = Path(data_dir) / manifest_name
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("door_shortcut_eliminated") is not True:
        raise ValueError(
            f"Fail-closed: {manifest_path} door_shortcut_eliminated={manifest.get('door_shortcut_eliminated')!r} (expected True)!"
        )
    door_audit = manifest.get("door_count_balance_audit")
    if not isinstance(door_audit, dict) or door_audit.get("door_shortcut_eliminated") is not True:
        raise ValueError(
            f"Fail-closed: {manifest_path} missing passing door_count_balance_audit.door_shortcut_eliminated!"
        )

    counts = manifest.get("counts") or {}
    return {
        **base_res,
        "schema_version": manifest.get("schema_version"),
        "door_shortcut_eliminated": True,
        "observed_min_bucket_ratios": door_audit.get("observed_min_bucket_ratios"),
        "dagger_sft_train": int(counts.get("dagger_sft_train", 0)),
        "dagger_dpo_curated": int(counts.get("dagger_dpo_curated", 0)),
    }


def build_v3_arg_parser() -> argparse.ArgumentParser:
    parser = v2_trainer.build_arg_parser()
    parser.description = (
        "Closed-Loop v3 DAgger Full-BF16 / LoRA-BF16 SFT -> On-Policy Mining -> DPO -> "
        "GGUF (Q8_0 + Q4_K_M) + Final Blind Eval trainer for nara-pilot-v3-cl."
    )
    for action in parser._actions:
        if action.dest == "data_dir":
            action.default = DEFAULT_DATA_DIR
            action.help = "Closed-Loop v3 dataset directory (default: data/finetune/v3_closed_loop)"
        elif action.dest == "output_dir":
            action.default = DEFAULT_OUTPUT_DIR
            action.help = "Run output & checkpoint directory (default: runs/nara_pilot_v3_closed_loop)"
        elif action.dest == "gguf_tmp_dir":
            action.default = DEFAULT_GGUF_TMP_DIR
        elif action.dest == "model_tag_prefix":
            action.default = DEFAULT_MODEL_TAG_PREFIX
        elif action.dest == "seed":
            action.default = DEFAULT_SEED
        elif action.dest == "training_mode":
            action.choices = V3_TRAINING_MODES
            action.default = "auto"
            action.help = "Training regime: auto (full_bf16 >=72GiB else lora_bf16), full_bf16, lora_bf16, loraplus_bf16"
        elif action.dest == "sft_lr":
            action.default = None
            action.help = "Stage-1 SFT learning rate (auto: 1.5e-5 full_bf16, 1.0e-4 lora_bf16/loraplus_bf16)"
        elif action.dest == "dpo_lr":
            action.default = None
            action.help = "Stage-3 DPO learning rate (auto: 2.0e-6 full_bf16, 5.0e-6 lora_bf16/loraplus_bf16)"
    return parser


def _bind_v3_manifest_hooks() -> tuple[str, Any]:
    orig_name = v2_trainer.MANIFEST_FILENAME
    orig_fn = v2_trainer.verify_manifest_v2_blackwell
    v2_trainer.MANIFEST_FILENAME = MANIFEST_FILENAME
    v2_trainer.verify_manifest_v2_blackwell = verify_manifest_v3_closed_loop  # type: ignore[assignment]
    return orig_name, orig_fn


def _restore_v2_manifest_hooks(orig_name: str, orig_fn: Any) -> None:
    v2_trainer.MANIFEST_FILENAME = orig_name
    v2_trainer.verify_manifest_v2_blackwell = orig_fn


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_v3_arg_parser()
    args = parser.parse_args(argv)
    resolved_mode = resolve_v3_training_mode(args.training_mode, dry_run=bool(args.dry_run))
    args.training_mode = resolved_mode
    default_sft_lr, default_dpo_lr = resolve_v3_default_lrs(resolved_mode)
    if args.sft_lr is None:
        args.sft_lr = default_sft_lr
    if args.dpo_lr is None:
        args.dpo_lr = default_dpo_lr

    orig_name, orig_fn = _bind_v3_manifest_hooks()
    try:
        if args.dry_run:
            v2_trainer.run_dry_run(args)
            return 0

        stage_dispatch = {
            "preflight": v2_trainer.run_stage_preflight,
            "sft": v2_trainer.run_stage_sft,
            "mine": v2_trainer.run_stage_mine,
            "dpo": v2_trainer.run_stage_dpo,
            "export": v2_trainer.run_stage_export,
            "eval": v2_trainer.run_stage_eval,
        }
        ordered = ["preflight", "sft", "mine", "dpo", "export", "eval"] if args.stage == "all" else [args.stage]
        for st in ordered:
            stage_dispatch[st](args)
        return 0
    finally:
        _restore_v2_manifest_hooks(orig_name, orig_fn)


if __name__ == "__main__":
    raise SystemExit(main())
