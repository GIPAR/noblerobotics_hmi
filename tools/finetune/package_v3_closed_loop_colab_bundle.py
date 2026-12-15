#!/usr/bin/env python3
"""Fail-closed Colab bundle packager for NobleNARA-HMI Closed-Loop v3 DAgger training.

Builds a clean, self-contained ``nara_v3_closed_loop_colab.zip`` containing ONLY:
  1. Minimal runtime/trainer/verifier source modules (``core/``, ``backend/agent/``, ``tools/finetune/``)
  2. Verified ``data/finetune/v3_closed_loop/`` splits + ``manifest_v3_closed_loop.json`` (+ ``raw_trajectories.jsonl``)
  3. Read-only copies of held-out blind evaluation benchmarks for Stage 4b ``--stage eval`` and ``--verify``
  4. An embedded ``bundle_manifest_v3_colab.json`` recording SHA-256 digests of every archived member.

Strictly read-only on all source files, frozen v2/G4 artifacts, and ``raw_trajectories.jsonl``.
Never bundles secrets (``.env``), ``.git/``, ``data/finetune/v2_blackwell/``, or frozen G4 eval outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.finetune.train_nara_pilot_v3_closed_loop import (  # noqa: E402
    DEFAULT_DATA_DIR as DEFAULT_V3_DATA_DIR,
    verify_manifest_v3_closed_loop,
)

DEFAULT_BUNDLE_OUTPUT = DEFAULT_V3_DATA_DIR / "nara_v3_closed_loop_colab.zip"
BUNDLE_MANIFEST_NAME = "bundle_manifest_v3_colab.json"
DETERMINISTIC_ZIP_DATE = (2026, 12, 7, 0, 0, 0)

REQUIRED_CODE_RELPATHS: tuple[str, ...] = (
    "core/nara_pilot_contract.py",
    "backend/__init__.py",
    "backend/agent/__init__.py",
    "backend/agent/context.py",
    "backend/agent/graph.py",
    "backend/agent/door_dialogue.py",
    "backend/agent/locale.py",
    "backend/agent/manual_door.py",
    "tools/finetune/schema_contract.py",
    "tools/finetune/eval_nara_chatbot.py",
    "tools/finetune/build_nara_dataset.py",
    "tools/finetune/build_nara_dataset_v2_mega.py",
    "tools/finetune/build_v3_closed_loop_dataset.py",
    "tools/finetune/train_nara_pilot_v2_blackwell.py",
    "tools/finetune/train_nara_pilot_v3_closed_loop.py",
    "tools/finetune/NARA_Pilot_v3_ClosedLoop_Colab.ipynb",
)

REQUIRED_DATASET_FILENAMES: tuple[str, ...] = (
    "sft_train.jsonl",
    "sft_val.jsonl",
    "dpo_curated.jsonl",
    "hard_mining_pool.jsonl",
    "manifest_v3_closed_loop.json",
)

OPTIONAL_DATASET_FILENAMES: tuple[str, ...] = (
    "raw_trajectories.jsonl",
)

REQUIRED_HELDOUT_RELPATHS: tuple[str, ...] = (
    "data/finetune/nara_pilot_test_unseen_v2.jsonl",
    "data/finetune/nara_pilot_test_6room_v2.jsonl",
    "data/finetune/nara_pilot_test_blind.jsonl",
)

FORBIDDEN_ARCHIVE_SUBSTRINGS: tuple[str, ...] = (
    ".env",
    ".git/",
    "data/finetune/v2_blackwell",
    "eval_6room_v2_",
    "NARA_Pilot_Colab_Ultra_FineTuning.ipynb",
    "__pycache__",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_archive_relpath(relpath: str) -> None:
    if not relpath or relpath.startswith("/") or ".." in Path(relpath).parts:
        raise ValueError(f"Unsafe archive member path: {relpath!r}")
    for bad in FORBIDDEN_ARCHIVE_SUBSTRINGS:
        if bad in relpath:
            raise ValueError(f"Forbidden archive member path ({bad!r}): {relpath!r}")


def collect_v3_colab_bundle_entries(
    *,
    repo_root: Path = REPO_ROOT,
    data_dir: Path = DEFAULT_V3_DATA_DIR,
    include_raw_trajectories: bool = True,
) -> tuple[list[tuple[str, Path]], dict[str, Any]]:
    """Fail-closed preflight and deterministic member collection for the v3 Colab bundle."""
    manifest_info = verify_manifest_v3_closed_loop(data_dir)
    if not manifest_info.get("verified"):
        raise RuntimeError(f"v3 manifest verification failed for {data_dir}")
    if not manifest_info.get("zero_leakage_ok"):
        raise RuntimeError(f"v3 manifest zero_leakage_ok is False in {data_dir}")
    if not manifest_info.get("door_shortcut_eliminated"):
        raise RuntimeError(f"v3 manifest door_shortcut_eliminated is False in {data_dir}")

    entries: list[tuple[str, Path]] = []
    missing: list[str] = []

    for rel in REQUIRED_CODE_RELPATHS:
        src = repo_root / rel
        if not src.is_file():
            missing.append(rel)
        else:
            _validate_archive_relpath(rel)
            entries.append((rel, src))

    for rel in REQUIRED_HELDOUT_RELPATHS:
        src = repo_root / rel
        if not src.is_file():
            missing.append(rel)
        else:
            _validate_archive_relpath(rel)
            entries.append((rel, src))

    for fname in REQUIRED_DATASET_FILENAMES:
        src = data_dir / fname
        arc = f"data/finetune/v3_closed_loop/{fname}"
        if not src.is_file():
            missing.append(arc)
        else:
            _validate_archive_relpath(arc)
            entries.append((arc, src))

    if include_raw_trajectories:
        for fname in OPTIONAL_DATASET_FILENAMES:
            src = data_dir / fname
            if src.is_file():
                arc = f"data/finetune/v3_closed_loop/{fname}"
                _validate_archive_relpath(arc)
                entries.append((arc, src))

    if missing:
        raise FileNotFoundError(f"Missing required Colab bundle files: {missing}")

    entries.sort(key=lambda item: item[0])
    return entries, manifest_info


def build_v3_colab_bundle(
    output_zip: Path = DEFAULT_BUNDLE_OUTPUT,
    *,
    repo_root: Path = REPO_ROOT,
    data_dir: Path = DEFAULT_V3_DATA_DIR,
    include_raw_trajectories: bool = True,
    compresslevel: int = 6,
) -> dict[str, Any]:
    """Build deterministic ``nara_v3_closed_loop_colab.zip`` atomically after fail-closed checks."""
    entries, manifest_info = collect_v3_colab_bundle_entries(
        repo_root=repo_root,
        data_dir=data_dir,
        include_raw_trajectories=include_raw_trajectories,
    )

    output_zip = output_zip.resolve()
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.with_suffix(output_zip.suffix + ".tmp")

    members_meta: dict[str, dict[str, Any]] = {}
    total_uncompressed = 0

    try:
        with zipfile.ZipFile(
            tmp_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=compresslevel,
        ) as zf:
            for arcname, src in entries:
                raw = src.read_bytes()
                digest = _sha256_bytes(raw)
                info = zipfile.ZipInfo(filename=arcname, date_time=DETERMINISTIC_ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, raw)
                members_meta[arcname] = {"sha256": digest, "bytes": len(raw)}
                total_uncompressed += len(raw)

            bundle_manifest: dict[str, Any] = {
                "schema_version": "nara-pilot-v3-colab-bundle-v1",
                "dataset_schema_version": manifest_info["schema_version"],
                "zero_leakage_ok": bool(manifest_info["zero_leakage_ok"]),
                "door_shortcut_eliminated": bool(manifest_info["door_shortcut_eliminated"]),
                "dagger_sft_train": int(manifest_info.get("dagger_sft_train", 0)),
                "dagger_dpo_curated": int(manifest_info.get("dagger_dpo_curated", 0)),
                "dataset_files": manifest_info["files"],
                "member_count": len(members_meta),
                "total_uncompressed_bytes": total_uncompressed,
                "members": members_meta,
            }
            manifest_bytes = (json.dumps(bundle_manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            m_info = zipfile.ZipInfo(filename=BUNDLE_MANIFEST_NAME, date_time=DETERMINISTIC_ZIP_DATE)
            m_info.compress_type = zipfile.ZIP_DEFLATED
            m_info.external_attr = 0o644 << 16
            zf.writestr(m_info, manifest_bytes)

        os.replace(tmp_zip, output_zip)
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink()
        raise

    return {
        "status": "BUNDLE_OK",
        "output_zip": str(output_zip),
        "zip_bytes": output_zip.stat().st_size,
        "zip_sha256": _sha256_file(output_zip),
        "member_count": len(members_meta) + 1,
        "total_uncompressed_bytes": total_uncompressed,
        "zero_leakage_ok": bool(manifest_info["zero_leakage_ok"]),
        "door_shortcut_eliminated": bool(manifest_info["door_shortcut_eliminated"]),
        "dagger_sft_train": int(manifest_info.get("dagger_sft_train", 0)),
        "dagger_dpo_curated": int(manifest_info.get("dagger_dpo_curated", 0)),
    }


def verify_v3_colab_bundle(zip_path: Path) -> dict[str, Any]:
    """Read-only integrity, SHA-256, and completeness verification of a v3 Colab bundle archive."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Bundle zip not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Corrupted CRC inside zip member: {bad_member}")

        names = set(zf.namelist())
        for name in names:
            _validate_archive_relpath(name)

        if BUNDLE_MANIFEST_NAME not in names:
            raise RuntimeError(f"Missing {BUNDLE_MANIFEST_NAME} inside {zip_path}")

        bman = json.loads(zf.read(BUNDLE_MANIFEST_NAME).decode("utf-8"))
        if bman.get("schema_version") != "nara-pilot-v3-colab-bundle-v1":
            raise RuntimeError(f"Unexpected bundle schema_version: {bman.get('schema_version')!r}")
        if bman.get("zero_leakage_ok") is not True:
            raise RuntimeError("Bundle manifest zero_leakage_ok is not True")
        if bman.get("door_shortcut_eliminated") is not True:
            raise RuntimeError("Bundle manifest door_shortcut_eliminated is not True")

        expected_required = set(REQUIRED_CODE_RELPATHS) | set(REQUIRED_HELDOUT_RELPATHS) | {
            f"data/finetune/v3_closed_loop/{f}" for f in REQUIRED_DATASET_FILENAMES
        }
        missing_req = sorted(expected_required - names)
        if missing_req:
            raise RuntimeError(f"Required members missing from bundle: {missing_req}")

        members_meta = bman.get("members") or {}
        if not isinstance(members_meta, dict) or len(members_meta) == 0:
            raise RuntimeError("Bundle manifest has empty members map")

        for arcname, meta in members_meta.items():
            if arcname not in names:
                raise RuntimeError(f"Manifest member missing from zip: {arcname}")
            raw = zf.read(arcname)
            if len(raw) != int(meta["bytes"]):
                raise RuntimeError(f"Byte size mismatch for {arcname}: {len(raw)} != {meta['bytes']}")
            actual_sha = _sha256_bytes(raw)
            if actual_sha != str(meta["sha256"]):
                raise RuntimeError(f"SHA-256 mismatch for {arcname}: {actual_sha} != {meta['sha256']}")

        extra = sorted(names - set(members_meta.keys()) - {BUNDLE_MANIFEST_NAME})
        if extra:
            raise RuntimeError(f"Unlisted extra members inside bundle: {extra}")

    return {
        "verified": True,
        "zip_path": str(zip_path),
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": _sha256_file(zip_path),
        "member_count": len(names),
        "zero_leakage_ok": True,
        "door_shortcut_eliminated": True,
        "dagger_sft_train": int(bman.get("dagger_sft_train", 0)),
        "dagger_dpo_curated": int(bman.get("dagger_dpo_curated", 0)),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package or verify the NobleNARA-HMI Closed-Loop v3 Colab training .zip bundle."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_BUNDLE_OUTPUT,
        help=f"Output .zip path (default: {DEFAULT_BUNDLE_OUTPUT}).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_V3_DATA_DIR,
        help=f"Verified v3_closed_loop dataset directory (default: {DEFAULT_V3_DATA_DIR}).",
    )
    parser.add_argument(
        "--no-raw-trajectories",
        action="store_true",
        help="Omit raw_trajectories.jsonl from the packaged archive.",
    )
    parser.add_argument(
        "--verify-zip",
        type=Path,
        default=None,
        help="Read-only verification mode for an existing bundle .zip archive.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.verify_zip is not None:
        report = verify_v3_colab_bundle(args.verify_zip.resolve())
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    report = build_v3_colab_bundle(
        output_zip=args.output,
        data_dir=args.data_dir.resolve(),
        include_raw_trajectories=not args.no_raw_trajectories,
    )
    verified = verify_v3_colab_bundle(Path(report["output_zip"]))
    report["verified"] = bool(verified["verified"])
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
