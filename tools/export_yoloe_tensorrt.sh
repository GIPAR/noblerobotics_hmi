#!/usr/bin/env bash
# Reproducible Jetson AGX Orin 64 GB export pipeline for YOLOE-11s-seg.
#
# Pre-bakes WHEELCHAIR_OPEN_VOCAB text embeddings into the YOLOE detection head
# via `model.set_classes(classes, model.get_text_pe(classes))` BEFORE export so
# runtime TensorRT FP16 (.engine) inference runs completely prompt-free with
# zero CLIP/MobileCLIP text-encoder overhead.
#
# Target hardware:
#   - NVIDIA Jetson AGX Orin 64 GB (JetPack 6.x, TensorRT 10.x, Ultralytics >= 8.3.99)
#   - Fallback format: --onnx (opset 17, simplified) for CPU/ONNXRuntime/OpenCV verification
#   - Offline validation: --dry-run (validates vocabulary, paths, and export plan without GPU/network)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SCRIPTS_DIR="${REPO_ROOT}/nara-sim/src/smartwheelchair/scripts"

WEIGHTS="${NARA_YOLOE_WEIGHTS:-${REPO_ROOT}/nara-sim/models/yoloe-11s-seg.pt}"
OUTPUT_DIR="${NARA_MODELS_DIR:-${REPO_ROOT}/nara-sim/models}"
IMGSZ="640"
WORKSPACE_GB="4"
BATCH="1"
FORMAT="engine"
HALF="1"
DEVICE=""
DRY_RUN="0"
ALLOW_DOWNLOAD="0"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<'EOF'
Usage: bash tools/export_yoloe_tensorrt.sh [OPTIONS]

Export YOLOE-11s-seg with pre-baked WHEELCHAIR_OPEN_VOCAB embeddings to FP16
TensorRT (.engine) on Jetson AGX Orin 64 GB, or to ONNX (--onnx).

Options:
  --weights PATH        Path to local yoloe-11s-seg.pt (default: nara-sim/models/yoloe-11s-seg.pt)
  --output-dir DIR      Directory for exported engine/onnx + manifest (default: nara-sim/models)
  --imgsz N             Square input resolution (default: 640)
  --workspace-gb N      TensorRT workspace memory cap in GiB (default: 4)
  --batch N             Static batch size for TensorRT engine (default: 1)
  --device DEV          Ultralytics device (default: 0 for engine, cpu for onnx)
  --format FMT          Export format: engine | onnx | both (default: engine)
  --onnx                Shorthand for --format onnx
  --no-half             Disable FP16 half precision (default: FP16 enabled for TensorRT)
  --allow-download      Allow Ultralytics to download missing .pt weights (off by default)
  --dry-run             Validate vocabulary, environment, and print export plan without running export
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --weights)
      WEIGHTS="${2:-}"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="${2:-}"
      shift 2
      ;;
    --imgsz)
      IMGSZ="${2:-}"
      shift 2
      ;;
    --workspace-gb)
      WORKSPACE_GB="${2:-}"
      shift 2
      ;;
    --batch)
      BATCH="${2:-}"
      shift 2
      ;;
    --device)
      DEVICE="${2:-}"
      shift 2
      ;;
    --format)
      FORMAT="${2:-}"
      shift 2
      ;;
    --onnx)
      FORMAT="onnx"
      shift
      ;;
    --no-half)
      HALF="0"
      shift
      ;;
    --allow-download)
      ALLOW_DOWNLOAD="1"
      shift
      ;;
    --dry-run)
      DRY_RUN="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[export_yoloe_tensorrt] Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$FORMAT" in
  engine|onnx|both) ;;
  *)
    echo "[export_yoloe_tensorrt] Invalid --format '${FORMAT}' (expected engine, onnx, or both)" >&2
    exit 2
    ;;
esac

if [[ -z "$DEVICE" ]]; then
  if [[ "$FORMAT" == "onnx" ]]; then
    DEVICE="cpu"
  else
    DEVICE="0"
  fi
fi

export NARA_EXPORT_SCRIPTS_DIR="$SCRIPTS_DIR"
export NARA_EXPORT_WEIGHTS="$WEIGHTS"
export NARA_EXPORT_OUTPUT_DIR="$OUTPUT_DIR"
export NARA_EXPORT_IMGSZ="$IMGSZ"
export NARA_EXPORT_WORKSPACE_GB="$WORKSPACE_GB"
export NARA_EXPORT_BATCH="$BATCH"
export NARA_EXPORT_FORMAT="$FORMAT"
export NARA_EXPORT_HALF="$HALF"
export NARA_EXPORT_DEVICE="$DEVICE"
export NARA_EXPORT_DRY_RUN="$DRY_RUN"
export NARA_EXPORT_ALLOW_DOWNLOAD="$ALLOW_DOWNLOAD"

"$PYTHON_BIN" - <<'PYEOF'
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

scripts_dir = os.environ['NARA_EXPORT_SCRIPTS_DIR']
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)

from nara_open_vocab_perception import WHEELCHAIR_OPEN_VOCAB, translate_open_vocab_label

weights_path = Path(os.environ['NARA_EXPORT_WEIGHTS'])
output_dir = Path(os.environ['NARA_EXPORT_OUTPUT_DIR'])
imgsz = int(os.environ['NARA_EXPORT_IMGSZ'])
workspace_gb = int(os.environ['NARA_EXPORT_WORKSPACE_GB'])
batch = int(os.environ['NARA_EXPORT_BATCH'])
export_format = os.environ['NARA_EXPORT_FORMAT']
use_half = os.environ['NARA_EXPORT_HALF'] == '1'
device = os.environ['NARA_EXPORT_DEVICE']
dry_run = os.environ['NARA_EXPORT_DRY_RUN'] == '1'
allow_download = os.environ['NARA_EXPORT_ALLOW_DOWNLOAD'] == '1'

formats = ['onnx', 'engine'] if export_format == 'both' else [export_format]
classes = list(WHEELCHAIR_OPEN_VOCAB)
translations = {cls: translate_open_vocab_label(cls)[0] for cls in classes}

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

plan = {
    'mode': 'dry_run' if dry_run else 'export',
    'target_hardware': 'NVIDIA Jetson AGX Orin 64 GB (JetPack 6 / TensorRT FP16)',
    'weights': str(weights_path),
    'weights_present': weights_path.is_file(),
    'output_dir': str(output_dir),
    'formats': formats,
    'imgsz': imgsz,
    'batch': batch,
    'half': use_half,
    'workspace_gb': workspace_gb,
    'device': device,
    'prompt_free_prebaked_classes': True,
    'class_count': len(classes),
    'classes': classes,
    'translations_pt_br': translations,
    'expected_artifacts': [str(output_dir / f'{weights_path.stem}.{fmt}') for fmt in formats],
    'manifest_path': str(output_dir / f'{weights_path.stem}.export.json'),
}

if dry_run:
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        try:
            import ultralytics
            plan['ultralytics_version'] = getattr(ultralytics, '__version__', 'unknown')
            plan['has_yoloe_class'] = hasattr(ultralytics, 'YOLOE')
        except ImportError:
            plan['ultralytics_version'] = None
            plan['has_yoloe_class'] = False
        try:
            import torch
            plan['torch_version'] = getattr(torch, '__version__', 'unknown')
            plan['cuda_available'] = bool(torch.cuda.is_available())
        except ImportError:
            plan['torch_version'] = None
            plan['cuda_available'] = False
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    sys.exit(0)

if not weights_path.is_file() and not allow_download:
    print(
        f'[export_yoloe_tensorrt] Missing local weights: {weights_path}. '
        'Download yoloe-11s-seg.pt beforehand or pass --allow-download.',
        file=sys.stderr,
    )
    sys.exit(1)

try:
    import ultralytics
    import torch
except ImportError as exc:
    print(f'[export_yoloe_tensorrt] Missing dependency: {exc}', file=sys.stderr)
    sys.exit(1)

yoloe_cls = getattr(ultralytics, 'YOLOE', None)
if yoloe_cls is None:
    print(
        f'[export_yoloe_tensorrt] ultralytics.YOLOE not found in version '
        f'{getattr(ultralytics, "__version__", "unknown")}; upgrade to ultralytics>=8.3.99 on Jetson Orin.',
        file=sys.stderr,
    )
    sys.exit(1)

if 'engine' in formats and not torch.cuda.is_available():
    print(
        '[export_yoloe_tensorrt] TensorRT .engine export requires CUDA/TensorRT GPU (Jetson AGX Orin). '
        'Use --onnx for CPU ONNX export or --dry-run to validate configuration.',
        file=sys.stderr,
    )
    sys.exit(1)

output_dir.mkdir(parents=True, exist_ok=True)

def _load_prebaked_yoloe():
    instance = yoloe_cls(str(weights_path))
    if hasattr(instance, 'get_text_pe') and hasattr(instance, 'set_classes'):
        text_pe = instance.get_text_pe(classes)
        instance.set_classes(classes, text_pe)
    elif hasattr(instance, 'set_classes'):
        instance.set_classes(classes)
    return instance

exported_records = []
for fmt in formats:
    # Reload a clean pre-baked model per format so FP16/CUDA TensorRT export
    # never mutates the PyTorch graph used by ONNX export.
    model = _load_prebaked_yoloe()
    fmt_half = bool(use_half and fmt == 'engine')
    fmt_device = 'cpu' if (fmt == 'onnx' and not torch.cuda.is_available()) else device
    export_kwargs = {
        'format': fmt,
        'imgsz': imgsz,
        'batch': batch,
        'half': fmt_half,
        'device': fmt_device,
        'simplify': True,
    }
    if fmt == 'engine':
        export_kwargs['workspace'] = workspace_gb
    elif fmt == 'onnx':
        export_kwargs['opset'] = 17
    exported = Path(str(model.export(**export_kwargs)))
    target = output_dir / exported.name
    if exported.resolve() != target.resolve():
        shutil.copy2(exported, target)
    exported_records.append({
        'format': fmt,
        'path': str(target),
        'sha256': _sha256(target),
        'size_bytes': target.stat().st_size,
        'half': fmt_half,
    })

manifest = {
    **plan,
    'mode': 'exported',
    'exported_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'ultralytics_version': getattr(ultralytics, '__version__', 'unknown'),
    'torch_version': getattr(torch, '__version__', 'unknown'),
    'weights_sha256': _sha256(weights_path) if weights_path.is_file() else None,
    'artifacts': exported_records,
}
manifest_path = output_dir / f'{weights_path.stem}.export.json'
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps(manifest, indent=2, ensure_ascii=False))
PYEOF
