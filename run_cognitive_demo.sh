#!/usr/bin/env bash
# Local research mode: no automatic motion; release and commands remain explicit.
set -euo pipefail
NARA_DEMO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$NARA_DEMO_ROOT"
[[ "$(git branch --show-current)" == AULO-LLM ]] || { echo 'Use AULO-LLM.' >&2; exit 1; }
export NARA_AI_ENABLED=1
export NARA_HMI_IMAGE=nara-hmi:vision
export NARA_LLM_MODEL="${NARA_LLM_MODEL:-qwen2.5:3b}"
if [[ -f nara-sim/models/yolo11n.pt ]]; then
 export NARA_OBJECT_YOLO_WEIGHTS=/workspace/nara-sim/models/yolo11n.pt
fi
export NARA_VLM_MODEL="${NARA_VLM_MODEL:-qwen3.5:2b}"
docker image inspect "$NARA_HMI_IMAGE" >/dev/null 2>&1 || docker build -f nara-sim/docker/Dockerfile.vision -t "$NARA_HMI_IMAGE" .
if [[ -f nara-sim/models/doors_nara.pt ]]; then
 export NARA_DOOR_YOLO_WEIGHTS=/workspace/nara-sim/models/doors_nara.pt
else
 echo 'Pesos YOLO de portas ausentes: usando propostas por bordas e validação RGB-D; detecção não é universal.' >&2
fi
npm run build --prefix frontend
bash nara-sim/tools/start_research_stack.sh
