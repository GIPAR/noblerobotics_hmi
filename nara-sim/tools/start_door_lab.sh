#!/usr/bin/env bash
# Zero-cheat one-command launcher for the NARA Door Lab interactive session.
# Preserves previous world containers and persisted maps in a dedicated session
# directory, and strictly disables simulation-only opaque depth shortcuts so the
# wheelchair runs under the real-sensor (ZED 2i RGB-D + 2D LiDAR + RTAB-Map/Nav2
# + local Qwen LLM/VLM) contract.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: nara-sim/tools/start_door_lab.sh [--restart] [--no-backup] [--help]

Launches the interactive NARA Door Lab session (nara_door_lab.world) with:
  - NARA_SIM_LAUNCH=door_lab.launch.py
  - NARA_WORLD_FILE=/workspace/nara-sim/src/smartwheelchair/worlds/nara_door_lab.world
  - NARA_SIM_OPAQUE_DEPTH_APERTURES=0  (strictly off; real-sensor confirmation only)
  - NARA_DOOR_PROFILE=edges            (color-independent real-sensor detector)
  - NARA_ASSISTANCE_ARM=1
  - NARA_AI_ENABLED=1
  - NARA_HMI_IMAGE=nara-hmi:vision
  - Dedicated separate NARA_MAPS_HOST session directory
  - DISPLAY=${DISPLAY:-:1}

Options:
  --restart    Stop/archive any running Door Lab session and start a fresh one.
  --no-backup  Skip POST /api/mapping/save before switching worlds (use only if
               no previous map needs preservation).
  -h, --help   Show this help message and exit.
EOF
}

NARA_FORCE_RESTART=0
NARA_SKIP_BACKUP=0
while (($#)); do
  case "$1" in
    --restart)
      NARA_FORCE_RESTART=1
      shift
      ;;
    --no-backup)
      NARA_SKIP_BACKUP=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Argumento desconhecido: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

# Strict zero-cheat guardrails: reject simulation-only shortcuts before touching Docker.
if [[ -n "${NARA_SIM_OPAQUE_DEPTH_APERTURES:-}" && "${NARA_SIM_OPAQUE_DEPTH_APERTURES}" != "0" ]]; then
  echo 'Zero-cheat policy: NARA_SIM_OPAQUE_DEPTH_APERTURES deve permanecer 0 (modo sensor real).' >&2
  exit 1
fi
export NARA_SIM_OPAQUE_DEPTH_APERTURES=0

NARA_DOOR_PROFILE_REQ="${NARA_DOOR_PROFILE:-edges}"
case "$NARA_DOOR_PROFILE_REQ" in
  edges|disabled) ;;
  *)
    echo "Zero-cheat policy: NARA_DOOR_PROFILE='${NARA_DOOR_PROFILE_REQ}' não permitido; use 'edges'." >&2
    exit 1
    ;;
esac
export NARA_DOOR_PROFILE="$NARA_DOOR_PROFILE_REQ"

NARA_ASSISTANCE_ARM_REQ="${NARA_ASSISTANCE_ARM:-1}"
case "$NARA_ASSISTANCE_ARM_REQ" in
  0|1) ;;
  *)
    echo "NARA_ASSISTANCE_ARM deve ser 0 ou 1 (recebido: '${NARA_ASSISTANCE_ARM_REQ}')." >&2
    exit 1
    ;;
esac

NARA_DOOR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$NARA_DOOR_ROOT"

[[ "$(git branch --show-current)" == AULO-LLM ]] || { echo 'Use a branch AULO-LLM.' >&2; exit 1; }
[[ -f frontend/dist/index.html ]] || { echo 'Execute npm run build --prefix frontend.' >&2; exit 1; }

export NARA_HMI_IMAGE="${NARA_HMI_IMAGE:-nara-hmi:vision}"
docker image inspect "$NARA_HMI_IMAGE" >/dev/null
docker image inspect nara-sim:jazzy >/dev/null

container_env_value() {
  local container="$1" key="$2"
  docker inspect "$container" --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null \
    | sed -n "s/^${key}=//p" | head -n 1 || true
}

container_running() {
  local container="$1"
  [[ "$(docker inspect "$container" --format '{{.State.Running}}' 2>/dev/null || true)" == true ]]
}

NARA_DOOR_WORLD=/workspace/nara-sim/src/smartwheelchair/worlds/nara_door_lab.world
NARA_RUNNING_WORLD="$(container_env_value nara_research_sim NARA_WORLD_FILE)"

if [[ "$NARA_FORCE_RESTART" == 0 ]] \
  && [[ "$NARA_RUNNING_WORLD" == "$NARA_DOOR_WORLD" ]] \
  && container_running nara_research_sim \
  && container_running nara_hmi_gateway; then
  NARA_SIM_OPAQUE_LIVE="$(container_env_value nara_research_sim NARA_SIM_OPAQUE_DEPTH_APERTURES)"
  NARA_GW_OPAQUE_LIVE="$(container_env_value nara_hmi_gateway NARA_SIM_OPAQUE_DEPTH_APERTURES)"
  if [[ -n "$NARA_SIM_OPAQUE_LIVE" && "$NARA_SIM_OPAQUE_LIVE" != "0" ]] \
    || [[ -n "$NARA_GW_OPAQUE_LIVE" && "$NARA_GW_OPAQUE_LIVE" != "0" ]]; then
    echo 'Sessão Door Lab ativa foi iniciada com atalho de profundidade opaca. Reinicie com --restart para modo zero-cheat.' >&2
    exit 1
  fi
  echo 'O cenário de portas (zero-cheat, NARA_SIM_OPAQUE_DEPTH_APERTURES=0) já está ativo. HMI: http://localhost:8000'
  exit 0
fi

NARA_DOOR_STAMP="$(date +%Y%m%d-%H%M%S)"
NARA_PREVIOUS_MAPS="$(docker inspect nara_navigation_stack --format '{{range .Mounts}}{{if eq .Destination "/workspace/nara-sim/evidence/maps"}}{{.Source}}{{end}}{{end}}' 2>/dev/null || true)"
NARA_DOOR_SESSION="$NARA_DOOR_ROOT/nara-sim/evidence/door-lab-session-$NARA_DOOR_STAMP"
NARA_DOOR_MAPS="${NARA_MAPS_HOST:-$NARA_DOOR_SESSION/maps}"
mkdir -p "$NARA_DOOR_SESSION" "$NARA_DOOR_MAPS"

if [[ "$NARA_SKIP_BACKUP" == 0 ]]; then
  if curl --max-time 2 -fsS http://127.0.0.1:8000/api/state >/dev/null 2>&1; then
    curl --max-time 10 -fsS -X POST http://127.0.0.1:8000/api/explore/stop > "$NARA_DOOR_SESSION/previous-stop.json"
    curl --max-time 25 -fsS -X POST http://127.0.0.1:8000/api/mapping/save > "$NARA_DOOR_SESSION/previous-map-save.json"
    # Stop if backup did not actually finish. Do not pretend persistence succeeded.
    python3 - "$NARA_DOOR_SESSION/previous-map-save.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    result = json.load(fh)
if result.get("status") != "saved" or result.get("slam_backup") != "done":
    raise SystemExit("Backup SLAM não concluído. Cenário atual preservado; investigue antes de trocar.")
PY
  elif container_running nara_hmi_gateway; then
    echo 'Gateway ativo sem resposta: não trocar o cenário sem parada/backup confirmados (ou use --no-backup se não houver mapa a preservar).' >&2
    exit 1
  fi
fi

for NARA_DOOR_SERVICE in nara_hmi_gateway nara_safety_bridge; do
  if docker inspect "$NARA_DOOR_SERVICE" >/dev/null 2>&1; then
    docker stop --timeout 8 "$NARA_DOOR_SERVICE" >/dev/null || true
    for _ in {1..25}; do
      if ! docker inspect "$NARA_DOOR_SERVICE" >/dev/null 2>&1; then
        break
      fi
      sleep 0.2
    done
    if docker inspect "$NARA_DOOR_SERVICE" >/dev/null 2>&1; then
      docker rename "$NARA_DOOR_SERVICE" "${NARA_DOOR_SERVICE}_before_doors_${NARA_DOOR_STAMP}" >/dev/null
    fi
  fi
done

for NARA_DOOR_SERVICE in nara_navigation_stack nara_research_sim; do
  if docker inspect "$NARA_DOOR_SERVICE" >/dev/null 2>&1; then
    docker stop --timeout 12 "$NARA_DOOR_SERVICE" >/dev/null || true
    docker rename "$NARA_DOOR_SERVICE" "${NARA_DOOR_SERVICE}_before_doors_${NARA_DOOR_STAMP}" >/dev/null
  fi
done

python3 - "$NARA_DOOR_SESSION" "$NARA_DOOR_STAMP" "$NARA_PREVIOUS_MAPS" "$NARA_DOOR_MAPS" <<'PY'
import json
import sys
from pathlib import Path

root, stamp, prev_maps, new_maps = sys.argv[1:]
Path(root, "previous-session.json").write_text(
    json.dumps(
        {
            "previous_maps": prev_maps,
            "new_maps": new_maps,
            "simulation_container": "nara_research_sim_before_doors_" + stamp,
            "navigation_container": "nara_navigation_stack_before_doors_" + stamp,
            "zero_cheat_opaque_depth_apertures": 0,
            "scope": "old containers stopped; maps preserved; world change starts a new coordinate session",
        },
        indent=2,
        ensure_ascii=False,
    )
    + "\n",
    encoding="utf-8",
)
PY

NARA_DOOR_CONFIG="$NARA_DOOR_ROOT/data/hmi/door-devices.json"
if [[ ! -f "$NARA_DOOR_CONFIG" ]]; then
  mkdir -p "$(dirname "$NARA_DOOR_CONFIG")"
  install -m 600 "$NARA_DOOR_ROOT/nara-sim/config/door-devices.example.json" "$NARA_DOOR_CONFIG"
fi

export NARA_SIM_LAUNCH=door_lab.launch.py
export NARA_WORLD_FILE="$NARA_DOOR_WORLD"
export NARA_GZ_WORLD=nara_door_lab
export NARA_MAPS_HOST="$NARA_DOOR_MAPS"
export NARA_DOOR_DEVICES_FILE=/workspace/data/hmi/door-devices.json
export NARA_AI_ENABLED=1
export NARA_SAFETY_LEASE_HARD_LATCH_S="${NARA_SAFETY_LEASE_HARD_LATCH_S:-8.0}"
export NARA_ASSISTANCE_ARM="$NARA_ASSISTANCE_ARM_REQ"
export NARA_PRECONFIGURED_DOOR_CHECKER="${NARA_PRECONFIGURED_DOOR_CHECKER:-1}"
export NARA_LLM_MODEL="${NARA_LLM_MODEL:-qwen2.5:3b}"
export NARA_VLM_MODEL="${NARA_VLM_MODEL:-qwen3.5:2b}"
export NARA_CONVERSATION_PROVIDER="${NARA_CONVERSATION_PROVIDER:-ollama}"
export NARA_VLM_PROVIDER="${NARA_VLM_PROVIDER:-ollama}"
export DISPLAY="${DISPLAY:-:1}"

if [[ "$NARA_ASSISTANCE_ARM" == 1 ]]; then
  export NARA_HANDLE_REACH_PROFILE="${NARA_HANDLE_REACH_PROFILE:-/workspace/nara-sim/src/smartwheelchair/config/handle_reach_study.json}"
  export NARA_ASSISTANCE_RGBD_TOPIC="${NARA_ASSISTANCE_RGBD_TOPIC:-/noblenara/alfa/assistance_depth}"
fi

# Keep PyTorch/Ultralytics YOLO11n opt-in (NARA_ENABLE_PYTORCH_PREVIEW=1 or explicit
# NARA_OBJECT_YOLO_WEIGHTS): loading libtorch_cpu (~450 MB) inside the ROS 2 control
# gateway causes swap-induced lease stalls on 16 GB hosts, while Door Lab already
# runs OpenCV DNN YOLOX-s (~35 MB, zero PyTorch) in the perception worker.
if [[ "${NARA_ENABLE_PYTORCH_PREVIEW:-0}" == 1 && -f "$NARA_DOOR_ROOT/nara-sim/models/yolo11n.pt" ]]; then
  export NARA_OBJECT_YOLO_WEIGHTS="${NARA_OBJECT_YOLO_WEIGHTS:-/workspace/nara-sim/models/yolo11n.pt}"
fi

if [[ "$NARA_CONVERSATION_PROVIDER" == ollama || "$NARA_VLM_PROVIDER" == ollama ]]; then
  if ! curl --max-time 3 -fsS "${OLLAMA_BASE_URL:-http://127.0.0.1:11434}/api/tags" >/dev/null 2>&1; then
    echo "AVISO: Ollama local (${OLLAMA_BASE_URL:-http://127.0.0.1:11434}) indisponível; verifique o serviço ollama para ${NARA_LLM_MODEL} e ${NARA_VLM_MODEL}." >&2
  fi
fi

bash "$NARA_DOOR_ROOT/nara-sim/tools/start_research_stack.sh"

# Post-launch zero-cheat verification across both sim and gateway containers.
NARA_SIM_OPAQUE_POST="$(container_env_value nara_research_sim NARA_SIM_OPAQUE_DEPTH_APERTURES)"
NARA_GW_OPAQUE_POST="$(container_env_value nara_hmi_gateway NARA_SIM_OPAQUE_DEPTH_APERTURES)"
if [[ -n "$NARA_SIM_OPAQUE_POST" && "$NARA_SIM_OPAQUE_POST" != "0" ]] \
  || [[ -n "$NARA_GW_OPAQUE_POST" && "$NARA_GW_OPAQUE_POST" != "0" ]]; then
  echo 'ERRO CRÍTICO: container ativo recebeu NARA_SIM_OPAQUE_DEPTH_APERTURES diferente de 0.' >&2
  exit 1
fi

echo "Cenário de portas (zero-cheat) ativo."
echo "  HMI: http://localhost:8000"
echo "  Sessão de mapas dedicada: $NARA_MAPS_HOST"
echo "  Sessão anterior preservada: $NARA_DOOR_SESSION/previous-session.json"
echo "  NARA_SIM_OPAQUE_DEPTH_APERTURES=0 · NARA_DOOR_PROFILE=$NARA_DOOR_PROFILE · NARA_ASSISTANCE_ARM=$NARA_ASSISTANCE_ARM · DISPLAY=$DISPLAY"
echo "  Modelos: LLM=$NARA_LLM_MODEL ($NARA_CONVERSATION_PROVIDER) · VLM=$NARA_VLM_MODEL ($NARA_VLM_PROVIDER)"
echo 'Defina a senha no painel Autorizar porta (administrador). Nenhuma senha padrão foi criada.'
