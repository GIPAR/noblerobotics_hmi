#!/usr/bin/env bash
# NobleNARA HMI launcher for the REAL wheelchair (NVIDIA Jetson Orin AGX, arm64).
#
# Starts ONLY the HMI gateway (FastAPI + agent) next to the upstream GIPAR/noblenara
# stack (micro-ROS base, EKF, RPLiDAR, ZED 2i, Nav2) on ROS_DOMAIN_ID=77.
# No Gazebo, no simulation containers, no branch requirement.
#
# Usage: ./run_jetson.sh [--shadow] [--codename NAME]
#   --shadow          Observe-only: NARA_SHADOW_MODE=1, the HMI never writes velocity.
#   --codename NAME   Robot codename passed to the gateway (default: alfa).
#
# ZED SDK 5.x (zed-ros2-wrapper v5.x) topic override hint:
#   NARA_CAMERA_RGB_TOPIC=/zed/zed_node/rgb/color/rect/image \
#   NARA_CAMERA_INFO_TOPIC=/zed/zed_node/rgb/color/rect/camera_info \
#   ./run_jetson.sh --shadow
set -euo pipefail

usage() {
  sed -n '2,/^set -euo pipefail/{/^#/s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"
}

NARA_CODENAME="${NARA_CODENAME:-alfa}"
NARA_SHADOW_MODE="${NARA_SHADOW_MODE:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --shadow) NARA_SHADOW_MODE=1; shift ;;
    --codename)
      [[ $# -ge 2 && -n "$2" ]] || { echo 'Erro: --codename exige um valor.' >&2; exit 2; }
      NARA_CODENAME="$2"; shift 2 ;;
    --codename=*) NARA_CODENAME="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Erro: argumento desconhecido: $1" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ ! "$NARA_CODENAME" =~ ^[A-Za-z][A-Za-z0-9_]{0,63}$ ]]; then
  echo "Erro: codinome inválido: $NARA_CODENAME" >&2; exit 2
fi
if [[ "$NARA_SHADOW_MODE" != 0 && "$NARA_SHADOW_MODE" != 1 ]]; then
  echo "Erro: NARA_SHADOW_MODE deve ser 0 ou 1 (recebido: $NARA_SHADOW_MODE)." >&2; exit 2
fi

NARA_HMI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$NARA_HMI_ROOT"

# ---- Real-chair runtime profile (consumed by core/robot_profile.py) ----
export NARA_ROBOT_PROFILE=real_chair
export NARA_SHADOW_MODE
export NARA_CODENAME
export ROS_DOMAIN_ID=77
export NARA_USE_SIM_TIME=0
export NARA_RGBD_RELIABLE=0
export NARA_ASSISTANCE_ARM=0
export NARA_SINGLE_LIDAR_360="${NARA_SINGLE_LIDAR_360:-1}"
export NARA_CONFIRM_MOTION="${NARA_CONFIRM_MOTION:-1}"
export NARA_LLM_MODEL="${NARA_LLM_MODEL:-nara-pilot-q4}"
export NARA_OLLAMA_NUM_CTX="${NARA_OLLAMA_NUM_CTX:-4096}"
export NARA_LANGUAGE_MODE="${NARA_LANGUAGE_MODE:-auto}"
export NARA_ACTUATION_OWNER="${NARA_ACTUATION_OWNER:-base_nav2}"
NARA_JETSON_IMAGE="${NARA_JETSON_IMAGE:-nara-hmi:jetson-arm64}"
NARA_DDS_PROFILE="$NARA_HMI_ROOT/nara-sim/config/dds_udp.xml"

if [[ "$NARA_ACTUATION_OWNER" != base_nav2 && "$NARA_ACTUATION_OWNER" != safety_bridge ]]; then
  echo "Erro: NARA_ACTUATION_OWNER inválido: $NARA_ACTUATION_OWNER (use base_nav2)." >&2; exit 2
fi
if [[ "$NARA_ACTUATION_OWNER" == safety_bridge ]]; then
  # The HMI safety bridge is wired to the simulation namespace; on the real chair the
  # base (ESP32 watchdog + Nav2 + nara_safety) is the only final velocity writer.
  echo 'Erro: NARA_ACTUATION_OWNER=safety_bridge não é suportado na cadeira real. Use base_nav2.' >&2
  exit 1
fi

# ---- Preflight (warnings never start motion; errors abort) ----
if [[ "$(uname -m)" != aarch64 ]]; then
  echo "AVISO: host $(uname -m) não é aarch64; este launcher é destinado ao Jetson Orin." >&2
fi
command -v docker >/dev/null || { echo 'Erro: docker não encontrado.' >&2; exit 1; }
docker image inspect "$NARA_JETSON_IMAGE" >/dev/null 2>&1 || {
  echo "Erro: imagem $NARA_JETSON_IMAGE ausente. Construa com:" >&2
  echo "  docker build --platform linux/arm64 -f nara-sim/docker/Dockerfile.jetson-arm64 -t $NARA_JETSON_IMAGE ." >&2
  exit 1
}
[[ -f "$NARA_DDS_PROFILE" ]] || { echo "Erro: perfil FastDDS ausente: $NARA_DDS_PROFILE" >&2; exit 1; }
if [[ ! -f frontend/dist/index.html ]]; then
  echo 'AVISO: frontend/dist ausente. Execute npm install --prefix frontend && npm run build --prefix frontend.' >&2
fi
if [[ ! -f native/nara_fast_core/libnara_fast_core.so ]]; then
  echo 'AVISO: libnara_fast_core.so ausente; kernels usarão fallback Python. Execute native/nara_fast_core/build_arm64.sh.' >&2
fi
NARA_OLLAMA_TAGS="$(curl --max-time 3 -fsS http://127.0.0.1:11434/api/tags 2>/dev/null || true)"
if [[ -z "$NARA_OLLAMA_TAGS" ]]; then
  echo 'AVISO: Ollama indisponível em 127.0.0.1:11434; a conversa por IA ficará indisponível.' >&2
elif [[ "$NARA_OLLAMA_TAGS" != *"\"${NARA_LLM_MODEL}"* ]]; then
  echo "AVISO: modelo $NARA_LLM_MODEL não encontrado no Ollama (ollama list)." >&2
fi

NARA_DATA_HOST="${NARA_MAPS_HOST:-$NARA_HMI_ROOT/nara-sim/evidence/maps}"
mkdir -p "$NARA_DATA_HOST"
[[ -w "$NARA_DATA_HOST" ]] || { echo "Erro: diretório de mapas sem escrita: $NARA_DATA_HOST" >&2; exit 1; }

# ---- Never run two HMI writers together ----
for NARA_SERVICE in nara_hmi_gateway nara_safety_bridge; do
  if docker inspect "$NARA_SERVICE" >/dev/null 2>&1; then
    docker stop --time 5 "$NARA_SERVICE" >/dev/null || true
    for NARA_ATTEMPT in {1..30}; do
      docker inspect "$NARA_SERVICE" >/dev/null 2>&1 || break
      sleep .2
    done
    if docker inspect "$NARA_SERVICE" >/dev/null 2>&1; then
      docker rm -f "$NARA_SERVICE" >/dev/null 2>&1 || true
    fi
    if docker inspect "$NARA_SERVICE" >/dev/null 2>&1; then
      echo "Erro: contêiner $NARA_SERVICE ainda existe; inicialização interrompida." >&2; exit 1
    fi
  fi
done

NARA_ENV=(
  -e PYTHONPATH=/workspace -e PYTHONUNBUFFERED=1
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1
  -e "ROS_LOG_DIR=${ROS_LOG_DIR:-/tmp/roslogs}"
  -e "ROS_HOME=${ROS_HOME:-/tmp/.ros}"
  -e ROS_DOMAIN_ID -e RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/nara-sim/config/dds_udp.xml
  -e NARA_ROBOT_PROFILE -e NARA_SHADOW_MODE -e NARA_CODENAME
  -e NARA_USE_SIM_TIME -e NARA_RGBD_RELIABLE -e NARA_ASSISTANCE_ARM -e NARA_SINGLE_LIDAR_360
  -e NARA_CONFIRM_MOTION -e NARA_LLM_MODEL -e NARA_OLLAMA_NUM_CTX -e NARA_LANGUAGE_MODE
  -e NARA_ACTUATION_OWNER
  -e "NARA_SHADOW_AUDIT_LOG=${NARA_SHADOW_AUDIT_LOG:-/workspace/nara-sim/evidence/maps/nara_shadow_audit.jsonl}"
  -e "NARA_AI_ENABLED=${NARA_AI_ENABLED:-1}"
  -e "NARA_BINARY_ROUTER=${NARA_BINARY_ROUTER:-1}"
)
# Forward optional auth / MQTT / model / Nav2 / topic overrides only when set by the caller.
NARA_FORWARD_KEYS=(
  NARA_HMI_PASSWORD NARA_HMI_ADMIN_PASSWORD NARA_HMI_SESSION_KEY NARA_HMI_DATA NARA_BIND_HOST
  MONGO_URI_LOCAL MONGODB_URI
  NARA_VLM_MODEL NARA_VLM_PROVIDER NARA_CONVERSATION_PROVIDER NARA_PROMPT_CONTRACT
  NARA_OLLAMA_KEEP_ALIVE NARA_OLLAMA_VLM_KEEP_ALIVE OLLAMA_BASE_URL OLLAMA_URL OLLAMA_HOST
  NARA_FAST_KERNELS_BACKEND NARA_MJPEG_FPS NARA_MJPEG_QUALITY
  NARA_DOOR_YOLO_WEIGHTS NARA_OBJECT_YOLO_WEIGHTS NARA_DOOR_DEVICES_FILE
  NARA_PATH_ACTION NARA_NAV2_ROUTE_ACTION NARA_NAV2_LIFECYCLE_SERVICE
  NARA_GLOBAL_COSTMAP_TOPIC NARA_CONTROLLER_PARAMETER_SERVICE
  NARA_PATH_PLANNER_ID NARA_USE_RTABMAP
)
declare -A NARA_SEEN_KEYS=()
for NARA_ENV_KEY in "${NARA_FORWARD_KEYS[@]}"; do
  NARA_SEEN_KEYS["$NARA_ENV_KEY"]=1
done
while IFS= read -r NARA_ENV_KEY; do
  if [[ -n "$NARA_ENV_KEY" && -z "${NARA_SEEN_KEYS[$NARA_ENV_KEY]+x}" ]]; then
    NARA_FORWARD_KEYS+=("$NARA_ENV_KEY")
    NARA_SEEN_KEYS["$NARA_ENV_KEY"]=1
  fi
done < <(compgen -v | grep -E '^(NARA_MQTT_|MQTT_|NARA_[A-Z0-9_]+_TOPIC$|NARA_[A-Z0-9_]+_FRAME$|NARA_NAV2_ACTION$)' || true)
for NARA_ENV_KEY in "${NARA_FORWARD_KEYS[@]}"; do
  if [[ -n "${!NARA_ENV_KEY:-}" ]]; then NARA_ENV+=(-e "$NARA_ENV_KEY"); fi
done

docker run --rm -d --net=host --ipc=host --user "$(id -u):$(id -g)" \
  -v "$NARA_HMI_ROOT:/workspace" \
  -v "$NARA_DATA_HOST:/workspace/nara-sim/evidence/maps" \
  -v "$NARA_DDS_PROFILE:/workspace/nara-sim/config/dds_udp.xml:ro" \
  "${NARA_ENV[@]}" \
  --name nara_hmi_gateway "$NARA_JETSON_IMAGE" \
  python3 /workspace/backend/app.py "$NARA_CODENAME" >/dev/null

NARA_HEALTH_HOST="${NARA_BIND_HOST:-127.0.0.1}"
if [[ "$NARA_HEALTH_HOST" == "0.0.0.0" ]]; then
  NARA_HEALTH_HOST="127.0.0.1"
elif [[ "$NARA_HEALTH_HOST" == "::" ]]; then
  NARA_HEALTH_HOST="[::1]"
elif [[ "$NARA_HEALTH_HOST" == *:* && "$NARA_HEALTH_HOST" != \[*\] ]]; then
  NARA_HEALTH_HOST="[$NARA_HEALTH_HOST]"
fi
for NARA_ATTEMPT in {1..45}; do
  if curl --max-time 2 -fsS "http://${NARA_HEALTH_HOST}:8000/api/health" >/dev/null 2>&1; then
    NARA_MODE_LABEL='ATIVO (atuação pela base/Nav2)'
    [[ "$NARA_SHADOW_MODE" == 1 ]] && NARA_MODE_LABEL='SHADOW (somente observação, sem comandos de velocidade)'
    echo "HMI cadeira real [$NARA_CODENAME] $NARA_MODE_LABEL: http://localhost:8000"
    exit 0
  fi
  sleep 1
done
echo 'O gateway não respondeu em /api/health. Consulte docker logs nara_hmi_gateway.' >&2
exit 1
