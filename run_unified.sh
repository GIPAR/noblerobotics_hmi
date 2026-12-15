#!/usr/bin/env bash
set -euo pipefail
NARA_HMI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$NARA_HMI_ROOT"
[[ "$(git branch --show-current)" == AULO-LLM ]] || { echo 'Use AULO-LLM.' >&2; exit 1; }
[[ -f frontend/dist/index.html ]] || { echo 'Execute npm install --prefix frontend e npm run build --prefix frontend.' >&2; exit 1; }
NARA_HMI_IMAGE="${NARA_HMI_IMAGE:-nara-hmi:jazzy}"
docker image inspect "$NARA_HMI_IMAGE" >/dev/null
if ! curl --max-time 3 -fsS http://127.0.0.1:11434/api/tags >/dev/null; then
  echo 'AVISO: Ollama indisponível. Capturas e detector continuam; interpretação VLM/LLM indisponível. Verifique systemctl status ollama.' >&2
fi
if [[ ! -f nara-sim/models/yolox_s.onnx ]]; then
  echo 'AVISO: detector sem pesos. Execute bash nara-sim/tools/download_detector.sh.' >&2
fi
# Existing simulation can remain running: no world reset or loss of SLAM history.
if ! docker inspect -f '{{.State.Running}}' nara_research_sim 2>/dev/null | grep -q true; then
  echo 'Inicie Gazebo/Nav2 com nara-sim/tools/start_research_stack.sh antes do gateway.' >&2; exit 1
fi
if [[ -z "${NARA_SIM_OPAQUE_DEPTH_APERTURES+x}" ]] &&
   docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' nara_research_sim |
   grep -Fxq 'NARA_SIM_OPAQUE_DEPTH_APERTURES=1'; then
  export NARA_SIM_OPAQUE_DEPTH_APERTURES=1
fi
if [[ -z "${NARA_PRECONFIGURED_DOOR_CHECKER:-}" ]]; then
  NARA_NAV_CHECKERS="$(timeout 5s docker exec nara_navigation_stack bash -lc 'source /opt/ros/jazzy/setup.bash && ros2 param get /noblenara/alfa/controller_server goal_checker_plugins' 2>/dev/null || true)"
  if [[ "$NARA_NAV_CHECKERS" == *"'door_goal_checker'"* ]]; then
    export NARA_PRECONFIGURED_DOOR_CHECKER=1
  fi
fi
source "$NARA_HMI_ROOT/nara-sim/tools/map_storage.sh"
nara_resolve_map_storage "$NARA_HMI_ROOT"
NARA_DATA_HOST="$NARA_MAPS_HOST"
mkdir -p "$NARA_DATA_HOST"
if [[ ! -w "$NARA_DATA_HOST" ]]; then
  echo "Diretório de mapas sem permissão de escrita: $NARA_DATA_HOST. Corrija o proprietário antes de iniciar." >&2
  exit 1
fi
# Stop before replacing the old writer; never run two final publishers together.
if docker inspect -f '{{.State.Running}}' nara_agent_app 2>/dev/null | grep -q true; then
  curl --max-time 5 -fsS -X POST http://127.0.0.1:8000/api/explore/stop >/dev/null
  docker stop --time 5 nara_agent_app >/dev/null
fi
NARA_ARGS=(--rm -d --net=host --ipc=host --user "$(id -u):$(id -g)"
 -v "$NARA_HMI_ROOT:/workspace" -v "$NARA_DATA_HOST:/workspace/nara-sim/evidence/maps"
 -e "NARA_AI_ENABLED=${NARA_AI_ENABLED:-0}" -e PYTHONPATH=/workspace -e GZ_PARTITION=nara -e "GZ_IP=${GZ_IP:-127.0.0.1}"
 -e "NARA_ASSISTANCE_ARM=${NARA_ASSISTANCE_ARM:-0}"
 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1
 -e FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/nara-sim/config/dds_udp.xml)
for NARA_SERVICE in nara_hmi_gateway nara_safety_bridge; do
 if docker inspect "$NARA_SERVICE" >/dev/null 2>&1; then
  docker stop --time 5 "$NARA_SERVICE" >/dev/null
  # AutoRemove completes after stop returns on some Docker versions.
  for NARA_ATTEMPT in {1..30}; do
   if ! docker inspect "$NARA_SERVICE" >/dev/null 2>&1; then break; fi
   sleep .2
  done
  if docker inspect "$NARA_SERVICE" >/dev/null 2>&1; then
   echo "Contêiner $NARA_SERVICE ainda existe; inicialização interrompida." >&2; exit 1
  fi
 fi
done
NARA_BRIDGE_OPT=()
if [[ -n "${NARA_SAFETY_LEASE_HARD_LATCH_S:-}" ]]; then
 NARA_BRIDGE_OPT+=(-e NARA_SAFETY_LEASE_HARD_LATCH_S)
fi
docker run "${NARA_ARGS[@]}" "${NARA_BRIDGE_OPT[@]}" \
 -e PYTHONUNBUFFERED=1 \
 -e "NARA_SAFETY_REQUIRE_ODOM_TF=${NARA_SAFETY_REQUIRE_ODOM_TF:-1}" \
 -e "NARA_USE_SIM_TIME=${NARA_USE_SIM_TIME:-1}" \
 --name nara_safety_bridge "$NARA_HMI_IMAGE" python3 /workspace/core/safety_bridge.py alfa
NARA_OPTIONAL_ENV=()
if [[ "${NARA_CONVERSATION_PROVIDER:-}" == antigravity || "${NARA_VLM_PROVIDER:-}" == antigravity ]]; then
 NARA_ADVISOR_RUNTIME="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/nara-advisor"
 [[ -f "$NARA_ADVISOR_RUNTIME/token" ]] || { echo 'Inicie tools/nara_advisor_host.py antes da HMI.' >&2; exit 1; }
 NARA_OPTIONAL_ENV+=(-v "$NARA_ADVISOR_RUNTIME/token:/run/nara-advisor-token:ro" -e NARA_ADVISOR_TOKEN_FILE=/run/nara-advisor-token -e "NARA_CONVERSATION_PROVIDER=${NARA_CONVERSATION_PROVIDER:-ollama}" -e "NARA_VLM_PROVIDER=${NARA_VLM_PROVIDER:-ollama}")
fi
for NARA_ENV_KEY in MONGO_URI_LOCAL MONGODB_URI NARA_HMI_PASSWORD NARA_HMI_ADMIN_PASSWORD NARA_HMI_SESSION_KEY NARA_BIND_HOST NARA_PROMPT_CONTRACT NARA_OLLAMA_KEEP_ALIVE NARA_NAV2_ACTION NARA_PATH_ACTION NARA_MAP_FRAME NARA_NAV2_LIFECYCLE_SERVICE NARA_DOOR_YOLO_WEIGHTS NARA_OBJECT_YOLO_WEIGHTS NARA_DOOR_PROFILE NARA_DOOR_DEVICES_FILE NARA_HANDLE_REACH_PROFILE NARA_ASSISTANCE_RGBD_TOPIC NARA_RUNTIME_WORLD_FILE NARA_WORLD_FILE NARA_GZ_WORLD NARA_PRECONFIGURED_DOOR_CHECKER NARA_SIM_OPAQUE_DEPTH_APERTURES NARA_OLLAMA_NUM_CTX NARA_LANGUAGE_MODE NARA_FAST_KERNELS_BACKEND NARA_MJPEG_FPS NARA_MJPEG_QUALITY NARA_ASSISTANCE_ADAPTER; do
 if [[ -n "${!NARA_ENV_KEY:-}" ]]; then NARA_OPTIONAL_ENV+=(-e "$NARA_ENV_KEY"); fi
done
docker run "${NARA_ARGS[@]}" "${NARA_OPTIONAL_ENV[@]}" --name nara_hmi_gateway \
 -e "NARA_LLM_MODEL=${NARA_LLM_MODEL:-qwen2.5:3b}" -e "NARA_VLM_MODEL=${NARA_VLM_MODEL:-qwen3.5:2b}" \
 -e "NARA_BINARY_ROUTER=${NARA_BINARY_ROUTER:-1}" \
 "$NARA_HMI_IMAGE" python3 /workspace/backend/app.py alfa
NARA_HEALTH_HOST="${NARA_BIND_HOST:-127.0.0.1}"
if [[ "$NARA_HEALTH_HOST" == "0.0.0.0" ]]; then
 NARA_HEALTH_HOST="127.0.0.1"
elif [[ "$NARA_HEALTH_HOST" == "::" ]]; then
 NARA_HEALTH_HOST="[::1]"
elif [[ "$NARA_HEALTH_HOST" == *:* && "$NARA_HEALTH_HOST" != \[*\] ]]; then
 NARA_HEALTH_HOST="[$NARA_HEALTH_HOST]"
fi
for NARA_ATTEMPT in {1..30}; do
 if curl --max-time 2 -fsS "http://${NARA_HEALTH_HOST}:8000/api/health" >/dev/null 2>&1; then
  echo 'HMI: http://localhost:8000 · Código: http://localhost:8000/codigo'; exit 0
 fi
 sleep 1
done
echo 'O gateway não respondeu. Consulte docker logs nara_hmi_gateway.' >&2
exit 1
