#!/usr/bin/env bash
set -euo pipefail
NARA_HMI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$NARA_HMI_ROOT"
[[ "$(git branch --show-current)" == AULO-LLM ]] || { echo 'Use AULO-LLM.' >&2; exit 1; }
[[ -f frontend/dist/index.html ]] || { echo 'Execute npm install --prefix frontend e npm run build --prefix frontend.' >&2; exit 1; }
docker image inspect nara-hmi:jazzy >/dev/null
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
NARA_DATA_HOST="${NARA_MAPS_HOST:-$NARA_HMI_ROOT/nara-sim/evidence/maps}"
mkdir -p "$NARA_DATA_HOST"
if [[ ! -w "$NARA_DATA_HOST" ]]; then
  echo "Diretório de mapas sem permissão de escrita: $NARA_DATA_HOST. Corrija o proprietário antes de iniciar." >&2
  exit 1
fi
# Stop before replacing the old writer; never run two final publishers together.
if docker inspect -f '{{.State.Running}}' nara_agent_app 2>/dev/null | grep -q true; then
  curl -fsS -X POST http://127.0.0.1:8000/api/explore/stop >/dev/null
  docker stop --time 5 nara_agent_app >/dev/null
fi
NARA_ARGS=(--rm -d --net=host --ipc=host --user "$(id -u):$(id -g)"
 -v "$NARA_HMI_ROOT:/workspace" -v "$NARA_DATA_HOST:/workspace/nara-sim/evidence/maps"
 -e "NARA_AI_ENABLED=${NARA_AI_ENABLED:-0}" -e PYTHONPATH=/workspace -e GZ_PARTITION=nara -e "GZ_IP=${GZ_IP:-127.0.0.1}"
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
docker run "${NARA_ARGS[@]}" --name nara_safety_bridge nara-hmi:jazzy python3 /workspace/core/safety_bridge.py alfa
NARA_OPTIONAL_ENV=()
for NARA_ENV_KEY in MONGO_URI_LOCAL MONGODB_URI NARA_HMI_PASSWORD; do
 if [[ -n "${!NARA_ENV_KEY:-}" ]]; then NARA_OPTIONAL_ENV+=(-e "$NARA_ENV_KEY"); fi
done
docker run "${NARA_ARGS[@]}" "${NARA_OPTIONAL_ENV[@]}" --name nara_hmi_gateway \
 -e "NARA_LLM_MODEL=${NARA_LLM_MODEL:-qwen2.5:3b}" -e "NARA_VLM_MODEL=${NARA_VLM_MODEL:-qwen3.5:2b}" \
 nara-hmi:jazzy python3 /workspace/backend/app.py alfa
for NARA_ATTEMPT in {1..30}; do
 if curl --max-time 2 -fsS http://127.0.0.1:8000/api/state >/dev/null 2>&1; then
  echo 'HMI: http://localhost:8000 · Código: http://localhost:8000/codigo'; exit 0
 fi
 sleep 1
done
echo 'O gateway não respondeu. Consulte docker logs nara_hmi_gateway.' >&2
exit 1
