#!/usr/bin/env bash
# Start the local research application without tying it to a terminal session.
set -euo pipefail

nara_sdf_world_name() {
    local sdf_path="$1"
    python3 - "$sdf_path" <<'PY'
import sys, xml.etree.ElementTree as ET
try:
    world = ET.parse(sys.argv[1]).getroot().find('world')
    print((world.get('name') or '').strip() if world is not None else '')
except Exception:
    print('')
PY
}

nara_select_world_source() {
    local repo_root="$1" sim_launch="${2:-sim_all.launch.py}" explicit_world="${3:-}" default_world source_path
    case "$sim_launch" in
        sim_all.launch.py) default_world="/workspace/nara-sim/src/smartwheelchair/worlds/nara_research.world" ;;
        door_lab.launch.py) default_world="/workspace/nara-sim/src/smartwheelchair/worlds/nara_door_lab.world" ;;
        *) echo 'Launch de simulação desconhecido.' >&2; return 1 ;;
    esac
    source_path="${explicit_world:-$default_world}"
    source_path="${source_path/#\/workspace/$repo_root}"
    if [[ ! -f "$source_path" ]]; then
        echo "Arquivo de mundo não encontrado: $source_path" >&2
        return 1
    fi
    printf '%s\n' "$source_path"
}

nara_prepare_world_snapshot() {
    local snapshot_path="$1" source_path="$2" sim_running="${3:-false}"
    local expected_world snapshot_world
    NARA_SNAPSHOT_REPLACED=0
    expected_world="$(nara_sdf_world_name "$source_path")"
    if [[ -z "$expected_world" ]]; then
        echo "Mundo SDF inválido (sem atributo <world name=...>): $source_path" >&2
        return 1
    fi
    if [[ ! -f "$snapshot_path" ]]; then
        if [[ "$sim_running" == true ]]; then
            echo 'Simulação já ativa sem snapshot de lançamento. Preserve/valide o mundo carregado antes de reiniciar a pilha.' >&2
            return 1
        fi
        install -m 444 "$source_path" "$snapshot_path"
        return 0
    fi
    snapshot_world="$(nara_sdf_world_name "$snapshot_path")"
    if [[ -z "$snapshot_world" || "$snapshot_world" != "$expected_world" ]]; then
        if [[ "$sim_running" == true ]]; then
            echo "Snapshot do mundo ativo (${snapshot_world:-inválido}) difere do mundo solicitado (${expected_world}). Pare nara_research_sim e nara_navigation_stack antes de trocar de mundo." >&2
            return 1
        fi
        rm -f "$snapshot_path"
        install -m 444 "$source_path" "$snapshot_path"
        NARA_SNAPSHOT_REPLACED=1
    fi
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return 0
fi

NARA_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "$(git -C "$NARA_REPO_ROOT" branch --show-current)" != AULO-LLM ]]; then
    echo 'Use a branch AULO-LLM para iniciar esta aplicação.' >&2; exit 1
fi
NARA_SIM_LAUNCH="${NARA_SIM_LAUNCH:-sim_all.launch.py}"
NARA_WORLD_SOURCE="$(nara_select_world_source "$NARA_REPO_ROOT" "$NARA_SIM_LAUNCH" "${NARA_WORLD_FILE:-}")"
docker image inspect nara-sim:jazzy >/dev/null
source "$NARA_REPO_ROOT/nara-sim/tools/map_storage.sh"
nara_resolve_map_storage "$NARA_REPO_ROOT"
docker run --rm --user "$(id -u):$(id -g)" -v "$NARA_REPO_ROOT:/workspace" nara-sim:jazzy bash -c 'colcon build --base-paths src --symlink-install'
NARA_MAPS_HOST="${NARA_MAPS_HOST:-$NARA_REPO_ROOT/nara-sim/evidence/maps}"
mkdir -p "$NARA_MAPS_HOST"
export NARA_MAPS_HOST
# Freeze source bytes once per world session. Gazebo, Nav2 and gateway share
# this artifact, so subsequent edits do not change a still-running world.
NARA_WORLD_SNAPSHOT="$NARA_MAPS_HOST/runtime-world.sdf"
NARA_SIM_RUNNING="$(docker inspect nara_research_sim --format '{{.State.Running}}' 2>/dev/null || true)"
NARA_NAV_RUNNING="$(docker inspect nara_navigation_stack --format '{{.State.Running}}' 2>/dev/null || true)"
NARA_STACK_ACTIVE=false
if [[ "$NARA_SIM_RUNNING" == true || "$NARA_NAV_RUNNING" == true ]]; then
    NARA_STACK_ACTIVE=true
fi
nara_prepare_world_snapshot "$NARA_WORLD_SNAPSHOT" "$NARA_WORLD_SOURCE" "$NARA_STACK_ACTIVE"
if [[ "$NARA_STACK_ACTIVE" != true ]]; then
    if docker container inspect nara_research_sim >/dev/null 2>&1; then
        NARA_STOPPED_CMD="$(docker inspect nara_research_sim --format '{{join .Config.Cmd " "}}' 2>/dev/null || true)"
        if [[ "${NARA_SNAPSHOT_REPLACED:-0}" == 1 || "$NARA_STOPPED_CMD" != *" $NARA_SIM_LAUNCH "* ]]; then
            docker rm nara_research_sim >/dev/null
        fi
    fi
    if [[ "${NARA_SNAPSHOT_REPLACED:-0}" == 1 ]] && docker container inspect nara_navigation_stack >/dev/null 2>&1; then
        docker rm nara_navigation_stack >/dev/null
    fi
fi
export NARA_RUNTIME_WORLD_FILE=/workspace/nara-sim/evidence/maps/runtime-world.sdf
NARA_COMMON_ARGS=(--net=host --ipc=host --pid=host --user "$(id -u):$(id -g)"
    -v "$NARA_REPO_ROOT:/workspace" -v "$NARA_MAPS_HOST:/workspace/nara-sim/evidence/maps" -e GZ_PARTITION=nara
    -e FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/nara-sim/config/dds_udp.xml
    -e "NARA_LLM_MODEL=${NARA_LLM_MODEL:-qwen2.5:3b}" -e "NARA_VLM_MODEL=${NARA_VLM_MODEL:-qwen3.5:2b}")
if [[ -n "${NARA_WORLD_FILE:-}" ]]; then NARA_COMMON_ARGS+=(-e NARA_WORLD_FILE); fi
if [[ "${NARA_SIM_OPAQUE_DEPTH_APERTURES:-0}" == 1 ]]; then
    NARA_COMMON_ARGS+=(-e NARA_SIM_OPAQUE_DEPTH_APERTURES=1)
fi
if [[ "${NARA_ASSISTANCE_ARM:-0}" == 1 ]]; then
    NARA_COMMON_ARGS+=(-e NARA_ASSISTANCE_ARM=1)
fi
NARA_COMMON_ARGS+=(-e NARA_RUNTIME_WORLD_FILE)
NARA_DISPLAY_ARGS=(-e "DISPLAY=${DISPLAY:-:1}" -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
if [[ -d /dev/dri ]]; then NARA_DISPLAY_ARGS+=(--device /dev/dri --group-add video); fi
function start_container() {
    local container_name="$1";shift
    if docker container inspect "$container_name" >/dev/null 2>&1; then
        docker start "$container_name" >/dev/null
    else
        docker run -d --name "$container_name" "${NARA_COMMON_ARGS[@]}" "$@" >/dev/null
    fi
}
start_container nara_research_sim "${NARA_DISPLAY_ARGS[@]}" nara-sim:jazzy ros2 launch smartwheelchair "$NARA_SIM_LAUNCH" robot_codename:=alfa camera_type:=rgbd_camera
if [[ "$(docker inspect nara_navigation_stack --format '{{.State.Running}}' 2>/dev/null || true)" != true ]]; then
    export NARA_PRECONFIGURED_DOOR_CHECKER="${NARA_PRECONFIGURED_DOOR_CHECKER:-1}"
fi
start_container nara_navigation_stack nara-sim:jazzy bash -c 'ros2 launch smartwheelchair research_navigation.launch.py robot_codename:=alfa slam_backend:=rgbd'
bash "$NARA_REPO_ROOT/run_unified.sh"
