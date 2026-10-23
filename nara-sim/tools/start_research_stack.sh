#!/usr/bin/env bash
# Start the local research application without tying it to a terminal session.
set -euo pipefail
NARA_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "$(git -C "$NARA_REPO_ROOT" branch --show-current)" != AULO-LLM ]]; then
    echo 'Use a branch AULO-LLM para iniciar esta aplicação.' >&2; exit 1
fi
docker image inspect nara-sim:jazzy >/dev/null
docker run --rm --user "$(id -u):$(id -g)" -v "$NARA_REPO_ROOT:/workspace" nara-sim:jazzy bash -c 'colcon build --symlink-install'
NARA_MAPS_HOST="${NARA_MAPS_HOST:-$NARA_REPO_ROOT/nara-sim/evidence/maps}"
mkdir -p "$NARA_MAPS_HOST"
export NARA_MAPS_HOST
NARA_COMMON_ARGS=(--net=host --ipc=host --pid=host --user "$(id -u):$(id -g)"
    -v "$NARA_REPO_ROOT:/workspace" -v "$NARA_MAPS_HOST:/workspace/nara-sim/evidence/maps" -e GZ_PARTITION=nara
    -e FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/nara-sim/config/dds_udp.xml
    -e "NARA_LLM_MODEL=${NARA_LLM_MODEL:-qwen2.5:3b}" -e "NARA_VLM_MODEL=${NARA_VLM_MODEL:-qwen3.5:2b}")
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
start_container nara_research_sim "${NARA_DISPLAY_ARGS[@]}" nara-sim:jazzy bash -c 'ros2 launch smartwheelchair sim_all.launch.py robot_codename:=alfa camera_type:=rgbd_camera'
start_container nara_navigation_stack nara-sim:jazzy bash -c 'ros2 launch smartwheelchair research_navigation.launch.py robot_codename:=alfa slam_backend:=rgbd'
bash "$NARA_REPO_ROOT/run_unified.sh"
