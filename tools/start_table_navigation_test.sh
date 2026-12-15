#!/usr/bin/env bash
# Separate network/ROS/Gazebo session; never restarts the operator's stack.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(git branch --show-current)" == AULO-LLM ]] || { echo 'Use AULO-LLM.' >&2; exit 1; }
[[ $# == 1 ]] || { echo 'Usage: bash tools/start_table_navigation_test.sh NEW_EVIDENCE_DIRECTORY' >&2; exit 1; }
NARA_TABLE_TRIAL_DIR="$(realpath -m "$1")"
[[ "$NARA_TABLE_TRIAL_DIR" == "$PWD"/* ]] || { echo 'Evidence directory must be inside the repository.' >&2; exit 1; }
[[ ! -e "$NARA_TABLE_TRIAL_DIR/table.world" ]] || { echo 'Use a new trial directory to preserve existing evidence.' >&2; exit 1; }
NARA_TABLE_CONTAINER="${NARA_TABLE_TEST_CONTAINER:-nara_table_navigation_trial}"
NARA_TABLE_SLAM_BACKEND="${NARA_TABLE_SLAM_BACKEND:-lidar}"
NARA_TABLE_RGBD_REGISTRATION="${NARA_TABLE_RGBD_REGISTRATION:-visual}"
case "$NARA_TABLE_RGBD_REGISTRATION" in visual|visual_icp) ;; *) echo 'Unknown RGB-D registration.' >&2;exit 1;; esac
NARA_NAVIGATION_FIXTURE="${NARA_NAVIGATION_FIXTURE:-table}"
NARA_NAVIGATION_ARM="${NARA_NAVIGATION_ARM:-0}"
NARA_TRIAL_NAV_DELAY_S="${NARA_TRIAL_NAV_DELAY_S:-0}"
[[ "$NARA_TRIAL_NAV_DELAY_S" =~ ^([0-9]|[12][0-9]|30)$ ]] || { echo 'Trial navigation delay must be 0 to 30 seconds.' >&2; exit 1; }
case "$NARA_NAVIGATION_ARM" in 0|1) ;; *) echo 'NARA_NAVIGATION_ARM must be 0 or 1.' >&2;exit 1;; esac
case "$NARA_NAVIGATION_FIXTURE" in
 table) NARA_NAVIGATION_GENERATOR=tools/generate_table_navigation_rig.py;;
 handle) NARA_NAVIGATION_GENERATOR=tools/generate_handle_navigation_rig.py;;
 door) NARA_NAVIGATION_GENERATOR=tools/generate_open_door_navigation_rig.py;;
 *) echo 'Fixture must be table, handle or door.' >&2;exit 1;;
esac
case "$NARA_TABLE_SLAM_BACKEND" in lidar|rgbd) ;; *) echo 'SLAM backend must be lidar or rgbd.' >&2;exit 1;; esac
if docker inspect "$NARA_TABLE_CONTAINER" >/dev/null 2>&1; then
 echo "Container $NARA_TABLE_CONTAINER already exists; inspect it before starting another trial." >&2;exit 1
fi
mkdir -p "$NARA_TABLE_TRIAL_DIR/maps"
python3 "$NARA_NAVIGATION_GENERATOR" "$NARA_TABLE_TRIAL_DIR/table.world"
cp "$NARA_TABLE_TRIAL_DIR/table.world" "$NARA_TABLE_TRIAL_DIR/maps/runtime-world.sdf"
NARA_TABLE_DEVICE_ARGS=()
if [[ -d /dev/dri ]]; then NARA_TABLE_DEVICE_ARGS+=(--device /dev/dri); fi
docker run -d --name "$NARA_TABLE_CONTAINER" --user "$(id -u):$(id -g)" --network none --shm-size=512m "${NARA_TABLE_DEVICE_ARGS[@]}" \
 -e ROS_DOMAIN_ID=216 -e GZ_PARTITION=nara_table_navigation_validation -e GZ_IP=127.0.0.1 \
 -e FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/nara-sim/config/dds_udp.xml \
 -e QT_QPA_PLATFORM=offscreen -e PYTHONPATH=/workspace -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
 -e "NARA_TABLE_SLAM_BACKEND=$NARA_TABLE_SLAM_BACKEND" \
 -e "NARA_TABLE_RGBD_REGISTRATION=$NARA_TABLE_RGBD_REGISTRATION" \
 -e "NARA_NAVIGATION_CAMERA_HEIGHT=${NARA_NAVIGATION_CAMERA_HEIGHT:-1.34}" \
 -e "NARA_NAVIGATION_CAMERA_PITCH=${NARA_NAVIGATION_CAMERA_PITCH:-0.0}" \
 -e "NARA_ASSISTANCE_ARM=$NARA_NAVIGATION_ARM" \
 -e "NARA_ASSISTANCE_DEPTH_CAMERA=${NARA_ASSISTANCE_DEPTH_CAMERA:-false}" \
 -e "NARA_TRIAL_NAV_DELAY_S=$NARA_TRIAL_NAV_DELAY_S" \
 -e NARA_RUNTIME_WORLD_FILE=/workspace/nara-sim/evidence/maps/runtime-world.sdf \
 -e NARA_WORLD_FILE=/workspace/nara-sim/evidence/maps/runtime-world.sdf -e ROS_LOG_DIR=/tmp/roslogs \
 -v "$PWD:/workspace" -v "$NARA_TABLE_TRIAL_DIR/maps:/workspace/nara-sim/evidence/maps" \
 -w /workspace "${NARA_TABLE_TEST_IMAGE:-nara-hmi:vision}" bash -c '
 source /opt/ros/jazzy/setup.bash
 source /workspace/nara-sim/install/setup.bash
 NARA_NAVIGATION_ARM_FLAG=false
 if [[ "$NARA_ASSISTANCE_ARM" == 1 ]]; then NARA_NAVIGATION_ARM_FLAG=true; fi
 ros2 launch smartwheelchair sim_all.launch.py world_file:="$NARA_WORLD_FILE" camera_rate:=8 camera_height:="$NARA_NAVIGATION_CAMERA_HEIGHT" camera_pitch:="$NARA_NAVIGATION_CAMERA_PITCH" occupant:="$NARA_NAVIGATION_ARM_FLAG" assistance_arm:="$NARA_NAVIGATION_ARM_FLAG" assistance_gripper:="$NARA_NAVIGATION_ARM_FLAG" assistance_depth_camera:="$NARA_ASSISTANCE_DEPTH_CAMERA" > /tmp/table-sim.log 2>&1 &
 (sleep "$NARA_TRIAL_NAV_DELAY_S"; exec ros2 launch smartwheelchair research_navigation.launch.py slam_backend:="$NARA_TABLE_SLAM_BACKEND" rgbd_registration:="$NARA_TABLE_RGBD_REGISTRATION") > /tmp/table-nav.log 2>&1 &
 NARA_USE_SIM_TIME=1 NARA_SAFETY_REQUIRE_ODOM_TF=1 python3 core/safety_bridge.py alfa > /tmp/table-safety.log 2>&1 &
 wait'
echo "Isolated trial: $NARA_TABLE_CONTAINER; evidence: $NARA_TABLE_TRIAL_DIR"
