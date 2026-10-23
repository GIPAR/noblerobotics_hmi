#!/usr/bin/env bash
# ==============================================================================
# NOBLENARA SIM - Runner com Docker, ROS 2 Jazzy, Gazebo Sim e LangGraph Agent
# Suporte total a Wayland / Xwayland com aceleracao de GPU (Mesa / AMD Radeon)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="nara-sim:jazzy"
WORKSPACE_DIR="$SCRIPT_DIR"

# Garante que a imagem exista
if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    echo "Imagem $IMAGE_NAME nao encontrada. Construindo imagem..."
    docker build -t "$IMAGE_NAME" -f "$SCRIPT_DIR/docker/Dockerfile" "$SCRIPT_DIR/docker"
fi

# Configura variaveis graficas para repasse ao container
DISPLAY_ARGS=(
    --user "$(id -u):$(id -g)"
    --ipc=host
    --pid=host
    -e FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/nara-sim/config/dds_udp.xml
    --net=host
    -e "GZ_PARTITION=${GZ_PARTITION:-nara}"
    -e "NARA_LLM_MODEL=${NARA_LLM_MODEL:-qwen2.5:3b}"
    -e "NARA_VLM_MODEL=${NARA_VLM_MODEL:-qwen3.5:2b}"
    -e "DISPLAY=${DISPLAY:-:1}"
    -v "/tmp/.X11-unix:/tmp/.X11-unix:rw"
)

# Adiciona Wayland se disponivel
if [ -n "${WAYLAND_DISPLAY:-}" ] && [ -n "${XDG_RUNTIME_DIR:-}" ]; then
    DISPLAY_ARGS+=(
        -e "WAYLAND_DISPLAY=$WAYLAND_DISPLAY"
        -e "XDG_RUNTIME_DIR=/tmp"
        -v "$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY:/tmp/$WAYLAND_DISPLAY"
    )
fi

# Adiciona aceleracao de GPU (DRI) se disponivel
if [ -d "/dev/dri" ]; then
    DISPLAY_ARGS+=(
        --device "/dev/dri"
        --group-add video
    )
fi

# Prepara comando de execucao no container
CMD="${1:-sim}"
CODENAME="${2:-alfa}"

case "$CMD" in
    autonomy)
        echo "=== SLAM + Nav2: requer simulador e gateway web ativos ($CODENAME) ==="
        docker run -it --rm --net=host --ipc=host --pid=host --user "$(id -u):$(id -g)" \
            -e FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/nara-sim/config/dds_udp.xml \
            -v "$WORKSPACE_DIR:/workspace/nara-sim" "$IMAGE_NAME" \
            bash -c "colcon build --symlink-install && ros2 launch smartwheelchair research_navigation.launch.py robot_codename:=$CODENAME slam_backend:=${3:-rgbd}"
        ;;
    research)
        echo "=== Campus NARA: desafios espaciais + RGB-D ($CODENAME) ==="
        docker run -it --rm \
            "${DISPLAY_ARGS[@]}" \
            -v "$WORKSPACE_DIR:/workspace/nara-sim" \
            "$IMAGE_NAME" \
            bash -c "colcon build --symlink-install && ros2 launch smartwheelchair sim_all.launch.py robot_codename:=$CODENAME world_file:=/workspace/nara-sim/src/smartwheelchair/worlds/nara_research.world camera_type:=rgbd_camera"
        ;;
    sim)
        echo "=== Iniciando Simulacao Completa (Mundo + Cadeira NARA: $CODENAME) ==="
        docker run -it --rm \
            "${DISPLAY_ARGS[@]}" \
            -v "$WORKSPACE_DIR:/workspace/nara-sim" \
            "$IMAGE_NAME" \
            bash -c "colcon build --symlink-install && ros2 launch smartwheelchair sim_all.launch.py robot_codename:=$CODENAME"
        ;;
    agent)
        echo "=== Iniciando NARA LangGraph Agent CLI ($CODENAME) ==="
        docker run -it --rm \
            "${DISPLAY_ARGS[@]}" \
            -v "$WORKSPACE_DIR:/workspace/nara-sim" \
            "$IMAGE_NAME" \
            bash -c "colcon build --symlink-install && python3 /workspace/nara-sim/src/smartwheelchair/scripts/nara_agent_node.py $CODENAME"
        ;;
    world)
        echo "=== Iniciando Mundo no Gazebo Sim ==="
        docker run -it --rm \
            "${DISPLAY_ARGS[@]}" \
            -v "$WORKSPACE_DIR:/workspace/nara-sim" \
            "$IMAGE_NAME" \
            bash -c "colcon build --symlink-install && ros2 launch smartwheelchair worldmuseum.launch.py"
        ;;
    spawn)
        echo "=== Spawnando Cadeira NARA (codename: $CODENAME) ==="
        docker run -it --rm \
            "${DISPLAY_ARGS[@]}" \
            -v "$WORKSPACE_DIR:/workspace/nara-sim" \
            "$IMAGE_NAME" \
            bash -c "colcon build --symlink-install && ros2 launch smartwheelchair noblenara.launch.py robot_codename:=$CODENAME"
        ;;
    teleop)
        echo "=== Teleoperador Teclado NARA ==="
        docker run -it --rm \
            "${DISPLAY_ARGS[@]}" \
            -v "$WORKSPACE_DIR:/workspace/nara-sim" \
            "$IMAGE_NAME" \
            bash -c "ros2 run smartwheelchair teleop_keyboard.py"
        ;;
    slam)
        echo "=== Iniciando SLAM + RViz2 ($CODENAME) ==="
        docker run -it --rm \
            "${DISPLAY_ARGS[@]}" \
            -v "$WORKSPACE_DIR:/workspace/nara-sim" \
            "$IMAGE_NAME" \
            bash -c "colcon build --symlink-install && ros2 launch smartwheelchair slam_rviz.launch.py robot_codename:=$CODENAME"
        ;;
    nav2)
        echo "=== Iniciando Nav2 ($CODENAME) ==="
        docker run -it --rm \
            "${DISPLAY_ARGS[@]}" \
            -v "$WORKSPACE_DIR:/workspace/nara-sim" \
            "$IMAGE_NAME" \
            bash -c "colcon build --symlink-install && ros2 launch smartwheelchair nav2_launch.py robot_codename:=$CODENAME"
        ;;
    bash)
        echo "=== Abrindo Shell Interativo no Container ROS 2 Jazzy ==="
        docker run -it --rm \
            "${DISPLAY_ARGS[@]}" \
            -v "$WORKSPACE_DIR:/workspace/nara-sim" \
            "$IMAGE_NAME" \
            bash
        ;;
    *)
        echo "Uso: $0 [research|sim|agent|autonomy|world|spawn|teleop|slam|nav2|bash] [robot_codename]"
        echo ""
        echo "Exemplos:"
        echo "  $0 sim          # Roda mundo + cadeira NARA no Gazebo"
        echo "  $0 research alfa # Campus de 36 x 28 m com desafios e RGB-D"
        echo "  $0 agent alfa   # Inicia CLI com LangGraph + Llama para falar com a NARA"
        echo "  $0 teleop       # Controle manual por teclado"
        echo "  $0 slam alfa    # Roda SLAM toolbox e abre RViz2"
        echo "  $0 nav2 alfa    # Roda navegacao autonoma Nav2"
        echo "  $0 bash         # Terminal interativo dentro do ROS2"
        ;;
esac
