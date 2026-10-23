FROM osrf/ros:jazzy-desktop-full

ENV DEBIAN_FRONTEND=noninteractive

# Instala dependencias complementares da simulacao NARA e ferramentas de IA
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-gz-ros2-control \
    ros-jazzy-slam-toolbox \
    ros-jazzy-rtabmap-ros \
    ros-jazzy-navigation2 \
    ros-jazzy-nav2-bringup \
    ros-jazzy-nav2-map-server \
    ros-jazzy-teleop-twist-keyboard \
    ros-jazzy-joint-state-publisher \
    ros-jazzy-joint-state-publisher-gui \
    ros-jazzy-xacro \
    mesa-utils \
    python3-pip \
    python3-opencv \
    && rm -rf /var/lib/apt/lists/*

# Instala LangGraph, suporte a Ollama e provedores de IA
RUN pip install --break-system-packages --no-cache-dir \
    langgraph \
    langchain-ollama \
    langchain-core \
    langchain-google-genai \
    pydantic \
    requests \
    fastapi \
    uvicorn \
    websockets

WORKDIR /workspace/nara-sim

# Configura o environment para sessoes interativas e entrypoint
RUN echo "source /opt/ros/jazzy/setup.bash" >> /etc/bash.bashrc && \
    echo "if [ -f /workspace/nara-sim/install/setup.bash ]; then source /workspace/nara-sim/install/setup.bash; fi" >> /etc/bash.bashrc

ENTRYPOINT ["/bin/bash", "-c", "source /opt/ros/jazzy/setup.bash && if [ -f /workspace/nara-sim/install/setup.bash ]; then source /workspace/nara-sim/install/setup.bash; fi && exec \"$@\"", "--"]
CMD ["bash"]
