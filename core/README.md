# Robótica
Os pacotes ROS 2, URDF, mundos, launch e adaptadores estão em `../nara-sim`, preservando seus caminhos de recursos e compatibilidade com colcon. `safety_bridge.py` roda em processo independente e é o único escritor do cmd_vel final. O gateway é iniciado por `backend/app.py`; a orquestração cognitiva está em `backend/agent/`.
