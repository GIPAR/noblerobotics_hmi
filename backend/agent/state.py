from typing import TypedDict, Optional, Literal
from pydantic import BaseModel, ConfigDict, Field

class RobotAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action_type: Literal[
        "forward", "backward", "turn_left", "turn_right", 
        "stop", "describe_scene", "explore", "export_3d_map", "query_map", "observe_map", "navigate_to_landmark", "chat"
    ] = Field(
        description="Tipo de ação: 'forward', 'backward', 'turn_left', 'turn_right', 'stop', 'describe_scene' (ver câmera), 'explore' (exploração contínua com VLM), 'export_3d_map' (gerar mapa 3D), 'chat'"
    )
    # Distância é a unidade pública dos comandos lineares. `duration` fica
    # apenas para giros e compatibilidade com clientes antigos; nunca deve
    # transformar "4 metros" em quatro segundos.
    distance_m: Optional[float] = Field(
        default=None, ge=0, le=10, allow_inf_nan=False,
        description="Distância linear solicitada em metros (máximo seguro por comando: 10 m)"
    )
    duration: float = Field(default=1.5, ge=0, le=8, allow_inf_nan=False,
                            description="Duração em segundos somente para giros ou comando legado")
    explore_steps: int = Field(default=6, ge=1, le=20, description="Campo legado de compatibilidade; não limita a exploração contínua")
    explanation: str = Field(min_length=1, max_length=240, description="Explicação amigável em português do que a NARA irá fazer")


class AgentState(TypedDict):
    user_input: str
    action_plan: Optional[RobotAction]
    safety_approved: bool
    safety_reason: str
    frontal_laser_dist: float
    last_frame_b64: Optional[str]
    execution_result: str
    final_reply: str
    person_context: dict
    motion_epoch: int


class MapSelection(BaseModel):
    object_id: Optional[str] = Field(default=None, description="ID existente no mapa ou null")

