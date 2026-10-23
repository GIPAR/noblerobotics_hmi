from typing import TypedDict, Optional, Literal, NotRequired
from pydantic import BaseModel, ConfigDict, Field, model_validator

class RobotAction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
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
        default=None, gt=0, le=10, allow_inf_nan=False,
        description="Distância linear solicitada em metros (máximo seguro por comando: 10 m)"
    )
    duration: float = Field(default=1.5, ge=0, le=8, allow_inf_nan=False,
                            description="Duração em segundos somente para giros ou comando legado")
    explore_steps: int = Field(default=6, ge=1, le=20, description="Campo legado de compatibilidade; não limita a exploração contínua")
    explanation: str = Field(min_length=1, max_length=240, description="Explicação amigável em português do que a NARA irá fazer")

    @model_validator(mode="after")
    def validate_distance_for_action(self):
        if self.action_type in {"forward", "backward"}:
            if self.distance_m is None:
                raise ValueError("Movimento linear exige distance_m explícita e válida")
        elif self.distance_m is not None:
            raise ValueError("distance_m pertence somente a movimentos lineares")
        return self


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
    intent_source: NotRequired[Literal["deterministic", "ollama", "rejected"]]
    intent_error: NotRequired[str]
    intent_latency_ms: NotRequired[float]


class MapSelection(BaseModel):
    object_id: Optional[str] = Field(default=None, description="ID existente no mapa ou null")

