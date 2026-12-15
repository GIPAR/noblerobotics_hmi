from typing import TypedDict, Optional, Literal, NotRequired
from pydantic import BaseModel, ConfigDict, Field, model_validator
from backend.agent.units import MAX_DISTANCE_M

class RobotAction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    action_type: Literal[
        "forward", "backward", "move_left", "move_right", "turn_left", "turn_right", "arc_move",
        "stop", "describe_scene", "query_visible_doors", "explore", "export_3d_map", "query_map", "observe_map", "name_room", "navigate_to_landmark", "navigate_to_place", "resume_navigation", "follow_corridor", "cross_door", "approach_door", "assist_door", "query_sensors", "chat"
    ] = Field(
        description=(
            "Tipo de ação: 'forward', 'backward', 'move_left', 'move_right', 'turn_left', 'turn_right', 'arc_move', "
            "'stop', 'describe_scene', 'query_visible_doors', 'explore', 'export_3d_map', 'query_map', "
            "'observe_map', 'name_room', 'navigate_to_landmark', 'navigate_to_place', 'resume_navigation', "
            "'follow_corridor', 'cross_door', 'approach_door', 'assist_door', 'query_sensors', 'chat'"
        )
    )
    # Distância é a unidade pública dos comandos lineares. `duration` fica
    # apenas para giros e compatibilidade com clientes antigos; nunca deve
    # transformar "4 metros" em quatro segundos.
    distance_m: Optional[float] = Field(
        default=None, gt=0, le=MAX_DISTANCE_M, allow_inf_nan=False,
        description="Distância linear solicitada em metros (limite operacional por comando: 20 m)"
    )
    angle_deg: Optional[float] = Field(default=None,gt=0,le=180,allow_inf_nan=False,
        description='Ângulo em graus somente para turn_left/turn_right/arc_move; padrão 90')
    arc_linear: Optional[Literal['forward', 'backward']] = None
    arc_turn: Optional[Literal['left', 'right']] = None
    episodic_min_doors: Optional[int] = Field(default=None, ge=1, le=6)
    room_name: Optional[str] = Field(default=None, min_length=1, max_length=80)
    target_id: Optional[str] = Field(default=None,max_length=100,
        description='ID observado, somente para cross_door, approach_door, assist_door, navigate_to_landmark, navigate_to_place ou resume_navigation')
    door_assistance: Optional[Literal[
        'request_help','approach_handle','inspect_viewpoint','verify_grip',
        'confirm_grip','authorize_pull','continue_pull','release_arm','status','cancel'
    ]] = None
    door_ordinal: Optional[int] = Field(default=None,ge=1,le=10)
    door_side: Optional[Literal['left','right','either','unspecified']] = None
    duration: float = Field(default=1.5, ge=0, le=8, allow_inf_nan=False,
                            description="Duração em segundos somente para giros ou comando legado")
    continuous: bool = Field(default=False,
                             description="Se verdadeiro, avança continuamente até ordem de parada ou sensor de obstáculo")
    explore_steps: int = Field(default=6, ge=1, le=20, description="Campo legado de compatibilidade; não limita a exploração contínua")
    explanation: str = Field(min_length=1, max_length=1200, description="Resposta ou explicação breve no idioma ativo; nunca comprova execução")

    @model_validator(mode="after")
    def validate_distance_for_action(self):
        if self.action_type in {"forward", "backward", "move_left", "move_right", "arc_move"}:
            if self.distance_m is None:
                raise ValueError("Movimento linear exige distance_m explícita e válida")
        elif self.distance_m is not None:
            raise ValueError("distance_m pertence somente a movimentos lineares")
        if self.action_type == "arc_move":
            if self.arc_linear is None or self.arc_turn is None or self.angle_deg is None:
                raise ValueError("Manobra curva exige arc_linear, arc_turn e angle_deg válidos")
        elif self.arc_linear is not None or self.arc_turn is not None:
            raise ValueError("Parâmetros de arco pertencem somente a arc_move")
        if self.angle_deg is not None and self.action_type not in {'turn_left','turn_right','arc_move'}:
            raise ValueError('Ângulo pertence somente a giros ou manobras curvas')
        if self.episodic_min_doors is not None and self.action_type != 'navigate_to_place':
            raise ValueError('Filtro episódico de portas pertence somente a navigate_to_place')
        if self.action_type == 'name_room':
            if not self.room_name:
                raise ValueError('Nomeação de ambiente exige room_name')
        elif self.room_name is not None:
            raise ValueError('room_name pertence somente a name_room')
        if self.target_id is not None and self.action_type not in {'cross_door','approach_door','assist_door','navigate_to_landmark','navigate_to_place','resume_navigation'}:
            raise ValueError('Destino pertence somente a ferramentas de navegação')
        if self.action_type == 'approach_door' and not self.target_id:
            raise ValueError('Aproximação à porta exige porta observada (target_id)')
        if self.action_type=='assist_door':
            if not self.target_id or self.door_assistance is None:raise ValueError('Assistência exige porta observada e escolha explícita')
        elif self.door_assistance is not None:raise ValueError('Escolha pertence somente à assistência de porta')
        if self.action_type=='follow_corridor':
            if self.door_ordinal is None or self.door_side is None:raise ValueError('Missão de corredor exige ordem e lado')
        elif self.door_ordinal is not None or self.door_side is not None:raise ValueError('Ordem/lado pertencem à missão de corredor')
        return self


class AgentState(TypedDict):
    manual_assistance_turn: NotRequired[Optional[dict]]
    conversation_id: NotRequired[Optional[str]]
    conversation_history: NotRequired[list]
    language_mode: NotRequired[Optional[str]]
    resolved_language: NotRequired[Optional[str]]
    original_goal: NotRequired[Optional[list]]
    reference_scene: NotRequired[Optional[dict]]
    conversation_only: NotRequired[bool]
    can_request_operator_help: NotRequired[bool]
    deadline: NotRequired[float]
    dialogue_focus: NotRequired[Optional[dict]]
    voice_prosody: NotRequired[Optional[dict]]
    steering_resolution: NotRequired[Optional[dict]]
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
    intent_source: NotRequired[Literal["deterministic", "ollama", "antigravity", "rejected"]]
    intent_error: NotRequired[str]
    intent_latency_ms: NotRequired[float]


class MapSelection(BaseModel):
    object_id: Optional[str] = Field(default=None, description="ID existente no mapa ou null")

