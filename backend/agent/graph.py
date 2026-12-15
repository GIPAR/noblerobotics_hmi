"""Cognitive orchestration; hardware operations go through the injected robot adapter."""
import copy, json, math, os, re, stat, tempfile, threading, time, requests
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4
from dataclasses import replace
from typing import Any, Dict, List, Optional
import numpy as np
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END
from nara_orchestration import TracedStateGraph
from nara_exploration import ExplorationService
from nara_web_server import notify_state_transition, notify_new_landmark, SHARED_STATE
from backend.agent.binary_router import ollama_keep_alive, ollama_num_ctx
from backend.agent.state import AgentState, RobotAction, MapSelection
from backend.agent.intent import parse_robot_intent
from backend.agent.door_dialogue import DoorDialogues

_FALLBACK_ROUTES_LOCK = threading.Lock()
_FALLBACK_NAV_LOCK = threading.Lock()
_FALLBACK_OFFERS_LOCK = threading.Lock()
_FALLBACK_TABLE_LOCK = threading.Lock()
_FALLBACK_DOOR_INSPECT_LOCK = threading.Lock()
_FALLBACK_PROPOSAL_LOCK = threading.RLock()
_FALLBACK_CHAT_ACTIVITY_LOCK = threading.Lock()

# --- Real-chair propose-and-confirm / shadow-mode gate --------------------------------
# Contract-level motion tools that require explicit 1-click / vocal confirmation when
# `confirm_motion` is enabled (and are NEVER executed when `shadow_mode` is enabled).
# L0 `stop` and every read-only tool are never intercepted.
MOTION_CONFIRM_ACTIONS = frozenset({
    'move_relative', 'navigate_to', 'cross_door', 'approach_door', 'explore', 'approach_table',
})
NEVER_INTERCEPT_ACTIONS = frozenset({
    'stop', 'chat', 'describe_environment', 'list_places', 'status',
    'describe_scene', 'query_visible_doors', 'query_map', 'observe_map', 'name_room', 'query_sensors', 'export_3d_map',
})
_INTERNAL_TO_CONTRACT_MOTION = {
    'forward': 'move_relative', 'backward': 'move_relative',
    'move_left': 'move_relative', 'move_right': 'move_relative',
    'turn_left': 'move_relative', 'turn_right': 'move_relative',
    'arc_move': 'move_relative',
    'navigate_to_landmark': 'navigate_to', 'navigate_to_place': 'navigate_to',
    'resume_navigation': 'navigate_to', 'follow_corridor': 'navigate_to',
    'cross_door': 'cross_door', 'approach_door': 'approach_door', 'explore': 'explore',
}
_READ_ONLY_DOOR_ASSISTANCE = frozenset({'status', 'cancel', 'request_help'})
PROPOSAL_TTL_S = 20.0
_SHADOW_AUDIT_MAX_LINE_BYTES = 16384
_VOCAL_CONFIRM_RE = re.compile(
    r'^(?:nara\s*[,!.:-]?\s*)?(?:'
    r'confirmar|confirmo|confirma|confirmado|sim,?\s+pode\s+ir|sim,?\s+confirmo|pode\s+ir|'
    r'confirm|confirmed|yes,?\s+go\s+ahead|yes,?\s+confirm|go\s+ahead'
    r')\s*[.!]*\s*$'
)
_VOCAL_CANCEL_RE = re.compile(
    r'^(?:nara\s*[,!.:-]?\s*)?(?:'
    r'cancelar|cancela|cancelo|nao|nao,?\s+cancela|nao\s+quero|'
    r'cancel|no|no,?\s+cancel|cancel\s+it'
    r')\s*[.!]*\s*$'
)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {'1', 'true', 'yes', 'on'}


def _json_safe_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        num = float(value)
        if not math.isfinite(num):
            return None
        return int(value) if isinstance(value, (int, np.integer)) else round(num, 4)
    return None


def _json_clean(value: Any, *, _depth: int = 0) -> Any:
    if _depth > 6:
        return str(value)[:120]
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        num = float(value)
        return round(num, 6) if math.isfinite(num) else None
    if isinstance(value, np.ndarray):
        return _json_clean(value.tolist(), _depth=_depth + 1)
    if isinstance(value, dict):
        return {str(k)[:80]: _json_clean(v, _depth=_depth + 1) for k, v in list(value.items())[:32]}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_clean(v, _depth=_depth + 1) for v in list(value)[:32]]
    return str(value)[:200]


def _finite_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _single_lidar_active(node: Any) -> bool:
    profile = getattr(node, 'runtime_profile', None) if node is not None else None
    raw = getattr(profile, 'single_lidar_360', None) if profile is not None else None
    if isinstance(raw, bool):
        return raw
    if getattr(node, 'single_lidar_360', False) is True:
        return True
    return _env_flag('NARA_SINGLE_LIDAR_360')


def _base_nav2_active(node: Any) -> bool:
    profile = getattr(node, 'runtime_profile', None) if node is not None else None
    owner = getattr(profile, 'actuation_owner', None) if profile is not None else None
    if isinstance(owner, str):
        return owner == 'base_nav2'
    return os.getenv('NARA_ACTUATION_OWNER', '').strip() == 'base_nav2'


def _can_publish_direct_twist(node: Any) -> bool:
    if node is None or not callable(getattr(node, 'publish_twist', None)):
        return False
    profile = getattr(node, 'runtime_profile', None)
    if profile is not None:
        may = getattr(profile, 'may_publish_cmd_vel', None)
        if isinstance(may, bool):
            return may
        if getattr(profile, 'shadow_mode', None) is True:
            return False
        owner = getattr(profile, 'actuation_owner', None)
        if isinstance(owner, str) and owner != 'safety_bridge':
            return False
    if _env_flag('NARA_SHADOW_MODE'):
        return False
    if os.getenv('NARA_ACTUATION_OWNER', '').strip() == 'base_nav2':
        return False
    return True

_STANDOFF_OFFER_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'\bPosso parar(\s+a\s+~?1[.,]5\s*m)\b'), r'Posso me aproximar\1'),
    (re.compile(r'\bposso parar(\s+a\s+~?1[.,]5\s*m)\b'), r'posso me aproximar\1'),
    (re.compile(r'\bparar(\s+a\s+~?1[.,]5\s*m)\b'), r'me aproximar\1'),
    (re.compile(r'\bPosso parar(\s+(?:de|em|na)\s+frente)\b'), r'Posso me aproximar\1'),
    (re.compile(r'\bposso parar(\s+(?:de|em|na)\s+frente)\b'), r'posso me aproximar\1'),
    (re.compile(r'\bpara parar(\s+(?:de|em|na)\s+frente)\b'), r'para se posicionar\1'),
    (re.compile(r'\bI can stop(\s+(?:at\s+)?~?1\.5\s*m)\b'), r'I can position myself\1'),
    (re.compile(r'\bcan stop(\s+(?:at\s+)?~?1\.5\s*m)\b'), r'can position myself\1'),
    (re.compile(r'\bI can stop(\s+in\s+front\s+of)\b'), r'I can position myself\1'),
    (re.compile(r'\bcan stop(\s+in\s+front\s+of)\b'), r'can position myself\1'),
    (re.compile(r'\bto stop(\s+in\s+front\s+of)\b'), r'to position myself\1'),
)

_STANDOFF_OFFER_CUE_RE = re.compile(
    r'\b(?:posso\s+(?:me\s+aproximar|parar|ficar\s+de\s+frente|ir\s+ate)|'
    r'i\s+can\s+(?:position\s+myself|approach|move\s+to\s+a\s+frontal|stop(?:\s+at)?\s+~?1\.5\s*m|stop\s+in\s+front\s+of))\b'
)

_NEGATED_OFFER_CLAUSE_RE = re.compile(
    r'\b(?:nao\s+posso|nunca\s+posso|jamais\s+posso|sem\s+poder|nao\s+consigo|'
    r'cannot|can\'?t|unable\s+to|not\s+able\s+to|won\'?t\s+(?:be\s+able\s+to\s+)?(?:approach|position|stop))\b'
    r'|\b(?:nao|nunca|jamais|nem|not|never)\s+(?:posso|i\s+can|can)\b'
)

_DOOR_OR_STANDOFF_ANCHOR_RE = re.compile(
    r'\b(?:portas?|vaos?|batentes?|passagem|entradas?|doors?|doorways?|thresholds?|1[.,]5\s*m)\b'
)

_NON_DOOR_TARGET_RE = re.compile(
    r'\b(?:mesas?|cadeiras?|bancos?|sofas?|paine(?:l|is)|bebedouros?|lixeiras?|elevador(?:es)?|rampas?|balc(?:ao|oes)|'
    r'tables?|chairs?|bench(?:es)?|couch(?:es)?|panels?|fountains?|bins?|elevators?|ramps?|counters?)\b'
)

_MULTI_OPTION_OFFER_RE = re.compile(
    r'\b(?:'
    r'solicitar\s+ajuda|pedir\s+ajuda|usar\s+a\s+passagem|atravessar\s+a\s+(?:outra|porta\s+aberta)|'
    r'request\s+help|ask\s+for\s+help|use\s+the\s+open|cross\s+the\s+(?:other|open)'
    r')\b'
    r'|\b(?:esquerda|left)\b.*\b(?:ou|or)\b.*\b(?:direita|right)\b'
    r'|\b(?:direita|right)\b.*\b(?:ou|or)\b.*\b(?:esquerda|left)\b'
)

_QUERY_MAP_OBJECTS_RE = re.compile(
    r'\b(?:objetos?|marcos?|mesas?|cadeiras?|pain(?:el|eis)|bebedouros?|lixeiras?|bancos?|sofas?|'
    r'objects?|landmarks?|tables?|chairs?|panels?|water\s+fountains?|fountains?|bins?|bench(?:es)?|couch(?:es)?)\b'
)

_QUERY_MAP_REGIONS_RE = re.compile(
    r'\b(?:salas?|comodos?|ambientes?|lugar(?:es)?|locais|corredor(?:es)?|areas?|'
    r'rooms?|places?|corridors?|hallways?)\b'
    r'|\b(?:what(?:\s+is|\'s)?|which|list|show)\s+(?:all\s+)?(?:the\s+)?mapped\b'
)


def _sanitize_standoff_offer_phrasing(reply: str) -> str:
    """Rewrite outbound standoff offers so NARA never primes users into saying L0 E-Stop words."""
    if not isinstance(reply, str) or not reply:
        return reply
    out = reply
    for pattern, repl in _STANDOFF_OFFER_REWRITES:
        out = pattern.sub(repl, out)
    return out


def _safe_inline_json(data: Any) -> str:
    """Serialize JSON safely for inline <script> blocks (blocks </script> and JS line-separator XSS)."""
    raw = json.dumps(data, ensure_ascii=False)
    return (
        raw.replace('&', '\\u0026')
        .replace('<', '\\u003c')
        .replace('>', '\\u003e')
        .replace('\u2028', '\\u2028')
        .replace('\u2029', '\\u2029')
    )


def _narrow_door_refusal(width_m: float, min_width_m: float, *, lang: str = 'pt-BR') -> str:
    """Bilingual fail-closed refusal for narrow doorways (< wheelchair width + safety margin)."""
    if lang == 'en-US':
        return (
            f'The measured doorway width is {width_m:.2f} m, below the {min_width_m:.2f} m lateral clearance '
            'required for the wheelchair. I stopped safely without crossing; I can request human assistance '
            'or look for an accessible wider passage.'
        )
    return (
        f'O vão medido tem {width_m:.2f} m (abaixo dos {min_width_m:.2f} m; falta a margem lateral exigida para a cadeira). '
        'Parei com segurança sem atravessar; posso solicitar auxílio humano ou procurar uma passagem mais larga.'
    )


def _callable_accepts_kwarg(fn: Any, kw_name: str) -> bool:
    """Return True if callable (or its Mock side_effect) accepts kw_name or **kwargs."""
    import inspect

    target = getattr(fn, 'side_effect', None)
    check_fn = target if callable(target) else fn
    try:
        sig = inspect.signature(check_fn)
    except (TypeError, ValueError):
        return False
    return (
        kw_name in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )


def _align_upgraded_door_geom(upgraded: Dict[str, Any], initial_portal_yaw: float | None) -> Dict[str, Any]:
    """Preserve initial portal normal sign when match_door_by_geometry matches an unoriented portal (+pi)."""
    aligned = copy.deepcopy(upgraded)
    raw_yaw = aligned.get('yaw')
    if (
        initial_portal_yaw is not None
        and isinstance(raw_yaw, (int, float))
        and not isinstance(raw_yaw, bool)
        and math.isfinite(raw_yaw)
        and isinstance(initial_portal_yaw, (int, float))
        and math.isfinite(initial_portal_yaw)
        and math.cos(float(raw_yaw) - float(initial_portal_yaw)) < 0.0
    ):
        aligned['yaw'] = math.atan2(
            math.sin(float(raw_yaw) + math.pi),
            math.cos(float(raw_yaw) + math.pi),
        )
    return aligned


def _pick_safe_standoff_goal(
    nav: Any,
    pool: Any,
    *,
    door_geom: Dict[str, Any] | None,
    side: int,
    expected_epoch: int,
    node: Any = None,
    start_pose: Any = None,
    deadline: float | None = None,
    default_timeout: float = 0.9,
):
    """Select the first standoff/advance pose whose planned path stays strictly on side of door_geom."""
    from backend.agent.door_crossing import path_stays_on_side

    candidates = list(pool or [])[:6]
    if not candidates or door_geom is None:
        return None

    path_cost_fn = getattr(nav, 'path_cost', None)
    has_path_cost = callable(path_cost_fn)
    supports_validator = _callable_accepts_kwarg(path_cost_fn, 'path_validator') if has_path_cost else False

    def _validator(pts, dg=door_geom, sd=side):
        return None if path_stays_on_side(pts, dg, sd) else 'Rota cruza o vão não confirmado'

    for cand in candidates:
        if node is not None and (
            getattr(node, 'stop_requested', False)
            or getattr(node, 'motion_epoch', expected_epoch) != expected_epoch
        ):
            return None
        if start_pose is not None and len(start_pose) >= 2:
            chord = [(float(start_pose[0]), float(start_pose[1])), (float(cand[0]), float(cand[1]))]
            if not path_stays_on_side(chord, door_geom, side):
                continue
        elif not path_stays_on_side([(float(cand[0]), float(cand[1]))], door_geom, side):
            continue
        if not has_path_cost:
            return cand
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                break
            timeout = min(float(default_timeout), remaining)
        else:
            timeout = float(default_timeout)
        kwargs: Dict[str, Any] = {'expected_epoch': expected_epoch, 'timeout': timeout}
        if supports_validator:
            kwargs['path_validator'] = _validator
        cost, _ = path_cost_fn(*cand, **kwargs)
        if cost is not None:
            return cand
    return None

def _describe_motion_plan(plan: Any, lang: str = 'pt-BR') -> str:
    """Human-readable PT-BR/EN summary of a validated motion plan (never contains L0 stop words)."""
    at = getattr(plan, 'action_type', '')
    en = lang == 'en-US'
    dist = getattr(plan, 'distance_m', None)
    angle = getattr(plan, 'angle_deg', None) or 90
    target = getattr(plan, 'target_id', None) or ''
    d_txt = f'{float(dist):.1f} m' if isinstance(dist, (int, float)) and math.isfinite(dist) else ('a short distance' if en else 'uma curta distância')
    if at == 'forward':
        if getattr(plan, 'continuous', False):
            return 'move forward continuously' if en else 'avançar continuamente'
        return f'move forward {d_txt}' if en else f'avançar {d_txt}'
    if at == 'backward':
        return f'move backward {d_txt}' if en else f'recuar {d_txt}'
    if at in {'move_left', 'move_right'}:
        side = ('left' if at == 'move_left' else 'right') if en else ('à esquerda' if at == 'move_left' else 'à direita')
        return f'shift to the {side} {d_txt}' if en else f'deslocar {side} {d_txt}'
    if at in {'turn_left', 'turn_right'}:
        side = ('left' if at == 'turn_left' else 'right') if en else ('à esquerda' if at == 'turn_left' else 'à direita')
        return f'turn {side} {float(angle):.0f}°' if en else f'girar {side} {float(angle):.0f}°'
    if at == 'arc_move':
        lin_en = 'reverse' if getattr(plan, 'arc_linear', None) == 'backward' else 'move forward'
        lin_pt = 'recuar em curva' if getattr(plan, 'arc_linear', None) == 'backward' else 'avançar em curva'
        side = ('left' if getattr(plan, 'arc_turn', None) == 'left' else 'right') if en else ('à esquerda' if getattr(plan, 'arc_turn', None) == 'left' else 'à direita')
        return f'{lin_en} {side} ({d_txt}, {float(angle):.0f}°)' if en else f'{lin_pt} {side} ({d_txt}, {float(angle):.0f}°)'
    if at in {'navigate_to_landmark', 'navigate_to_place'}:
        return f'navigate to "{target}"' if en else f'navegar até "{target}"'
    if at == 'resume_navigation':
        return 'resume the pending navigation' if en else 'retomar a navegação pendente'
    if at == 'follow_corridor':
        ordinal = getattr(plan, 'door_ordinal', None)
        if ordinal:
            return f'follow the corridor to door #{ordinal}' if en else f'seguir o corredor até a {ordinal}ª porta'
        return 'follow the corridor' if en else 'seguir o corredor'
    if at == 'cross_door':
        return f'cross door "{target}"' if en else f'atravessar a porta "{target}"'
    if at == 'approach_door':
        return (f'position myself about 1.5 m in front of door "{target}"' if en
                else f'me aproximar a ~1,5 m da porta "{target}"')
    if at == 'explore':
        return 'explore the environment autonomously' if en else 'explorar o ambiente de forma autônoma'
    if at == 'assist_door':
        mode = getattr(plan, 'door_assistance', None) or ''
        return f'door assistance ({mode})' if en else f'assistência à porta ({mode})'
    return at


class NaraAgentSystem:
    _pick_safe_standoff_goal = staticmethod(_pick_safe_standoff_goal)
    MOTION_CONFIRM_ACTIONS = MOTION_CONFIRM_ACTIONS

    def __init__(self, ros_node):
        self.ros_node = ros_node
        self.text_model_name = os.getenv("NARA_LLM_MODEL", "qwen2.5:3b")
        self.vision_model_name = os.getenv("NARA_VLM_MODEL", "qwen3.5:2b")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        
        print(f"\n[LangGraph] Conectando ao Ollama em: {self.ollama_base_url}")
        print(f"[LangGraph] LLM de Raciocínio (Leve): {self.text_model_name}")
        print(f"[LangGraph] Modo: Leve (Raciocínio Qwen + Sensores ROS 2)")
        
        self.llm = ChatOllama(
            base_url=self.ollama_base_url,
            model=self.text_model_name,
            temperature=0.0,
            num_ctx=ollama_num_ctx(self.text_model_name),
            keep_alive=ollama_keep_alive(),
            reasoning=False,
            client_kwargs={"timeout": 30}
        )
        
        self.exploration = ExplorationService(self.ros_node, lambda: self.vision_model_name)
        self.ros_node.exploration = self.exploration
        self.command_lock = threading.Lock()
        self._pending_routes_lock = threading.Lock()
        self._pending_nav_lock = threading.Lock()
        self._pending_offers_lock = threading.Lock()
        self._table_fallback_lock = threading.Lock()
        self._door_inspection_lock = threading.Lock()
        self._chat_activity_lock = threading.Lock()
        self._chat_in_flight_count = 0
        self.chat_in_flight = False
        self.last_turn_at = None
        if self.ros_node is not None:
            try:
                self.ros_node.chat_in_flight = False
                self.ros_node.last_chat_activity_at = None
            except Exception:
                pass
        self.door_dialogues = DoorDialogues()
        self.landmark_dialogues = DoorDialogues(goal='navigate_to_landmark')
        from backend.agent.manual_door import ManualDoorDialogues
        self.manual_door_dialogues = ManualDoorDialogues()
        from backend.agent.conversation import ConversationMemory
        self.conversations = ConversationMemory()
        self.pending_navigation = {}
        self.pending_routes = {}
        self.pending_offers = {}
        self.pending_door_inspection = None
        self._door_inspection_notices = {}
        self._door_inspection_attempts = {}
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = TracedStateGraph(AgentState, 'commands')
        
        # Nós
        builder.add_node("parse_intent", self.node_parse_intent)
        builder.add_node("safety_guard", self.node_safety_guard)
        builder.add_node("motion_executor", self.node_motion_executor)
        builder.add_node("vision_describer", self.node_vision_describer)
        builder.add_node("autonomous_explorer", self.node_autonomous_explorer)
        builder.add_node("map_3d_exporter", self.node_map_3d_exporter)
        builder.add_node("generate_response", self.node_generate_response)
        builder.add_node("query_map", self.node_query_map)
        builder.add_node("observe_map", self.node_observe_map)
        builder.add_node("name_room", self.node_name_room)
        builder.add_node("query_sensors", self.node_query_sensors)
        builder.add_node("navigate_to_landmark", self.node_semantic_goal)
        builder.add_node("cross_door", self.node_cross_door)
        builder.add_node("approach_door", self.node_approach_door)
        builder.add_node("assist_door", self.node_assist_door)
        builder.add_node("navigate_to_place", self.node_navigate_place)
        builder.add_node("resume_navigation", self.node_resume_navigation)
        builder.add_node("follow_corridor", self.node_follow_corridor)
        builder.add_node("motion_gate", self.node_motion_gate)
        
        builder.set_entry_point("parse_intent")
        
        def route_by_action(state: AgentState):
            plan = state.get("action_plan")
            if plan and self._motion_gate_contract(plan) is not None:
                return "motion_gate"
            return self._route_for_plan(plan)
                
        builder.add_conditional_edges(
            "parse_intent",
            route_by_action,
            {
                "motion_gate": "motion_gate",
                "vision_describer": "vision_describer",
                "autonomous_explorer": "autonomous_explorer",
                "map_3d_exporter": "map_3d_exporter",
                "safety_guard": "safety_guard",
                "generate_response": "generate_response",
                "query_map": "query_map", "observe_map": "observe_map", "name_room": "name_room", "navigate_to_landmark": "navigate_to_landmark", "cross_door":"cross_door", "approach_door":"approach_door", "query_sensors":"query_sensors",
                "navigate_to_place":"navigate_to_place", "resume_navigation":"resume_navigation", "follow_corridor":"follow_corridor", "assist_door":"assist_door"
            }
        )
        
        builder.add_edge("vision_describer", "generate_response")
        builder.add_edge("autonomous_explorer", "generate_response")
        builder.add_edge("map_3d_exporter", "generate_response")
        builder.add_edge("safety_guard", "motion_executor")
        builder.add_edge("motion_executor", "generate_response")
        builder.add_edge("generate_response", END)
        builder.add_edge("query_map", "generate_response")
        builder.add_edge("observe_map", "generate_response")
        builder.add_edge("name_room", "generate_response")
        builder.add_edge("query_sensors", "generate_response")
        builder.add_edge("navigate_to_landmark", "generate_response")
        builder.add_edge("cross_door", "generate_response")
        builder.add_edge("approach_door", "generate_response")
        builder.add_edge("assist_door", "generate_response")
        builder.add_edge("navigate_to_place", "generate_response")
        builder.add_edge("resume_navigation", "generate_response")
        builder.add_edge("follow_corridor", "generate_response")
        builder.add_edge("motion_gate", END)
        
        return builder.compile()

    @staticmethod
    def _route_for_plan(plan) -> str:
        """Ungated graph route for a validated RobotAction (shared by the graph and confirmed proposals)."""
        if not plan:
            return "generate_response"
        if plan.action_type in {"describe_scene", "query_visible_doors"}:
            return "vision_describer"
        if plan.action_type in {"query_map", "observe_map", "name_room", "navigate_to_landmark", "navigate_to_place", "resume_navigation", "follow_corridor", "cross_door", "approach_door", "assist_door", "query_sensors"}:
            return plan.action_type
        if plan.action_type == "explore":
            return "autonomous_explorer"
        if plan.action_type == "export_3d_map":
            return "map_3d_exporter"
        if plan.action_type in {"forward", "backward", "move_left", "move_right", "turn_left", "turn_right", "arc_move", "stop"}:
            return "safety_guard"
        return "generate_response"

    # --- Real-chair runtime flags: shadow mode + propose-and-confirm ---------------------
    def _runtime_flags(self) -> tuple[bool, bool]:
        """Return (shadow_mode, confirm_motion) from ros_node.runtime_profile, else env (fail-safe parsing)."""
        profile = getattr(getattr(self, 'ros_node', None), 'runtime_profile', None)
        shadow_raw = getattr(profile, 'shadow_mode', None) if profile is not None else None
        confirm_raw = getattr(profile, 'confirm_motion', None) if profile is not None else None
        shadow = shadow_raw if isinstance(shadow_raw, bool) else _env_flag('NARA_SHADOW_MODE')
        confirm = confirm_raw if isinstance(confirm_raw, bool) else _env_flag('NARA_CONFIRM_MOTION')
        return bool(shadow), bool(confirm)

    @staticmethod
    def _motion_contract_action(plan, *, include_assist: bool = False) -> str | None:
        """Map an internal motion RobotAction to its contract tool name (None for read-only / L0 stop)."""
        at = getattr(plan, 'action_type', None)
        if not at or at in NEVER_INTERCEPT_ACTIONS:
            return None
        if at == 'assist_door':
            if include_assist and getattr(plan, 'door_assistance', None) not in _READ_ONLY_DOOR_ASSISTANCE:
                return 'assist_door'
            return None
        contract = _INTERNAL_TO_CONTRACT_MOTION.get(at)
        return contract if contract in MOTION_CONFIRM_ACTIONS else None

    def _motion_gate_contract(self, plan) -> str | None:
        shadow, confirm = self._runtime_flags()
        if not (shadow or confirm):
            return None
        return self._motion_contract_action(plan, include_assist=True)

    def _shadow_world_state_summary(self) -> Dict[str, Any]:
        node = getattr(self, 'ros_node', None)
        summary: Dict[str, Any] = {}
        for key in ('current_x', 'current_y', 'current_yaw', 'frontal_distance', 'left_distance', 'right_distance', 'motion_epoch'):
            val = _json_safe_scalar(getattr(node, key, None))
            if val is not None and not isinstance(val, (bool, str)):
                summary[key] = val
        stop = getattr(node, 'stop_requested', None)
        if isinstance(stop, bool):
            summary['stop_requested'] = stop
        nav = getattr(node, 'navigation', None)
        if nav is not None:
            summary['navigation_active'] = getattr(nav, 'active', False) is True
        exploration = getattr(self, 'exploration', None)
        if exploration is not None:
            summary['exploration_active'] = getattr(exploration, 'active', False) is True
        profile = getattr(node, 'runtime_profile', None)
        mode = getattr(profile, 'mode', None) if profile is not None else None
        summary['profile_mode'] = mode if isinstance(mode, str) else os.getenv('NARA_ROBOT_PROFILE', 'sim')
        return summary

    def _write_shadow_audit(self, *, user_text: str, action_type: str | None, args: Dict[str, Any],
                            gate_blocked: bool, extra: Dict[str, Any] | None = None) -> bool:
        """Atomically append one JSONL shadow-mode audit record; never raises (FIFO/symlink/RO-FS safe)."""
        record: Dict[str, Any] = {
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'timestamp_unix': round(time.time(), 3),
            'user_text': str(user_text or '')[:2000],
            'action_type': str(action_type)[:80] if action_type is not None else None,
            'args': _json_clean(args or {}),
            'gate_blocked': bool(gate_blocked),
            'world_state_summary': _json_clean(self._shadow_world_state_summary()),
            'executed': False,
        }
        if extra:
            record.update(_json_clean(extra))
        try:
            line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        except (TypeError, ValueError):
            record['args'] = {}
            record['world_state_summary'] = {}
            line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        data = (line + '\n').encode('utf-8')
        if len(data) > _SHADOW_AUDIT_MAX_LINE_BYTES:
            record['user_text'] = record['user_text'][:256]
            record['args'] = {'truncated': True}
            data = (json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode('utf-8')
        env_path = os.getenv('NARA_SHADOW_AUDIT_LOG', '').strip()
        if env_path:
            target = Path(env_path)
        else:
            import backend.auth as _auth
            target = Path(_auth.DATA_ROOT) / 'shadow_audit.jsonl'
        try:
            if target.parent and not target.parent.exists():
                os.makedirs(target.parent, mode=0o700, exist_ok=True)
            open_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_APPEND
                | getattr(os, 'O_NOFOLLOW', 0)
                | getattr(os, 'O_NONBLOCK', 0)
                | getattr(os, 'O_CLOEXEC', 0)
            )
            fd = os.open(str(target), open_flags, 0o600)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid():
                    print(f'[ShadowMode] Alvo de auditoria recusado (não regular ou UID inválido): {target}')
                    return False
                if (st.st_mode & 0o777) != 0o600:
                    os.fchmod(fd, 0o600)
                os.write(fd, data)  # single O_APPEND write => atomic line append
            finally:
                os.close(fd)
            return True
        except (OSError, ValueError) as exc:
            print(f'[ShadowMode] Falha ao gravar auditoria em {target}: {type(exc).__name__}: {exc}')
            return False

    def node_motion_gate(self, state: AgentState) -> Dict[str, Any]:
        """Shadow-mode audit (zero motion) or propose-and-confirm hold for a validated motion plan."""
        from backend.agent.locale import tr
        plan: RobotAction = state['action_plan']
        lang = state.get('resolved_language') or 'pt-BR'
        shadow, _confirm = self._runtime_flags()
        contract = self._motion_contract_action(plan, include_assist=True) or plan.action_type
        summary_pt = _describe_motion_plan(plan, 'pt-BR')
        summary_en = _describe_motion_plan(plan, 'en-US')
        if shadow:
            dump = plan.model_dump()
            args = {k: v for k, v in dump.items() if k not in {'action_type', 'explanation'} and v is not None}
            args['internal_action_type'] = plan.action_type
            self._write_shadow_audit(user_text=state.get('user_input', ''), action_type=contract,
                                     args=args, gate_blocked=False)
            reply = tr(
                lang,
                f'[MODO SOMBRA] Entendi o pedido ({summary_pt}), mas nenhum movimento foi executado: '
                'a cadeira está em modo somente leitura e a decisão foi registrada para auditoria.',
                f'[SHADOW MODE] I understood the request ({summary_en}), but no motion was executed: '
                'the wheelchair is in read-only mode and the decision was logged for audit.',
            )
            notify_state_transition("SHADOW_MODE", f"Ação auditada sem movimento: {contract}")
            notify_state_transition("IDLE", "Pronta para novo comando.")
            return {'execution_result': reply, 'final_reply': reply, 'safety_approved': False,
                    'safety_reason': 'shadow_mode'}
        if plan.action_type == 'backward' and _single_lidar_active(self.ros_node):
            self.clear_mission_proposal()
            reply = tr(
                lang,
                'Ré bloqueada: o LiDAR único 360° tem o cone traseiro ocluído pelo encosto da cadeira. '
                'Nenhuma proposta de movimento foi criada.',
                'Reverse motion blocked: the single 360° LiDAR has its rear cone occluded by the wheelchair backrest. '
                'No motion proposal was created.',
            )
            notify_state_transition("IDLE", "Pronta para novo comando.")
            return {'execution_result': reply, 'final_reply': reply, 'safety_approved': False,
                    'safety_reason': 'single_lidar_reverse_blocked'}
        proposal = self._store_mission_proposal(state, plan, contract, summary_pt, summary_en)
        if proposal is None:
            reply = tr(
                lang,
                'A parada está ativa. Use Liberar controle antes de propor um novo movimento; nenhuma proposta foi criada.',
                'Emergency stop is latched. Use Release Control before proposing new motion; no proposal was created.',
            )
            notify_state_transition("IDLE", "Pronta para novo comando.")
            return {'execution_result': reply, 'final_reply': reply, 'safety_approved': False,
                    'safety_reason': 'stop_latched'}
        reply = tr(
            lang,
            f"Proposta pronta: {summary_pt}. Confirme na tela ou diga 'confirmar' (válida por {int(PROPOSAL_TTL_S)} s). "
            "Nenhum movimento foi iniciado.",
            f"Proposal ready: {summary_en}. Confirm on screen or say 'confirm' (valid for {int(PROPOSAL_TTL_S)} s). "
            "No motion has started.",
        )
        notify_state_transition("AWAITING_CONFIRMATION", f"Proposta {proposal['proposal_id']}: {contract}")
        return {'execution_result': reply, 'final_reply': reply, 'safety_approved': False,
                'safety_reason': 'awaiting_confirmation'}

    def _proposal_lock(self):
        lock = getattr(getattr(self, 'ros_node', None), 'lock', None)
        return lock if lock is not None and hasattr(lock, '__enter__') else _FALLBACK_PROPOSAL_LOCK

    def _current_map_tag(self) -> tuple[Optional[str], Optional[int]]:
        """Read (map_id, generation) OUTSIDE ros_node.lock so canonical lock ordering is preserved."""
        mapping = getattr(getattr(self, 'ros_node', None), 'mapping', None)
        if mapping is None:
            return None, None
        raw_gen = getattr(mapping, 'generation', None)
        gen = int(raw_gen) if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) else None
        map_id: Optional[str] = None
        snap_fn = getattr(mapping, 'snapshot', None)
        if callable(snap_fn):
            try:
                snap = snap_fn(0)
            except TypeError:
                try:
                    snap = snap_fn()
                except Exception:
                    snap = None
            except Exception:
                snap = None
            if isinstance(snap, dict):
                raw_mid = (snap.get('persistence') or {}).get('map_id')
                if isinstance(raw_mid, str) and raw_mid:
                    map_id = raw_mid
        if map_id is None:
            manifest = getattr(getattr(mapping, 'store', None), 'manifest', None)
            if isinstance(manifest, dict) and isinstance(manifest.get('map_id'), str):
                map_id = manifest['map_id']
        return map_id, gen

    def _store_mission_proposal(self, state, plan, contract, summary_pt, summary_en) -> Dict[str, Any] | None:
        node = self.ros_node
        lang = state.get('resolved_language') or 'pt-BR'
        map_id, generation = self._current_map_tag()
        dispatch: Dict[str, Any] = {
            'conversation_id': state.get('conversation_id'),
            'language_mode': state.get('language_mode'),
            'resolved_language': lang,
            'user_input': str(state.get('user_input', ''))[:2000],
            'reference_scene': copy.deepcopy(state.get('reference_scene')),
            'original_goal': copy.deepcopy(state.get('original_goal')),
            'dialogue_focus': copy.deepcopy(state.get('dialogue_focus')),
            'can_request_operator_help': bool(state.get('can_request_operator_help', False)),
            'map_id': map_id,
            'generation': generation,
        }
        with self._proposal_lock():
            if getattr(node, 'stop_requested', False) is True:
                node.mission_proposal = None
                return None
            cx = _finite_float(getattr(node, 'current_x', None))
            cy = _finite_float(getattr(node, 'current_y', None))
            cyaw = _finite_float(getattr(node, 'current_yaw', None))
            dispatch['initial_pose'] = (cx, cy, cyaw) if (cx is not None and cy is not None and cyaw is not None) else None
            now = time.monotonic()
            proposal = {
                'proposal_id': uuid4().hex[:12],
                'action_type': contract,
                'internal_action_type': plan.action_type,
                'action': plan.model_dump(),
                'summary': summary_en if lang == 'en-US' else summary_pt,
                'summary_pt': summary_pt,
                'summary_en': summary_en,
                'created_at': now,
                'expires_at': now + PROPOSAL_TTL_S,
                'scene_epoch': {
                    'motion_epoch': getattr(node, 'motion_epoch', 0),
                    'stop_requested': False,
                },
                'language': lang,
                'conversation_id': state.get('conversation_id'),
                'dispatch': dispatch,
            }
            node.mission_proposal = proposal
            return dict(proposal)

    def pending_mission_proposal(self) -> Dict[str, Any] | None:
        node = getattr(self, 'ros_node', None)
        with self._proposal_lock():
            raw = getattr(node, 'mission_proposal', None)
            return dict(raw) if isinstance(raw, dict) and raw.get('proposal_id') else None

    def _proposal_failure(self, reason: str, lang: str) -> Dict[str, Any]:
        from backend.agent.locale import tr
        messages = {
            'missing': ('Não há proposta de movimento pendente.', 'There is no pending motion proposal.'),
            'mismatch': ('Esta proposta não é mais a atual; nenhum movimento foi executado.',
                         'This proposal is no longer current; no motion was executed.'),
            'expired': ('A proposta expirou (limite de 20 s). Faça um novo pedido; nenhum movimento foi executado.',
                        'The proposal expired (20 s limit). Please make a new request; no motion was executed.'),
            'stop_latched': ('A parada está ativa; a proposta foi descartada e nenhum movimento foi executado.',
                             'Emergency stop is latched; the proposal was discarded and no motion was executed.'),
            'scene_changed': ('A posição ou o mapa mudou desde a proposta; ela foi descartada e nenhum movimento foi executado.',
                              'Wheelchair pose or map changed since the proposal; it was discarded and no motion was executed.'),
            'busy': ('Há uma ação em andamento. Aguarde antes de confirmar a proposta.',
                     'Another action is running. Wait before confirming the proposal.'),
            'other_conversation': ('Esta proposta pertence a outra conversa; confirme pela tela.',
                                   'This proposal belongs to another conversation; confirm on screen.'),
            'shadow_mode': ('[MODO SOMBRA] Confirmações de movimento estão desativadas em modo somente leitura.',
                            '[SHADOW MODE] Motion confirmations are disabled in read-only mode.'),
            'invalid': ('A proposta armazenada é inválida; nenhum movimento foi executado.',
                        'The stored proposal is invalid; no motion was executed.'),
        }
        pt, en = messages.get(reason, messages['invalid'])
        return {'ok': False, 'reason': reason, 'reply': tr(lang, pt, en), 'safety_approved': False}

    def _proposal_pose_or_map_drifted_locked(self, dispatch: Dict[str, Any],
                                             now_map_id: Optional[str], now_gen: Optional[int]) -> bool:
        node = self.ros_node
        if dispatch.get('map_id') is not None or now_map_id is not None:
            if dispatch.get('map_id') != now_map_id:
                return True
        if dispatch.get('generation') is not None or now_gen is not None:
            if dispatch.get('generation') != now_gen:
                return True
        initial_pose = dispatch.get('initial_pose')
        if isinstance(initial_pose, (list, tuple)) and len(initial_pose) == 3:
            ix, iy, iyaw = initial_pose
            cx = _finite_float(getattr(node, 'current_x', None))
            cy = _finite_float(getattr(node, 'current_y', None))
            cyaw = _finite_float(getattr(node, 'current_yaw', None))
            if cx is not None and cy is not None and cyaw is not None:
                if math.hypot(cx - float(ix), cy - float(iy)) >= 0.5:
                    return True
                if abs(math.atan2(math.sin(cyaw - float(iyaw)), math.cos(cyaw - float(iyaw)))) >= 0.35:
                    return True
        return False

    def confirm_mission_proposal(self, proposal_id: str | None = None, *, conversation_id: str | None = None,
                                 command_lock_held: bool = False, enforce_conversation: bool = False,
                                 from_vocal: bool = False) -> Dict[str, Any]:
        """Validate (id, TTL <= 20 s, no stop latch, unchanged epoch/pose/map) and execute once."""
        node = self.ros_node
        shadow, _ = self._runtime_flags()
        now_map_id, now_gen = self._current_map_tag()
        with self._proposal_lock():
            current = getattr(node, 'mission_proposal', None)
            proposal = current if isinstance(current, dict) and current.get('proposal_id') else None
            lang = (proposal or {}).get('language') or getattr(self, 'last_language', None) or 'pt-BR'
            if proposal is None:
                return self._proposal_failure('missing', lang)
            if proposal_id is not None and proposal_id != proposal['proposal_id']:
                return self._proposal_failure('mismatch', lang)
            if shadow:
                node.mission_proposal = None
                return self._proposal_failure('shadow_mode', lang)
            now = time.monotonic()
            created = proposal.get('created_at')
            expires = proposal.get('expires_at')
            if (not isinstance(created, (int, float)) or not isinstance(expires, (int, float))
                    or expires - created > PROPOSAL_TTL_S + 1e-6 or now > expires or now < created):
                node.mission_proposal = None
                return self._proposal_failure('expired', lang)
            if getattr(node, 'stop_requested', False) is not False:
                node.mission_proposal = None
                return self._proposal_failure('stop_latched', lang)
            scene_epoch = proposal.get('scene_epoch') or {}
            if getattr(node, 'motion_epoch', 0) != scene_epoch.get('motion_epoch') or scene_epoch.get('stop_requested'):
                node.mission_proposal = None
                return self._proposal_failure('scene_changed', lang)
            dispatch = proposal.get('dispatch') or {}
            if self._proposal_pose_or_map_drifted_locked(dispatch, now_map_id, now_gen):
                node.mission_proposal = None
                return self._proposal_failure('scene_changed', lang)
            owner = proposal.get('conversation_id')
            if enforce_conversation:
                if owner != conversation_id:
                    return self._proposal_failure('other_conversation', lang)
            elif conversation_id is not None and owner != conversation_id:
                return self._proposal_failure('other_conversation', lang)
            # Single-use: consume before dispatch so a double-click can never execute twice.
            node.mission_proposal = None
        acquired = False
        if not command_lock_held:
            cmd_lock = getattr(self, 'command_lock', None)
            if cmd_lock is not None:
                if not cmd_lock.acquire(blocking=False):
                    return self._proposal_failure('busy', lang)
                acquired = True
        try:
            return self._execute_confirmed_proposal(proposal, from_vocal=from_vocal)
        finally:
            if acquired:
                self.command_lock.release()

    def cancel_mission_proposal(self, proposal_id: str | None = None, *,
                                conversation_id: str | None = None,
                                enforce_conversation: bool = False) -> Dict[str, Any]:
        from backend.agent.locale import tr
        node = self.ros_node
        with self._proposal_lock():
            current = getattr(node, 'mission_proposal', None)
            proposal = current if isinstance(current, dict) and current.get('proposal_id') else None
            lang = (proposal or {}).get('language') or getattr(self, 'last_language', None) or 'pt-BR'
            if proposal is None:
                return self._proposal_failure('missing', lang)
            if proposal_id is not None and proposal_id != proposal['proposal_id']:
                return self._proposal_failure('mismatch', lang)
            owner = proposal.get('conversation_id')
            if enforce_conversation:
                if owner != conversation_id:
                    return self._proposal_failure('other_conversation', lang)
            elif conversation_id is not None and owner != conversation_id:
                return self._proposal_failure('other_conversation', lang)
            node.mission_proposal = None
        notify_state_transition("IDLE", "Proposta de movimento cancelada.")
        return {'ok': True, 'reason': 'canceled', 'proposal_id': proposal['proposal_id'],
                'reply': tr(lang, 'Proposta cancelada. Nenhum movimento foi executado.',
                            'Proposal canceled. No motion was executed.')}

    def clear_mission_proposal(self) -> None:
        node = getattr(self, 'ros_node', None)
        if node is None:
            return
        with self._proposal_lock():
            current = getattr(node, 'mission_proposal', None)
            if isinstance(current, dict) and current.get('proposal_id'):
                node.mission_proposal = None

    @staticmethod
    def _handler_approved(route: str, out: Dict[str, Any]) -> bool:
        if 'safety_approved' in out:
            return bool(out['safety_approved'])
        res = str(out.get('execution_result') or '')
        if route in {'navigate_to_place', 'resume_navigation'}:
            return res.startswith('Destino alcançado')
        if route == 'navigate_to_landmark':
            return False
        if route == 'cross_door':
            return res.startswith(('Porta atravessada', 'Cheguei à pose do outro lado',
                                   'Vou me aproximar de frente', 'I will move to a frontal spot'))
        if route == 'approach_door':
            return res.startswith(('Enviei ao Nav2', 'Sent a safe approach',
                                   'Já estou posicionada', 'I am already safely positioned'))
        return not res.startswith(('A parada está ativa', 'Emergency stop is latched', 'Parada ativa',
                                   'Há uma missão ativa', 'Another mission is active',
                                   'Não iniciei', 'Navegação não iniciada'))

    def _execute_confirmed_proposal(self, proposal: Dict[str, Any], *, from_vocal: bool = False) -> Dict[str, Any]:
        """Dispatch an already validated action through the same (ungated) graph nodes."""
        try:
            plan = RobotAction.model_validate(proposal['action'])
        except Exception:
            return self._proposal_failure('invalid', proposal.get('language') or 'pt-BR')
        dispatch = proposal.get('dispatch') or {}
        lang = dispatch.get('resolved_language') or proposal.get('language') or 'pt-BR'
        state: Dict[str, Any] = {
            'conversation_id': dispatch.get('conversation_id'),
            'conversation_history': [],
            'language_mode': dispatch.get('language_mode'),
            'resolved_language': lang,
            'conversation_only': False,
            'can_request_operator_help': bool(dispatch.get('can_request_operator_help', False)),
            'motion_epoch': (proposal.get('scene_epoch') or {}).get('motion_epoch', getattr(self.ros_node, 'motion_epoch', 0)),
            'user_input': dispatch.get('user_input', ''),
            'action_plan': plan,
            'safety_approved': True,
            'safety_reason': '',
            'frontal_laser_dist': 999.0,
            'last_frame_b64': None,
            'execution_result': '',
            'final_reply': '',
            'reference_scene': copy.deepcopy(dispatch.get('reference_scene')),
            'original_goal': copy.deepcopy(dispatch.get('original_goal')),
            'dialogue_focus': copy.deepcopy(dispatch.get('dialogue_focus')),
            'intent_error': None,
        }
        try:
            from backend.people import PEOPLE
            state['person_context'] = PEOPLE.snapshot()
        except Exception:
            state['person_context'] = {}
        notify_state_transition("MOTION_CONFIRMED", f"Proposta {proposal.get('proposal_id')} confirmada: {plan.action_type}")
        route = self._route_for_plan(plan)
        if route == 'safety_guard':
            state.update(self.node_safety_guard(state))
            state.update(self.node_motion_executor(state))
            approved = bool(state.get('safety_approved', True))
        else:
            handlers = {
                'navigate_to_landmark': self.node_semantic_goal,
                'navigate_to_place': self.node_navigate_place,
                'resume_navigation': self.node_resume_navigation,
                'follow_corridor': self.node_follow_corridor,
                'cross_door': self.node_cross_door,
                'approach_door': self.node_approach_door,
                'assist_door': self.node_assist_door,
                'autonomous_explorer': self.node_autonomous_explorer,
            }
            handler = handlers.get(route)
            if handler is None:
                return self._proposal_failure('invalid', lang)
            out = handler(state) or {}
            state.update(out)
            approved = self._handler_approved(route, out)
            state['safety_approved'] = approved
        state.update(self.node_generate_response(state))
        reply = state.get('final_reply', '')
        conversations = getattr(self, 'conversations', None)
        key = state.get('conversation_id')
        if conversations is not None and key:
            try:
                if not from_vocal and reply:
                    if hasattr(conversations, 'notice') and key in getattr(conversations, 'entries', {}):
                        conversations.notice(key, f"proposal:{proposal.get('proposal_id')}", reply)
                    elif hasattr(conversations, 'begin') and hasattr(conversations, 'finish'):
                        tkt, _ = conversations.begin(key, dispatch.get('user_input') or '[confirm]')
                        conversations.finish(key, tkt, reply)
                if hasattr(conversations, 'record_last_action'):
                    conversations.record_last_action(key, {
                        'action_type': plan.action_type, 'target_id': plan.target_id,
                        'safety_approved': approved,
                    })
            except Exception:
                pass
        return {'ok': True, 'reason': 'confirmed', 'proposal_id': proposal.get('proposal_id'),
                'action_type': proposal.get('action_type'), 'reply': reply,
                'safety_approved': approved}

    def _maybe_handle_vocal_proposal(self, user_command: str, *, conversation_id=None,
                                     conversation_only=False, lang: str = 'pt-BR') -> str | None:
        """Unambiguous vocal confirm/cancel of a pending proposal; None when the utterance is unrelated."""
        if self.pending_mission_proposal() is None:
            return None
        from backend.agent.intent import normalize, STOP
        norm = normalize(user_command or '')
        if STOP.search(norm):
            return None
        if _VOCAL_CANCEL_RE.match(norm):
            return self.cancel_mission_proposal(
                None, conversation_id=conversation_id, enforce_conversation=True,
            )['reply']
        if _VOCAL_CONFIRM_RE.match(norm):
            if conversation_only:
                return self._proposal_failure('busy', lang)['reply']
            pending = self.pending_mission_proposal()
            result = self.confirm_mission_proposal(
                pending['proposal_id'] if pending else None,
                conversation_id=conversation_id,
                command_lock_held=True,
                enforce_conversation=True,
                from_vocal=True,
            )
            return result['reply']
        return None

    # --- NÓ 1: Interpretação de Intenção ---
    def node_parse_intent(self, state: AgentState) -> Dict[str, Any]:
        user_input = state["user_input"]
        started = time.perf_counter()
        if not state.get('conversation_only'):
            # Any new non-concurrent turn supersedes a previously held motion proposal.
            self.clear_mission_proposal()
        from backend.agent.context import observed_context
        from backend.agent.intent import STOP, normalize
        from backend.agent.locale import normalize_lang_mode, resolve_turn_language, tr
        key = state.get('conversation_id')
        conversations = getattr(self, 'conversations', None)
        lang_mode = state.get('language_mode')
        resolved_lang = state.get('resolved_language')
        if resolved_lang not in {'pt-BR', 'en-US'}:
            session_lang = conversations.active_language(key) if (conversations is not None and hasattr(conversations, 'active_language')) else 'pt-BR'
            resolved_lang, _ = resolve_turn_language(user_input, mode=lang_mode, session_lang=session_lang)
        effective_lang_mode = normalize_lang_mode(lang_mode)
        is_urgent_stop = bool(STOP.search(normalize(user_input)))
        context = {} if is_urgent_stop else observed_context(self.ros_node)
        if not is_urgent_stop:
            context['language_mode'] = effective_lang_mode
            context['resolved_reply_language'] = resolved_lang
            # 1) Carry measured doorway width_m onto closed/leaf observations paired with a known portal
            #    (by ID OR bearing/geometry fallback when observed_portal_id is omitted) so narrow-door
            #    safety refusal (< 0.80 m) ALWAYS takes precedence over generic standoff offers.
            # 2) For bound motorized portals (e.g. Room 103), promote state to 'open_measured' ONLY when
            #    live hardware JointState confirms mechanism_open AND no blocking surface is measured
            #    (preserving fail-closed rejection whenever the actuator is closed/stale).
            vis_list = context.get('visible_portals')
            if isinstance(vis_list, list) and vis_list:
                mapping_w = getattr(self.ros_node, 'mapping', None)
                mem_w = getattr(mapping_w, 'memory', None) if mapping_w is not None else None
                scene_w = context.get('scene_identity') if isinstance(context.get('scene_identity'), dict) else {}
                pose_w = scene_w.get('pose') if isinstance(scene_w.get('pose'), (list, tuple)) and len(scene_w.get('pose')) >= 3 else None
                frame_w = scene_w.get('frame_id')
                portal_records: list[dict] = []
                portal_w_by_id: dict[str, float] = {}
                if mem_w is not None and isinstance(getattr(mem_w, 'portals', None), list):
                    try:
                        mapping_lock_w = getattr(mapping_w, 'lock', None)
                        with (mapping_lock_w if mapping_lock_w is not None else nullcontext()):
                            for mp in mem_w.portals:
                                if isinstance(mp, dict) and mp.get('id'):
                                    mw = mp.get('width_m') if mp.get('width_m') is not None else mp.get('clear_width_m')
                                    if isinstance(mw, (int, float)) and not isinstance(mw, bool) and math.isfinite(mw) and float(mw) > 0.0:
                                        portal_w_by_id[str(mp['id'])] = float(mw)
                                        portal_records.append({
                                            'id': str(mp['id']),
                                            'frame_id': mp.get('frame_id'),
                                            'x': mp.get('x'),
                                            'y': mp.get('y'),
                                            'width_m': float(mw),
                                        })
                    except Exception:
                        pass
                try:
                    from backend.doors import bound_device_runtime
                    door_rt_ctx = bound_device_runtime(self.ros_node)
                except Exception:
                    door_rt_ctx = None
                for vp in vis_list:
                    if not isinstance(vp, dict):
                        continue
                    cur_w = vp.get('width_m')
                    if not (isinstance(cur_w, (int, float)) and not isinstance(cur_w, bool) and math.isfinite(cur_w) and float(cur_w) > 0.0):
                        pfg = vp.get('paired_frame_geometry') if isinstance(vp.get('paired_frame_geometry'), dict) else {}
                        fallback_w = (
                            vp.get('clear_width_m')
                            or pfg.get('width_m')
                            or portal_w_by_id.get(str(vp.get('observed_portal_id') or ''))
                            or portal_w_by_id.get(str(vp.get('id') or ''))
                        )
                        if not (isinstance(fallback_w, (int, float)) and not isinstance(fallback_w, bool) and math.isfinite(fallback_w) and float(fallback_w) > 0.0):
                            # Geometric / bearing fallback for closed-door-* leaves lacking observed_portal_id
                            vp_pos = vp.get('position') if isinstance(vp.get('position'), (list, tuple)) and len(vp.get('position')) >= 2 else None
                            vp_xy = (
                                (float(vp['x']), float(vp['y']))
                                if all(isinstance(vp.get(k), (int, float)) and not isinstance(vp.get(k), bool) and math.isfinite(vp[k]) for k in ('x', 'y'))
                                else ((float(vp_pos[0]), float(vp_pos[1])) if vp_pos and all(isinstance(v, (int, float)) and math.isfinite(v) for v in vp_pos[:2]) else None)
                            )
                            vp_b = vp.get('bearing_deg')
                            vp_d = vp.get('distance_m')
                            geo_w_matches: list[tuple[float, float]] = []
                            for pr in portal_records:
                                if frame_w and pr.get('frame_id') and pr['frame_id'] != frame_w:
                                    continue
                                if not all(isinstance(pr.get(k), (int, float)) and math.isfinite(pr[k]) for k in ('x', 'y')):
                                    continue
                                px, py = float(pr['x']), float(pr['y'])
                                if vp_xy is not None:
                                    d_xy = math.hypot(px - vp_xy[0], py - vp_xy[1])
                                    if d_xy <= 0.75:
                                        geo_w_matches.append((d_xy, pr['width_m']))
                                elif (pose_w is not None and isinstance(vp_b, (int, float)) and not isinstance(vp_b, bool) and math.isfinite(vp_b)):
                                    d_p = math.hypot(px - float(pose_w[0]), py - float(pose_w[1]))
                                    if d_p <= 4.5:
                                        b_p = math.degrees(math.atan2(
                                            math.sin(math.atan2(py - float(pose_w[1]), px - float(pose_w[0])) - float(pose_w[2])),
                                            math.cos(math.atan2(py - float(pose_w[1]), px - float(pose_w[0])) - float(pose_w[2])),
                                        ))
                                        db = abs((b_p - float(vp_b) + 180.0) % 360.0 - 180.0)
                                        d_ok = (
                                            not (isinstance(vp_d, (int, float)) and not isinstance(vp_d, bool) and math.isfinite(vp_d))
                                            or abs(d_p - float(vp_d)) <= 1.2
                                        )
                                        if db <= 12.0 and d_ok:
                                            geo_w_matches.append((db, pr['width_m']))
                            if len(geo_w_matches) == 1 or (
                                len(geo_w_matches) > 1
                                and (max(w for _, w in geo_w_matches) - min(w for _, w in geo_w_matches)) <= 0.05
                            ):
                                geo_w_matches.sort(key=lambda item: item[0])
                                fallback_w = geo_w_matches[0][1]
                        if isinstance(fallback_w, (int, float)) and not isinstance(fallback_w, bool) and math.isfinite(fallback_w) and float(fallback_w) > 0.0:
                            vp['width_m'] = round(float(fallback_w), 3)
                    if (
                        door_rt_ctx is not None
                        and (vp.get('id') or vp.get('observed_portal_id'))
                        and not vp.get('blocking_surface_measured')
                        and (
                            vp.get('state') in {'opening_uncertain', 'open_measured', 'open_confirmed'}
                            or vp.get('opening_status') == 'open_confirmed'
                        )
                    ):
                        mech_ev = None
                        for cand_pid in (vp.get('id'), vp.get('observed_portal_id')):
                            if not cand_pid:
                                continue
                            try:
                                cand_ev = door_rt_ctx.portal_mechanism_evidence(str(cand_pid))
                            except Exception:
                                cand_ev = None
                            if isinstance(cand_ev, dict) and cand_ev.get('state') == 'mechanism_open':
                                mech_ev = cand_ev
                                break
                        if mech_ev is not None:
                            vp['state'] = 'open_measured'
                            vp['traversable'] = True
        context['conversation_history'] = state.get('conversation_history', [])
        scene = context.get('scene_identity', {})
        if not is_urgent_stop and isinstance(scene, dict) and scene.get('pose') and scene.get('frame_id'):
            mapping_obj = getattr(self.ros_node, 'mapping', None)
            mem_obj = getattr(mapping_obj, 'memory', None) if mapping_obj is not None else None
            if mem_obj is not None and callable(getattr(mem_obj, 'record_viewpoint', None)):
                try:
                    live_door_ids = [
                        str(p['id']) for p in (context.get('visible_portals') or [])
                        if isinstance(p, dict) and p.get('id')
                    ]
                    live_obj_labels = [
                        str(lm.get('label') or lm.get('category') or '').strip().lower()
                        for lm in (context.get('landmarks') or [])
                        if isinstance(lm, dict) and (lm.get('label') or lm.get('category'))
                    ]
                    mem_obj.record_viewpoint(
                        scene['pose'],
                        frame_id=scene['frame_id'],
                        visible_door_ids=live_door_ids,
                        visible_objects=live_obj_labels,
                    )
                except Exception:
                    pass
        if state.get('conversation_only'):
            context['conversation_only'] = True
            if conversations is not None and hasattr(conversations, 'active_request'):
                active_req = conversations.active_request(key)
                if active_req:
                    context['active_request'] = active_req
        manual = getattr(self, 'manual_door_dialogues', None)
        manual_pending = manual.context(key, scene, self.ros_node.navigation.snapshot()) if manual else None
        from backend.agent.manual_door import pull_context
        pull_pending = pull_context(self.ros_node, key, scene)
        pull_session = getattr(self.ros_node, 'manual_pull_session', None)
        if pull_pending:
            if manual and key:
                manual.clear(key)
            manual_pending = pull_pending
        elif manual_pending and pull_session is not None and hasattr(pull_session, 'released_receipt'):
            receipt = pull_session.released_receipt(key)
            if receipt is not None and receipt.get('door_id') == manual_pending.get('door_id'):
                # Pull release completed; do not let stale at_handle hijack "atravesse a porta".
                manual.clear(key)
                manual_pending = None
        if manual_pending:
            context['pending_manual_door'] = manual_pending
        routes_lock = getattr(self, '_pending_routes_lock', _FALLBACK_ROUTES_LOCK)
        with routes_lock:
            pending_route = getattr(self, 'pending_routes', {}).get(key)
            if pending_route:
                from backend.agent.door_dialogue import same_scene
                if time.monotonic() - pending_route['time'] < 120 and same_scene(pending_route['scene'], scene):
                    context['pending_route'] = pending_route['request']
                else:
                    self.pending_routes.pop(key, None)
        nav_lock = getattr(self, '_pending_nav_lock', _FALLBACK_NAV_LOCK)
        with nav_lock:
            pending_goal = getattr(self, 'pending_navigation', {}).get(key)
            if pending_goal:
                from backend.agent.door_dialogue import same_scene
                if time.monotonic() - pending_goal['time'] < 120 and same_scene(pending_goal['scene'], scene):
                    context['pending_navigation'] = {
                        'id': pending_goal['id'],
                        'goal': 'Contornar o obstáculo até o destino original; aguardando concordância.',
                    }
                else:
                    self.pending_navigation.pop(key, None)
        offers_lock = getattr(self, '_pending_offers_lock', _FALLBACK_OFFERS_LOCK)
        with offers_lock:
            pending_offer = getattr(self, 'pending_offers', {}).get(key)
            if pending_offer:
                from backend.agent.door_dialogue import same_scene
                offer_age = time.monotonic() - float(pending_offer.get('time', 0.0))
                stamp_ok = (
                    pending_offer.get('scene_stamp') is None
                    or (
                        scene.get('pose_received_monotonic_s') is not None
                        and abs(float(scene['pose_received_monotonic_s']) - float(pending_offer['scene_stamp'])) <= 120.0
                    )
                )
                scene_ok = (
                    0.0 <= offer_age <= 120.0
                    and pending_offer.get('map_id') == scene.get('map_id')
                    and pending_offer.get('generation') == scene.get('generation')
                    and stamp_ok
                    and same_scene(pending_offer.get('scene') or {}, scene)
                )
                offer_options = copy.deepcopy(list(pending_offer.get('options') or []))
                target_ok = True
                if scene_ok and 'visible_portals' in context:
                    live_portal_ids = {p.get('id') for p in context.get('visible_portals', []) if isinstance(p, dict)}
                    if pending_offer.get('tool') in {'approach_door', 'cross_door'} and pending_offer.get('target_id'):
                        target_ok = pending_offer['target_id'] in live_portal_ids
                    elif offer_options:
                        door_targets = [
                            o.get('target_id') for o in offer_options
                            if isinstance(o, dict) and o.get('tool') in {'approach_door', 'cross_door'} and o.get('target_id')
                        ]
                        if door_targets and not all(tid in live_portal_ids for tid in door_targets):
                            target_ok = False
                offer_valid = bool(scene_ok and target_ok)
                context['pending_offer'] = {
                    'map_id': pending_offer.get('map_id'),
                    'generation': pending_offer.get('generation'),
                    'scene_stamp': pending_offer.get('scene_stamp'),
                    'tool': pending_offer.get('tool'),
                    'target_id': pending_offer.get('target_id'),
                    'options': offer_options,
                    'invalidated': not offer_valid,
                }
                if not offer_valid:
                    self.pending_offers.pop(key, None)
        dialogues = getattr(self, 'door_dialogues', None)
        ticket, pending = dialogues.begin(key, scene) if dialogues else (None, None)
        landmark_dialogues = getattr(self, 'landmark_dialogues', None)
        landmark_ticket, landmark_pending = landmark_dialogues.begin(key, scene) if landmark_dialogues else (None, None)
        if landmark_pending:
            context['pending_landmark'] = landmark_pending
        discourse_focus = {}
        if dialogues and hasattr(dialogues, 'discourse_context'):
            door_focus = dialogues.discourse_context(key, scene)
            if door_focus.get('displayed'):
                context['displayed_doors'] = door_focus['displayed']
            if door_focus.get('last_target_id'):
                discourse_focus['last_target_door_id'] = door_focus['last_target_id']
            if door_focus.get('excluded_ids'):
                discourse_focus['rejected_door_ids'] = door_focus['excluded_ids']
            if door_focus.get('salient_id'):
                discourse_focus['salient_door_id'] = door_focus['salient_id']
        if landmark_dialogues and hasattr(landmark_dialogues, 'discourse_context'):
            lm_focus = landmark_dialogues.discourse_context(key, scene)
            if lm_focus.get('displayed'):
                context['displayed_landmarks'] = lm_focus['displayed']
            if lm_focus.get('last_target_id'):
                discourse_focus['last_target_landmark_id'] = lm_focus['last_target_id']
            if lm_focus.get('excluded_ids'):
                discourse_focus['rejected_landmark_ids'] = lm_focus['excluded_ids']
            if lm_focus.get('salient_id'):
                discourse_focus['salient_landmark_id'] = lm_focus['salient_id']
        if conversations is not None and hasattr(conversations, 'get_last_action'):
            last_act = conversations.get_last_action(key)
            if last_act:
                discourse_focus['last_action'] = last_act
        if discourse_focus:
            context['discourse_focus'] = discourse_focus
        steering_res_dict = None
        if ticket is False or landmark_ticket is False:
            from backend.agent.intent import refusal
            parsed = refusal(tr(resolved_lang, 'Estou interpretando sua mensagem anterior. Aguarde um instante antes de enviar outro pedido.', 'I am still interpreting your previous message. Please wait a moment before sending another request.'))
            if dialogues:
                dialogues.finish(key, ticket)
            if landmark_dialogues:
                landmark_dialogues.finish(key, landmark_ticket)
        else:
            if pending:
                context['pending_door'] = pending
            from backend.agent.door_dialogue import sanitize_llm_user_input
            from backend.agent.intent import ParsedIntent
            from backend.agent.voice_steering import (
                assistant_asked_choice_or_door_question,
                assistant_mentioned_door_context,
                detect_compound_arc_command,
                detect_direct_steering_command,
                detect_speed_adjustment,
                extract_explicit_angle_deg,
                is_continuous_forward_command,
                is_direct_motion_request,
                resolve_steering_angle,
            )
            sanitized_user_input = sanitize_llm_user_input(user_input)
            direct_actuation = not _base_nav2_active(self.ros_node)
            bridge_status = getattr(self.ros_node, 'safety_bridge_status', None)
            safety_latched = bool(getattr(self.ros_node, 'stop_requested', False)) or (
                isinstance(bridge_status, str)
                and bridge_status in {'estop', 'estop_handshake_required', 'gateway_watchdog_latched', 'rogue_cmd_vel_publisher'}
            )
            shadow_on, confirm_on = self._runtime_flags()
            has_pending_dialogue = bool(
                pending
                or manual_pending
                or landmark_pending
                or context.get('pending_route')
                or context.get('pending_navigation')
                or context.get('pending_offer')
            )
            in_continuous_cruise = bool(
                callable(getattr(self.ros_node, 'is_continuous_motion_active', None))
                and self.ros_node.is_continuous_motion_active()
            )
            conv_history = state.get('conversation_history', [])
            assistant_choice_q = assistant_asked_choice_or_door_question(conv_history)
            choice_question_active = bool(has_pending_dialogue or assistant_choice_q)
            displayed_doors_valid = bool(
                isinstance(context.get('displayed_doors'), dict)
                and not context['displayed_doors'].get('invalidated')
                and context['displayed_doors'].get('options')
            )
            displayed_lm_valid = bool(
                isinstance(context.get('displayed_landmarks'), dict)
                and not context['displayed_landmarks'].get('invalidated')
                and context['displayed_landmarks'].get('options')
            )
            door_or_choice_context = bool(
                choice_question_active
                or displayed_doors_valid
                or displayed_lm_valid
                or assistant_mentioned_door_context(conv_history)
            )
            speed_adj = (
                detect_speed_adjustment(sanitized_user_input)
                if (
                    direct_actuation
                    and in_continuous_cruise
                    and not is_urgent_stop
                    and not state.get('conversation_only')
                    and not shadow_on
                    and not confirm_on
                    and not safety_latched
                )
                else None
            )
            arc_cmd = (
                detect_compound_arc_command(
                    sanitized_user_input,
                    choice_question_active=choice_question_active,
                )
                if (direct_actuation and not is_urgent_stop and not state.get('conversation_only'))
                else None
            )
            steer_dir = (
                detect_direct_steering_command(
                    sanitized_user_input,
                    choice_question_active=choice_question_active,
                    door_or_choice_context=door_or_choice_context,
                    in_continuous_cruise=in_continuous_cruise,
                )
                if (direct_actuation and arc_cmd is None and not is_urgent_stop and not state.get('conversation_only'))
                else None
            )
            try:
                if (
                    direct_actuation
                    and safety_latched
                    and not shadow_on
                    and not confirm_on
                    and not is_urgent_stop
                    and not state.get('conversation_only')
                    and not has_pending_dialogue
                    and is_direct_motion_request(
                        sanitized_user_input,
                        choice_question_active=choice_question_active,
                        door_or_choice_context=door_or_choice_context,
                    )
                ):
                    # Fail closed deterministically under emergency/bridge latch without
                    # asking the LLM to invent door/obstacle excuses.
                    if arc_cmd is not None:
                        lin_dir, turn_dir, dist_m, angle_deg = arc_cmd
                        parsed = ParsedIntent(
                            RobotAction(
                                action_type='arc_move',
                                arc_linear=lin_dir,
                                arc_turn=turn_dir,
                                distance_m=dist_m,
                                angle_deg=angle_deg,
                                explanation='Parada ativa.',
                            ),
                            'deterministic',
                        )
                    elif steer_dir is not None:
                        sres = resolve_steering_angle(user_input, prosody=state.get('voice_prosody'))
                        parsed = ParsedIntent(
                            RobotAction(action_type=steer_dir, angle_deg=sres.angle_deg, explanation='Parada ativa.'),
                            'deterministic',
                        )
                    else:
                        parsed = ParsedIntent(
                            RobotAction(action_type='forward', distance_m=1.0, explanation='Parada ativa.'),
                            'deterministic',
                        )
                elif speed_adj is not None:
                    speed_reply = self._adjust_continuous_cruise_speed(
                        speed_adj,
                        expected_epoch=state.get('motion_epoch'),
                        lang=resolved_lang,
                    )
                    parsed = ParsedIntent(
                        RobotAction(action_type='chat', explanation=speed_reply),
                        'deterministic',
                        routing={'mode': 'continuous_cruise_speed', 'adjustment': speed_adj, 'binary_skipped': True},
                    )
                elif arc_cmd is not None:
                    lin_dir, turn_dir, dist_m, angle_deg = arc_cmd
                    side_pt = 'esquerda' if turn_dir == 'left' else 'direita'
                    side_en = turn_dir
                    expl = (
                        tr(
                            resolved_lang,
                            f'Executando ré em curva para a {side_pt} ({dist_m:g} m, {angle_deg:g}°).',
                            f'Reversing in an arc to the {side_en} ({dist_m:g} m, {angle_deg:g}°).',
                        )
                        if lin_dir == 'backward'
                        else tr(
                            resolved_lang,
                            f'Avançando em curva para a {side_pt} ({dist_m:g} m, {angle_deg:g}°).',
                            f'Moving forward in an arc to the {side_en} ({dist_m:g} m, {angle_deg:g}°).',
                        )
                    )
                    parsed = ParsedIntent(
                        RobotAction(
                            action_type='arc_move',
                            arc_linear=lin_dir,
                            arc_turn=turn_dir,
                            distance_m=dist_m,
                            angle_deg=angle_deg,
                            explanation=expl,
                        ),
                        'deterministic',
                        clear_dialogue=True,
                        routing={'mode': 'compound_arc_deterministic', 'binary_skipped': True},
                    )
                elif (
                    direct_actuation
                    and not is_urgent_stop
                    and not state.get('conversation_only')
                    and not has_pending_dialogue
                    and (in_continuous_cruise or not assistant_choice_q)
                    and is_continuous_forward_command(sanitized_user_input)
                ):
                    parsed = ParsedIntent(
                        RobotAction(
                            action_type='forward',
                            distance_m=1.0,
                            continuous=True,
                            explanation=tr(
                                resolved_lang,
                                'Avançando continuamente para frente até ordem de parada ou sensor de obstáculo.',
                                'Moving forward continuously until stopped or an obstacle sensor brakes.',
                            ),
                        ),
                        'deterministic',
                        clear_dialogue=True,
                    )
                elif steer_dir is not None:
                    sres = resolve_steering_angle(user_input, prosody=state.get('voice_prosody'))
                    steering_res_dict = {
                        'angle_deg': sres.angle_deg,
                        'source': sres.source,
                        'emphasis_score': sres.emphasis_score,
                        'cue_pt': sres.cue_pt,
                        'cue_en': sres.cue_en,
                    }
                    side_pt = 'esquerda' if steer_dir == 'turn_left' else 'direita'
                    side_en = 'left' if steer_dir == 'turn_left' else 'right'
                    parsed = ParsedIntent(
                        RobotAction(
                            action_type=steer_dir,
                            angle_deg=sres.angle_deg,
                            explanation=tr(
                                resolved_lang,
                                f'Ajustando {sres.angle_deg:g}° para a {side_pt} ({sres.cue_pt}).',
                                f'Steering {sres.angle_deg:g}° {side_en} ({sres.cue_en}).',
                            ),
                        ),
                        'deterministic',
                        clear_dialogue=True,
                    )
                else:
                    parsed = parse_robot_intent(sanitized_user_input, model=self.text_model_name,
                                               base_url=self.ollama_base_url, context=context)
                    if parsed.unobserved_door_reference is not None and not state.get('conversation_only'):
                        parsed = self._reobserve_door_for_intent(parsed, context, state)
                    if (
                        direct_actuation
                        and parsed.action.action_type in {'turn_left', 'turn_right'}
                        and extract_explicit_angle_deg(user_input) is None
                    ):
                        sres = resolve_steering_angle(user_input, prosody=state.get('voice_prosody'))
                        steering_res_dict = {
                            'angle_deg': sres.angle_deg,
                            'source': sres.source,
                            'emphasis_score': sres.emphasis_score,
                            'cue_pt': sres.cue_pt,
                            'cue_en': sres.cue_en,
                        }
                        parsed = replace(
                            parsed,
                            action=parsed.action.model_copy(update={'angle_deg': sres.angle_deg}),
                        )
            except Exception:
                if dialogues:
                    dialogues.finish(key, ticket)
                if landmark_dialogues:
                    landmark_dialogues.finish(key, landmark_ticket)
                raise
            # P0 SAFETY INVARIANT: 'stop' is ALWAYS allowed even when conversation_only=True
            # during an active motion command, and rejected concurrent motor requests must
            # NEVER corrupt/wipe active pending clarification dialogues.
            read_only_actions = {'chat', 'query_sensors', 'query_map', 'describe_scene', 'query_visible_doors', 'name_room'}
            allowed_concurrent = read_only_actions | {'stop'}
            read_only_assistance = (parsed.action.action_type == 'assist_door'
                                    and parsed.action.door_assistance in {'status', 'cancel'})
            rejected_concurrent = bool(
                state.get('conversation_only')
                and parsed.action.action_type not in allowed_concurrent
                and not read_only_assistance
            )
            if rejected_concurrent:
                if dialogues:
                    dialogues.finish(key, ticket)
                if landmark_dialogues:
                    landmark_dialogues.finish(key, landmark_ticket)
                from backend.agent.intent import ParsedIntent
                parsed = ParsedIntent(
                    RobotAction(
                        action_type='chat',
                        explanation=tr(resolved_lang, 'Já há uma ação em andamento. Posso responder perguntas enquanto ela termina; para trocar o movimento, pare a missão primeiro.', 'Another action is currently running. I can answer questions while it finishes; to change motion, stop the current mission first.'),
                    ),
                    'rejected',
                )
            else:
                is_motor_or_stop = parsed.action.action_type not in read_only_actions
                gated_door_id = (
                    parsed.routing.get('gated_target_id')
                    if isinstance(parsed.routing, dict)
                    and parsed.routing.get('gate_reason') in {'door_not_open', 'narrow_door_blocked', 'human_blocking_doorway'}
                    else None
                )
                if dialogues:
                    clear = parsed.clear_dialogue or is_motor_or_stop
                    dialogues.finish(
                        key, ticket, options=parsed.door_options, scene=scene,
                        clear=clear, goal=getattr(parsed, 'door_goal', None),
                    )
                    if parsed.action.action_type in {'cross_door', 'approach_door'} and parsed.action.target_id and scene:
                        dialogues.record_target(key, parsed.action.target_id, scene, rejected=False)
                    elif gated_door_id and scene:
                        dialogues.record_target(key, str(gated_door_id), scene, rejected=True)
                if gated_door_id and scene:
                    discourse_focus['last_target_door_id'] = str(gated_door_id)
                    discourse_focus['salient_door_id'] = str(gated_door_id)
                if landmark_dialogues:
                    clear = parsed.clear_dialogue or is_motor_or_stop
                    landmark_dialogues.finish(key, landmark_ticket, options=parsed.landmark_options, scene=scene, clear=clear)
                    if parsed.action.action_type == 'navigate_to_landmark' and parsed.action.target_id and scene:
                        landmark_dialogues.record_target(key, parsed.action.target_id, scene)
                if getattr(parsed, 'clear_manual_door', False) and manual and parsed.action.action_type != 'assist_door':
                    manual.clear(key)
                keep_pending_offer = bool(
                    state.get('conversation_only')
                    or (isinstance(parsed.routing, dict) and parsed.routing.get('mode') == 'pending_offer_disambiguate')
                )
                if not keep_pending_offer or parsed.action.action_type == 'stop':
                    with offers_lock:
                        getattr(self, 'pending_offers', {}).pop(key, None)
                if (
                    isinstance(parsed.routing, dict)
                    and parsed.routing.get('mode') == 'missing_landmark_observe_offer'
                    and not state.get('conversation_only')
                    and not getattr(getattr(self.ros_node, 'navigation', None), 'active', False)
                    and not getattr(getattr(self, 'exploration', None), 'active', False)
                ):
                    req_label = str(parsed.routing.get('requested_label') or 'objeto').strip()
                    mapping_svc = getattr(self.ros_node, 'mapping', None)
                    observe_fn = getattr(mapping_svc, 'observe', None) if mapping_svc is not None else None
                    vision_model = getattr(self, 'vision_model_name', None)
                    triggered_obs = False
                    if callable(observe_fn) and vision_model:
                        try:
                            obs_res = observe_fn(vision_model)
                            triggered_obs = bool(isinstance(obs_res, dict) and obs_res.get('accepted'))
                        except Exception:
                            triggered_obs = False
                    if triggered_obs:
                        with offers_lock:
                            getattr(self, 'pending_offers', {}).pop(key, None)
                        parsed = replace(
                            parsed,
                            action=parsed.action.model_copy(
                                update={
                                    'explanation': tr(
                                        resolved_lang,
                                        f"Ainda não tenho '{req_label}' localizado no mapa atual. Iniciei uma inspeção focada da câmera para procurá-lo e atualizar o mapa (nenhum movimento foi enviado).",
                                        f"I do not have '{req_label}' localized on the current map yet. I started a focused camera inspection to look for it and update the map (no motion was sent).",
                                    )
                                }
                            ),
                        )
                    elif key and scene:
                        self.record_pending_offer(key, scene, tool='observe_map')
                if parsed.clear_dialogue or parsed.action.action_type == 'stop':
                    with nav_lock:
                        getattr(self, 'pending_navigation', {}).pop(key, None)
                    with routes_lock:
                        getattr(self, 'pending_routes', {}).pop(key, None)
                    if manual and parsed.action.action_type != 'assist_door':
                        manual.clear(key)
                    if parsed.action.action_type == 'stop':
                        self.cancel_pending_door_inspection('estop')
                    elif parsed.action.action_type == 'chat' and not getattr(parsed, 'clear_manual_door', False):
                        self.cancel_pending_door_inspection('user_cancel', conversation_id=key)
                elif is_motor_or_stop:
                    if parsed.action.action_type != 'resume_navigation':
                        with nav_lock:
                            getattr(self, 'pending_navigation', {}).pop(key, None)
                    if parsed.action.action_type != 'follow_corridor':
                        with routes_lock:
                            getattr(self, 'pending_routes', {}).pop(key, None)
                    if manual and parsed.action.action_type != 'assist_door':
                        manual.clear(key)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if parsed.action.action_type == 'stop':
            # L0 STOP always invalidates any held motion proposal (fail-closed).
            self.clear_mission_proposal()
        elif isinstance(parsed.routing, dict) and parsed.routing.get('gate_reason'):
            shadow_on, _ = self._runtime_flags()
            if shadow_on and not state.get('conversation_only'):
                self._write_shadow_audit(
                    user_text=user_input,
                    action_type=parsed.routing.get('gated_action_type') or 'gate_blocked',
                    args={k: parsed.routing[k] for k in ('gate_reason', 'gated_target_id', 'mode') if parsed.routing.get(k)},
                    gate_blocked=True,
                )
        self.ros_node.last_decision = {
            **parsed.action.model_dump(), "intent_source": parsed.source,
            "intent_latency_ms": round(elapsed_ms, 3), "intent_error": parsed.error,
            "binary_routing": parsed.routing,
            "llm_telemetry": parsed.llm_telemetry,
            "resolved_language": resolved_lang,
            "steering_resolution": steering_res_dict,
            "confidence": None, "confidence_kind": "not_calibrated",
        }
        notify_state_transition("PARSE_INTENT", f"Interpretando comando: '{user_input}'")
        return {"action_plan": parsed.action, "intent_source": parsed.source,
                "language_mode": effective_lang_mode,
                "resolved_language": resolved_lang,
                "steering_resolution": steering_res_dict,
                "manual_assistance_turn": {'operation_id': pull_pending['operation_id'], 'revision': pull_pending['revision']} if pull_pending else None,
                "original_goal": self._forward_goal(parsed.action, context),
                "reference_scene": context.get('scene_identity') if parsed.action.action_type in {'cross_door', 'approach_door'} else None,
                "dialogue_focus": discourse_focus or None,
                "intent_error": parsed.error, "intent_latency_ms": elapsed_ms,
                "execution_result": parsed.error}

    def _reobserve_door_for_intent(self, parsed, context, state):
        """Resolve the same typed request when current door observations return."""
        from backend.agent.context import wait_for_door_view
        from backend.agent.door_dialogue import resolve_door

        initial_scene = context.get('scene_identity', {})
        refreshed = wait_for_door_view(
            self.ros_node, initial_scene, lambda doors: doors,
            epoch=state.get('motion_epoch', initial_scene.get('epoch')),
            until=min(time.monotonic() + 3., state.get('deadline', float('inf'))))
        if refreshed is None:
            return parsed
        _, doors = refreshed
        effective_goal = (
            getattr(parsed, 'door_goal', None)
            or (parsed.action.action_type if parsed.action.action_type in {'cross_door', 'approach_door'} else None)
            or (context.get('pending_door') or {}).get('goal')
            or 'cross_door'
        )
        lang = context.get('resolved_reply_language') or state.get('resolved_language') or 'pt-BR'
        resolution = resolve_door(
            parsed.unobserved_door_reference,
            {**context, 'visible_portals': doors},
            state['user_input'],
            goal=effective_goal,
            lang=lang,
        )
        return replace(parsed, action=RobotAction(
            action_type=effective_goal if resolution.target_id else 'chat',
            target_id=resolution.target_id, explanation=resolution.reply),
            door_options=resolution.options, door_goal=effective_goal,
            clear_dialogue=bool(resolution.target_id),
            unobserved_door_reference=None)

    def _forward_goal(self,plan,context):
        pose=context.get('scene_identity',{}).get('pose')
        if plan.action_type!='forward' or not pose:return None
        x,y,yaw=pose
        return [x+plan.distance_m*math.cos(yaw),y+plan.distance_m*math.sin(yaw),yaw]

    def _stop_continuous_cruise_if_active(self, *, join_timeout: float = 0.3) -> None:
        """Stop an active continuous cruise cleanly before transitioning to another motion/Nav2 task."""
        node = getattr(self, 'ros_node', None)
        if (
            node is not None
            and callable(getattr(node, 'is_continuous_motion_active', None))
            and node.is_continuous_motion_active()
            and callable(getattr(node, 'cancel_continuous_motion', None))
        ):
            node.cancel_continuous_motion(join_timeout=join_timeout)

    def _adjust_continuous_cruise_speed(
        self,
        adjustment: str,
        *,
        expected_epoch: int | None = None,
        lang: str = 'pt-BR',
    ) -> str:
        """Smoothly adjust bounded forward cruise speed in-place while continuous cruise is running."""
        from contextlib import nullcontext
        from backend.agent.locale import tr
        from backend.agent.voice_steering import (
            DEFAULT_CRUISE_SPEED_MPS,
            MAX_CRUISE_SPEED_MPS,
            MIN_CRUISE_SPEED_MPS,
            compute_adjusted_cruise_speed,
        )

        node = self.ros_node
        lock = getattr(node, 'lock', None) or nullcontext()
        with lock:
            epoch = getattr(node, 'motion_epoch', None)
            if expected_epoch is not None and epoch != expected_epoch:
                return tr(lang, 'Comando anterior à parada descartado.', 'Command predating stop was discarded.')
            if getattr(node, 'stop_requested', False):
                return tr(lang, 'A parada está ativa; velocidade não alterada.', 'Emergency stop is latched; speed unchanged.')
            if not (getattr(node, '_cruise_active', False) and getattr(node, '_cruise_epoch', None) == epoch):
                return tr(lang, 'Nenhum deslocamento contínuo ativo para ajustar a velocidade.', 'No active continuous cruise to adjust speed.')
            cur = float(getattr(node, '_cruise_linear_x', DEFAULT_CRUISE_SPEED_MPS))
            new_speed, changed = compute_adjusted_cruise_speed(cur, adjustment)
            node._cruise_linear_x = new_speed
            progress = getattr(node, 'motion_progress', None)
            if isinstance(progress, dict):
                progress['detail'] = f'Avançando continuamente a {new_speed:.2f} m/s'
        if not changed:
            if adjustment == 'slower':
                return tr(
                    lang,
                    f'Já estou na velocidade mínima segura de cruzeiro ({MIN_CRUISE_SPEED_MPS:.2f} m/s).',
                    f'Already at minimum safe cruise speed ({MIN_CRUISE_SPEED_MPS:.2f} m/s).',
                )
            if adjustment == 'faster':
                return tr(
                    lang,
                    f'Já estou no limite seguro de velocidade de cruzeiro ({MAX_CRUISE_SPEED_MPS:.2f} m/s).',
                    f'Already at the safe cruise speed limit ({MAX_CRUISE_SPEED_MPS:.2f} m/s).',
                )
            return tr(
                lang,
                f'Mantendo velocidade normal de cruzeiro ({new_speed:.2f} m/s).',
                f'Maintaining normal cruise speed ({new_speed:.2f} m/s).',
            )
        if adjustment == 'slower':
            return tr(
                lang,
                f'✅ Velocidade contínua reduzida para {new_speed:.2f} m/s.',
                f'✅ Continuous cruise speed reduced to {new_speed:.2f} m/s.',
            )
        if adjustment == 'faster':
            return tr(
                lang,
                f'✅ Velocidade contínua aumentada para {new_speed:.2f} m/s.',
                f'✅ Continuous cruise speed increased to {new_speed:.2f} m/s.',
            )
        return tr(
            lang,
            f'✅ Velocidade contínua ajustada para o padrão ({new_speed:.2f} m/s).',
            f'✅ Continuous cruise speed set to normal ({new_speed:.2f} m/s).',
        )

    def node_follow_corridor(self,state):
        self._stop_continuous_cruise_if_active()
        from backend.agent.corridor_mission import run_corridor
        plan=state['action_plan'];key=state.get('conversation_id')
        routes_lock = getattr(self, '_pending_routes_lock', _FALLBACK_ROUTES_LOCK)
        if plan.door_side=='unspecified':
            if key:
                import copy
                from backend.agent.context import scene_identity
                with routes_lock:
                    if not hasattr(self,'pending_routes'):self.pending_routes={}
                    if key not in self.pending_routes and len(self.pending_routes)>=64:
                        oldest = min(self.pending_routes, key=lambda k: self.pending_routes[k].get('time', 0.0))
                        self.pending_routes.pop(oldest, None)
                    self.pending_routes[key]={'request':{'ordinal':plan.door_ordinal},'time':time.monotonic(),
                        'scene':copy.deepcopy(scene_identity(self.ros_node,self.ros_node.mapping.snapshot(1)))}
            return {'execution_result':f'Para chegar à {plan.door_ordinal}ª porta, devo contar as portas da esquerda, da direita ou dos dois lados?'}
        with routes_lock:
            getattr(self,'pending_routes',{}).pop(key,None)
        return {'execution_result':run_corridor(self,state)}

    def node_name_room(self, state):
        from backend.agent.locale import tr
        plan = state['action_plan']
        lang = state.get('resolved_language') or 'pt-BR'
        room_label = str(getattr(plan, 'room_name', '') or '').strip()
        mapping = getattr(self.ros_node, 'mapping', None)
        memory = getattr(mapping, 'memory', None) if mapping is not None else None
        if not room_label or memory is None or not callable(getattr(memory, 'set_region_user_name', None)):
            return {
                'execution_result': tr(
                    lang,
                    'Não consegui registrar o nome deste ambiente no mapa atual.',
                    'I could not save this room name in the current map.',
                ),
            }
        updated = memory.set_region_user_name(None, room_label)
        if updated is None:
            return {
                'execution_result': tr(
                    lang,
                    'Ainda não há um ambiente localizado para nomear no mapa atual.',
                    'There is no localized region yet to name in the current map.',
                ),
            }
        saved_name = updated.get('name') or room_label
        return {
            'execution_result': tr(
                lang,
                f'Ambiente registrado como "{saved_name}". Agora você pode pedir para voltar até ele pelo nome.',
                f'Area saved as "{saved_name}". You can now ask to navigate back to it by name.',
            ),
        }

    def node_navigate_place(self,state):
        self._stop_continuous_cruise_if_active()
        from backend.agent.locale import tr
        from backend.agent.navigation_goals import resolve_place_or_viewpoint_pose, navigate
        plan = state['action_plan']
        lang = state.get('resolved_language') or 'pt-BR'
        min_doors = getattr(plan, 'episodic_min_doors', None)
        pose, reason = resolve_place_or_viewpoint_pose(
            self.ros_node,
            plan.target_id,
            min_visible_doors=min_doors,
        )
        if pose is None:
            if reason == 'no_matching_viewpoint':
                count_str = str(min_doors or 2)
                return {
                    'execution_result': tr(
                        lang,
                        f'Ainda não registrei um ponto anterior onde fosse possível ver {count_str} portas simultaneamente no campo de visão.',
                        f'I have not recorded a previous viewpoint where {count_str} doors were simultaneously visible yet.',
                    ),
                }
            if reason in {'already_at_place', 'already_at_viewpoint'}:
                return {
                    'execution_result': tr(
                        lang,
                        'Você já está praticamente nesse ponto. Indique outra referência ou direção para eu me mover.',
                        'You are already practically at that spot. Please specify another reference point or direction to move.',
                    ),
                }
            if reason == 'awaiting_relocalization':
                return {
                    'execution_result': tr(
                        lang,
                        'Aguardando relocalização no mapa antes de navegar.',
                        'Awaiting map relocalization before navigating.',
                    ),
                }
            return {
                'execution_result': tr(
                    lang,
                    'Não encontrei uma pose livre e localizada nesse ambiente observado.',
                    'I could not find a free localized pose in that observed area.',
                ),
            }
        return {'execution_result': navigate(self.ros_node, pose, state['motion_epoch'], lang=lang)}

    def node_resume_navigation(self,state):
        self._stop_continuous_cruise_if_active()
        from backend.agent.navigation_goals import navigate
        from backend.agent.context import scene_identity
        from backend.agent.door_dialogue import same_scene
        nav_lock = getattr(self, '_pending_nav_lock', _FALLBACK_NAV_LOCK)
        with nav_lock:
            goal=getattr(self,'pending_navigation',{}).pop(state.get('conversation_id'),None)
        if not goal or goal['id']!=state['action_plan'].target_id or time.monotonic()-goal['time']>120:
            return {'execution_result':'O desvio pendente expirou. Faça um novo pedido.'}
        if not same_scene(goal['scene'],scene_identity(self.ros_node,self.ros_node.mapping.snapshot(1))):
            return {'execution_result':'A posição mudou; faça um novo pedido para atualizar o destino.'}
        return {'execution_result':navigate(self.ros_node,goal['goal'],state['motion_epoch'])}

    # --- NÓ 2: Trava de Segurança ---
    def node_safety_guard(self, state: AgentState) -> Dict[str, Any]:
        plan: RobotAction = state["action_plan"]
        with self.ros_node.lock:
            dist = self.ros_node.frontal_distance
            
        notify_state_transition("SAFETY_GUARD", f"Verificação LIDAR: {dist:.2f}m frontal")
        state["frontal_laser_dist"] = dist
        bridge_status = getattr(self.ros_node, 'safety_bridge_status', None)
        bridge_latched = isinstance(bridge_status, str) and bridge_status in {
            'estop', 'estop_handshake_required', 'gateway_watchdog_latched', 'rogue_cmd_vel_publisher',
        }
        if plan.action_type != "stop" and (self.ros_node.stop_requested or bridge_latched or state["motion_epoch"] != self.ros_node.motion_epoch):
            if bridge_latched and not self.ros_node.stop_requested:
                return {"safety_approved": False, "safety_reason": f"Ponte de segurança travou a parada ({bridge_status}); libere o controle explicitamente."}
            return {"safety_approved": False, "safety_reason": "Parada ativa; libere o controle explicitamente."}
        if plan.action_type != "stop" and self.ros_node.navigation.active:
            return {"safety_approved":False,"safety_reason":"Nav2 está navegando; o movimento manual foi bloqueado."}
        if plan.action_type != "stop" and self.exploration.active:
            return {"safety_approved":False,"safety_reason":"Pause a exploração antes de usar movimento manual."}
        is_reverse_cmd = plan.action_type == "backward" or (
            plan.action_type == "arc_move" and getattr(plan, "arc_linear", None) == "backward"
        )
        is_forward_cmd = plan.action_type == "forward" or (
            plan.action_type == "arc_move" and getattr(plan, "arc_linear", None) == "forward"
        )
        if is_reverse_cmd and _single_lidar_active(self.ros_node):
            reason = "Ré bloqueada: LiDAR único 360° tem o cone traseiro ocluído pelo encosto"
            self.ros_node.safety_reason = reason
            return {
                "safety_approved": False,
                "safety_reason": reason,
                "execution_result": reason,
            }
        if is_reverse_cmd:
            with self.ros_node.lock:
                rear_dist = float(getattr(self.ros_node, "rear_distance", 999.0))
            if math.isfinite(rear_dist) and rear_dist < 0.55:
                reason = f"Obstáculo traseiro detectado a {rear_dist:.2f}m atrás! Ré bloqueada pelo sensor traseiro."
                self.ros_node.safety_reason = reason
                return {
                    "safety_approved": False,
                    "safety_reason": reason,
                    "execution_result": reason,
                }
        
        if is_forward_cmd and dist < 0.80:
            self._obstacle_event(state)
            self.ros_node.safety_reason=f"Obstáculo frontal a {dist:.2f} m; ação bloqueada"
            return {
                "safety_approved": False,
                "safety_reason": f"Obstáculo detectado a {dist:.2f}m à frente!",
                "execution_result": "Bloqueado pelo sensor a laser."
            }
        
        return {
            "safety_approved": True,
            "safety_reason": f"Livre ({dist:.2f}m)",
            "execution_result": "Aprovado para execução."
        }

    # --- NÓ 3: Executor de Movimento ---
    def node_motion_executor(self, state: AgentState) -> Dict[str, Any]:
        if not state.get("safety_approved", False):
            return {"execution_result": state.get("safety_reason", "Bloqueado.")}
            
        plan: RobotAction = state["action_plan"]
        if plan.action_type != "stop" and state["motion_epoch"] != self.ros_node.motion_epoch:
            return {"execution_result": "Plano anterior à parada foi descartado."}
        notify_state_transition("MOTION_EXECUTOR", f"Executando habilidade validada: {plan.action_type}")
        
        if plan.action_type == "stop":
            self.cancel_pending_door_inspection('estop')
            self.stop_continuous_exploration()
            self.ros_node.stop_robot()
            return {"execution_result": "Cadeira parada com sucesso."}
        if (_base_nav2_active(self.ros_node)
                and callable(getattr(getattr(self.ros_node, 'navigation', None), 'send_nav2_goal', None))):
            return self._execute_base_nav2_relative_motion(plan, state)
        # O modelo seleciona a habilidade; parâmetros de velocidade pertencem
        # ao controlador e não à saída generativa.
        if plan.action_type == 'arc_move':
            self._stop_continuous_cruise_if_active()
            if callable(getattr(self.ros_node, 'execute_arc_motion', None)):
                success, msg = self.ros_node.execute_arc_motion(
                    plan.arc_linear or 'backward',
                    plan.arc_turn or 'left',
                    distance_m=float(plan.distance_m or 0.75),
                    angle_deg=float(plan.angle_deg or 35.0),
                    expected_epoch=state['motion_epoch'],
                )
            else:
                # Minimal test-node fallback
                lin_v = -0.18 if plan.arc_linear == 'backward' else 0.22
                ang_w = (-0.28 if plan.arc_turn == 'left' else 0.28) if plan.arc_linear == 'backward' else (0.28 if plan.arc_turn == 'left' else -0.28)
                success, msg = self.ros_node.execute_motion(
                    linear_x=lin_v,
                    angular_z=ang_w,
                    duration=2.5,
                    distance_m=float(plan.distance_m or 0.75),
                    expected_epoch=state['motion_epoch'],
                )
            return {'execution_result': msg, 'safety_approved': success, 'safety_reason': '' if success else msg}
        if plan.action_type in {'move_left','move_right'}:
            self._stop_continuous_cruise_if_active()
            from backend.agent.motion import turn_by_angle
            turned, detail = turn_by_angle(self.ros_node,
                math.pi/2 if plan.action_type == 'move_left' else -math.pi/2, state['motion_epoch'])
            if not turned:
                return {'execution_result':detail,'safety_approved':False,'safety_reason':detail}
            success, msg = self.ros_node.execute_motion(linear_x=.25, angular_z=0., duration=0.,
                distance_m=plan.distance_m, expected_epoch=state['motion_epoch'])
            if not success:self._obstacle_event(state)
            return {'execution_result':detail+' '+msg,'safety_approved':success,'safety_reason':'' if success else msg}
        if plan.action_type in {'turn_left','turn_right'}:
            from backend.agent.motion import turn_by_angle
            from backend.agent.voice_steering import extract_explicit_angle_deg
            angle_deg = plan.angle_deg or 10.0
            angle = math.radians(angle_deg) * (1 if plan.action_type == 'turn_left' else -1)
            sres = state.get('steering_resolution') or {}
            lang = state.get('resolved_language') or 'pt-BR'
            cue = sres.get('cue_en' if lang == 'en-US' else 'cue_pt')
            explicit_large_turn = (
                extract_explicit_angle_deg(state.get('user_input', '')) is not None
                and float(angle_deg) >= 90.0
            )
            if (
                not explicit_large_turn
                and callable(getattr(self.ros_node, 'is_continuous_motion_active', None))
                and self.ros_node.is_continuous_motion_active()
                and callable(getattr(self.ros_node, 'steer_continuous', None))
            ):
                success, msg = self.ros_node.steer_continuous(angle, expected_epoch=state['motion_epoch'])
                if success and cue:
                    msg = f'{msg} ({cue})'
                return {'execution_result': msg, 'safety_approved': success, 'safety_reason': '' if success else msg}
            self._stop_continuous_cruise_if_active()
            success, msg = turn_by_angle(self.ros_node, angle, state['motion_epoch'])
            if success and cue and sres.get('source') in {'voice_prosody', 'text_emphasis', 'default_gentle'}:
                msg = f'{msg} ({cue})'
            return {'execution_result': msg, 'safety_approved': success, 'safety_reason': '' if success else msg}
        linear, angular = {"forward": (.25, 0), "backward": (-.15, 0)}[plan.action_type]
        if (
            plan.action_type == 'forward'
            and getattr(plan, 'continuous', False)
            and callable(getattr(self.ros_node, 'start_continuous_motion', None))
        ):
            from backend.agent.voice_steering import resolve_initial_cruise_speed
            cruise_vx = resolve_initial_cruise_speed(state.get('user_input', ''))
            self.ros_node.last_decision["controller_parameters"] = {
                "linear_m_s": cruise_vx, "angular_rad_s": angular, "mode": "continuous",
            }
            success, msg = self.ros_node.start_continuous_motion(
                linear_x=cruise_vx,
                angular_z=angular,
                expected_epoch=state["motion_epoch"],
                on_stop=self._emit_continuous_stop_notice,
            )
            if not success and ('Obstáculo' in msg or 'Frenagem' in msg):
                self._obstacle_event(state)
            return {
                "execution_result": msg,
                "safety_approved": success,
                "safety_reason": msg if not success else state.get("safety_reason", ""),
            }
        self.ros_node.last_decision["controller_parameters"]={"linear_m_s":linear,"angular_rad_s":angular}
        duration = max(0, min(8, plan.duration)) if math.isfinite(plan.duration) else 0
        distance = plan.distance_m if plan.action_type in {"forward", "backward"} else None
        if distance is not None:
            self.ros_node.last_decision["requested_distance_m"]=distance
        success, msg = self.ros_node.execute_motion(
            linear_x=linear,
            angular_z=angular,
            duration=duration,
            distance_m=distance,
            expected_epoch=state["motion_epoch"]
        )
        if not success and ('Frenagem automática' in msg or 'Sem progresso' in msg):
            self._obstacle_event(state)
        return {"execution_result": msg, "safety_approved": success,
                "safety_reason": msg if not success else state.get("safety_reason", "")}

    def _localized_map_pose(self) -> Optional[tuple[float, float, float]]:
        node = self.ros_node
        nav = getattr(node, 'navigation', None)
        mapping = getattr(node, 'mapping', None)
        if mapping is not None and callable(getattr(mapping, 'snapshot', None)):
            try:
                snap = mapping.snapshot(1)
            except TypeError:
                snap = mapping.snapshot()
            except Exception:
                snap = None
            if isinstance(snap, dict):
                if (snap.get('persistence') or {}).get('localization') == 'awaiting_slam_relocalization':
                    return None
                nav_frame = getattr(nav, 'frame', None)
                snap_frame = snap.get('frame_id')
                if not nav_frame or not snap_frame or snap_frame == nav_frame:
                    from backend.agent.context import scene_identity
                    pose = scene_identity(node, snap).get('pose')
                    if isinstance(pose, (list, tuple)) and len(pose) >= 3:
                        px, py, pyaw = _finite_float(pose[0]), _finite_float(pose[1]), _finite_float(pose[2])
                        if px is not None and py is not None and pyaw is not None:
                            return (px, py, pyaw)
        snap_fn = getattr(nav, 'snapshot', None) if nav is not None else None
        if callable(snap_fn):
            try:
                nav_snap = snap_fn()
            except Exception:
                nav_snap = None
            tf = nav_snap.get('map_to_odom') if isinstance(nav_snap, dict) else None
            if isinstance(tf, dict):
                tx, ty, tyaw = _finite_float(tf.get('x')), _finite_float(tf.get('y')), _finite_float(tf.get('yaw'))
                cx = _finite_float(getattr(node, 'current_x', None))
                cy = _finite_float(getattr(node, 'current_y', None))
                cyaw = _finite_float(getattr(node, 'current_yaw', None))
                if all(v is not None for v in (tx, ty, tyaw, cx, cy, cyaw)):
                    c, s = math.cos(tyaw), math.sin(tyaw)
                    dx, dy = cx - tx, cy - ty
                    return (
                        c * dx + s * dy,
                        -s * dx + c * dy,
                        math.atan2(math.sin(cyaw - tyaw), math.cos(cyaw - tyaw)),
                    )
        return None

    def _execute_base_nav2_relative_motion(self, plan: RobotAction, state: AgentState) -> Dict[str, Any]:
        """Execute relative motion via localized Nav2 goal when the wheelchair base owns cmd_vel."""
        from backend.agent.locale import tr
        from backend.agent.navigation_goals import navigate
        lang = state.get('resolved_language') or 'pt-BR'
        if plan.action_type == 'backward' and _single_lidar_active(self.ros_node):
            reason = tr(
                lang,
                'Ré bloqueada: LiDAR único 360° tem o cone traseiro ocluído pelo encosto.',
                'Reverse motion blocked: single 360° LiDAR rear cone is occluded by the backrest.',
            )
            return {'execution_result': reason, 'safety_approved': False, 'safety_reason': reason}
        pose = self._localized_map_pose()
        if pose is None:
            reason = tr(
                lang,
                'Localização no mapa indisponível; aguarde o SLAM localizar a cadeira antes de enviar movimento relativo pelo Nav2.',
                'Map localization unavailable; wait for SLAM localization before sending relative motion via Nav2.',
            )
            return {'execution_result': reason, 'safety_approved': False, 'safety_reason': reason}
        rx, ry, ryaw = pose
        if plan.action_type == 'forward':
            d = float(plan.distance_m)
            target = (rx + d * math.cos(ryaw), ry + d * math.sin(ryaw), ryaw)
        elif plan.action_type == 'backward':
            d = float(plan.distance_m)
            target = (rx - d * math.cos(ryaw), ry - d * math.sin(ryaw), ryaw)
        elif plan.action_type in {'turn_left', 'turn_right'}:
            delta = math.radians(plan.angle_deg or 90.0) * (1.0 if plan.action_type == 'turn_left' else -1.0)
            target = (rx, ry, math.atan2(math.sin(ryaw + delta), math.cos(ryaw + delta)))
        else:
            delta = (math.pi / 2.0) if plan.action_type == 'move_left' else (-math.pi / 2.0)
            tyaw = math.atan2(math.sin(ryaw + delta), math.cos(ryaw + delta))
            d = float(plan.distance_m)
            target = (rx + d * math.cos(tyaw), ry + d * math.sin(tyaw), tyaw)
        nav = self.ros_node.navigation
        nav_lock = getattr(nav, 'lock', None)
        if getattr(nav, 'grid', None) is not None and getattr(nav, 'meta', None) is not None:
            from nara_navigation import footprint_is_free
            if nav_lock is not None and hasattr(nav_lock, '__enter__'):
                with nav_lock:
                    free = footprint_is_free(nav.grid, nav.meta['origin'], nav.meta['resolution'], *target)
            else:
                free = footprint_is_free(nav.grid, nav.meta['origin'], nav.meta['resolution'], *target)
            if isinstance(free, tuple):
                free = free[0]
            if not free:
                reason = tr(
                    lang,
                    'A pose relativa pedida não está confirmada como livre no mapa SLAM; nenhum movimento foi enviado.',
                    'The requested relative target pose is not confirmed free on the SLAM map; no motion was sent.',
                )
                return {'execution_result': reason, 'safety_approved': False, 'safety_reason': reason}
        msg = navigate(self.ros_node, target, state['motion_epoch'])
        ok = msg.startswith('Destino alcançado')
        return {'execution_result': msg, 'safety_approved': ok, 'safety_reason': '' if ok else msg}

    def _obstacle_event(self,state):
        mapping=getattr(self.ros_node,'mapping',None)
        if mapping and hasattr(mapping,'request_event'):
            mapping.request_event('obstacle',f"motion:{state['motion_epoch']}:{int(time.monotonic()//20)}")

    def node_query_sensors(self,state):
        node=self.ros_node
        with node.lock:
            age=time.monotonic()-node.last_scan_time
            distance=node.frontal_distance
            position=(node.current_x,node.current_y)
            stopped=node.stop_requested
        front=f'{distance:.2f} m' if age<.5 and math.isfinite(distance) else 'indisponível (leitura antiga ou inválida)'
        pull_note = ''
        pull_session = getattr(node, 'manual_pull_session', None)
        if pull_session is not None and hasattr(pull_session, 'telemetry_snapshot'):
            pull_tel = pull_session.telemetry_snapshot()
            if pull_tel.get('active') or pull_tel.get('force_n') is not None:
                force_str = f"{pull_tel['force_n']:.2f} N" if pull_tel.get('force_n') is not None else 'indisponível'
                torque_str = f"{pull_tel['torque_nm']:.2f} N·m" if pull_tel.get('torque_nm') is not None else 'indisponível'
                grip_str = 'confirmada' if pull_tel.get('grip_confirmed') else 'não confirmada'
                pull_note = (f" Assistência manual ({pull_tel.get('stage', 'idle')}): força no punho {force_str}, "
                             f"torque {torque_str}, pegada {grip_str}.")
        return {'execution_result':f'LiDAR frontal: {front}. Posição pela odometria: x={position[0]:.2f} m, y={position[1]:.2f} m. '
                f'Parada: {"ativa" if stopped else "liberada"}.{pull_note} Sensores configurados: LiDAR frontal e traseiro, câmera ZED RGB-D, câmera de usuário e odometria. '
                'A posição odométrica não identifica sozinha o nome do ambiente.'}

    # --- NÓ 4: Percepção Sensorial e Visual (Modo Leve Qwen 2.5 + Sensores ROS 2) ---
    def node_observe_map(self, state):
        notify_state_transition("VLM_PERCEPTION", "Localizando propostas visuais com RGB-D + TF")
        result = self.ros_node.mapping.observe(self.vision_model_name)
        return {"execution_result": "Análise iniciada. Acompanhe o mapa RGB-D." if result["accepted"] else result["reason"]}

    def record_pending_offer(
        self,
        conversation_id: str | None,
        scene: dict | None,
        *,
        tool: str | None,
        target_id: str | None = None,
        options: list[dict] | None = None,
    ) -> dict | None:
        """Record a scene-gated, TTL-bounded pending offer for affirmative follow-up."""
        if not conversation_id or not isinstance(scene, dict) or not scene.get('pose'):
            return None
        self.clear_mission_proposal()
        offers_lock = getattr(self, '_pending_offers_lock', _FALLBACK_OFFERS_LOCK)
        record = {
            'map_id': scene.get('map_id'),
            'generation': scene.get('generation'),
            'scene_stamp': scene.get('pose_received_monotonic_s'),
            'scene': copy.deepcopy(scene),
            'time': time.monotonic(),
            'tool': tool,
            'target_id': target_id,
            'options': copy.deepcopy(list(options or [])),
        }
        with offers_lock:
            if not hasattr(self, 'pending_offers') or self.pending_offers is None:
                self.pending_offers = {}
            if conversation_id not in self.pending_offers and len(self.pending_offers) >= 64:
                oldest = min(self.pending_offers, key=lambda k: self.pending_offers[k].get('time', 0.0))
                self.pending_offers.pop(oldest, None)
            self.pending_offers[conversation_id] = record
        return record

    def _maybe_record_chat_offer(self, state: AgentState, reply: str) -> None:
        """Extract an unambiguous single-option or grounded 2-option standoff offer from a chat reply."""
        key = state.get('conversation_id')
        if not key or state.get('conversation_only') or not isinstance(reply, str) or not reply.strip():
            return
        if reply.startswith(('Qual opção você prefere?', 'Which option do you prefer?')):
            return
        from backend.agent.intent import normalize
        # Evaluate clause-by-clause so a refusal sentence ("Não posso ignorar o vidro.")
        # never poisons a valid follow-up offer sentence ("Posso me aproximar a 1,5 m da porta."),
        # while a negated offer clause ("Não posso me aproximar da porta agora.") is strictly rejected.
        raw_clauses = re.split(
            r'(?:(?<!\d)\.(?!\d)|[!?;\n])+|\b(?:mas|por[eé]m|contudo|but|however)\b',
            reply,
            flags=re.IGNORECASE,
        )
        offer_clause = None
        for clause in raw_clauses:
            cn = normalize(clause)
            if not cn or not _STANDOFF_OFFER_CUE_RE.search(cn):
                continue
            if _NEGATED_OFFER_CLAUSE_RE.search(cn):
                continue
            if not _DOOR_OR_STANDOFF_ANCHOR_RE.search(cn):
                continue
            if _NON_DOOR_TARGET_RE.search(cn):
                continue
            offer_clause = cn
            break
        if not offer_clause:
            return
        from backend.agent.context import observed_context
        ctx = observed_context(self.ros_node)
        scene = ctx.get('scene_identity') if isinstance(ctx, dict) else None
        if not isinstance(scene, dict) or not scene.get('pose'):
            return
        portals = [p for p in (ctx.get('visible_portals') or []) if isinstance(p, dict) and p.get('id')]
        focus = state.get('dialogue_focus') if isinstance(state.get('dialogue_focus'), dict) else {}
        lang = state.get('resolved_language') or 'pt-BR'

        def _pick_unique_door(preferred_side: str | None = None) -> str | None:
            pool = portals
            if preferred_side in {'left', 'right', 'front'}:
                sided = [p for p in pool if p.get('side') == preferred_side]
                if len(sided) == 1:
                    return sided[0]['id']
                return None
            salient = focus.get('salient_door_id') or focus.get('last_target_door_id')
            if salient and any(p['id'] == salient for p in pool):
                return salient
            if len(pool) == 1:
                return pool[0]['id']
            if re.search(r'\b(?:mais\s+proxim\w*|nearest|closest)\b', offer_clause):
                finite = [p for p in pool if isinstance(p.get('distance_m'), (int, float)) and math.isfinite(p['distance_m'])]
                if len(finite) == len(pool) and len(finite) >= 2:
                    ranked = sorted(finite, key=lambda p: p['distance_m'])
                    if abs(ranked[0]['distance_m'] - ranked[1]['distance_m']) >= 0.4:
                        return ranked[0]['id']
            return None

        is_multi = bool(
            _MULTI_OPTION_OFFER_RE.search(offer_clause)
            or re.search(r'\b(?:aproximar|posicionar|approach|position)\b.*\b(?:ou|or)\b', offer_clause)
        )
        if is_multi:
            candidate_options: list[dict] = []
            # Case A: Grounded left-vs-right door standoff offer.
            if re.search(r'\b(?:esquerda|left)\b', offer_clause) and re.search(r'\b(?:direita|right)\b', offer_clause):
                left_id = _pick_unique_door('left')
                right_id = _pick_unique_door('right')
                if left_id and right_id and left_id != right_id:
                    candidate_options = [
                        {
                            'tool': 'approach_door',
                            'target_id': left_id,
                            'label': 'position 1.5 m before the left door' if lang == 'en-US' else 'aproximar a 1,5 m da porta à esquerda',
                        },
                        {
                            'tool': 'approach_door',
                            'target_id': right_id,
                            'label': 'position 1.5 m before the right door' if lang == 'en-US' else 'aproximar a 1,5 m da porta à direita',
                        },
                    ]
            # Case B: Grounded standoff on salient/closed door vs crossing a unique open doorway.
            elif (
                re.search(r'\b(?:passagem\s+aberta|porta\s+aberta|outra\s+porta|open\s+(?:door|passage)|other\s+door)\b', offer_clause)
                and not re.search(r'\b(?:solicitar\s+ajuda|pedir\s+ajuda|request\s+help|ask\s+for\s+help)\b', offer_clause)
            ):
                opt1_target = _pick_unique_door()
                open_doors = [
                    p for p in portals
                    if p.get('state') in {'open_measured', 'open_confirmed', 'open'} and p['id'] != opt1_target
                ]
                if opt1_target and len(open_doors) == 1:
                    candidate_options = [
                        {
                            'tool': 'approach_door',
                            'target_id': opt1_target,
                            'label': 'position 1.5 m before the door' if lang == 'en-US' else 'aproximar a 1,5 m da porta',
                        },
                        {
                            'tool': 'cross_door',
                            'target_id': open_doors[0]['id'],
                            'label': 'cross the open doorway' if lang == 'en-US' else 'atravessar a porta aberta',
                        },
                    ]
            # Fail closed: only record a multi-option offer if BOTH options have grounded executable targets.
            if len(candidate_options) == 2:
                self.record_pending_offer(
                    key,
                    scene,
                    tool=None,
                    target_id=None,
                    options=candidate_options,
                )
            return

        preferred_side = (
            'left' if re.search(r'\b(?:esquerda|left)\b', offer_clause) and not re.search(r'\b(?:direita|right)\b', offer_clause)
            else 'right' if re.search(r'\b(?:direita|right)\b', offer_clause) and not re.search(r'\b(?:esquerda|left)\b', offer_clause)
            else None
        )
        target_id = _pick_unique_door(preferred_side)
        if target_id:
            label = 'position 1.5 m before the door' if lang == 'en-US' else 'aproximar a 1,5 m da porta'
            self.record_pending_offer(
                key,
                scene,
                tool='approach_door',
                target_id=target_id,
                options=[{'tool': 'approach_door', 'target_id': target_id, 'label': label}],
            )

    def node_query_map(self, state):
        notify_state_transition("SEMANTIC_MAPPER", "Consultando somente objetos observados")
        from backend.agent.intent import normalize
        from backend.agent.locale import resolve_turn_language, tr
        lang = state.get('resolved_language') or resolve_turn_language(state.get('user_input', ''))[0]
        memory=self.ros_node.mapping.memory.snapshot()
        query_norm = normalize(state['user_input'])
        asks_objects = bool(_QUERY_MAP_OBJECTS_RE.search(query_norm))
        asks_regions = bool(_QUERY_MAP_REGIONS_RE.search(query_norm))
        if asks_regions and not asks_objects:
            if not memory['regions']:
                return {
                    'execution_result': tr(
                        lang,
                        'Ainda não há capturas analisadas para propor cômodos.',
                        'There are no analyzed captures to propose rooms yet.',
                    )
                }
            if lang == 'en-US':
                summaries = [
                    f"{r['id']}: hypothesis {r['room_type'].replace('_', ' ')}, "
                    f"{r['independent_views']} distinct views, position ({r['x']:.1f}, {r['y']:.1f}) in {r['frame_id']}; "
                    f"proposed objects: {', '.join(r['labels'][:8]) or 'none'}."
                    for r in memory['regions'][-8:]
                ]
                return {'execution_result': ' '.join(summaries) + ' Categories are hypotheses and do not certify accessibility.'}
            summaries=[f"{r['id']}: hipótese {r['room_type'].replace('_',' ')}, "
                       f"{r['independent_views']} vistas distintas, posição ({r['x']:.1f}, {r['y']:.1f}) em {r['frame_id']}; "
                       f"objetos propostos: {', '.join(r['labels'][:8]) or 'nenhum'}."
                       for r in memory['regions'][-8:]]
            return {'execution_result':' '.join(summaries)+' As classes são hipóteses e não comprovam acessibilidade.'}
        snapshot = self.ros_node.mapping.snapshot(limit=1)
        objects = [o for o in snapshot["objects"]
                   if o["semantic_status"] in {"human_confirmed","multi_view_supported"}]
        if not objects:
            return {
                "execution_result": tr(
                    lang,
                    "Ainda não há marcos com suporte multivista. Continue explorando para reunir observações.",
                    "There are no multi-view supported landmarks yet. Keep exploring to gather observations.",
                )
            }
        try:
            selection = self.llm.with_structured_output(MapSelection).invoke([
                SystemMessage(content="Escolha somente o ID de um objeto observado que corresponda ao pedido. "
                                      "Retorne null se não existir. Não invente objetos. Mapa: " + json.dumps(objects, ensure_ascii=False)),
                HumanMessage(content=state["user_input"])])
        except Exception as exc:
            return {
                "execution_result": tr(
                    lang,
                    f"Não foi possível consultar o modelo: {type(exc).__name__}. Nenhuma ação enviada.",
                    f"Could not query the language model: {type(exc).__name__}. No action sent.",
                )
            }
        obj = next((o for o in objects if o["id"] == selection.object_id), None)
        if obj is None:
            return {
                "execution_result": tr(
                    lang,
                    "Não encontrei uma observação correspondente no mapa.",
                    "I did not find a matching observation on the map.",
                )
            }
        landmark_dialogues = getattr(self, 'landmark_dialogues', None)
        key = state.get('conversation_id')
        if landmark_dialogues is not None and key and hasattr(landmark_dialogues, 'record_displayed'):
            from backend.agent.context import scene_identity
            from backend.agent.landmark_reference import landmark_options
            landmark_dialogues.record_displayed(key, landmark_options([obj]), scene_identity(self.ros_node, snapshot))
        return {
            "execution_result": tr(
                lang,
                f"{obj['label']}: ({obj['x']:.2f}, {obj['y']:.2f}, {obj['z']:.2f}) m, "
                f"frame {obj['frame_id']}. Estado do rótulo: {obj['semantic_status']}; acessibilidade ainda desconhecida.",
                f"{obj['label']}: ({obj['x']:.2f}, {obj['y']:.2f}, {obj['z']:.2f}) m, "
                f"frame {obj['frame_id']}. Label status: {obj['semantic_status']}; accessibility still unknown.",
            )
        }

    def _retain_crossing_choice(self, state, *, clear=False, attempted_id=None):
        """A rejected/preflight crossing is still the user's task, not a new drive.

        Keep only current sensor references. The dialogue store invalidates them
        on pose/map/epoch changes and never carries motion permission forward.
        """
        dialogues=getattr(self,'door_dialogues',None)
        key=state.get('conversation_id')
        if dialogues is None or not key:return
        from backend.agent.context import scene_identity,current_door_observations
        from backend.agent.door_dialogue import same_scene,door_options
        snapshot=self.ros_node.mapping.snapshot(1)
        scene=scene_identity(self.ros_node,snapshot)
        if not clear and state.get('reference_scene') and not same_scene(state['reference_scene'],scene):return
        options=[] if clear else door_options(current_door_observations(self.ros_node.mapping,snapshot))
        if hasattr(dialogues, 'update_pending'):
            dialogues.update_pending(key, options=options, scene=scene, clear=clear, attempted_id=attempted_id)
        else:
            ticket,_=dialogues.begin(key,scene)
            dialogues.finish(key,ticket,options=options,scene=scene,clear=clear)

    def _record_door_inspection_notice(self, conversation_id, notice):
        if not conversation_id or not isinstance(notice, dict):
            return
        notices = getattr(self, '_door_inspection_notices', None)
        if notices is None:
            notices = {}
            self._door_inspection_notices = notices
        now = time.monotonic()
        for k in list(notices):
            if now - notices[k][0] > 120.:
                notices.pop(k, None)
        if conversation_id not in notices and len(notices) >= 64:
            notices.pop(next(iter(notices)))
        notices[conversation_id] = (now, dict(notice))

    def cancel_pending_door_inspection(self, reason='canceled', *, conversation_id=None, emit_notice=True):
        """Immediately cancel an active frontal door inspection / auto-crossing mission."""
        lock = getattr(self, '_door_inspection_lock', _FALLBACK_DOOR_INSPECT_LOCK)
        mission = None
        with lock:
            current = getattr(self, 'pending_door_inspection', None)
            if current is None:
                node = getattr(self, 'ros_node', None)
                if node is not None and getattr(node, 'door_inspection_mission', None) is not None:
                    node.door_inspection_mission = None
                return False
            if conversation_id is not None and current.get('conversation_id') != conversation_id:
                return False
            mission = current
            self.pending_door_inspection = None
            node = getattr(self, 'ros_node', None)
            if node is not None:
                node.door_inspection_mission = None
        nav = getattr(getattr(self, 'ros_node', None), 'navigation', None)
        owned_tokens = {tok for tok in (mission.get('token'), mission.get('crossing_token')) if tok is not None}
        if nav is not None and getattr(nav, 'active', False) and getattr(nav, 'token', None) in owned_tokens:
            try:
                nav.cancel(reason=f'Inspeção frontal de porta cancelada ({reason})')
            except TypeError:
                nav.cancel()
        if emit_notice and mission.get('conversation_id'):
            text_map = {
                'estop': 'A aproximação frontal para inspecionar a porta foi cancelada pela parada de segurança.',
                'epoch_changed': 'A aproximação frontal para inspecionar a porta foi cancelada por mudança de missão.',
                'map_changed': 'A aproximação frontal para inspecionar a porta foi cancelada porque o mapa ou a localização mudou.',
                'user_cancel': 'Inspeção frontal da porta cancelada a seu pedido. A cadeira permanece parada.',
            }
            notice = {
                'id': f"{mission['id']}:door_inspection_interrupted",
                'stage': 'door_inspection_interrupted',
                'text': text_map.get(reason, 'A aproximação frontal para inspecionar a porta foi interrompida antes da travessia.'),
                'navigation_token': mission.get('crossing_token') or mission.get('token'),
                'motion_epoch': mission.get('epoch'),
            }
            with lock:
                self._record_door_inspection_notice(mission['conversation_id'], notice)
        return True

    def _request_door_inspection_capture(self, target_id):
        """Request a fresh focused door capture without permanent dedup blacklisting."""
        mapping = self.ros_node.mapping
        direct = getattr(mapping, 'request_door_inspection', None)
        if callable(direct):
            return bool(direct(target_id))
        attempts = getattr(self, '_door_inspection_attempts', None)
        if attempts is None:
            attempts = {}
            self._door_inspection_attempts = attempts
        attempt = attempts.get(target_id, 0) + 1
        attempts[target_id] = attempt
        packet = getattr(mapping, 'packet', None)
        if (isinstance(packet, tuple) and len(packet) >= 5
                and isinstance(packet[4], (int, float)) and not isinstance(packet[4], bool)
                and math.isfinite(packet[4])):
            key = f'selected-jamb-needs-current-aperture:{target_id}:{float(packet[4]):.3f}:{attempt}'
        elif attempt > 1:
            key = f'selected-jamb-needs-current-aperture:{target_id}:{time.monotonic():.3f}:{attempt}'
        else:
            key = 'selected-jamb-needs-current-aperture:' + target_id
        return bool(mapping.request_event('requested_door', key, target_id=target_id))

    def _dispatch_frontal_door_standoff(self, state, target_id, current, snapshot, door_geom, view_geom, *, auto_cross=True):
        """Dispatch Nav2 to a safe same-side frontal standoff pose (1.35-1.65 m before doorway)."""
        import copy
        from contextlib import nullcontext
        from pathlib import Path
        from backend.agent.context import scene_identity
        from backend.agent.door_crossing import (
            compute_frontal_inspection_pose, compute_corridor_advance_pose,
        )
        from backend.agent.door_dialogue import same_scene, side_label_pt
        from backend.agent.locale import tr
        from nara_navigation import footprint_is_free

        node = self.ros_node
        nav = node.navigation
        epoch = state['motion_epoch']
        def _log_standoff(msg):
            logger = getattr(node, 'get_logger', None)
            if callable(logger):
                try:
                    logger().info(f'[door_standoff] {msg}')
                except Exception:
                    pass
        if node.stop_requested or node.motion_epoch != epoch or nav.active or self.exploration.active:
            _log_standoff(f'skip target={target_id} stop={node.stop_requested} active={nav.active}')
            return None
        if door_geom is None or view_geom is None:
            _log_standoff(f'skip target={target_id} missing door_geom/view_geom')
            return None
        if door_geom.get('frame_id') != getattr(nav, 'frame', None):
            _log_standoff(f'skip target={target_id} frame mismatch {door_geom.get("frame_id")} != {getattr(nav, "frame", None)}')
            return None
        persistence = snapshot.get('persistence', {})
        if persistence.get('localization') == 'awaiting_slam_relocalization':
            _log_standoff(f'skip target={target_id} awaiting_slam_relocalization')
            return None
        current_pose = snapshot.get('semantic_memory', {}).get('last_visit_pose')
        if not current_pose:
            _log_standoff(f'skip target={target_id} missing current_pose')
            return None
        if state.get('reference_scene') and not same_scene(state['reference_scene'], scene_identity(node, snapshot)):
            _log_standoff(f'skip target={target_id} scene changed')
            return None
        if not callable(getattr(nav, 'path_cost', None)):
            _log_standoff(f'skip target={target_id} nav.path_cost unavailable')
            return None
        nav_lock = getattr(nav, 'lock', nullcontext())
        node_lock = getattr(node, 'lock', nullcontext())
        with nav_lock:
            if getattr(nav, 'grid', None) is None or getattr(nav, 'meta', None) is None:
                _log_standoff(f'skip target={target_id} nav.grid missing')
                return None
            grid = nav.grid.copy()
            meta = dict(nav.meta)
            costmap = nav.costmap_snapshot() if callable(getattr(nav, 'costmap_snapshot', None)) else None
            local_frame = getattr(nav, 'local_costmap_frame', None)
            local_costmap = (
                nav.local_costmap_snapshot()
                if callable(getattr(nav, 'local_costmap_snapshot', None)) and local_frame == getattr(nav, 'frame', None)
                else None
            )
        lidar_pts = None
        with node_lock:
            scan_times = getattr(node, 'scan_times', None)
            obs_pts = getattr(node, 'obstacle_points', None)
            if isinstance(scan_times, dict) and isinstance(obs_pts, dict):
                front_t = scan_times.get('front', 0.)
                front_pts = obs_pts.get('front')
                if front_t and 0 <= time.monotonic() - front_t <= .5 and front_pts is not None and len(front_pts) > 0:
                    rx, ry, ryaw = current_pose
                    c, s = math.cos(ryaw), math.sin(ryaw)
                    raw_pts = np.asarray(front_pts, dtype=float)
                    if raw_pts.ndim == 2 and raw_pts.shape[1] >= 2:
                        lidar_pts = np.column_stack((
                            rx + c * raw_pts[:, 0] - s * raw_pts[:, 1],
                            ry + s * raw_pts[:, 0] + c * raw_pts[:, 1],
                        ))
        standoff_diag = {}
        candidates = compute_frontal_inspection_pose(
            door_geom, current_pose, grid, meta,
            costmap=costmap, local_costmap=local_costmap,
            lidar_points_map=lidar_pts, return_candidates=True,
            diagnostics=standoff_diag,
        )
        side = view_geom['side']
        chosen = None
        chosen_stage = 'approaching_standoff'
        plan_deadline = min(time.monotonic() + 3.0, state.get('deadline', float('inf')))

        if candidates:
            chosen = _pick_safe_standoff_goal(
                nav,
                candidates,
                door_geom=door_geom,
                side=side,
                expected_epoch=epoch,
                node=node,
                start_pose=current_pose,
                deadline=plan_deadline,
                default_timeout=1.0,
            )
        if chosen is None and (
            standoff_diag.get('unknown_poses', 0) > 0
            or standoff_diag.get('outside_map_poses', 0) > 0
            or not candidates
        ):
            advance_pool = compute_corridor_advance_pose(
                door_geom, current_pose, grid, meta,
                costmap=costmap, lidar_points_map=lidar_pts,
                return_candidates=True,
            )
            if advance_pool:
                chosen = _pick_safe_standoff_goal(
                    nav,
                    advance_pool,
                    door_geom=door_geom,
                    side=side,
                    expected_epoch=epoch,
                    node=node,
                    start_pose=current_pose,
                    deadline=plan_deadline,
                    default_timeout=1.0,
                )
                if chosen is not None:
                    chosen_stage = 'advancing_toward_standoff'
        if chosen is None:
            _log_standoff(f'no plannable pose target={target_id} diag={standoff_diag} direct={len(candidates)}')
            return None
        _log_standoff(f'dispatch target={target_id} stage={chosen_stage} pose={tuple(round(v, 3) for v in chosen)} diag={standoff_diag}')
        generation = getattr(node.mapping, 'generation', None)
        map_id = persistence.get('map_id')
        latest_snapshot = node.mapping.snapshot(1)
        latest_scene = scene_identity(node, latest_snapshot)
        bt_config = Path(__file__).resolve().parents[2] / 'nara-sim/src/smartwheelchair/config'
        inspect_bt = bt_config / 'door_frontal_inspect.xml'
        crossing_bt = bt_config / 'door_crossing.xml'
        bt_kwargs = {}
        if chosen_stage == 'approaching_standoff':
            if inspect_bt.is_file():
                bt_kwargs['behavior_tree'] = str(inspect_bt)
            elif crossing_bt.is_file():
                bt_kwargs['behavior_tree'] = str(crossing_bt)
        with node_lock, nav_lock:
            if (node.stop_requested or node.motion_epoch != epoch or nav.active or self.exploration.active
                    or getattr(node.mapping, 'generation', None) != generation
                    or latest_snapshot.get('persistence', {}).get('map_id') != map_id
                    or latest_snapshot.get('persistence', {}).get('localization') == 'awaiting_slam_relocalization'):
                return None
            if state.get('reference_scene') and not same_scene(state['reference_scene'], latest_scene):
                return None
            if (getattr(nav, 'grid', None) is None or getattr(nav, 'meta', None) is None
                    or not footprint_is_free(nav.grid, nav.meta['origin'], nav.meta['resolution'], *chosen)):
                return None
            accepted, _ = nav.send_nav2_goal(*chosen, expected_epoch=epoch, **bt_kwargs)
            token = getattr(nav, 'token', None)
        if not accepted:
            return None
        mission_id = uuid4().hex
        conversation_id = state.get('conversation_id')
        lang = state.get('resolved_language') or 'pt-BR'
        mission = {
            'id': mission_id,
            'door_id': target_id,
            'original_door_id': target_id,
            'conversation_id': conversation_id,
            'token': token,
            'epoch': epoch,
            'generation': generation,
            'map_id': map_id,
            'frame_id': nav.frame,
            'scene': copy.deepcopy(latest_scene),
            'door_geom': copy.deepcopy(door_geom),
            'initial_side': side,
            'initial_portal_yaw': float(door_geom['yaw']),
            'side_label': side_label_pt((current or {}).get('side')),
            'standoff_pose': tuple(chosen),
            'stage': chosen_stage,
            'advance_hops': 1 if chosen_stage == 'advancing_toward_standoff' else 0,
            'started_at': time.monotonic(),
            'inspection_requested': False,
            'inspection_requested_at': None,
            'auto_cross': bool(auto_cross),
            'lang': lang,
            'crossing_token': None,
            'crossing_portal': None,
            'crossing_exit_goal': None,
            'crossing_previous_events': set(),
        }
        lock = getattr(self, '_door_inspection_lock', _FALLBACK_DOOR_INSPECT_LOCK)
        with lock:
            self.pending_door_inspection = mission
            notices = getattr(self, '_door_inspection_notices', None)
            if isinstance(notices, dict) and conversation_id:
                notices.pop(conversation_id, None)
        node.door_inspection_mission = {
            'status': 'running',
            'stage': chosen_stage,
            'door_id': target_id,
            'side': (current or {}).get('side'),
            'auto_cross': bool(auto_cross),
        }
        dialogues = getattr(self, 'door_dialogues', None)
        if dialogues is not None and conversation_id and hasattr(dialogues, 'record_target'):
            dialogues.record_target(conversation_id, target_id, latest_scene, rejected=False)
        self._retain_crossing_choice(state, clear=True)
        if not auto_cross:
            return tr(
                lang,
                'Enviei ao Nav2 uma aproximação segura para posicionar a cadeira de frente para a porta, mantendo distância antes do vão.',
                'Sent a safe approach goal to Nav2 to position the wheelchair in front of the doorway, stopping before the threshold.',
            )
        return tr(
            lang,
            'Vou me aproximar de frente para a porta para confirmar com a câmera e o LiDAR se a passagem está livre antes de atravessar.',
            'I will move to a frontal spot before the doorway to verify with my camera and LiDAR whether the passage is clear before crossing.',
        )

    def node_approach_door(self, state):
        """Navigate safely to a same-side frontal standoff (1.35-1.65 m) BEFORE doorway WITHOUT crossing."""
        self._stop_continuous_cruise_if_active()
        from backend.agent.context import (
            _has_overlapping_closed_or_glass_cue,
            current_door_geometry,
            current_door_observations,
            scene_identity,
            visible_closed_doors,
            visible_portals,
            wait_for_door_view,
        )
        from backend.agent.door_crossing import door_viewing_geometry
        from backend.agent.door_dialogue import same_scene
        from backend.agent.locale import tr

        node = self.ros_node
        nav = node.navigation
        target_id = state['action_plan'].target_id
        lang = state.get('resolved_language') or 'pt-BR'

        if node.stop_requested:
            self.cancel_pending_door_inspection('estop')
            return {
                'execution_result': tr(
                    lang,
                    'A parada está ativa. Use Liberar controle antes de solicitar a aproximação à porta.',
                    'Emergency stop is latched. Use Release Control before requesting a door approach.',
                )
            }
        if nav.active or self.exploration.active:
            return {
                'execution_result': tr(
                    lang,
                    'Há uma missão ativa. Pare ou conclua essa missão antes de se aproximar da porta.',
                    'Another mission is active. Stop or finish it before approaching the door.',
                )
            }

        snapshot = node.mapping.snapshot(1)
        scene_now = scene_identity(node, snapshot)
        if state.get('reference_scene') and not same_scene(state['reference_scene'], scene_now):
            return {
                'execution_result': tr(
                    lang,
                    'A posição mudou enquanto eu interpretava o pedido. Indique novamente a porta observada.',
                    'Wheelchair position changed while interpreting your request. Please indicate the observed door again.',
                )
            }
        if snapshot.get('persistence', {}).get('localization') == 'awaiting_slam_relocalization':
            return {
                'execution_result': tr(
                    lang,
                    'A porta ainda não está alinhada ao mapa de navegação. Aguarde a relocalização SLAM.',
                    'The doorway is not yet aligned with the navigation map. Please wait for SLAM relocalization.',
                )
            }

        has_preview = hasattr(node.mapping, 'detection_preview')
        obs_list = (
            current_door_observations(node.mapping, snapshot)
            if has_preview
            else (visible_portals(snapshot) + visible_closed_doors(snapshot))
        )
        current_obs = next(
            (d for d in obs_list if d.get('id') == target_id or d.get('observed_portal_id') == target_id),
            None,
        )
        door_geom = current_door_geometry(node.mapping, snapshot, target_id)
        if door_geom is None:
            portal_fallback = next(
                (
                    p for p in snapshot.get('semantic_memory', {}).get('portals', [])
                    if p.get('id') == target_id and p.get('frame_id') == snapshot.get('frame_id')
                ),
                None,
            )
            if portal_fallback is not None and all(
                isinstance(portal_fallback.get(k), (int, float)) and math.isfinite(portal_fallback[k])
                for k in ('x', 'y', 'yaw')
            ):
                door_geom = {
                    'id': target_id,
                    'portal_id': portal_fallback['id'],
                    'x': float(portal_fallback['x']),
                    'y': float(portal_fallback['y']),
                    'yaw': float(portal_fallback['yaw']),
                    'frame_id': portal_fallback.get('frame_id') or snapshot.get('frame_id'),
                    'width_m': portal_fallback.get('width_m'),
                    'frame_span_m': portal_fallback.get('frame_span_m'),
                    'frame_outline_3d': portal_fallback.get('frame_outline_3d'),
                    'portal_geometry_verified': portal_fallback.get('tracking_status') == 'confirmed',
                }
        if door_geom is None and has_preview and state.get('reference_scene'):
            refreshed = wait_for_door_view(
                node,
                state['reference_scene'],
                lambda doors: next((d for d in doors if d.get('id') == target_id or d.get('observed_portal_id') == target_id), None),
                epoch=state['motion_epoch'],
                until=min(time.monotonic() + 2., state.get('deadline', float('inf'))),
            )
            if refreshed is not None:
                snapshot, current_obs = refreshed
                scene_now = scene_identity(node, snapshot)
                door_geom = current_door_geometry(node.mapping, snapshot, target_id)

        if door_geom is None:
            return {
                'execution_result': tr(
                    lang,
                    'Identifiquei a porta, mas ainda não tenho geometria 3D medida dos batentes para calcular uma posição frontal segura. Nenhum movimento foi enviado.',
                    'I detected the door, but I do not yet have measured 3D jamb geometry to compute a safe frontal position. No motion was sent.',
                )
            }

        pose_now = snapshot.get('semantic_memory', {}).get('last_visit_pose')
        view_geom = door_viewing_geometry(door_geom, pose_now)
        if view_geom is None:
            return {
                'execution_result': tr(
                    lang,
                    'A localização atual da cadeira não permite validar o lado seguro da porta. Nenhum movimento foi enviado.',
                    'Current wheelchair localization cannot validate the safe side of the doorway. No motion was sent.',
                )
            }

        dialogues = getattr(self, 'door_dialogues', None)
        conv_id = state.get('conversation_id')
        if dialogues is not None and conv_id and hasattr(dialogues, 'record_target'):
            dialogues.record_target(conv_id, target_id, scene_now, rejected=False)

        # If already settled inside the safe frontal standoff envelope on this side, do not move unnecessarily.
        if (
            1.15 <= view_geom['normal_standoff_m'] <= 1.85
            and abs(view_geom['lateral_m']) <= 0.28
            and view_geom['incidence_deg'] <= 15.0
            and view_geom['heading_err_deg'] <= 15.0
        ):
            inspect_id = door_geom.get('portal_id') or target_id
            self._request_door_inspection_capture(inspect_id)
            has_closed_cue, closed_rec = _has_overlapping_closed_or_glass_cue(door_geom, snapshot)
            is_closed = bool(
                has_closed_cue
                or (current_obs and (
                    current_obs.get('state') in {'closed_hypothesis', 'unknown_hypothesis'}
                    or current_obs.get('blocking_surface_measured')
                ))
            )
            offered_manual = False
            if is_closed and conv_id:
                from backend.agent.manual_door import ManualDoorDialogues
                if not hasattr(self, 'manual_door_dialogues'):
                    self.manual_door_dialogues = ManualDoorDialogues()
                offer_id = (closed_rec.get('id') if isinstance(closed_rec, dict) and closed_rec.get('id') else target_id)
                offer_kind = (closed_rec or current_obs or {}).get('kind') or 'unknown'
                self.manual_door_dialogues.offer(
                    conv_id, offer_id, offer_kind, scene_now, nav.snapshot(),
                    observed_portal_id=door_geom.get('portal_id'),
                )
                offered_manual = True
            self._retain_crossing_choice(state, clear=True)
            if offered_manual:
                return {
                    'execution_result': tr(
                        lang,
                        'Já estou posicionada em segurança de frente para a porta fechada, antes do vão. '
                        'Se quiser abrir, use Autorizar porta, solicite auxílio ou peça a verificação da aproximação ao puxador.',
                        'I am already safely positioned in front of the closed door, before the threshold. '
                        'If you want to open it, use Authorize Door, request help, or ask me to check a handle approach.',
                    )
                }
            return {
                'execution_result': tr(
                    lang,
                    'Já estou posicionada em segurança de frente para a porta, antes do vão.',
                    'I am already safely positioned in front of the doorway, before the threshold.',
                )
            }

        dispatch_id = door_geom.get('portal_id') or target_id
        standoff_reply = self._dispatch_frontal_door_standoff(
            state,
            dispatch_id,
            current_obs or {'id': target_id, 'side': None},
            snapshot,
            door_geom,
            view_geom,
            auto_cross=False,
        )
        if standoff_reply is not None:
            return {'execution_result': standoff_reply}

        return {
            'execution_result': tr(
                lang,
                'Ainda não encontrei uma posição livre e segura no mapa para se posicionar de frente para essa porta. Nenhum movimento foi enviado.',
                'I could not yet confirm a free and safe spot on the map to position myself in front of that door. No motion was sent.',
            )
        }

    def node_cross_door(self, state):
        """Observed portal ID -> approach and crossing poses; Nav2 owns motion."""
        self._stop_continuous_cruise_if_active()
        from backend.agent.context import (visible_portals, visible_closed_doors,
                                           current_door_observations, current_door_geometry,
                                           current_portal_jambs_match,
                                           current_selected_portal_aperture,
                                           wait_for_door_view)
        from backend.agent.door_crossing import needs_frontal_inspection
        from backend.doors import bound_device_runtime
        from nara_navigation import footprint_is_free, LOCALIZATION_STALE, LOCALIZATION_MISSING, LIDAR_STALE
        from nara_safety import FOOTPRINT
        node=self.ros_node;nav=node.navigation
        target_id = state['action_plan'].target_id
        self._retain_crossing_choice(state, attempted_id=target_id)
        if node.stop_requested:
            self.cancel_pending_door_inspection('estop')
        if nav.active or self.exploration.active:
            return {'execution_result':'Há uma missão ativa. Pare ou conclua essa missão antes de atravessar a porta.'}
        snapshot=node.mapping.snapshot(1)
        device_runtime = bound_device_runtime(node)
        mechanism = None
        aperture_intervals = None

        def request_selected_door_view():
            return self._request_door_inspection_capture(target_id)

        def opening_confirmed(view, updated=None, observed=None):
            nonlocal aperture_intervals
            aperture_intervals = None
            if view is not None and view.get('blocking_surface_measured'):
                return False
            if mechanism is not None:
                geometry_verified = (view.get('portal_geometry_verified')
                    and view.get('state') in {'opening_uncertain', 'open_measured'}) if view is not None else (
                    observed is not None and current_portal_jambs_match(node.mapping, updated, observed))
                return geometry_verified and device_runtime.mechanism_remains_open(mechanism)
            kind = view.get('state') if view is not None else None
            if kind == 'open_measured':
                aperture_intervals = view.get('aperture_intervals_m')
                return True
            if observed is None or kind not in {None, 'opening_uncertain'}:
                return False
            if device_runtime is not None and device_runtime.portal_has_binding(
                    target_id, updated.get('persistence', {}).get('map_id'),
                    getattr(node.mapping, 'generation', None), updated.get('frame_id')):
                return False
            aperture_intervals = current_selected_portal_aperture(node.mapping, updated, observed)
            return aperture_intervals is not None

        current=None
        has_preview=hasattr(node.mapping,'detection_preview')
        if has_preview:
            current=next((d for d in current_door_observations(node.mapping,snapshot)
                          if d['id']==target_id),None)
        else:
            current=next((d for d in visible_closed_doors(snapshot) if d['id']==target_id),None)
        bound = (device_runtime is not None and device_runtime.portal_has_binding(
            target_id, snapshot.get('persistence', {}).get('map_id'),
            getattr(node.mapping, 'generation', None), snapshot.get('frame_id')))
        standoff_attempted = False
        # Far (>2.5 m) or oblique (>35 deg) uncertain doorways cannot be resolved
        # while frozen down the corridor. Immediately dispatch a safe pre-threshold
        # frontal standoff approach instead of waiting stationary.
        from backend.agent.context import _has_overlapping_closed_or_glass_cue
        portal_hint = next((p for p in visible_portals(snapshot) if p['id'] == target_id), None)
        if portal_hint is None:
            portal_hint = next(
                (p for p in snapshot.get('semantic_memory', {}).get('portals', [])
                 if p.get('id') == target_id and p.get('frame_id') == snapshot.get('frame_id')),
                None,
            )
        opening_ev = (snapshot.get('door_opening_evidence') or {}).get(target_id)
        ev_blocked = bool(
            isinstance(opening_ev, dict)
            and (
                opening_ev.get('blocking_surface_measured')
                or opening_ev.get('closed_hypothesis')
                or opening_ev.get('glass_hypothesis')
                or opening_ev.get('status') == 'closed_or_glass'
            )
        )
        min_door_width = FOOTPRINT[3] - FOOTPRINT[2] + .2
        lang = state.get('resolved_language') or 'pt-BR'

        def _measured_narrow_width(*door_dicts):
            for d in door_dicts:
                if not isinstance(d, dict):
                    continue
                w = d.get('width_m')
                if isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and 0.0 < float(w) < min_door_width:
                    return float(w)
            return None

        def _reject_narrow_door(measured_w: float):
            from backend.agent.context import scene_identity
            dialogues = getattr(self, 'door_dialogues', None)
            if dialogues is not None and state.get('conversation_id') and hasattr(dialogues, 'record_target'):
                dialogues.record_target(
                    state['conversation_id'],
                    target_id,
                    scene_identity(node, snapshot),
                    rejected=True,
                )
            self._retain_crossing_choice(state, clear=True)
            return {'execution_result': _narrow_door_refusal(measured_w, min_door_width, lang=lang)}

        standoff_candidate = current
        if (standoff_candidate is None and has_preview and portal_hint is not None
                and not portal_hint.get('blocking_surface_measured') and not ev_blocked):
            has_closed_cue, _ = _has_overlapping_closed_or_glass_cue(portal_hint, snapshot)
            if not has_closed_cue:
                standoff_candidate = {
                    'id': target_id,
                    'state': 'opening_uncertain',
                    'portal_geometry_verified': portal_hint.get('tracking_status') == 'confirmed',
                    'side': None,
                }
        early_narrow_w = _measured_narrow_width(current, portal_hint)
        if early_narrow_w is not None and not node.stop_requested:
            return _reject_narrow_door(early_narrow_w)
        if (has_preview and standoff_candidate is not None and standoff_candidate.get('state') == 'opening_uncertain'
                and not standoff_candidate.get('blocking_surface_measured') and not bound and not node.stop_requested):
            door_geom = current_door_geometry(node.mapping, snapshot, target_id) or portal_hint
            pose_now = snapshot.get('semantic_memory', {}).get('last_visit_pose')
            should_approach, view_geom = needs_frontal_inspection(
                door_geom, pose_now, portal_geometry_verified=bool(standoff_candidate.get('portal_geometry_verified')),
            )
            if should_approach:
                standoff_attempted = True
                standoff_reply = self._dispatch_frontal_door_standoff(
                    state, target_id, standoff_candidate, snapshot, door_geom, view_geom,
                )
                if standoff_reply is not None:
                    return {'execution_result': standoff_reply}
        if has_preview and state.get('reference_scene') and (
                current is None or current.get('state') == 'opening_uncertain'):
            if not bound:
                def classified_door(doors):
                    return next((door for door in doors if door['id'] == target_id
                                 and door.get('state') in {'open_measured', 'closed_hypothesis', 'unknown_hypothesis'}), None)

                refreshed = wait_for_door_view(
                    node, state['reference_scene'], classified_door, epoch=state['motion_epoch'],
                    until=min(time.monotonic() + 3., state.get('deadline', float('inf'))))
                if refreshed is not None:
                    snapshot, current = refreshed
        def _resolve_closed_kind(rec: dict | None, fallback: dict | None = None, *, glass_hint: bool = False) -> str:
            if isinstance(rec, dict) and rec.get('kind'):
                return str(rec['kind'])
            if (
                glass_hint
                or (isinstance(rec, dict) and (rec.get('glass_barrier_detected') or rec.get('glass_hypothesis')))
                or (isinstance(fallback, dict) and (fallback.get('glass_barrier_detected') or fallback.get('glass_hypothesis')))
            ):
                return 'glass_sliding'
            if isinstance(fallback, dict) and fallback.get('kind'):
                return str(fallback['kind'])
            return 'unknown'

        closed = None
        if (
            isinstance(current, dict)
            and current.get('id') == target_id
            and current.get('state') in {'closed_hypothesis', 'unknown_hypothesis'}
        ):
            closed = {
                **current,
                'id': target_id,
                'kind': _resolve_closed_kind(current),
            }
        if (closed is None and not bound and (
                (current is not None and current.get('id') == target_id and current.get('blocking_surface_measured'))
                or ev_blocked
                or (portal_hint is not None and portal_hint.get('id') == target_id and portal_hint.get('blocking_surface_measured')))):
            ref_door = portal_hint or current_door_geometry(node.mapping, snapshot, target_id) or current
            _, closed_rec = _has_overlapping_closed_or_glass_cue(ref_door, snapshot) if ref_door else (False, None)
            closed_rec_matches_target = bool(
                isinstance(closed_rec, dict)
                and closed_rec.get('id')
                and closed_rec.get('observed_portal_id') in {None, '', target_id}
            )
            is_glass_ev = bool(isinstance(opening_ev, dict) and (opening_ev.get('glass_hypothesis') or opening_ev.get('glass_barrier_detected')))
            if closed_rec_matches_target:
                closed = {
                    **closed_rec,
                    'kind': _resolve_closed_kind(closed_rec, current, glass_hint=is_glass_ev),
                    'observed_portal_id': closed_rec.get('observed_portal_id') or target_id,
                }
            else:
                base_closed = dict(current or portal_hint or {'id': target_id})
                closed = {
                    **base_closed,
                    'id': base_closed.get('id') or target_id,
                    'state': 'closed_hypothesis',
                    'kind': _resolve_closed_kind(base_closed, None, glass_hint=is_glass_ev),
                    'observed_portal_id': target_id,
                }
        if node.stop_requested and not closed:
            if current and current.get('state') == 'opening_uncertain' and request_selected_door_view():
                return {'execution_result':'A parada está ativa. Solicitei uma análise focada no batente com a cadeira parada.'}
            return {'execution_result':'A parada está ativa. Use Liberar controle e repita o pedido quando quiser iniciar a travessia.'}
        portal=next((p for p in visible_portals(snapshot) if p['id']==target_id),None)
        if portal is None and str(target_id or '').startswith('jamb-'):
            door_geom = current_door_geometry(node.mapping, snapshot, target_id)
            if isinstance(door_geom, dict) and all(
                isinstance(door_geom.get(k), (int, float)) and not isinstance(door_geom.get(k), bool) and math.isfinite(door_geom[k])
                for k in ('x', 'y', 'yaw')
            ):
                vis_portals = visible_portals(snapshot)
                def _match_jamb_portals(pool):
                    return [
                        p for p in pool
                        if p.get('frame_id') == door_geom.get('frame_id')
                        and all(isinstance(p.get(k), (int, float)) and not isinstance(p.get(k), bool) and math.isfinite(p[k]) for k in ('x', 'y', 'yaw'))
                        and math.hypot(p['x'] - door_geom['x'], p['y'] - door_geom['y']) <= 0.65
                        and abs(math.cos(p['yaw'] - door_geom['yaw'])) >= 0.7
                    ]
                geo_matches = _match_jamb_portals(vis_portals)
                if not geo_matches:
                    mem_confirmed = [
                        p for p in snapshot.get('semantic_memory', {}).get('portals', [])
                        if isinstance(p, dict) and p.get('tracking_status') == 'confirmed'
                    ]
                    geo_matches = _match_jamb_portals(mem_confirmed)
                if geo_matches:
                    map_id_now = snapshot.get('persistence', {}).get('map_id')
                    gen_now = getattr(node.mapping, 'generation', None)
                    frame_now = snapshot.get('frame_id')
                    geo_matches.sort(
                        key=lambda p: (
                            0 if (device_runtime is not None and device_runtime.portal_has_binding(
                                p['id'], map_id_now, gen_now, frame_now
                            )) else 1,
                            math.hypot(p['x'] - door_geom['x'], p['y'] - door_geom['y']),
                        )
                    )
                    portal = geo_matches[0]
                    target_id = portal['id']
                    if isinstance(current, dict):
                        current = {**current, 'id': target_id, 'portal_geometry_verified': True}
                    bound = bool(
                        device_runtime is not None and device_runtime.portal_has_binding(
                            target_id, map_id_now, gen_now, frame_now
                        )
                    )
                elif (
                    isinstance(current, dict)
                    and current.get('state') == 'open_measured'
                    and not current.get('blocking_surface_measured')
                    and door_geom.get('frame_id') == nav.frame
                    and isinstance(door_geom.get('width_m'), (int, float))
                    and not isinstance(door_geom.get('width_m'), bool)
                    and math.isfinite(door_geom['width_m'])
                ):
                    portal = dict(door_geom)
        if has_preview and not closed:
            if (device_runtime is not None and current is not None
                    and (current.get('portal_geometry_verified') or (portal is not None and bound))
                    and current.get('state') in {'opening_uncertain','open_measured'}):
                evidence = device_runtime.portal_mechanism_evidence(target_id)
                if evidence and evidence['state'] == 'mechanism_not_open':
                    self._retain_crossing_choice(state,clear=True)
                    return {'execution_result': 'O mecanismo desta porta ainda não confirmou a abertura. Use Autorizar porta para liberar a abertura ou acompanhar o estado.'}
                if evidence and evidence['state'] == 'mechanism_open':
                    mechanism = evidence
                elif (current.get('aperture_intervals_m') is not None
                        and device_runtime.portal_has_binding(target_id,
                            snapshot.get('persistence', {}).get('map_id'), node.mapping.generation,
                            snapshot.get('frame_id'))):
                    return {'execution_result':'Aguardo a confirmação atual do mecanismo desta porta. Consulte o painel Autorizar porta.'}
            narrow_preview_w = _measured_narrow_width(portal, current, portal_hint)
            if narrow_preview_w is not None:
                return _reject_narrow_door(narrow_preview_w)
            # Unknown or newly introduced states must never implicitly grant
            # permission to start the approach. Only an explicit measured
            # opening or a known closed-door assistance path may continue.
            if not opening_confirmed(current, snapshot, portal) and (
                    current is None or current.get('state') not in {'closed_hypothesis','unknown_hypothesis'}):
                if (not standoff_attempted and current is not None
                        and current.get('state') == 'opening_uncertain'
                        and not current.get('blocking_surface_measured')
                        and not bound and not node.stop_requested):
                    door_geom = current_door_geometry(node.mapping, snapshot, target_id)
                    pose_now = snapshot.get('semantic_memory', {}).get('last_visit_pose')
                    should_approach, view_geom = needs_frontal_inspection(
                        door_geom, pose_now, portal_geometry_verified=bool(current.get('portal_geometry_verified')),
                    )
                    if should_approach:
                        standoff_reply = self._dispatch_frontal_door_standoff(
                            state, target_id, current, snapshot, door_geom, view_geom,
                        )
                        if standoff_reply is not None:
                            return {'execution_result': standoff_reply}
                queued=request_selected_door_view()
                detail=('Solicitei uma análise focada nesse batente para distinguir passagem, folha e possível vidro.' if queued else
                        'Não consegui enfileirar uma nova observação agora; preciso de uma imagem atual desse batente ou concluir a análise pendente.')
                return {'execution_result':'Vejo o batente selecionado, mas ainda não confirmei uma abertura livre. '+detail+' Nenhum movimento foi enviado.'}
        if closed:
            if state.get('reference_scene'):
                from backend.agent.context import scene_identity
                from backend.agent.door_dialogue import same_scene
                if not same_scene(state['reference_scene'],scene_identity(node,snapshot)):
                    return {'execution_result':'A posição mudou enquanto eu interpretava o pedido. Indique novamente a porta observada.'}
            from backend.agent.context import scene_identity
            from backend.agent.manual_door import offer
            dialogues = getattr(self, 'door_dialogues', None)
            if dialogues is not None and state.get('conversation_id') and hasattr(dialogues, 'record_target'):
                dialogues.record_target(
                    state['conversation_id'],
                    target_id,
                    scene_identity(node, snapshot),
                    rejected=True,
                )
            self._retain_crossing_choice(state,clear=True)
            return {'execution_result':offer(self,state,closed,snapshot)}
        if node.stop_requested:
            return {'execution_result':'A parada está ativa. Use Liberar controle e repita o pedido quando quiser iniciar a travessia.'}
        if not has_preview:
            return {'execution_result':'Não tenho uma observação atual que confirme a abertura da porta. Nenhuma meta foi enviada.'}
        if state.get('reference_scene'):
            from backend.agent.context import scene_identity
            from backend.agent.door_dialogue import same_scene
            if not same_scene(state['reference_scene'],scene_identity(node,snapshot)):
                return {'execution_result':'A posição mudou enquanto eu interpretava o pedido. Indique novamente a porta a partir da visão atual; nenhum movimento foi enviado.'}
        if portal is None:
            node.mapping.request_event('requested_door','missing-visible-portal')
            return {'execution_result':'Não tenho uma porta recentemente confirmada nessa direção. Solicitei uma observação da câmera; nenhum movimento foi enviado.'}
        if portal['frame_id']!=nav.frame or snapshot.get('persistence',{}).get('localization')=='awaiting_slam_relocalization':
            return {'execution_result':'A porta ainda não está alinhada ao mapa de navegação. Aguarde a localização.'}
        if portal['width_m']<FOOTPRINT[3]-FOOTPRINT[2]+.2:
            return _reject_narrow_door(float(portal['width_m']))
        from backend.agent.door_crossing import (
            crossing_entry_distance, crossing_frame, choose_observed_approach, choose_observed_exit,
            recover_observed_exit,
        )
        from nara_place_geometry import compatible_portal_geometry
        side,point=crossing_frame(portal,snapshot['semantic_memory']['last_visit_pose'])
        initial_side=side
        initial_portal_yaw=portal['yaw']
        approach_clearance = {}
        with nav.lock:
            if nav.grid is None or nav.meta is None:return {'execution_result':'Aguarde o mapa SLAM antes de atravessar.'}
            approach=choose_observed_approach(portal,snapshot['semantic_memory']['last_visit_pose'],
                                              nav.grid,nav.meta,diagnostics=approach_clearance)
            map_version=getattr(nav,'version',None)
        if approach is None and isinstance(map_version,int):
            from backend.agent.context import scene_identity
            from backend.agent.door_dialogue import same_scene
            original_scene=scene_identity(node,snapshot)
            navigation_token = getattr(nav, 'token', None)
            opening_pending = False
            until=min(time.monotonic()+4.,state.get('deadline',float('inf')))
            while time.monotonic()<until:
                if node.stop_requested or node.motion_epoch!=state['motion_epoch']:
                    return {'execution_result':'Travessia cancelada pela parada enquanto aguardava o mapa.'}
                time.sleep(.1)
                if node.stop_requested or node.motion_epoch!=state['motion_epoch']:
                    return {'execution_result':'Travessia cancelada pela parada enquanto aguardava o mapa.'}
                if nav.active or self.exploration.active or getattr(nav, 'token', None) != navigation_token:
                    return {'execution_result':'Outra missão começou enquanto eu aguardava o mapa. Indique a porta novamente quando a cadeira estiver parada.'}
                current=node.mapping.snapshot(1)
                if not same_scene(original_scene,scene_identity(node,current)):
                    return {'execution_result':'A posição ou o mapa mudou enquanto eu aguardava. Indique a porta novamente.'}
                refreshed=next((p for p in visible_portals(current)
                                if p['id']==target_id),None)
                if refreshed is None or refreshed.get('frame_id')!=nav.frame:
                    return {'execution_result':'A porta deixou de ter uma observação recente enquanto eu aguardava o mapa. Preciso observá-la novamente.'}
                if (math.hypot(refreshed['x']-portal['x'],refreshed['y']-portal['y'])>.3 or
                    abs(math.cos(refreshed['yaw']-initial_portal_yaw))<.7 or
                    refreshed['width_m']<FOOTPRINT[3]-FOOTPRINT[2]+.2):
                    return {'execution_result':'A geometria da porta mudou enquanto eu aguardava o mapa. Preciso confirmar a observação novamente.'}
                if hasattr(node.mapping,'detection_preview'):
                    current_view=next((d for d in current_door_observations(node.mapping,current)
                                       if d['id']==refreshed['id']),None)
                    if not opening_confirmed(current_view):
                        if current_view and current_view.get('state') == 'closed_hypothesis':
                            return {'execution_result':'A observação indica que a porta pode estar fechada. Parei antes de enviar uma meta.'}
                        opening_pending = True
                        continue
                opening_pending = False
                portal=refreshed
                with nav.lock:
                    if nav.version==map_version or nav.grid is None or nav.meta is None:continue
                    map_version=nav.version
                    approach=choose_observed_approach(portal,current['semantic_memory']['last_visit_pose'],
                                                      nav.grid,nav.meta,diagnostics=approach_clearance)
                if approach is not None:break
            if approach is None and opening_pending:
                return {'execution_result':'A abertura da porta não voltou a ser confirmada dentro do prazo. Nenhuma meta foi enviada.'}
        if approach is None:
            if approach_clearance and hasattr(nav,'record_door_clearance'):
                nav.record_door_clearance('approach',target_id,{**approach_clearance,'grid_version':map_version},
                                          expected_epoch=state['motion_epoch'])
            if (approach_clearance.get('candidate_poses')
                    and approach_clearance['unknown_poses']==approach_clearance['candidate_poses']):
                return {'execution_result':'Há espaço ainda não observado em todas as posições de aproximação. Preciso de mais leituras do mapa para me aproximar da porta.'}
            return {'execution_result':'O mapa ainda não confirma uma pose livre para observar a porta de perto.'}
        previous={e.get('event_id') for e in snapshot['semantic_memory'].get('crossing_events',[])}
        identity=(snapshot.get('frame_id'),snapshot.get('persistence',{}).get('map_id'),getattr(node.mapping,'generation',None))

        def refresh_crossing_observation(reference, *, require_open=True):
            updated = node.mapping.snapshot(1)
            persistence = updated.get('persistence', {})
            current_identity = (updated.get('frame_id'), persistence.get('map_id'),
                                getattr(node.mapping, 'generation', None))
            memory = updated['semantic_memory']
            observed = next((p for p in memory.get('portals', []) if p['id'] == target_id), None)
            pose = memory.get('last_visit_pose')
            age = updated.get('sensor_age_s')
            if (current_identity != identity or persistence.get('localization') == 'awaiting_slam_relocalization'
                    or pose is None or age is None or age > 2 or observed is None or observed.get('frame_id') != nav.frame
                    or observed['width_m'] < FOOTPRINT[3]-FOOTPRINT[2]+.2
                    or not compatible_portal_geometry(observed, reference)):
                return None
            if require_open:
                view = next((d for d in current_door_observations(node.mapping, updated) if d['id'] == target_id), None)
                if not opening_confirmed(view, updated, observed):
                    return None
            new_side, new_point = crossing_frame(observed, pose)
            normal_sign = 1 if math.cos(observed['yaw']-initial_portal_yaw) > 0 else -1
            if new_side * normal_sign != initial_side:
                return None
            return observed, new_side, new_point, pose, memory.get('last_visit_stamp')

        from pathlib import Path
        bt_config=Path(__file__).resolve().parents[2]/'nara-sim/src/smartwheelchair/config'
        crossing_bt=str(bt_config/'door_crossing.xml')
        dedicated_precision=os.getenv('NARA_PRECONFIGURED_DOOR_CHECKER')=='1'
        precise_bt=str(bt_config/'door_crossing_precise.xml') if dedicated_precision else crossing_bt
        clearance = {}

        def find_exit(observed, side, pose):
            with nav.lock:
                grid, meta = nav.grid, nav.meta
                version = getattr(nav, 'version', None)
            if grid is None or meta is None:
                return None
            # The ROS grid callback replaces these arrays rather than editing
            # them. Keep receiving new data while checking the prior version.
            counts = {'grid_version': version}
            goal = choose_observed_exit(observed, side, grid, meta, robot_pose=pose, diagnostics=counts,
                                        aperture_intervals=aperture_intervals)
            with nav.lock:
                if nav.grid is not grid or getattr(nav, 'version', None) != version:
                    return None
                clearance.clear()
                clearance.update(counts)
                return goal

        try:
            aligned_lane=None
            for stage in ('aproximação','alinhamento','travessia'):
                goal=approach;options={'expected_epoch':state['motion_epoch'],'behavior_tree':crossing_bt}
                if stage!='aproximação':
                    clearance.clear()
                    # The RGB-D stream and its registered door observation
                    # update independently. Wait at the observation pose for
                    # both, within the same bounded sensing window.
                    fresh_deadline=min(time.monotonic()+4.,state.get('deadline',float('inf')))
                    confirmed = False
                    while True:
                        if node.stop_requested or node.motion_epoch!=state['motion_epoch']:
                            return {'execution_result':'Travessia cancelada pela parada enquanto aguardava os sensores.'}
                        current=node.mapping.snapshot(1)
                        persistence=current.get('persistence',{})
                        if (identity!=(current.get('frame_id'),persistence.get('map_id'),getattr(node.mapping,'generation',None))
                                or persistence.get('localization')=='awaiting_slam_relocalization'):
                            return {'execution_result':'O mapa mudou durante a aproximação. A travessia foi interrompida.'}
                        observed=next((p for p in current['semantic_memory'].get('portals',[]) if p['id']==target_id),None)
                        age=current.get('sensor_age_s')
                        if (observed is not None and observed.get('frame_id')==nav.frame and age is not None and age<=2
                                and current['semantic_memory'].get('last_visit_pose')):
                            current_view=next((d for d in current_door_observations(node.mapping,current)
                                               if d['id']==target_id),None)
                            if opening_confirmed(current_view, current, observed):
                                portal=observed
                                confirmed = True
                                break
                        if time.monotonic()>=fresh_deadline:
                            break
                        time.sleep(.1)
                    if not confirmed and (stage != 'alinhamento' or not _can_publish_direct_twist(node)):
                        return {'execution_result':'Aproximei, mas a abertura da porta não está confirmada na imagem atual. Preciso observá-la novamente antes de atravessar.'}
                    current_pose = current['semantic_memory'].get('last_visit_pose')
                    if current_pose is None:
                        return {'execution_result':'Aproximei, mas perdi a localização antes de atravessar.'}
                    if portal['width_m']<FOOTPRINT[3]-FOOTPRINT[2]+.2:
                        return {'execution_result':'A nova medição não confirma largura suficiente para atravessar com a cadeira.'}
                    side,point=crossing_frame(portal,current_pose)
                    alignment=math.cos(portal['yaw']-initial_portal_yaw)
                    if abs(alignment)<.7:
                        return {'execution_result':'A orientação estimada da porta mudou durante a aproximação. Preciso confirmar a geometria antes de continuar; nenhuma nova meta foi enviada.'}
                    # A planar doorway normal has two equivalent signs. Compare
                    # physical sides, not the arbitrary sign of its normal.
                    if side*(1 if alignment>0 else -1)!=initial_side:
                        return {'execution_result':'A posição estimada mudou para o outro lado da porta durante a aproximação. Preciso confirmar a localização antes de continuar; nenhuma nova meta foi enviada.'}
                    with nav.lock:
                        version = getattr(nav, 'version', None)
                    goal = find_exit(portal, side, current_pose) if confirmed else None
                    if goal is None and confirmed and isinstance(version, int):
                        wait_until = min(time.monotonic()+4., state.get('deadline', float('inf')))
                        while goal is None and time.monotonic() < wait_until:
                            time.sleep(.1)
                            if node.stop_requested or node.motion_epoch != state['motion_epoch']:
                                return {'execution_result':'Travessia cancelada pela parada enquanto aguardava o mapa.'}
                            if mechanism is not None and not device_runtime.mechanism_remains_open(mechanism):
                                return {'execution_result':'A confirmação do mecanismo expirou enquanto eu aguardava o mapa.'}
                            with nav.lock:
                                if nav.version == version or nav.grid is None or nav.meta is None:
                                    continue
                                version = nav.version
                            refreshed = refresh_crossing_observation(portal)
                            if refreshed is None:
                                if _can_publish_direct_twist(node) and stage == 'alinhamento':
                                    break
                                return {'execution_result':'A referência da porta mudou enquanto eu aguardava o mapa. Preciso observá-la novamente.'}
                            observed, new_side, new_point, pose, _ = refreshed
                            goal = find_exit(observed, new_side, pose)
                            if goal is not None:
                                portal, side, point, current_pose = observed, new_side, new_point, pose
                    lost_opening = False
                    if goal is None and stage == 'alinhamento' and _can_publish_direct_twist(node):
                        def interrupted():
                            return (node.stop_requested or node.motion_epoch != state['motion_epoch']
                                    or nav.active or self.exploration.active
                                    or getattr(node.mapping, 'generation', None) != identity[2]
                                    or (mechanism is not None and not device_runtime.mechanism_remains_open(mechanism)))

                        recovery = recover_observed_exit(
                            node, lambda *, require_open: refresh_crossing_observation(portal, require_open=require_open),
                            interrupted, find_exit,
                            epoch=state['motion_epoch'],
                            deadline=min(time.monotonic()+15., state.get('deadline', float('inf'))),
                        )
                        if interrupted():
                            return {'execution_result':'A observação foi interrompida antes de seguir pela porta.'}
                        if recovery is not None:
                            portal, side, point, current_pose, goal = recovery
                        else:
                            lost_opening = refresh_crossing_observation(portal) is None
                    if goal is None:
                        if clearance and hasattr(nav, 'record_door_clearance'):
                            nav.record_door_clearance('alignment' if stage == 'alinhamento' else 'crossing',
                                                      target_id, clearance, expected_epoch=state['motion_epoch'])
                        if lost_opening:
                            if clearance.get('occupied_lanes', 0):
                                return {'execution_result':'Aproximei da porta, mas o mapa ainda mostrava ocupação na faixa de passagem. Também perdi a confirmação visual da abertura durante a reobservação. Parei antes do vão.'}
                            return {'execution_result':'Aproximei, mas não consegui confirmar novamente a abertura desta porta. Parei antes do vão.'}
                        if not clearance:
                            return {'execution_result':'Observei a abertura, mas ainda preciso de uma grade atual para confirmar a faixa. Parei antes do vão.'}
                        reply = ('O mecanismo confirmou a abertura, mas o mapa ainda não mostra espaço livre para a cadeira inteira.'
                                 if mechanism is not None else
                                 'Aproximei para observar a porta, mas ainda falta espaço livre observado para passar a cadeira inteira.')
                        return {'execution_result':reply}
                    tangent=(-math.sin(portal['yaw']),math.cos(portal['yaw']))
                    offset=(goal[0]-portal['x'])*tangent[0]+(goal[1]-portal['y'])*tangent[1]
                    if stage=='alinhamento':
                        if abs(offset)<.01:continue
                        # Reach the same free corridor BEFORE entering the
                        # jambs. A remote exit alone lets the route cut corners.
                        x,y,yaw=point(side*crossing_entry_distance(portal, side, current_pose))
                        goal=(x+offset*tangent[0],y+offset*tangent[1],yaw)
                        aligned_lane=offset
                    elif aligned_lane is not None and abs(offset-aligned_lane)>.08:
                        return {'execution_result':'A faixa livre mudou durante o alinhamento. Preciso atualizar a observação antes de entrar no vão.'}
                    options['behavior_tree']=precise_bt
                    if not dedicated_precision and hasattr(nav,'ensure_door_precision'):
                        ready,reason=nav.ensure_door_precision(expected_epoch=state['motion_epoch'])
                        if not ready:return {'execution_result':reason}
                mechanism_lost = 'A confirmação do mecanismo expirou ou a porta deixou de estar aberta.'
                if mechanism is not None and not device_runtime.mechanism_remains_open(mechanism):
                    return {'execution_result':mechanism_lost}
                dispatch_token = getattr(nav, 'token', None)
                accepted,reason=nav.send_nav2_goal(*goal,**options)
                rejected_before_dispatch = (LOCALIZATION_STALE, LOCALIZATION_MISSING, LIDAR_STALE)
                if stage == 'travessia' and not accepted and reason in rejected_before_dispatch:
                    # These refusals occur before the Action is sent. Recheck the
                    # same lane with the restored pose instead of replaying a goal.
                    retry_until = min(time.monotonic() + 2., state.get('deadline', float('inf')))
                    observed_again = False
                    while not accepted and reason in rejected_before_dispatch and time.monotonic() < retry_until:
                        time.sleep(.1)
                        if (node.stop_requested or node.motion_epoch != state['motion_epoch']
                                or nav.active or getattr(nav, 'token', None) != dispatch_token
                                or self.exploration.active):
                            return {'execution_result':'Travessia interrompida enquanto eu aguardava os sensores.'}
                        if mechanism is not None and not device_runtime.mechanism_remains_open(mechanism):
                            return {'execution_result':mechanism_lost}
                        refreshed = refresh_crossing_observation(portal)
                        observed_again = refreshed is not None
                        if refreshed is None:
                            continue
                        observed, new_side, _, pose, _ = refreshed
                        candidate = find_exit(observed, new_side, pose)
                        tangent = (-math.sin(observed['yaw']), math.cos(observed['yaw']))
                        if candidate is None or abs(sum((a - b) * v for a, b, v in zip(candidate[:2], goal[:2], tangent))) > .08:
                            if candidate is None and clearance and hasattr(nav, 'record_door_clearance'):
                                nav.record_door_clearance('crossing', target_id, clearance,
                                                          expected_epoch=state['motion_epoch'])
                            return {'execution_result':'A faixa livre mudou enquanto eu aguardava os sensores. Parei antes do vão.'}
                        if time.monotonic() >= retry_until:
                            break
                        accepted, reason = nav.send_nav2_goal(*candidate, **options)
                    if not accepted and not observed_again:
                        return {'execution_result':reason+'. Também não consegui confirmar novamente a abertura da porta. Parei antes do vão.'}
                if not accepted:return {'execution_result':f'Não iniciei a etapa de {stage}: '+reason}
                deadline=min(time.monotonic()+60,state.get("deadline",float("inf")))
                while nav.active and time.monotonic()<deadline:
                    if node.stop_requested or node.motion_epoch!=state['motion_epoch']:
                        nav.cancel();return {'execution_result':'Travessia cancelada pela parada.'}
                    if mechanism is not None and not device_runtime.mechanism_remains_open(mechanism):
                        nav.cancel(reason=mechanism_lost)
                        return {'execution_result':mechanism_lost+' Solicitei o cancelamento ao Nav2.'}
                    time.sleep(.1)
                status=nav.snapshot()
                if status['status']!='succeeded':
                    if nav.active and time.monotonic()>=deadline:
                        reason=f'O prazo da etapa de {stage} terminou antes de o Nav2 confirmar a chegada.'
                        nav.cancel(reason=reason)
                        return {'execution_result':reason}
                    nav.cancel();return {'execution_result':'A navegação não concluiu a etapa da travessia: '+status.get('detail',status['status'])}
            events=node.mapping.snapshot(1)['semantic_memory'].get('crossing_events',[])
            crossed=any(e.get('portal_id')==portal['id'] and e.get('event_id') not in previous for e in events)
            self._retain_crossing_choice(state,clear=True)
            return {'execution_result':'Porta atravessada e transição de ambiente registrada.' if crossed else
                    'Cheguei à pose do outro lado, mas a percepção ainda não confirmou a transição de ambiente.'}
        finally:
            if not dedicated_precision and hasattr(nav,'restore_door_precision'):
                # Cancel results are asynchronous; never relax an active goal.
                until=time.monotonic()+3.
                while nav.active and time.monotonic()<until:time.sleep(.05)
                restored,reason=nav.restore_door_precision()
                if not restored:
                    notify_state_transition("NAVIGATOR",reason)


    def node_assist_door(self,state):
        from backend.agent.manual_door import execute
        return execute(self,state)

    def node_semantic_goal(self, state):
        """O LLM escolhe um ID observado; código resolve a pose e despacha ao Nav2."""
        self._stop_continuous_cruise_if_active()
        if self.ros_node.navigation.active or self.exploration.active:
            return {"execution_result":"Cancele ou conclua a missão atual antes de propor outro destino."}
        snapshot = self.ros_node.mapping.snapshot(1)
        mapping_status=snapshot.get('persistence',{})
        if mapping_status.get('localization')=='awaiting_slam_relocalization':
            return {'execution_result':'Lugares salvos estão disponíveis para consulta, mas aguardam relocalização SLAM antes de serem usados como destino.'}
        from nara_navigation import footprint_is_free
        from backend.agent.context import destination_landmarks
        notify_state_transition("SEMANTIC_MAPPER", "Consultando marcos e validando uma pose de aproximação")
        objects = destination_landmarks(snapshot)
        if not objects:
            return {"execution_result":"Ainda não há marcos com evidência suficiente para este destino. Posso reunir novas observações."}
        try:
            plan=state.get('action_plan')
            selection=MapSelection(object_id=plan.target_id) if plan and plan.target_id else self.llm.with_structured_output(MapSelection).invoke([
                SystemMessage(content="Selecione somente um ID existente que corresponda ao destino pedido. "
                    "Use null se não corresponder. Não deduza acessibilidade. Marcos: "+json.dumps(objects,ensure_ascii=False)),
                HumanMessage(content=state["user_input"])])
            obj=next((o for o in objects if o["id"]==selection.object_id),None)
            if obj is None:
                return {"execution_result":"Não há um marco confirmado correspondente ao pedido."}
            from nara_object_surfaces import is_table_label
            if obj.get('affordance')=='table_approach' or is_table_label(obj['label']):
                return self._approach_observed_table(obj,state)
            from backend.agent.locale import resolve_turn_language, tr
            lang = state.get("resolved_language") or resolve_turn_language(state.get("user_input", ""))[0]
            query_folded = state["user_input"].casefold()
            if any(
                word in query_folded
                for word in (
                    "acessível", "acessivel", "sem degrau", "rampa", "estreit",
                    "accessible", "step-free", "step free", "ramp", "narrow", "wheelchair accessible",
                )
            ):
                return {
                    "execution_result": tr(
                        lang,
                        "Acessibilidade deste marco e da rota ainda não foi medida. Não posso autorizar esse requisito com uma legenda visual.",
                        "Accessibility of this landmark and route has not been measured yet. I cannot guarantee that requirement from a visual label alone.",
                    )
                }
            nav=self.ros_node.navigation
            tf=nav.snapshot()["map_to_odom"]
            if tf is None:
                return {"execution_result":"A transformação map/odom ainda não está disponível. Nenhuma ação enviada."}
            odom_frame=nav.frame.removesuffix('/map')+'/odom' if '/' in nav.frame else 'odom'
            if obj['frame_id'] not in {nav.frame,odom_frame}:
                return {"execution_result":"O marco pertence a um frame incompatível com o mapa atual. Nenhuma ação enviada."}
            c,s=math.cos(tf["yaw"]),math.sin(tf["yaw"])
            if obj['frame_id']==nav.frame:ox,oy=obj['x'],obj['y']
            else:
                dx,dy=obj["x"]-tf["x"],obj["y"]-tf["y"]
                ox,oy=c*dx+s*dy,-s*dx+c*dy
            candidates=[]
            with nav.lock:
                if nav.grid is None or nav.meta is None:
                    return {"execution_result":"O mapa SLAM ainda não está disponível."}
                for radius in (1.8, 1.4, 2.2):
                    for theta in np.linspace(-math.pi,math.pi,32,endpoint=False):
                        x,y=ox+radius*math.cos(theta),oy+radius*math.sin(theta)
                        yaw=math.atan2(oy-y,ox-x)
                        ok=footprint_is_free(nav.grid,nav.meta["origin"],nav.meta["resolution"],x,y,yaw)
                        if isinstance(ok,tuple):ok=ok[0]
                        if ok:
                            wx,wy=tf["x"]+c*x-s*y,tf["y"]+s*x+c*y
                            candidates.append((math.hypot(wx-self.ros_node.current_x,wy-self.ros_node.current_y),x,y,yaw))
                    if candidates:
                        break
            if not candidates:
                return {"execution_result":"Não há pose observada e livre para aproximar a cadeira deste marco."}
            _,x,y,yaw=min(candidates)
            with self.ros_node.lock:
                if state["motion_epoch"]!=self.ros_node.motion_epoch or self.ros_node.stop_requested:
                    return {"execution_result":"Parada ativa; a proposta foi descartada."}
                accepted,reason=nav.send_nav2_goal(x,y,yaw,expected_epoch=state['motion_epoch'])
                if accepted:self.ros_node.mission_proposal=None
            if not accepted:
                return {"execution_result":f"Destino não despachado: {reason}","safety_approved":False,"safety_reason":reason}
            return {"execution_result":f"Meta de aproximação a {obj['label']} enviada ao Nav2, em ({x:.2f}, {y:.2f}) no frame {nav.frame}. "
                    "Aguarde o resultado da navegação; a chegada ainda não foi confirmada. Acessibilidade não certificada.","safety_approved":True}
        except Exception as exc:
            return {"execution_result":f"Não foi possível propor o destino: {type(exc).__name__}: {str(exc)[:120]}. Nenhuma ação enviada."}

    def _approach_observed_table(self,obj,state):
        deadline = min(time.monotonic() + 5., state.get('deadline', float('inf')))
        result = self._try_approach_observed_table(obj, state, deadline)
        retry_context = result.pop('retry_context', None)
        if retry_context is not None and time.monotonic() < deadline:
            result = self._try_approach_observed_table(obj, state, deadline, expected_map=retry_context)
            result.pop('retry_context', None)
        return result

    def _try_approach_observed_table(self, obj, state, deadline, *, expected_map=None, fallback=None):
        from nara_table_approach import candidates, approach_is_free, table_alignment_pose
        from backend.agent.context import destination_landmarks
        from backend.agent.navigation_goals import TableApproachFallback
        node=self.ros_node;mapping=node.mapping;nav=node.navigation
        if node.stop_requested or node.motion_epoch != state['motion_epoch'] or nav.active or self.exploration.active:
            return {'execution_result':'A aproximação foi interrompida por parada ou por outra missão.'}
        snapshot=mapping.snapshot(1);pose=snapshot.get('semantic_memory',{}).get('last_visit_pose')
        generation=getattr(mapping,'generation',None);map_id=snapshot.get('persistence',{}).get('map_id')
        if expected_map is not None and expected_map != (generation, map_id):
            return {'execution_result':'O mapa mudou durante o cálculo da aproximação. Faça um novo pedido.'}
        points=mapping.table_surface_points(obj['id']) if hasattr(mapping,'table_surface_points') else []
        if not points:
            if hasattr(mapping,'request_event'):mapping.request_event('requested_table_surface',obj['id'])
            return {'execution_result':'Reconheço uma mesa, mas ainda não medi o tampo para escolher um lado livre. Solicitei uma observação; preciso de outras vistas antes de aproximar.'}
        age = snapshot.get('sensor_age_s')
        if not pose or obj.get('frame_id')!=nav.frame or age is None or age>2:
            return {'execution_result':'A mesa ainda não está alinhada à localização atual. Aguarde RGB-D e SLAM recentes.'}
        if snapshot.get('persistence',{}).get('localization')=='awaiting_slam_relocalization':
            return {'execution_result':'A mesa salva aguarda relocalização SLAM.'}
        with nav.lock:
            if nav.grid is None or nav.meta is None:return {'execution_result':'Aguarde o mapa SLAM para verificar os espaços ao redor da mesa.'}
            costmap=nav.costmap_snapshot()
            options=candidates(points,nav.grid,nav.meta,pose,costmap=costmap)
        if fallback is not None:
            options = fallback.filter_candidates(options)
        if not options:
            return {'execution_result':'Não encontrei um lado da mesa com espaço livre observado para toda a cadeira. Posso reunir outras vistas; nenhum movimento foi enviado.'}
        # A free bay may be on the far side of an unreachable wall. Ask the real
        # planner before dispatching; this query has no motor authority.
        goal = None
        measured = hasattr(mapping, 'table_knee_clearances')
        evidence = []
        if measured:
            surveyed = TableApproachFallback.stratified_survey(options, limit=24)
            depth_deadline = min(deadline, time.monotonic() + 1.)
            evidence = mapping.table_knee_clearances(surveyed, nav.frame, generation)
            while evidence[0].get('reason') == 'no_current_depth':
                if (node.stop_requested or node.motion_epoch != state['motion_epoch']
                        or nav.active or self.exploration.active):
                    return {'execution_result':'A aproximação foi interrompida enquanto eu aguardava profundidade.'}
                remaining = depth_deadline - time.monotonic()
                if remaining <= 0:
                    return {'execution_result':'Aguardo uma imagem de profundidade atual para comparar as vagas da mesa. Nenhuma meta foi enviada.'}
                time.sleep(min(.05, remaining))
                evidence = mapping.table_knee_clearances(surveyed, nav.frame, generation)
            if evidence[0].get('reason') == 'invalid_table_context':
                return {'execution_result':'O mapa mudou enquanto eu media as vagas da mesa. Faça um novo pedido.'}
            surveyed_statuses = [result['status'] for result in evidence]
            if surveyed_statuses and all(status == 'occupied' for status in surveyed_statuses):
                return {
                    'execution_result': 'Todas as vagas alcançáveis medidas sob a borda da mesa apresentam obstáculo no espaço para os joelhos. Nenhum movimento foi enviado.',
                    'safety_approved': False,
                    'safety_reason': 'table_knee_occupied',
                }
            surveyed_ids = {id(opt) for opt in surveyed}
            ordered_options = list(surveyed) + [opt for opt in options if id(opt) not in surveyed_ids]
            clearances = surveyed_statuses + ['unknown'] * (len(ordered_options) - len(surveyed_statuses))
            ranked = TableApproachFallback.rank_candidates(ordered_options, clearances, allow_occupied=False)
            if not ranked:
                return {
                    'execution_result': 'Todas as vagas alcançáveis medidas sob a borda da mesa apresentam obstáculo no espaço para os joelhos. Nenhum movimento foi enviado.',
                    'safety_approved': False,
                    'safety_reason': 'table_knee_occupied',
                }
        else:
            clearances = ['unknown'] * len(options)
            ranked = TableApproachFallback.rank_candidates(options, clearances, allow_occupied=True)
        for option, clearance in ranked:
            remaining=deadline-time.monotonic()
            if remaining<=0:break
            alignment = table_alignment_pose(option)
            cost, _ = nav.path_cost(*alignment, expected_epoch=state['motion_epoch'],
                                    timeout=min(2.5, remaining), arrival_tolerance=(.05, .08))
            if cost is not None:
                goal=option;break
            if node.stop_requested or node.motion_epoch!=state['motion_epoch']:break
        if goal is None:
            return {'execution_result':'Há espaço junto à mesa, mas o Nav2 ainda não confirmou uma rota até ele. Nenhum movimento foi enviado.'}
        current = mapping.snapshot(1)
        refresh_until = min(deadline, time.monotonic() + 1.)
        while (current.get('sensor_age_s') is None or current['sensor_age_s'] > 2
               or not current.get('semantic_memory', {}).get('last_visit_pose')):
            if (time.monotonic() >= refresh_until or node.stop_requested or nav.active
                    or node.motion_epoch != state['motion_epoch']
                    or generation != getattr(mapping, 'generation', None)
                    or current.get('persistence', {}).get('map_id') != map_id
                    or current.get('persistence', {}).get('localization') == 'awaiting_slam_relocalization'):
                break
            time.sleep(.05)
            current = mapping.snapshot(1)
        current_points = mapping.table_surface_points(obj['id'])
        current_map_id = current.get('persistence', {}).get('map_id')
        current_pose = current.get('semantic_memory', {}).get('last_visit_pose')
        with node.lock,nav.lock:
            if node.stop_requested or node.motion_epoch!=state['motion_epoch'] or nav.active or self.exploration.active:
                return {'execution_result':'A aproximação foi interrompida por parada ou por outra missão.'}
            if generation!=getattr(mapping,'generation',None) or map_id!=current_map_id:
                return {'execution_result':'O mapa mudou durante o cálculo da aproximação. Faça um novo pedido.'}
            age = current.get('sensor_age_s')
            if (not current_pose or age is None or age > 2
                    or current.get('persistence', {}).get('localization') == 'awaiting_slam_relocalization'):
                return {'execution_result':'Preciso de localização e RGB-D recentes para confirmar a posição atual da mesa.'}
            if obj.get('semantic_status') == 'vlm_proposal' and not any(
                    item['id'] == obj['id'] for item in destination_landmarks(current)):
                return {'execution_result':'A observação da mesa deixou de valer para esta visita. Preciso confirmar o tampo novamente.'}
            if nav.grid is None or nav.meta is None or not approach_is_free(goal,nav.grid,nav.meta):
                return {'execution_result':'O espaço observado ao lado da mesa mudou durante o planejamento; nenhuma meta foi enviada.',
                        'retry_context': (generation, map_id)}
            costmap=nav.costmap_snapshot()
            if costmap is not None and not approach_is_free(goal,*costmap):
                return {'execution_result':'O espaço ao lado da mesa ficou bloqueado no mapa de obstáculos; nenhuma meta foi enviada.',
                        'retry_context': (generation, map_id)}
            if not np.array_equal(points, current_points):
                current_options = candidates(current_points, nav.grid, nav.meta, current_pose, costmap=costmap)
                if not any(math.hypot(option['x']-goal['x'], option['y']-goal['y']) <= .05
                           and abs(math.remainder(option['yaw']-goal['yaw'], math.tau)) <= .05
                           for option in current_options):
                    return {'execution_result':'A medição do tampo mudou durante o planejamento. Preciso recalcular a aproximação da mesa.'}
            accepted, reason = nav.send_table_approach(
                alignment, (goal['x'], goal['y'], goal['yaw']), expected_epoch=state['motion_epoch'])
            if accepted:
                node.mission_proposal = None
                owner = state.get('conversation_id')
                if owner and measured:
                    coordinator = fallback or TableApproachFallback(
                        owner=owner, table_id=obj['id'], map_id=map_id,
                        generation=generation, frame_id=nav.frame, epoch=state['motion_epoch'],
                    )
                    coordinator.record_attempt(goal, {'status': clearance}, failed=False)
                    self.table_arrival = {'owner':owner, 'id':uuid4().hex, 'table_id':obj['id'],
                                          'table_obj':obj, 'token':nav.token,
                                          'epoch':state['motion_epoch'], 'generation':generation,
                                          'map_id':map_id, 'frame_id':nav.frame, 'goal':goal,
                                          'fallback':coordinator, 'clearance_status':clearance}
        if not accepted:return {'execution_result':'Não iniciei a aproximação à mesa: '+reason,'safety_approved':False,'safety_reason':reason}
        if not measured and hasattr(mapping, 'table_knee_clearance'):
            clearance = mapping.table_knee_clearance(goal, nav.frame, generation)['status']
        detail = {
            'observed_free': 'O volume sob a borda foi observado livre para o perfil de teste da NARA.',
            'occupied': 'Na medição, detectei uma superfície no volume sob a borda.',
        }.get(clearance, 'O espaço para joelhos ainda não foi medido por completo.')
        return {'execution_result':'Escolhi um lado com espaço observado para a cadeira e enviei a aproximação ao Nav2. '
                'Aguarde a confirmação da chegada. A cadeira ficará diante do tampo. ' + detail,
                'safety_approved':True}

    def attempt_table_fallback(self, conversation_id, clearance_result=None):
        """Deterministic alternate-edge fallback when a table bay is blocked underneath.

        Zero LLM/VLM calls. Halts permanently on e-stop, epoch, or map change.
        Guarded by a dedicated table-fallback lock and non-blocking command_lock
        check so concurrent /api/chat/events polls or /api/chat commands never race.
        """
        table_lock = getattr(self, '_table_fallback_lock', _FALLBACK_TABLE_LOCK)
        if not table_lock.acquire(blocking=False):
            return None
        cmd_lock = getattr(self, 'command_lock', None)
        cmd_acquired = False
        try:
            if cmd_lock is not None:
                if not cmd_lock.acquire(blocking=False):
                    return None
                cmd_acquired = True
            return self._attempt_table_fallback_locked(conversation_id, clearance_result)
        finally:
            if cmd_acquired:
                cmd_lock.release()
            table_lock.release()

    def _attempt_table_fallback_locked(self, conversation_id, clearance_result=None):
        from nara_table_approach import candidates, approach_is_free, table_alignment_pose
        from backend.agent.context import scene_identity
        from backend.agent.navigation_goals import TableApproachFallback

        mission = getattr(self, 'table_arrival', None)
        if mission is None or mission.get('owner') != conversation_id:
            return None
        fallback = mission.get('fallback')
        table_id = mission.get('table_id')
        if fallback is None or not table_id:
            return None
        node = self.ros_node
        mapping = node.mapping
        nav = node.navigation
        snapshot = mapping.snapshot(1)
        scene = scene_identity(node, snapshot)
        if node.stop_requested or nav.active or self.exploration.active:
            return None
        if not fallback.can_retry(scene):
            return None
        # Record the failed arrival bay/edge (lateral leg-clip allows same-edge shift).
        fallback.record_attempt(mission['goal'], clearance_result, failed=True)
        points = mapping.table_surface_points(table_id) if hasattr(mapping, 'table_surface_points') else []
        pose = scene.get('pose')
        if not points or not pose or snapshot.get('sensor_age_s', 99) > 2:
            return None
        with nav.lock:
            if nav.grid is None or nav.meta is None:
                return None
            costmap = nav.costmap_snapshot()
            options = candidates(points, nav.grid, nav.meta, pose, costmap=costmap)
        remaining = fallback.filter_candidates(options)
        if not remaining:
            return None
        if hasattr(mapping, 'table_knee_clearances'):
            surveyed = TableApproachFallback.stratified_survey(remaining, limit=24)
            evidence = mapping.table_knee_clearances(surveyed, mission['frame_id'], mission['generation'])
            if not evidence or evidence[0].get('reason') in {'no_current_depth', 'invalid_table_context'}:
                return None
            surveyed_ids = {id(opt) for opt in surveyed}
            ordered = list(surveyed) + [opt for opt in remaining if id(opt) not in surveyed_ids]
            clearances = [item['status'] for item in evidence] + ['unknown'] * (len(ordered) - len(evidence))
            ranked = TableApproachFallback.rank_candidates(ordered, clearances, allow_occupied=False)
        else:
            ranked = [(opt, 'unknown') for opt in remaining]
        if not ranked:
            return None
        goal = None
        goal_clearance = 'unknown'
        deadline = time.monotonic() + 3.0
        for option, clearance in ranked:
            if node.stop_requested or node.motion_epoch != mission['epoch'] or time.monotonic() >= deadline:
                return None
            alignment = table_alignment_pose(option)
            cost, _ = nav.path_cost(*alignment, expected_epoch=mission['epoch'],
                                    timeout=min(1.5, max(0.1, deadline - time.monotonic())),
                                    arrival_tolerance=(.05, .08))
            if cost is not None:
                goal = option
                goal_clearance = clearance
                break
        if goal is None:
            return None
        latest_snapshot = mapping.snapshot(1)
        latest_scene = scene_identity(node, latest_snapshot)
        with node.lock, nav.lock:
            if (node.stop_requested or nav.active or self.exploration.active
                    or not fallback.can_retry(latest_scene)):
                return None
            if nav.grid is None or nav.meta is None or not approach_is_free(goal, nav.grid, nav.meta):
                return None
            latest_costmap = nav.costmap_snapshot()
            if latest_costmap is not None and not approach_is_free(goal, *latest_costmap):
                return None
            accepted, _ = nav.send_table_approach(
                table_alignment_pose(goal), (goal['x'], goal['y'], goal['yaw']),
                expected_epoch=mission['epoch'],
            )
            if not accepted:
                return None
            fallback.record_attempt(goal, {'status': goal_clearance}, failed=False)
            attempt_num = len(fallback.attempted_goals)
            self.table_arrival = {
                'owner': conversation_id, 'id': uuid4().hex, 'table_id': table_id,
                'table_obj': mission.get('table_obj'), 'token': nav.token,
                'epoch': mission['epoch'], 'generation': mission['generation'],
                'map_id': mission['map_id'], 'frame_id': mission['frame_id'],
                'goal': goal, 'fallback': fallback, 'clearance_status': goal_clearance,
                'edges_tried': attempt_num,
            }
        return {
            'id': f"{mission['id']}:table_edge_retrying:{attempt_num}",
            'stage': 'table_edge_retrying',
            'text': (
                'Detectei obstáculo sob a borda nesta vaga da mesa. '
                'Já encontrei outra borda observada livre e enviei uma nova aproximação ao Nav2.'
            ),
            'navigation_token': nav.token,
            'motion_epoch': mission['epoch'],
        }

    def node_vision_describer(self, state: AgentState) -> Dict[str, Any]:
        lang = state.get('resolved_language') or 'pt-BR'
        if state['action_plan'].action_type=='query_visible_doors':
            from backend.agent.context import observed_context
            from backend.agent.door_dialogue import door_options, visible_door_report
            ctx = observed_context(self.ros_node)
            portals = ctx.get('visible_portals', [])
            dialogues = getattr(self, 'door_dialogues', None)
            key = state.get('conversation_id')
            if dialogues is not None and key and hasattr(dialogues, 'record_displayed'):
                opts = door_options(portals)
                if opts:
                    dialogues.record_displayed(key, opts, ctx.get('scene_identity', {}))
            return {'execution_result':visible_door_report(portals, lang=lang)}
        notify_state_transition("VLM_PERCEPTION", "Enviando a imagem frontal ao modelo visual")
        with self.ros_node.lock:
            if time.monotonic()-self.ros_node.last_camera_time > 2:
                return {"execution_result": "The camera has no recent frame; I cannot describe the scene." if lang == 'en-US' else "A câmera está sem imagem recente; não posso descrever a cena."}
            image = self.ros_node.get_latest_frame_b64(width=480, height=360)
            frame_seq=self.ros_node.camera_frame_seq
        started=time.monotonic()
        vlm_prompt = (
            "Describe in English, in up to three sentences, only the objects and architecture "
            "visible in this front camera image of a smart wheelchair. "
            "Do not claim a path is safe or estimate distances. Express uncertainty when needed."
            if lang == 'en-US'
            else "Descreva em português, em até três frases, apenas os objetos e a arquitetura "
            "visíveis nesta imagem da câmera frontal de uma cadeira de rodas. "
            "Não diga que um caminho é seguro nem estime medidas. Expresse dúvida quando necessário."
        )
        try:
            vlm_env_ctx = os.getenv("NARA_VLM_NUM_CTX", "").strip()
            if vlm_env_ctx.isdigit():
                vlm_ctx = max(1024, min(4096, int(vlm_env_ctx)))
            elif os.getenv("NARA_OLLAMA_NUM_CTX", "").strip():
                vlm_ctx = int(ollama_num_ctx(self.vision_model_name))
            else:
                vlm_ctx = min(2048, int(ollama_num_ctx(self.vision_model_name)))
            response=requests.post(self.ollama_base_url.rstrip("/")+"/api/chat", json={
                "model":self.vision_model_name, "stream":False, "think":False,
                "keep_alive":ollama_keep_alive(vision=True),
                "options":{"temperature":0,"num_predict":180,"num_ctx":vlm_ctx},
                "messages":[{"role":"user","images":[image],"content":vlm_prompt}]},
                timeout=(5,60))
            response.raise_for_status()
            description=response.json()["message"]["content"].strip()
            if not description:
                raise ValueError("Modelo retornou descrição vazia")
            self.ros_node.last_vision={"description":description,"model":self.vision_model_name,
                "frame_seq":frame_seq,"latency_s":round(time.monotonic()-started,2),
                "image_sent":True,"thumbnail":image,"status":"done"}
            return {"execution_result":description}
        except Exception as exc:
            self.ros_node.last_vision={"status":"failed","model":self.vision_model_name,
                "frame_seq":frame_seq,"image_sent":True,"error":str(exc)[:160]}
            return {"execution_result":"A análise visual falhou: "+str(exc)[:160]+". Nenhuma ação foi gerada."}

    # --- NÓ 5: Agente Autônomo de Exploração e Mapeamento Semântico ---
    @property
    def is_exploring_continuously(self):
        return self.exploration.active

    def node_autonomous_explorer(self, state: AgentState) -> Dict[str, Any]:
        # P0 SAFETY INVARIANT: An LLM-triggered explore tool must NEVER clear an active e-stop.
        self._stop_continuous_cruise_if_active()
        if self.ros_node.stop_requested or state["motion_epoch"] != self.ros_node.motion_epoch:
            return {
                "execution_result": "Parada ativa; libere o controle explicitamente antes de iniciar a exploração.",
                "safety_approved": False,
                "safety_reason": "Parada ativa; libere o controle explicitamente.",
            }
        accepted, reason = self.exploration.start(expected_epoch=state["motion_epoch"])
        return {"execution_result": reason, "safety_approved": accepted}

    def run_continuous_exploration(self):
        # Compatibilidade com chamadores antigos: o serviço possui uma única thread.
        return self.exploration.start()

    def stop_continuous_exploration(self):
        self.exploration.stop()

    # --- NÓ 6: Gerador do Mapa Semântico 3D Interativo ---
    def node_map_3d_exporter(self, state: AgentState) -> Dict[str, Any]:
        landmarks = self.ros_node.semantic_landmarks
        trajectory = self.ros_node.trajectory_points
        configured_dir = os.getenv("NARA_MAP_EXPORT_DIR")
        export_dirs = []
        if configured_dir:
            export_dirs.append((configured_dir, True))
        export_dirs.append(("/workspace/nara-sim", True))
        private_tmp_root = os.path.join(tempfile.gettempdir(), f"nara_exports_{os.getuid()}")
        export_dirs.append((private_tmp_root, False))

        print("\n🌐 Gerando Mapa Semântico 3D Interativo (Three.js)...")
        notify_state_transition("SEMANTIC_MAPPER", "Exportando arquivo HTML 3D Three.js...")

        html_content = self._render_3d_html(trajectory, landmarks)
        saved_path = None
        for target_dir, replace_named in export_dirs:
            tmp_path = None
            try:
                effective_dir = target_dir
                if not replace_named:
                    os.makedirs(effective_dir, mode=0o700, exist_ok=True)
                    st = os.lstat(effective_dir)
                    if os.path.islink(effective_dir) or not os.path.isdir(effective_dir) or st.st_uid != os.getuid():
                        effective_dir = tempfile.mkdtemp(prefix="nara_exports_")
                    else:
                        try:
                            os.chmod(effective_dir, 0o700)
                        except OSError:
                            pass
                elif not os.path.isdir(effective_dir):
                    continue
                fd, tmp_path = tempfile.mkstemp(
                    prefix="nara_semantic_map_3d_", suffix=".html", dir=effective_dir
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        f.write(html_content)
                        f.flush()
                        os.fsync(f.fileno())
                except Exception:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    raise
                if replace_named:
                    final_path = os.path.join(effective_dir, "nara_semantic_map_3d.html")
                    try:
                        os.replace(tmp_path, final_path)
                    except OSError:
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
                        raise
                    saved_path = final_path
                else:
                    saved_path = tmp_path
                break
            except OSError:
                continue

        if saved_path:
            res = (
                f"Mapa Semântico 3D exportado com sucesso em '{saved_path}'!\n"
                f"Contém {len(trajectory)} pontos de trajetória e {len(landmarks)} marcos visuais geolocalizados. "
                f"Você também pode visualizá-lo em tempo real no dashboard: http://localhost:8000"
            )
        else:
            res = "Visualização em tempo real disponível no dashboard: http://localhost:8000"

        return {"execution_result": res}

    def _render_3d_html(self, trajectory: List[Dict[str, float]], landmarks: List[Dict[str, Any]]) -> str:
        traj_json = _safe_inline_json(trajectory)
        landmarks_json = _safe_inline_json(landmarks)
        
        return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <title>NOBLENARA - Mapa Semântico 3D (Three.js)</title>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
  <style>
    body {{ margin: 0; background: #070a12; color: #fff; font-family: sans-serif; overflow: hidden; }}
    #info {{ position: absolute; top: 15px; left: 15px; background: rgba(15,23,42,0.85); padding: 15px; border-radius: 8px; border: 1px solid #06b6d4; font-family: monospace; }}
    #card {{ position: absolute; bottom: 20px; left: 20px; width: 320px; background: rgba(15,23,42,0.95); padding: 15px; border-radius: 8px; border: 1px solid #f43f5e; display: none; }}
    #card img {{ width: 100%; border-radius: 6px; margin-bottom: 8px; }}
  </style>
</head>
<body>
  <div id="info">
    <h3 style="margin:0 0 5px; color:#06b6d4;">NOBLENARA - Mapa Semântico 3D</h3>
    <div>Trajetória: {len(trajectory)} waypoints</div>
    <div>Marcos VLM: {len(landmarks)} detectados</div>
    <div style="font-size:11px; color:#94a3b8; margin-top:5px;">Arraste para orbitar, scroll para zoom.</div>
  </div>
  <div id="card">
    <h4 id="card-title" style="margin:0 0 5px; color:#f43f5e;"></h4>
    <img id="card-img" src="" alt="Snapshot">
    <div id="card-desc" style="font-size:13px; margin-bottom:5px;"></div>
    <div id="card-pos" style="font-size:11px; color:#94a3b8; font-family:monospace;"></div>
  </div>
  <canvas id="viewport"></canvas>
  <script>
    const trajectory = {traj_json};
    const landmarks = {landmarks_json};
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x070a12);
    const camera = new THREE.PerspectiveCamera(60, window.innerWidth/window.innerHeight, 0.1, 1000);
    camera.position.set(0, 10, 14);
    const renderer = new THREE.WebGLRenderer({{ canvas: document.getElementById('viewport'), antialias: true }});
    renderer.setSize(window.innerWidth, window.innerHeight);
    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    scene.add(new THREE.AmbientLight(0xffffff, 0.8));
    scene.add(new THREE.GridHelper(100, 100, 0x0891b2, 0x1e293b));

    // Trajetória
    if (trajectory.length > 1) {{
      const pts = trajectory.map(p => new THREE.Vector3(p.x, 0.05, -p.y));
      const geom = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({{ color: 0x06b6d4, linewidth: 2 }});
      scene.add(new THREE.Line(geom, mat));
    }}

    // Marcadores
    const markerMeshes = [];
    landmarks.forEach(lm => {{
      const pin = new THREE.Group();
      pin.position.set(lm.x, 0, -lm.y);
      const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.6), new THREE.MeshBasicMaterial({{ color: 0xf43f5e }}));
      stem.position.y = 0.3;
      pin.add(stem);
      const head = new THREE.Mesh(new THREE.SphereGeometry(0.18, 16, 16), new THREE.MeshStandardMaterial({{ color: 0xf43f5e, emissive: 0xbe123c, emissiveIntensity: 0.8 }}));
      head.position.y = 0.65;
      head.userData = lm;
      pin.add(head);
      scene.add(pin);
      markerMeshes.push(head);
    }});

    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();
    window.addEventListener('click', (e) => {{
      mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
      mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
      raycaster.setFromCamera(mouse, camera);
      const hits = raycaster.intersectObjects(markerMeshes);
      if (hits.length > 0) {{
        const lm = hits[0].object.userData;
        document.getElementById('card-title').innerText = `Marco #${{lm.id}} (${{lm.time}})`;
        document.getElementById('card-desc').innerText = lm.description;
        document.getElementById('card-pos').innerText = `X=${{lm.x}}m, Y=${{lm.y}}m, Yaw=${{lm.yaw}}rad`;
        document.getElementById('card-img').src = 'data:image/jpeg;base64,' + lm.thumbnail;
        document.getElementById('card').style.display = 'block';
      }}
    }});

    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}
    animate();
  </script>
</body>
</html>"""

    # --- NÓ 7: Resposta Final ao Usuário ---
    def node_generate_response(self, state: AgentState) -> Dict[str, Any]:
        notify_state_transition("GENERATE_RESPONSE", "Gerando resposta cognitiva...")
        plan: Optional[RobotAction] = state.get("action_plan")
        result = state.get("execution_result", "")
        safety_ok = state.get("safety_approved", True)
        safety_reason = state.get("safety_reason", "")
        
        lang = state.get("resolved_language") or "pt-BR"
        if state.get("intent_error"):
            reply = state["intent_error"]
        elif plan is None and result:
            reply=result
        elif plan and plan.action_type in {"describe_scene", "query_visible_doors"}:
            reply = f"👁️ NARA Vision: {result}" if lang == "en-US" else f"👁️ Visão da NARA: {result}"
        elif plan and plan.action_type in ["explore", "export_3d_map", "query_map", "observe_map", "name_room", "navigate_to_landmark", "navigate_to_place", "resume_navigation", "follow_corridor", "cross_door", "approach_door", "assist_door", "query_sensors"]:
            reply = f"🗺️ {result}"
        elif plan and not safety_ok:
            reply = f"⚠️ {result or safety_reason}"
        elif plan and plan.action_type in ["forward", "backward", "move_left", "move_right", "turn_left", "turn_right", "arc_move", "stop"]:
            # O executor mede odometria e informa a distância real. Não
            # repita a explicação do LLM como se ela fosse uma confirmação.
            reply = f"✅ {result}"
        else:
            reply = plan.explanation if plan else ('I could not interpret that message. Could you clarify?' if lang == 'en-US' else 'Não consegui interpretar a mensagem. Pode esclarecer?')
        if plan and plan.action_type=='forward' and not safety_ok and not self.ros_node.stop_requested:
            with self.ros_node.lock:
                blocked=math.isfinite(self.ros_node.frontal_distance) and self.ros_node.frontal_distance<.8
            if blocked:
                from backend.agent.navigation_goals import offer_detour
                reply=offer_detour(self,state,reply)
            
        reply = _sanitize_standoff_offer_phrasing(reply)
        if plan and plan.action_type == "chat" and not state.get("intent_error"):
            self._maybe_record_chat_offer(state, reply)

        notify_state_transition("IDLE", "Pronta para novo comando.")
        return {"final_reply": reply}

    def set_async_chat_notifier(self, callback) -> None:
        self._async_chat_notifier = callback

    def _emit_continuous_stop_notice(self, message: str) -> None:
        cb = getattr(self, '_async_chat_notifier', None)
        if callable(cb) and isinstance(message, str) and message.strip():
            try:
                cb(message.strip())
            except Exception:
                pass

    def _enter_chat_turn(self) -> None:
        """Increment thread-safe chat_in_flight refcount so MappingService defers background VLM."""
        lock = getattr(self, '_chat_activity_lock', _FALLBACK_CHAT_ACTIVITY_LOCK)
        now = time.monotonic()
        with lock:
            count = int(getattr(self, '_chat_in_flight_count', 0)) + 1
            self._chat_in_flight_count = count
            self.chat_in_flight = True
            self.last_turn_at = now
            node = getattr(self, 'ros_node', None)
            if node is not None:
                try:
                    node.chat_in_flight = True
                    node.last_chat_activity_at = now
                except Exception:
                    pass

    def _exit_chat_turn(self) -> None:
        """Decrement chat_in_flight refcount and stamp last_chat_activity_at on exit or exception."""
        lock = getattr(self, '_chat_activity_lock', _FALLBACK_CHAT_ACTIVITY_LOCK)
        now = time.monotonic()
        with lock:
            count = max(0, int(getattr(self, '_chat_in_flight_count', 0)) - 1)
            self._chat_in_flight_count = count
            still_active = count > 0
            self.chat_in_flight = still_active
            self.last_turn_at = now
            node = getattr(self, 'ros_node', None)
            if node is not None:
                try:
                    node.chat_in_flight = still_active
                    node.last_chat_activity_at = now
                except Exception:
                    pass

    def process_command(self, user_command: str, *, conversation_only=False, conversation_id=None,
                        can_request_operator_help=False, language_mode=None, voice_prosody=None) -> str:
        from backend.agent.locale import normalize_lang_mode, resolve_turn_language, tr
        if os.getenv('NARA_AI_ENABLED','0') != '1':
            return 'Controle LLM desativado nesta fase da HMI.'
        self._enter_chat_turn()
        try:
            notify_state_transition("USER_INPUT", f"Comando: '{user_command}'")
            conversations=getattr(self,'conversations',None)
            ticket,history=conversations.begin(conversation_id,user_command) if conversations else (None,[])
            if conversations is not None and hasattr(conversations, 'resolve_language'):
                resolved_lang, effective_mode, _ = conversations.resolve_language(
                    conversation_id, user_command, requested_mode=language_mode,
                )
            else:
                effective_mode = normalize_lang_mode(language_mode)
                resolved_lang, _ = resolve_turn_language(user_command, mode=effective_mode)
            self.last_language = resolved_lang
            self.last_language_mode = effective_mode
            try:
                vocal_reply = self._maybe_handle_vocal_proposal(
                    user_command, conversation_id=conversation_id,
                    conversation_only=conversation_only, lang=resolved_lang,
                )
            except Exception:
                if conversations:
                    conversations.finish(
                        conversation_id,
                        ticket,
                        tr(resolved_lang, 'A execução não foi concluída; não há confirmação de movimento.', 'Execution did not finish; no motion was confirmed.'),
                    )
                raise
            if vocal_reply is not None:
                if conversations:
                    conversations.finish(conversation_id, ticket, vocal_reply)
                return vocal_reply
            prosody_dict = None
            if voice_prosody is not None:
                prosody_dict = voice_prosody.model_dump() if hasattr(voice_prosody, 'model_dump') else (
                    dict(voice_prosody) if isinstance(voice_prosody, dict) else None
                )
            initial_state: AgentState = {
                "conversation_id": conversation_id,
                "conversation_history": history,
                "language_mode": effective_mode,
                "resolved_language": resolved_lang,
                "voice_prosody": prosody_dict,
                "conversation_only": conversation_only,
                "can_request_operator_help": can_request_operator_help,
                "motion_epoch": self.ros_node.motion_epoch,
                "user_input": user_command,
                "action_plan": None,
                "safety_approved": True,
                "safety_reason": "",
                "frontal_laser_dist": 999.0,
                "last_frame_b64": None,
                "execution_result": "",
                "final_reply": ""
            }
            from backend.people import PEOPLE
            initial_state["person_context"]=PEOPLE.snapshot()
            try:
                final_state = self.graph.invoke(initial_state)
            except Exception:
                if conversations:
                    conversations.finish(
                        conversation_id,
                        ticket,
                        tr(resolved_lang, 'A execução não foi concluída; não há confirmação de movimento.', 'Execution did not finish; no motion was confirmed.'),
                    )
                raise
            plan = final_state.get("action_plan")
            if conversations is not None and plan is not None and hasattr(conversations, 'record_last_action'):
                conversations.record_last_action(
                    conversation_id,
                    {
                        "action_type": plan.action_type,
                        "target_id": plan.target_id,
                        "safety_approved": bool(final_state.get("safety_approved", True)),
                    },
                )
            if conversations:conversations.finish(conversation_id,ticket,final_state['final_reply'])
            return final_state["final_reply"]
        finally:
            self._exit_chat_turn()

    def _table_arrival_notice(self, conversation_id):
        """Verify one table arrival using a new depth frame while stationary."""
        from backend.agent.context import scene_identity

        mission = getattr(self, 'table_arrival', None)
        if mission is None or mission['owner'] != conversation_id:
            return None
        node = self.ros_node
        nav = node.navigation

        def current(scene):
            return (self.table_arrival is mission and nav.token == mission['token']
                    and nav.status == 'succeeded' and not node.stop_requested
                    and all(scene[key] == mission[key] for key in ('epoch', 'generation', 'map_id', 'frame_id')))

        def at_goal(scene, now, arrival_at):
            pose_at = scene['pose_received_monotonic_s']
            pose = scene['pose']
            goal = mission['goal']
            return (arrival_at is not None and pose_at is not None and arrival_at <= pose_at
                    and 0 <= now - pose_at <= .5 and scene['base_stationary'] and pose
                    and math.hypot(pose[0] - goal['x'], pose[1] - goal['y']) <= .25
                    and abs(math.remainder(pose[2] - goal['yaw'], math.tau)) <= .20)

        snapshot = node.mapping.snapshot(1)
        with node.lock, nav.lock:
            scene = scene_identity(node, snapshot)
            if not current(scene):
                return None
            if 'notice' in mission:
                return mission['notice']
            arrival_at = next((event.get('received_monotonic_s') for event in reversed(nav.events)
                               if event['event'] == 'EVENT_NAVIGATION_RESULT' and event['token'] == nav.token), None)
            now = time.monotonic()
            if not at_goal(scene, now, arrival_at):
                return None
            if 'capture_after' not in mission:
                mission['capture_after'] = node.get_clock().now().nanoseconds / 1e9
                mission['capture_deadline'] = now + 8.

        clearance = node.mapping.table_knee_clearance(mission['goal'], mission['frame_id'], mission['generation'],
                                                      captured_after_s=mission['capture_after'])
        if clearance.get('reason') == 'invalid_table_context':
            return None
        if clearance.get('reason') == 'no_current_depth' and now < mission['capture_deadline']:
            return None
        mission['last_clearance'] = dict(clearance)
        if clearance.get('status') == 'occupied':
            table_lock = getattr(self, '_table_fallback_lock', _FALLBACK_TABLE_LOCK)
            cmd_lock = getattr(self, 'command_lock', None)
            if table_lock.locked() or (cmd_lock is not None and cmd_lock.locked()):
                return None
            retry_notice = self.attempt_table_fallback(conversation_id, clearance)
            if retry_notice is not None:
                return retry_notice
            if table_lock.locked() or (cmd_lock is not None and cmd_lock.locked()):
                return None
            fallback = mission.get('fallback')
            if fallback is not None and len(fallback.attempted_goals) > 1:
                snapshot = node.mapping.snapshot(1)
                with node.lock, nav.lock:
                    scene = scene_identity(node, snapshot)
                    if not current(scene) or not at_goal(scene, time.monotonic(), arrival_at):
                        return None
                    return mission.setdefault('notice', {
                        'id': mission['id'] + ':table_no_free_edge',
                        'stage': 'table_no_free_edge',
                        'text': (
                            'Verifiquei as bordas acessíveis da mesa, mas todas apresentaram obstáculo sob o tampo. '
                            'A cadeira permanece parada em segurança.'
                        ),
                        'navigation_token': mission['token'],
                        'motion_epoch': mission['epoch'],
                    })
        detail = {
            'occupied': 'A nova leitura detectou um obstáculo no espaço para os joelhos desta vaga.',
            'observed_free': 'A nova leitura confirmou espaço sob a borda para o volume medido.',
        }.get(clearance['status'], 'Ainda não consegui confirmar a folga para os joelhos.')
        snapshot = node.mapping.snapshot(1)
        with node.lock, nav.lock:
            scene = scene_identity(node, snapshot)
            if not current(scene) or not at_goal(scene, time.monotonic(), arrival_at):
                return None
            return mission.setdefault('notice', {'id':mission['id'] + ':table_arrived',
                'stage':'table_arrived', 'text':'Cheguei e parei diante da mesa. ' + detail,
                'navigation_token':mission['token'], 'motion_epoch':mission['epoch']})

    def _door_inspection_notice(self, conversation_id):
        """Drive active frontal standoff inspection -> auto-confirm -> auto-cross or safe stop.

        Strictly owner-scoped, non-blocking, and fail-closed on closed/glass/uncertain
        doorways, e-stop, epoch change, or map switch.
        """
        import copy
        from contextlib import nullcontext
        from pathlib import Path
        from backend.agent.context import (
            _fresh_frontal_vlm_verdict,
            _has_overlapping_closed_or_glass_cue,
            confirm_real_sensor_opening,
            current_door_geometry,
            current_door_observations,
            scene_identity,
            visible_closed_doors,
        )
        from backend.agent.door_crossing import (
            choose_observed_exit,
            crossing_entry_distance,
            crossing_frame,
            door_viewing_geometry,
            match_door_by_geometry,
        )
        from backend.doors import bound_device_runtime
        from nara_navigation import footprint_clearance
        from nara_safety import FOOTPRINT

        lock = getattr(self, '_door_inspection_lock', _FALLBACK_DOOR_INSPECT_LOCK)
        now = time.monotonic()
        with lock:
            mission = getattr(self, 'pending_door_inspection', None)
            if mission is None:
                notices = getattr(self, '_door_inspection_notices', None)
                if isinstance(notices, dict) and conversation_id in notices:
                    at, cached = notices[conversation_id]
                    if now - at <= 120.:
                        return dict(cached)
                    notices.pop(conversation_id, None)
                return None

        node = self.ros_node
        nav = node.navigation
        snapshot = node.mapping.snapshot(1)
        scene = scene_identity(node, snapshot)
        # Global safety cancellation checks run regardless of which tab polls.
        if node.stop_requested:
            self.cancel_pending_door_inspection('estop')
            return self._door_inspection_notice(conversation_id) if mission.get('conversation_id') == conversation_id else None
        if node.motion_epoch != mission['epoch']:
            self.cancel_pending_door_inspection('epoch_changed')
            return self._door_inspection_notice(conversation_id) if mission.get('conversation_id') == conversation_id else None
        if (getattr(node.mapping, 'generation', None) != mission['generation']
                or snapshot.get('persistence', {}).get('map_id') != mission['map_id']
                or snapshot.get('frame_id') != mission['frame_id']):
            self.cancel_pending_door_inspection('map_changed')
            return self._door_inspection_notice(conversation_id) if mission.get('conversation_id') == conversation_id else None
        if mission.get('conversation_id') != conversation_id:
            return None

        def finish_with_notice(stage, text, *, token=None, clear_mission=True):
            notice = {
                'id': f"{mission['id']}:{stage}",
                'stage': stage,
                'text': text,
                'navigation_token': token if token is not None else (mission.get('crossing_token') or mission.get('token')),
                'motion_epoch': mission['epoch'],
            }
            with lock:
                self._record_door_inspection_notice(conversation_id, notice)
                if clear_mission and getattr(self, 'pending_door_inspection', None) is mission:
                    self.pending_door_inspection = None
                    node.door_inspection_mission = None
            return dict(notice)

        nav_snap = nav.snapshot()
        stage = mission['stage']

        if stage == 'advancing_toward_standoff':
            from backend.agent.door_crossing import (
                compute_frontal_inspection_pose, compute_corridor_advance_pose,
            )
            if nav_snap.get('token') != mission['token']:
                self.cancel_pending_door_inspection('epoch_changed')
                return self._door_inspection_notice(conversation_id)
            if nav_snap.get('active'):
                return None
            if nav_snap.get('status') != 'succeeded':
                return finish_with_notice(
                    'door_inspection_blocked',
                    'Não consegui avançar pelo corredor até a posição frontal da porta com segurança. '
                    'A cadeira permanece parada antes do vão.',
                )
            if scene.get('base_stationary') is False:
                return None
            arrived_pose = scene.get('pose')
            arrived_geom = door_viewing_geometry(mission['door_geom'], arrived_pose)
            if arrived_geom is None or arrived_geom['side'] != mission['initial_side']:
                self.cancel_pending_door_inspection('map_changed')
                return self._door_inspection_notice(conversation_id)
            portals = snapshot.get('semantic_memory', {}).get('portals', [])
            upgraded = match_door_by_geometry(mission['door_geom'], portals, frame_id=mission['frame_id'])
            if upgraded is not None and upgraded.get('id'):
                mission['door_id'] = upgraded['id']
                mission['door_geom'] = _align_upgraded_door_geom(upgraded, mission.get('initial_portal_yaw'))
            nav_lock = getattr(nav, 'lock', nullcontext())
            node_lock = getattr(node, 'lock', nullcontext())
            with nav_lock:
                grid = None if getattr(nav, 'grid', None) is None else nav.grid.copy()
                meta = None if getattr(nav, 'meta', None) is None else dict(nav.meta)
                costmap = nav.costmap_snapshot() if callable(getattr(nav, 'costmap_snapshot', None)) else None
            next_stage = 'approaching_standoff'
            frontal_pool = compute_frontal_inspection_pose(
                mission['door_geom'], arrived_pose, grid, meta,
                costmap=costmap, return_candidates=True,
            ) if grid is not None and meta is not None else []
            chosen = _pick_safe_standoff_goal(
                nav,
                frontal_pool,
                door_geom=mission['door_geom'],
                side=mission['initial_side'],
                expected_epoch=mission['epoch'],
                node=node,
                start_pose=arrived_pose,
                default_timeout=0.9,
            ) if frontal_pool else None
            if chosen is None and mission.get('advance_hops', 0) < 3 and grid is not None and meta is not None:
                advance_pool = compute_corridor_advance_pose(
                    mission['door_geom'], arrived_pose, grid, meta,
                    costmap=costmap, return_candidates=True,
                )
                if advance_pool:
                    chosen = _pick_safe_standoff_goal(
                        nav,
                        advance_pool,
                        door_geom=mission['door_geom'],
                        side=mission['initial_side'],
                        expected_epoch=mission['epoch'],
                        node=node,
                        start_pose=arrived_pose,
                        default_timeout=0.9,
                    )
                    if chosen is not None:
                        next_stage = 'advancing_toward_standoff'
            if chosen is None:
                return finish_with_notice(
                    'door_inspection_blocked',
                    'Avancei pelo corredor, mas ainda não há área livre confirmada para posicionar de frente à porta. '
                    'Parei com segurança antes do vão.',
                )
            bt_kwargs = {}
            if next_stage == 'approaching_standoff':
                bt_config = Path(__file__).resolve().parents[2] / 'nara-sim/src/smartwheelchair/config'
                inspect_bt = bt_config / 'door_frontal_inspect.xml'
                crossing_bt = bt_config / 'door_crossing.xml'
                if inspect_bt.is_file():
                    bt_kwargs['behavior_tree'] = str(inspect_bt)
                elif crossing_bt.is_file():
                    bt_kwargs['behavior_tree'] = str(crossing_bt)
            with node_lock, nav_lock:
                if node.stop_requested or node.motion_epoch != mission['epoch'] or nav.active:
                    self.cancel_pending_door_inspection('estop' if node.stop_requested else 'epoch_changed')
                    return self._door_inspection_notice(conversation_id)
                accepted, reason = nav.send_nav2_goal(*chosen, expected_epoch=mission['epoch'], **bt_kwargs)
                next_token = getattr(nav, 'token', None)
            if not accepted:
                return finish_with_notice(
                    'door_inspection_blocked',
                    f'Não consegui continuar a aproximação frontal da porta: {reason}',
                )
            mission['stage'] = next_stage
            mission['token'] = next_token
            mission['standoff_pose'] = tuple(chosen)
            if next_stage == 'advancing_toward_standoff':
                mission['advance_hops'] = mission.get('advance_hops', 0) + 1
            if isinstance(getattr(node, 'door_inspection_mission', None), dict):
                node.door_inspection_mission['stage'] = next_stage
                node.door_inspection_mission['door_id'] = mission['door_id']
            return None

        if stage == 'approaching_standoff':
            if nav_snap.get('token') != mission['token']:
                self.cancel_pending_door_inspection('epoch_changed')
                return self._door_inspection_notice(conversation_id)
            if nav_snap.get('active'):
                return None
            if nav_snap.get('status') != 'succeeded':
                return finish_with_notice(
                    'door_inspection_blocked',
                    'Não consegui alcançar a posição frontal de observação da porta com segurança. '
                    'A cadeira permanece parada antes do vão.',
                )
            if scene.get('base_stationary') is False:
                return None
            arrival_at = next(
                (ev.get('received_monotonic_s') for ev in reversed(nav_snap.get('events', []))
                 if ev.get('event') == 'EVENT_NAVIGATION_RESULT' and ev.get('token') == mission['token']),
                None,
            )
            pose_at = scene.get('pose_received_monotonic_s')
            if arrival_at is not None and pose_at is not None and pose_at < arrival_at:
                if now - arrival_at > 2.5:
                    self.cancel_pending_door_inspection('interrupted')
                    return self._door_inspection_notice(conversation_id)
                return None
            arrived_pose = scene.get('pose')
            arrived_geom = door_viewing_geometry(mission['door_geom'], arrived_pose)
            if arrived_geom is None or arrived_geom['side'] != mission['initial_side'] or arrived_geom['normal_standoff_m'] < .85:
                self.cancel_pending_door_inspection('map_changed')
                return self._door_inspection_notice(conversation_id)
            # Re-associate target ID if provisional jamb-* upgraded to confirmed portal-*.
            portals = snapshot.get('semantic_memory', {}).get('portals', [])
            upgraded = match_door_by_geometry(mission['door_geom'], portals, frame_id=mission['frame_id'])
            if upgraded is not None and upgraded.get('id'):
                mission['door_id'] = upgraded['id']
                mission['door_geom'] = _align_upgraded_door_geom(upgraded, mission.get('initial_portal_yaw'))
            self._request_door_inspection_capture(mission['door_id'])
            mission['stage'] = 'inspecting_frontal'
            mission['inspection_requested'] = True
            mission['inspection_requested_at'] = now
            if isinstance(getattr(node, 'door_inspection_mission', None), dict):
                node.door_inspection_mission['stage'] = 'inspecting_frontal'
                node.door_inspection_mission['door_id'] = mission['door_id']
            # Refresh snapshot in case request_door_inspection populated a synchronous verdict.
            snapshot = node.mapping.snapshot(1)
            scene = scene_identity(node, snapshot)
            stage = 'inspecting_frontal'

        if stage == 'inspecting_frontal':
            if nav_snap.get('active'):
                self.cancel_pending_door_inspection('epoch_changed')
                return self._door_inspection_notice(conversation_id)
            obs_list = current_door_observations(node.mapping, snapshot)
            portals = snapshot.get('semantic_memory', {}).get('portals', [])
            portal = next((p for p in portals if p.get('id') in {mission['door_id'], mission['original_door_id']}), None)
            if portal is None:
                portal = match_door_by_geometry(mission['door_geom'], portals, frame_id=mission['frame_id'])
                if portal is not None and portal.get('id'):
                    mission['door_id'] = portal['id']
            obs = next((d for d in obs_list if d.get('id') in {mission['door_id'], mission['original_door_id']}), None)
            if obs is None and portal is not None:
                obs = next((d for d in obs_list if d.get('id') == portal.get('id')), None)
            if obs is None:
                enriched = []
                for item in obs_list:
                    g = current_door_geometry(node.mapping, snapshot, item.get('id'))
                    if g is not None:
                        enriched.append({**item, 'x': g['x'], 'y': g['y'], 'yaw': g['yaw'], 'frame_id': g['frame_id']})
                obs = match_door_by_geometry(mission['door_geom'], enriched, frame_id=mission['frame_id'])
                if obs is not None and obs.get('id'):
                    mission['door_id'] = obs['id']
            ref_geom = portal or mission['door_geom']
            alias_ids = tuple({mission['door_id'], mission['original_door_id']} - {None})
            real_verdict = (
                confirm_real_sensor_opening(node.mapping, snapshot, portal, node=node, now=now, alias_ids=alias_ids)
                if portal is not None else None
            )
            raw_vlm = _fresh_frontal_vlm_verdict(node.mapping, snapshot, ref_geom, now, alias_ids=alias_ids)
            has_closed, closed_rec = _has_overlapping_closed_or_glass_cue(ref_geom, snapshot)
            if not has_closed and obs and obs.get('state') in {'closed_hypothesis', 'unknown_hypothesis'}:
                has_closed = True
                closed_rec = next(
                    (d for d in visible_closed_doors(snapshot) if d.get('id') == obs.get('id')),
                    obs,
                )
            device_runtime = bound_device_runtime(node)
            mechanism = None
            mechanism_blocked = False
            if device_runtime is not None and portal is not None:
                evidence = device_runtime.portal_mechanism_evidence(portal['id'])
                if evidence and evidence.get('state') == 'mechanism_not_open':
                    mechanism_blocked = True
                elif evidence and evidence.get('state') == 'mechanism_open':
                    mechanism = evidence
            blocked_by_sensors = bool(
                mechanism_blocked
                or has_closed
                or (obs is not None and (obs.get('blocking_surface_measured') or obs.get('glass_barrier_detected')))
                or (real_verdict is not None and real_verdict.get('state') == 'closed_hypothesis')
                or (raw_vlm is not None and raw_vlm.get('status') in {'closed_glass', 'closed_solid'})
            )
            # Stand-only approach_door mission (auto_cross=False): NEVER cross threshold!
            if not mission.get('auto_cross', True):
                from backend.agent.locale import tr
                m_lang = mission.get('lang') or 'pt-BR'
                salient_target = portal['id'] if portal and portal.get('id') else mission['door_id']
                dialogues = getattr(self, 'door_dialogues', None)
                if dialogues is not None and conversation_id and hasattr(dialogues, 'record_target'):
                    dialogues.record_target(conversation_id, salient_target, scene, rejected=blocked_by_sensors)
                if blocked_by_sensors:
                    from backend.agent.manual_door import ManualDoorDialogues
                    if not hasattr(self, 'manual_door_dialogues'):
                        self.manual_door_dialogues = ManualDoorDialogues()
                    is_glass = bool(
                        (raw_vlm is not None and raw_vlm.get('status') == 'closed_glass')
                        or (real_verdict is not None and real_verdict.get('glass_barrier_detected'))
                        or (obs is not None and (obs.get('glass_barrier_detected') or obs.get('kind') == 'glass_sliding'))
                        or (closed_rec is not None and closed_rec.get('kind') == 'glass_sliding')
                    )
                    offer_id = (
                        closed_rec.get('id') if isinstance(closed_rec, dict) and closed_rec.get('id')
                        else (obs['id'] if obs and obs.get('id') else mission['door_id'])
                    )
                    offer_kind = 'glass_sliding' if is_glass else ((closed_rec or obs or {}).get('kind') or 'unknown')
                    self.manual_door_dialogues.offer(
                        conversation_id, offer_id, offer_kind, scene, nav_snap,
                        observed_portal_id=portal['id'] if portal else None,
                    )
                    return finish_with_notice(
                        'door_inspection_closed',
                        tr(
                            m_lang,
                            'Cheguei e parei em segurança de frente para a porta fechada, antes do vão. Se quiser abrir, use Autorizar porta, solicite auxílio ou peça a verificação do puxador.',
                            'I arrived and stopped safely in front of the closed door, before the threshold. If you want to open it, use Authorize Door, request help, or ask me to check the handle approach.',
                        ),
                    )
                # Check positive real-sensor opening confirmation without ever crossing!
                standoff_open = bool(
                    (obs is not None and obs.get('state') == 'open_measured' and not obs.get('blocking_surface_measured'))
                    or (real_verdict is not None and real_verdict.get('confirmed'))
                    or (mechanism is not None and portal is not None and device_runtime.mechanism_remains_open(mechanism))
                )
                if standoff_open:
                    return finish_with_notice(
                        'door_inspection_confirmed',
                        tr(
                            m_lang,
                            'Cheguei e parei em segurança de frente para a porta. Os sensores confirmam que a passagem está aberta; peça para atravessar se desejar entrar.',
                            'I arrived and stopped safely in front of the doorway. Sensors confirm the passage is open; ask me to cross if you want to enter.',
                        ),
                    )
                elapsed_standoff = now - (mission.get('inspection_requested_at') or now)
                if (
                    (raw_vlm is not None and raw_vlm.get('status') == 'uncertain')
                    or elapsed_standoff >= 5.0
                    or os.getenv('NARA_AI_ENABLED') != '1'
                ):
                    return finish_with_notice(
                        'door_inspection_confirmed',
                        tr(
                            m_lang,
                            'Cheguei e parei em segurança de frente para a porta, antes do vão.',
                            'I arrived and stopped safely in front of the doorway, before the threshold.',
                        ),
                    )
                return None

            if blocked_by_sensors:
                logger = getattr(node, 'get_logger', None)
                if callable(logger):
                    try:
                        logger().info(
                            f"[door_inspect] blocked door={mission['door_id']} mech={mechanism_blocked} "
                            f"has_closed={has_closed} real={(real_verdict or {}).get('state')}:{(real_verdict or {}).get('reason')} "
                            f"vlm={(raw_vlm or {}).get('status')}"
                        )
                    except Exception:
                        pass
                is_glass = bool(
                    (raw_vlm is not None and raw_vlm.get('status') == 'closed_glass')
                    or (real_verdict is not None and real_verdict.get('glass_barrier_detected'))
                    or (obs is not None and (obs.get('glass_barrier_detected') or obs.get('kind') == 'glass_sliding'))
                    or (closed_rec is not None and closed_rec.get('kind') == 'glass_sliding')
                )
                from backend.agent.manual_door import ManualDoorDialogues
                if not hasattr(self, 'manual_door_dialogues'):
                    self.manual_door_dialogues = ManualDoorDialogues()
                offer_id = (closed_rec.get('id') if isinstance(closed_rec, dict) and closed_rec.get('id')
                            else (obs['id'] if obs and obs.get('id') else mission['door_id']))
                offer_kind = 'glass_sliding' if is_glass else ((closed_rec or obs or {}).get('kind') or 'unknown')
                self.manual_door_dialogues.offer(
                    conversation_id, offer_id, offer_kind, scene, nav_snap,
                    observed_portal_id=portal['id'] if portal else None,
                )
                if mechanism_blocked:
                    msg = (
                        'Aproximei de frente para a porta, mas o mecanismo ainda não confirmou a abertura. '
                        'Parei com segurança antes do vão. Use Autorizar porta para liberar a abertura '
                        'ou informe se prefere solicitar auxílio ou verificar a aproximação ao puxador.'
                    )
                elif is_glass:
                    msg = (
                        'Aproximei de frente e identifiquei uma porta de vidro fechada. '
                        'Parei com segurança antes do vão. Se houver controle cadastrado, use Autorizar porta '
                        'para informar a senha fora da conversa; para abertura manual, prefere solicitar auxílio '
                        'ou que eu verifique a aproximação ao puxador?'
                    )
                else:
                    msg = (
                        'Aproximei de frente e identifiquei que a porta está fechada ou obstruída. '
                        'Parei com segurança antes do vão. Se houver controle cadastrado, use Autorizar porta '
                        'para informar a senha fora da conversa; para abertura manual, prefere solicitar auxílio '
                        'ou que eu verifique a aproximação ao puxador?'
                    )
                return finish_with_notice('door_inspection_blocked', msg)

            # Fail closed immediately if frontal observation measures a doorway too narrow for wheelchair clearance.
            min_inspect_w = FOOTPRINT[3] - FOOTPRINT[2] + .20
            for d_cand in (portal, obs):
                if isinstance(d_cand, dict):
                    cand_w = d_cand.get('width_m')
                    if isinstance(cand_w, (int, float)) and not isinstance(cand_w, bool) and math.isfinite(cand_w) and 0.0 < float(cand_w) < min_inspect_w:
                        dialogues = getattr(self, 'door_dialogues', None)
                        if dialogues is not None and conversation_id and hasattr(dialogues, 'record_target'):
                            dialogues.record_target(conversation_id, mission['door_id'], scene, rejected=True)
                        return finish_with_notice(
                            'door_inspection_blocked',
                            _narrow_door_refusal(float(cand_w), min_inspect_w, lang=mission.get('lang') or 'pt-BR'),
                        )

            # Check positive real-sensor opening confirmation.
            aperture_intervals = None
            opening_ok = False
            if obs is not None and obs.get('state') == 'open_measured' and not obs.get('blocking_surface_measured'):
                opening_ok = True
                aperture_intervals = obs.get('aperture_intervals_m')
            elif real_verdict is not None and real_verdict.get('confirmed'):
                opening_ok = True
                aperture_intervals = real_verdict.get('aperture_intervals_m')
            elif (mechanism is not None and portal is not None
                  and device_runtime.mechanism_remains_open(mechanism)):
                opening_ok = True

            if opening_ok and portal is not None:
                logger = getattr(node, 'get_logger', None)
                if callable(logger):
                    try:
                        logger().info(
                            f"[door_inspect] open_confirmed door={mission['door_id']} "
                            f"obs_state={(obs or {}).get('state')} real_reason={(real_verdict or {}).get('reason')}"
                        )
                    except Exception:
                        pass
                pose = scene.get('pose')
                width_ok = (isinstance(portal.get('width_m'), (int, float))
                            and math.isfinite(portal['width_m'])
                            and portal['width_m'] >= FOOTPRINT[3] - FOOTPRINT[2] + .20)
                if (pose and width_ok and portal.get('frame_id') == nav.frame
                        and snapshot.get('persistence', {}).get('localization') != 'awaiting_slam_relocalization'):
                    side, point = crossing_frame(portal, pose)
                    alignment = math.cos(portal['yaw'] - mission['initial_portal_yaw'])
                    if abs(alignment) >= .7 and side * (1 if alignment > 0 else -1) == mission['initial_side']:
                        nav_lock = getattr(nav, 'lock', nullcontext())
                        node_lock = getattr(node, 'lock', nullcontext())
                        with nav_lock:
                            grid = None if getattr(nav, 'grid', None) is None else nav.grid.copy()
                            meta = None if getattr(nav, 'meta', None) is None else dict(nav.meta)
                            costmap = nav.costmap_snapshot() if callable(getattr(nav, 'costmap_snapshot', None)) else None
                        clearance = {}
                        exit_goal = (
                            choose_observed_exit(
                                portal, side, grid, meta, robot_pose=pose,
                                diagnostics=clearance, aperture_intervals=aperture_intervals,
                            )
                            if grid is not None and meta is not None else None
                        )
                        if exit_goal is not None and costmap is not None:
                            cm_grid, cm_meta = costmap
                            if footprint_clearance(cm_grid, cm_meta['origin'], cm_meta['resolution'], *exit_goal) != 'free':
                                exit_goal = None
                                clearance['occupied_lanes'] = clearance.get('occupied_lanes', 0) + 1
                        if exit_goal is not None:
                            tangent = (-math.sin(portal['yaw']), math.cos(portal['yaw']))
                            offset = (exit_goal[0] - portal['x']) * tangent[0] + (exit_goal[1] - portal['y']) * tangent[1]
                            needs_align = abs(offset) >= .01
                            if needs_align:
                                ax, ay, ayaw = point(side * crossing_entry_distance(portal, side, pose))
                                first_goal = (ax + offset * tangent[0], ay + offset * tangent[1], ayaw)
                                next_stage = 'aligning_crossing'
                            else:
                                first_goal = exit_goal
                                next_stage = 'crossing_threshold'
                            bt_config = Path(__file__).resolve().parents[2] / 'nara-sim/src/smartwheelchair/config'
                            dedicated_precision = os.getenv('NARA_PRECONFIGURED_DOOR_CHECKER') == '1'
                            bt_file = bt_config / ('door_crossing_precise.xml' if dedicated_precision else 'door_crossing.xml')
                            bt_kwargs = {'behavior_tree': str(bt_file)} if bt_file.is_file() else {}
                            with node_lock, nav_lock:
                                if (node.stop_requested or node.motion_epoch != mission['epoch']
                                        or nav.active or self.exploration.active
                                        or getattr(node.mapping, 'generation', None) != mission['generation']):
                                    self.cancel_pending_door_inspection('estop' if node.stop_requested else 'epoch_changed')
                                    return self._door_inspection_notice(conversation_id)
                                accepted, reason = nav.send_nav2_goal(
                                    *first_goal, expected_epoch=mission['epoch'], **bt_kwargs,
                                )
                                crossing_token = getattr(nav, 'token', None)
                            if not accepted:
                                return finish_with_notice(
                                    'door_inspection_blocked',
                                    f'Passagem confirmada livre, mas não iniciei a travessia: {reason}',
                                )
                            mission['stage'] = next_stage
                            mission['crossing_token'] = crossing_token
                            mission['crossing_portal'] = copy.deepcopy(portal)
                            mission['crossing_exit_goal'] = tuple(exit_goal)
                            mission['crossing_previous_events'] = {
                                e.get('event_id') for e in snapshot.get('semantic_memory', {}).get('crossing_events', [])
                            }
                            if isinstance(getattr(node, 'door_inspection_mission', None), dict):
                                node.door_inspection_mission['stage'] = next_stage
                            return finish_with_notice(
                                'door_inspection_confirmed_crossing',
                                'Passagem confirmada livre pelos sensores; iniciando a travessia agora.',
                                token=crossing_token,
                                clear_mission=False,
                            )
                        if clearance.get('occupied_lanes', 0) > 0 or (now - (mission.get('inspection_requested_at') or now)) >= 4.0:
                            return finish_with_notice(
                                'door_inspection_blocked',
                                'A abertura visual parece livre, mas o mapa SLAM/costmap não confirma faixa livre '
                                'para toda a cadeira. Parei com segurança antes do vão.',
                            )
                        return None

            # Fail closed on explicit uncertain VLM verdict or inspection timeout.
            elapsed_inspect = now - (mission.get('inspection_requested_at') or now)
            if (raw_vlm is not None and raw_vlm.get('status') == 'uncertain') or elapsed_inspect >= 25.0:
                from backend.agent.manual_door import ManualDoorDialogues
                if not hasattr(self, 'manual_door_dialogues'):
                    self.manual_door_dialogues = ManualDoorDialogues()
                self.manual_door_dialogues.offer(
                    conversation_id, mission['door_id'], 'unknown', scene, nav_snap,
                    observed_portal_id=portal['id'] if portal else None,
                )
                return finish_with_notice(
                    'door_inspection_blocked',
                    'Aproximei de frente para a porta, mas os sensores ainda não confirmaram com segurança '
                    'que a passagem está livre. Parei antes do vão. Se quiser, use Autorizar porta, '
                    'solicite auxílio ou peça a verificação do puxador.',
                )
            return None

        if stage in {'aligning_crossing', 'crossing_threshold'}:
            if nav_snap.get('token') != mission.get('crossing_token'):
                self.cancel_pending_door_inspection('epoch_changed')
                return self._door_inspection_notice(conversation_id)
            if nav_snap.get('active'):
                with lock:
                    cached = (getattr(self, '_door_inspection_notices', {}) or {}).get(conversation_id)
                    return dict(cached[1]) if cached else None
            if nav_snap.get('status') != 'succeeded':
                return finish_with_notice(
                    'door_inspection_interrupted',
                    'A travessia da porta foi interrompida antes da chegada ao outro lado.',
                )
            if stage == 'aligning_crossing':
                exit_goal = mission.get('crossing_exit_goal')
                if exit_goal is None:
                    return finish_with_notice('door_inspection_interrupted', 'Faixa de travessia indisponível.')
                bt_config = Path(__file__).resolve().parents[2] / 'nara-sim/src/smartwheelchair/config'
                dedicated_precision = os.getenv('NARA_PRECONFIGURED_DOOR_CHECKER') == '1'
                bt_file = bt_config / ('door_crossing_precise.xml' if dedicated_precision else 'door_crossing.xml')
                bt_kwargs = {'behavior_tree': str(bt_file)} if bt_file.is_file() else {}
                nav_lock = getattr(nav, 'lock', nullcontext())
                node_lock = getattr(node, 'lock', nullcontext())
                with node_lock, nav_lock:
                    if node.stop_requested or node.motion_epoch != mission['epoch'] or nav.active:
                        self.cancel_pending_door_inspection('estop' if node.stop_requested else 'epoch_changed')
                        return self._door_inspection_notice(conversation_id)
                    accepted, reason = nav.send_nav2_goal(*exit_goal, expected_epoch=mission['epoch'], **bt_kwargs)
                    crossing_token = getattr(nav, 'token', None)
                if not accepted:
                    return finish_with_notice('door_inspection_interrupted', f'Não iniciei a etapa final de travessia: {reason}')
                mission['stage'] = 'crossing_threshold'
                mission['crossing_token'] = crossing_token
                if isinstance(getattr(node, 'door_inspection_mission', None), dict):
                    node.door_inspection_mission['stage'] = 'crossing_threshold'
                with lock:
                    cached = (getattr(self, '_door_inspection_notices', {}) or {}).get(conversation_id)
                    return dict(cached[1]) if cached else None
            events = snapshot.get('semantic_memory', {}).get('crossing_events', [])
            portal_id = (mission.get('crossing_portal') or {}).get('id')
            previous = mission.get('crossing_previous_events', set())
            crossed = any(e.get('portal_id') == portal_id and e.get('event_id') not in previous for e in events)
            return finish_with_notice(
                'door_crossed',
                'Porta atravessada e transição de ambiente registrada.' if crossed else
                'Cheguei ao outro lado da porta, mas a percepção ainda não registrou a transição de ambiente.',
            )
        return None

    def assistance_events(self,conversation_id):
        """Read the exact mission's arrival and return only this conversation.

        Runs outside the inference/velocity loops. Has no motion or model calls.
        """
        notices = [notice for notice in (self._table_arrival_notice(conversation_id),
                   self._door_inspection_notice(conversation_id),
                   self._door_assistance_notice(conversation_id)) if notice is not None]
        dialogues = getattr(self, 'manual_door_dialogues', None)
        if dialogues is not None:
            receipt = dialogues.operator_receipt(conversation_id)
            if receipt is not None:
                notices.append(receipt)
        memory = getattr(self, 'conversations', None)
        if memory:
            for notice in notices:
                memory.notice(conversation_id, notice['id'], notice['text'])
        return notices

    def _door_assistance_notice(self, conversation_id):
        from backend.agent.context import scene_identity
        from backend.agent.manual_door import pull_scene

        node = self.ros_node
        session = getattr(node, 'manual_pull_session', None)
        if session is not None:
            snapshot = node.mapping.snapshot(1)
            with node.lock:
                current = pull_scene(node, scene_identity(node, snapshot))
            owns_operation, notice = session.assistance_notice(conversation_id, current)
            if owns_operation:
                return notice
        dialogues=getattr(self,'manual_door_dialogues',None)
        if dialogues is None:return None
        with dialogues.lock:
            if conversation_id not in dialogues.entries:return None
        snapshot=node.mapping.snapshot(1)
        with node.lock:
            scene=scene_identity(node,snapshot)
            if node.stop_requested:scene['epoch']=None
            navigation=node.navigation.snapshot()
            if not node.stop_requested and navigation.get('status')=='succeeded':
                # Success is historical; do not announce a currently stopped
                # base from a stale encoder sample or while it is coasting.
                speed=getattr(node,'current_linear_speed',None)
                angular=getattr(node,'current_angular_speed',None)
                if (not all(isinstance(v,(float,int)) and math.isfinite(v) for v in (speed,angular)) or
                    abs(speed)>.005 or abs(angular)>.01 or time.monotonic()-getattr(node,'odom_received',0.)>.5):return None
        return dialogues.completion_notice(conversation_id,scene,navigation)
