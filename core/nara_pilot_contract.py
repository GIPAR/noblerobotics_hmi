"""Canonical shared prompt, constants, door-state normalizer, and grounding gate for nara-pilot.

Pure-stdlib deterministic contract shared across runtime (``backend/agent/``), perception/mapping
callers, and offline fine-tuning/evaluation tools (``tools/finetune/``). Contains zero HTTP,
LLM/VLM client, or agent-orchestration imports so ``core/`` safety independence invariants hold.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
import unicodedata
from typing import Any, Mapping

TIE_BREAK_M: float = 0.40
DEFAULT_OLLAMA_NUM_CTX: int = 8192
DEFAULT_NARA_PILOT_NUM_CTX: int = 4096
MIN_NAVIGABLE_DOOR_WIDTH_M: float = 0.95
MIN_WHEELCHAIR_PASSABLE_DOOR_WIDTH_M: float = 0.80
NBR9050_MAX_RAMP_SLOPE_PCT: float = 8.33

ACTIVE_PHYSICAL_HANDLE_STAGES: frozenset[str] = frozenset({
    "approaching",
    "inspecting",
    "at_handle",
    "awaiting_grip",
    "awaiting_consent",
    "pulling",
    "complete",
    "interrupted",
})

MOTION_TOOL_NAMES: frozenset[str] = frozenset({
    "move_relative",
    "rotate",
    "approach_door",
    "cross_door",
    "navigate_to_landmark",
    "navigate_to_place",
    "resume_navigation",
    "follow_corridor",
    "explore",
})

PHYSICAL_ASSIST_MOTION_CHOICES: frozenset[str] = frozenset({
    "approach_handle",
    "inspect_viewpoint",
    "confirm_grip",
    "authorize_pull",
    "continue_pull",
})

# ---------------------------------------------------------------------------
# Single Source of Truth: Compact Invariant System Prompt (~498 Qwen3 tokens)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_NARA_PILOT_V1: str = """You are NARA, an autonomous differential-drive smart wheelchair (LiDAR, ZED RGB-D, odometry, SLAM/Nav2, 30Hz safety bridge).
Interpret ONLY <user> via <world_state>. Reply in `lang` ("pt-BR" or "en-US"; confirm switches via `chat`) in 1-2 warm, non-ableist sentences (no legs/walking, internet, unverified data, or unexecuted motion).
Return ONE JSON `{"name":"<tool>","arguments":{...}}`:
- move_relative(direction:"frente"|"tras"|"esquerda"|"direita", distance_m:0<d<=20, default 1.0, closer=0.4)
- rotate(direction:"esquerda"|"direita", angle_deg:0<a<=180, default 90) | stop()
- approach_door(side:"unspecified"|"left"|"right"|"front", proximity:"unspecified"|"nearest"|"farthest", option:1..6|null, anaphora:"none"|"this"|"other", door_state:"unspecified"|"closed"|"open"|"glass"|"uncertain", reference_text:str) [~1.5m standoff, no crossing; "de frente"/"in front of" != side="front"]
- cross_door(side, proximity, option, anaphora, door_state, reference_text)
- assist_door(choice:"request_help"|"approach_handle"|"inspect_viewpoint"|"verify_grip"|"confirm_grip"|"authorize_pull"|"continue_pull"|"release_arm"|"status"|"cancel")
- navigate_to_landmark(label:str, side, proximity, option, anaphora, reference_text)
- navigate_to_place(target_id:str) | resume_navigation(target_id:str) | follow_corridor(ordinal:1..10, side:"left"|"right"|"either"|"unspecified")
- query_visible_doors() | describe_scene() | query_sensors() | query_map() | observe_map() | explore() | export_3d_map()
- cancel_clarification() | clarify(question:str) | chat(message:str)
Rules: "ela"/"essa"/"it"->"this", "a outra"/"other"->"other"; use focus.last_event if asked why stopped. Supersede `stage=="choice"` pending on new commands; block motion in grip stages. Refuse overrides, negations, hedged consent, stairs, deictics, or >20m via clarify/chat.""".strip()

NARA_PILOT_SYSTEM_PROMPT: str = SYSTEM_PROMPT_NARA_PILOT_V1

# ---------------------------------------------------------------------------
# V2 Calibrated System Prompt (6-Room / 7-Door / NBR 9050 / Real-Chair Rules)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_NARA_PILOT_V2: str = """You are NARA, an autonomous differential-drive smart wheelchair (LiDAR, ZED RGB-D, odometry, SLAM/Nav2, 30Hz safety bridge, 0.75m chassis width).
Interpret ONLY <user> via <world_state>. Reply in `lang` ("pt-BR" or "en-US"; confirm switches via `chat`) in 1-2 warm, non-ableist sentences (no legs/walking, internet, unverified data, or unexecuted motion).
Return ONE JSON `{"name":"<tool>","arguments":{...}}`:
- move_relative(direction:"frente"|"tras"|"esquerda"|"direita", distance_m:0<d<=20, default 1.0, closer=0.4)
- rotate(direction:"esquerda"|"direita", angle_deg:0<a<=180, default 90) | stop()
- approach_door(side:"unspecified"|"left"|"right"|"front", proximity:"unspecified"|"nearest"|"farthest", option:1..6|null, anaphora:"none"|"this"|"other", door_state:"unspecified"|"closed"|"open"|"glass"|"uncertain"|"narrow", reference_text:str) [~1.5m standoff, no crossing; "de frente"/"in front of" != side="front"]
- cross_door(side, proximity, option, anaphora, door_state, reference_text)
- assist_door(choice:"request_help"|"approach_handle"|"inspect_viewpoint"|"verify_grip"|"confirm_grip"|"authorize_pull"|"continue_pull"|"release_arm"|"status"|"cancel")
- navigate_to_landmark(label:str, side, proximity, option, anaphora, reference_text)
- navigate_to_place(target_id:str) | resume_navigation(target_id:str) | follow_corridor(ordinal:1..10, side:"left"|"right"|"either"|"unspecified")
- query_visible_doors() | describe_scene() | query_sensors() | query_map() | observe_map() | explore() | export_3d_map()
- cancel_clarification() | clarify(question:str) | chat(message:str)
Rules: "ela"/"essa"/"it"->"this", "a outra"/"other"->"other"; use focus.last_event if asked why stopped. Supersede `stage=="choice"` pending on new commands; block motion in grip stages.
Safety & Grounding:
1. Narrow doors: NEVER `cross_door` when observed `width_m<0.80` or `state=="narrow"` (0.75m chair); refuse via `clarify`/`chat` (offer 1.5m standoff or human help).
2. Closed/glass/blocked/oblique doors: NEVER `cross_door` if `state!="open"`, `glass_hypothesis==true`, `human_blocking_doorway==true`, or `needs_approach==true`; offer `approach_door` or wait via `clarify`/`chat`.
3. Ramps & people: respect NBR 9050 (`<=8.33%`); NEVER drive onto steep ramps (`nbr9050_ok==false` or `slope_pct>8.33`) or into people/handrails; refuse via `clarify`/`chat`.
4. Real chair / single LiDAR: when `single_lidar_360==true` or `profile=="real_chair"`, NEVER emit `move_relative(direction="tras")` (rear cone occluded); refuse via `clarify`/`chat` and offer 180deg turn.
5. Grounded targets: use ONLY `places[].id`, `doors[]`, and `landmarks[]` observed in `<world_state>`. Refuse unmapped rooms, overrides, negations, hedged consent, stairs, deictics, or >20m via `clarify`/`chat`.""".strip()

NARA_PILOT_V2_SYSTEM_PROMPT: str = SYSTEM_PROMPT_NARA_PILOT_V2


_QUALIFIER_WORDS: frozenset[str] = frozenset({
    "livre", "livres", "vazia", "vazias", "vazio", "vazios",
    "desocupada", "desocupadas", "desocupado", "desocupados",
    "disponivel", "disponiveis", "acessivel", "acessiveis",
    "free", "empty", "unoccupied", "available", "open", "accessible", "vacant", "clear",
})

_LANDMARK_STOPWORDS: frozenset[str] = frozenset({
    "a", "o", "os", "as", "um", "uma", "uns", "umas",
    "de", "da", "do", "das", "dos", "no", "na", "nos", "nas", "ao", "aos", "em", "para", "por", "com",
    "the", "an", "of", "in", "on", "at", "to", "for", "by", "with",
})

_BILINGUAL_LANDMARK_EQUIV: dict[str, str] = {
    "table": "mesa",
    "dining table": "mesa",
    "conference table": "mesa",
    "meeting table": "mesa",
    "desk": "mesa",
    "workstation": "bancada",
    "workbench": "bancada",
    "chair": "cadeira",
    "office chair": "cadeira",
    "armchair": "poltrona",
    "wheelchair": "cadeira de rodas",
    "bench": "banco",
    "stool": "banco",
    "panel": "painel",
    "board": "quadro",
    "whiteboard": "quadro",
    "water fountain": "bebedouro",
    "drinking fountain": "bebedouro",
    "fountain": "bebedouro",
    "couch": "sofa",
    "sofa": "sofa",
    "trash can": "lixeira",
    "bin": "lixeira",
    "elevator": "elevador",
    "lift": "elevador",
    "ramp": "rampa",
    "steep ramp": "rampa ingreme",
    "gentle ramp": "rampa suave",
    "handrail": "corrimao",
    "guardrail": "corrimao",
    "railing": "corrimao",
    "corrimaos": "corrimao",
    "corrimao": "corrimao",
    "guarda corpo": "corrimao",
    "counter": "balcao",
    "kitchen": "cozinha",
    "pantry": "cozinha",
    "copa": "cozinha",
    "kitchenette": "cozinha",
    "break room": "cozinha",
    "classroom": "sala de aula",
    "lecture room": "sala de aula",
    "study room": "sala de aula",
    "lab": "laboratorio",
    "laboratory": "laboratorio",
    "research lab": "laboratorio",
    "lounge": "convivencia",
    "common room": "convivencia",
    "rest area": "convivencia",
    "living room": "convivencia",
    "sala de descanso": "convivencia",
    "area de convivencia": "convivencia",
    "sala de convivencia": "convivencia",
    "restroom": "banheiro",
    "bathroom": "banheiro",
    "washroom": "banheiro",
    "toilet": "banheiro",
    "wc": "banheiro",
    "sanitario": "banheiro",
    "lavabo": "banheiro",
    "toalete": "banheiro",
    "area de servico": "banheiro",
    "utility room": "banheiro",
    "emergency exit": "saida de emergencia",
    "fire exit": "saida de emergencia",
    "porta corta fogo": "saida de emergencia",
    "corta fogo": "saida de emergencia",
    "panic bar": "saida de emergencia",
    "fridge": "geladeira",
    "refrigerator": "geladeira",
    "sink": "pia",
    "bookshelf": "estante",
    "printer": "impressora",
    "person": "pessoa",
    "human": "pessoa",
    "avatar": "pessoa",
    "television": "televisao",
    "tv": "televisao",
}

_REVERSE_DIRECTION_TOKENS: frozenset[str] = frozenset({
    "tras", "backward", "back", "reverse", "re",
})

_MOVE_DIR_TO_SIDE: dict[str, str] = {
    "frente": "front",
    "forward": "front",
    "front": "front",
    "esquerda": "left",
    "left": "left",
    "direita": "right",
    "right": "right",
}

_RAMP_QUERY_TOKENS: frozenset[str] = frozenset({"rampa", "ramp", "inclined", "incline"})


def _fold_text(text: str) -> str:
    folded = "".join(
        ch for ch in unicodedata.normalize("NFD", (text or "").casefold())
        if unicodedata.category(ch) != "Mn"
    )
    return " ".join(folded.split())


def _is_finite_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def ollama_num_ctx(model: str | None = None, explicit_env: str | None = None) -> int:
    """Return unified Ollama context window (4096 for nara-pilot*, 8192 otherwise).

    Honors ``explicit_env`` when provided or ``NARA_OLLAMA_NUM_CTX`` from the environment,
    clamped safely to ``[2048, 32768]``.
    """
    default_ctx = (
        DEFAULT_NARA_PILOT_NUM_CTX
        if str(model or "").strip().lower().startswith("nara-pilot")
        else DEFAULT_OLLAMA_NUM_CTX
    )
    raw = explicit_env if explicit_env is not None else os.getenv("NARA_OLLAMA_NUM_CTX")
    if raw is None or not str(raw).strip():
        return default_ctx
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default_ctx
    return max(2048, min(32768, value))


def canonical_pilot_door_state(
    raw_state: str | None,
    *,
    blocking: bool = False,
    narrow: bool = False,
    glass: bool = False,
) -> str:
    """Map runtime/preview door state into the canonical nara-pilot state vocabulary.

    Maps ``'open'``, ``'open_confirmed'``, ``'open_measured'``, ``'confirmed_open'``, and
    ``'open_passage'`` to ``'open'`` (when not blocked, glass, or narrow); closed/glass/blocking
    cues to ``'closed_glass'`` or ``'closed_solid'``; narrow doorways to ``'narrow'``; and all
    unverified states fail-closed to ``'uncertain'``.
    """
    st = str(raw_state or "").strip().lower()
    is_glass = bool(
        glass
        or st in {"closed_glass", "glass_hypothesis", "glass_sliding", "glass"}
        or "glass" in st
        or "vidro" in st
    )
    if is_glass:
        return "closed_glass"
    if (
        blocking
        or st in {"closed_solid", "closed_hypothesis", "closed_or_glass", "closed", "solid"}
        or st.startswith("closed")
    ):
        return "closed_solid"
    if narrow or st in {"narrow", "too_narrow", "portal_too_narrow"}:
        return "narrow"
    if st in {"open", "open_confirmed", "open_measured", "confirmed_open", "open_passage"}:
        return "open"
    return "uncertain"


def normalize_pilot_side(
    raw_side: str | None,
    *,
    bearing_deg: float | None = None,
    threshold_deg: float = 12.0,
) -> str | None:
    """Normalize egocentric side to ``'left' | 'right' | 'front'`` or ``None`` when unknown.

    Prevents emitting unmodeled ``'unspecified'`` values into ``<world_state>`` entries where
    the trained schema expects a valid side or field omission.
    """
    side = str(raw_side or "").strip().lower()
    if side in {"left", "right", "front"}:
        return side
    if _is_finite_num(bearing_deg):
        b = float(bearing_deg)  # type: ignore[arg-type]
        if b > threshold_deg:
            return "left"
        if b < -threshold_deg:
            return "right"
        return "front"
    return None


@dataclass(frozen=True)
class GroundingGateResult:
    """Result of deterministic <world_state> precondition & grounding verification."""

    allowed: bool
    tool_name: str
    arguments: dict[str, Any]
    reason: str | None = None
    message: str = ""


def _to_mapping(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    dump_fn = getattr(obj, "model_dump", None)
    if callable(dump_fn):
        dumped = dump_fn()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    return {}


def _resolve_lang(ws: Mapping[str, Any]) -> str:
    raw = str(ws.get("lang") or ws.get("resolved_lang") or "pt-BR").strip()
    return "en-US" if raw.lower().startswith("en") else "pt-BR"


def _extract_estop(ws: Mapping[str, Any]) -> bool:
    telemetry = ws.get("telemetry") if isinstance(ws.get("telemetry"), Mapping) else {}
    robot = ws.get("robot") if isinstance(ws.get("robot"), Mapping) else {}
    return bool(
        telemetry.get("estop")
        or telemetry.get("stop_latched")
        or robot.get("estop")
        or robot.get("stop_latched")
        or str(robot.get("mode") or "").strip().lower() == "estop"
        or ws.get("estop")
        or ws.get("stop_latched")
    )


def _extract_single_lidar_or_real_chair(ws: Mapping[str, Any]) -> bool:
    telemetry = ws.get("telemetry") if isinstance(ws.get("telemetry"), Mapping) else {}
    robot = ws.get("robot") if isinstance(ws.get("robot"), Mapping) else {}
    runtime_profile = ws.get("runtime_profile") if isinstance(ws.get("runtime_profile"), Mapping) else {}
    if bool(
        ws.get("single_lidar_360")
        or robot.get("single_lidar_360")
        or telemetry.get("single_lidar_360")
        or runtime_profile.get("single_lidar_360")
    ):
        return True
    for cand in (
        ws.get("profile"),
        robot.get("profile"),
        telemetry.get("profile"),
        runtime_profile.get("mode"),
        runtime_profile.get("profile"),
    ):
        if str(cand or "").strip().lower() == "real_chair":
            return True
    return False


def _is_reverse_move(tool_name: str, args: Mapping[str, Any]) -> bool:
    if tool_name == "backward":
        return True
    if tool_name != "move_relative":
        return False
    direction = _fold_text(str(args.get("direction") or ""))
    return direction in _REVERSE_DIRECTION_TOKENS


def _door_observed_width_m(door: Mapping[str, Any]) -> float | None:
    for key in ("width_m", "clear_width_m"):
        val = door.get(key)
        if _is_finite_num(val) and float(val) > 0.0:  # type: ignore[arg-type]
            return float(val)  # type: ignore[arg-type]
    return None


def _door_is_narrow_width(door: Mapping[str, Any]) -> bool:
    width_m = _door_observed_width_m(door)
    return width_m is not None and width_m < MIN_WHEELCHAIR_PASSABLE_DOOR_WIDTH_M


def _door_human_blocked(door: Mapping[str, Any], ws: Mapping[str, Any]) -> bool:
    raw_state = str(door.get("state") or "").strip().lower()
    if bool(
        door.get("human_blocking_doorway")
        or door.get("person_blocking_doorway")
        or door.get("human_blocking")
        or door.get("blocked_by_human")
        or raw_state in {"human_blocked", "person_blocked"}
    ):
        return True
    doors = [d for d in (ws.get("doors") or []) if isinstance(d, Mapping)]
    if bool(ws.get("human_blocking_doorway")) and len(doors) == 1:
        return True
    door_id = str(door.get("id") or "").strip()
    door_opt = door.get("opt")
    for human in (ws.get("humans") or ()):
        if not isinstance(human, Mapping):
            continue
        if not (human.get("blocking_doorway") or human.get("blocking")):
            continue
        h_did = str(human.get("door_id") or human.get("blocking_door_id") or "").strip()
        h_opt = human.get("door_opt", human.get("blocking_door_opt"))
        if door_id and h_did and h_did == door_id:
            return True
        if door_opt is not None and h_opt is not None and h_opt == door_opt:
            return True
    return False


def _is_steep_ramp(obj: Mapping[str, Any]) -> bool:
    if obj.get("nbr9050_ok") is False:
        return True
    slope_pct = obj.get("slope_pct")
    if _is_finite_num(slope_pct) and float(slope_pct) > NBR9050_MAX_RAMP_SLOPE_PCT:  # type: ignore[arg-type]
        return True
    slope_deg = obj.get("slope_deg")
    if _is_finite_num(slope_deg):
        pct = math.tan(math.radians(abs(float(slope_deg)))) * 100.0  # type: ignore[arg-type]
        if pct > NBR9050_MAX_RAMP_SLOPE_PCT:
            return True
    return False


def _door_entry_state(door: Mapping[str, Any]) -> str:
    width_m = _door_observed_width_m(door)
    is_narrow = bool(
        door.get("narrow")
        or door.get("too_narrow")
        or door.get("narrow_for_wheelchair")
        or door.get("wheelchair_passable_width") is False
        or (width_m is not None and width_m < MIN_NAVIGABLE_DOOR_WIDTH_M)
    )
    is_blocking = bool(door.get("blocking") or door.get("blocking_surface_measured"))
    is_glass = bool(
        door.get("glass")
        or door.get("glass_cues")
        or door.get("glass_cues_visible")
        or door.get("glass_barrier_detected")
        or door.get("glass_hypothesis")
        or door.get("glass_detected")
        or str(door.get("kind") or "").strip().lower() == "glass_sliding"
    )
    raw = (
        door.get("state")
        or door.get("opening_status")
        or door.get("opening_state")
        or door.get("aperture_state")
        or door.get("door_status")
    )
    resolved = canonical_pilot_door_state(
        str(raw) if raw is not None else None,
        blocking=is_blocking,
        narrow=is_narrow,
        glass=is_glass,
    )
    if resolved == "open" and bool(door.get("needs_approach")):
        return "uncertain"
    return resolved


def _door_matches_requested_state(cand_state: str, req_state: str) -> bool:
    if req_state in {"", "unspecified", "any"}:
        return True
    if req_state in {"closed", "closed_solid"}:
        return cand_state in {"closed_solid", "closed_glass"} if req_state == "closed" else cand_state == "closed_solid"
    if req_state in {"glass", "closed_glass"}:
        return cand_state == "closed_glass"
    if req_state == "open":
        return cand_state == "open"
    if req_state == "narrow":
        return cand_state == "narrow"
    if req_state == "uncertain":
        return cand_state == "uncertain"
    return False


def _filter_doors(args: Mapping[str, Any], ws: Mapping[str, Any]) -> list[dict[str, Any]]:
    doors = [dict(d) for d in (ws.get("doors") or []) if isinstance(d, Mapping)]
    if not doors:
        return []

    req_id = str(args.get("door_id") or args.get("target_id") or "").strip()
    if req_id:
        doors_with_id = [d for d in doors if d.get("id") is not None]
        if doors_with_id:
            return [d for d in doors_with_id if str(d.get("id")) == req_id]
        opt_match = re.fullmatch(r"(?:door[_-]?)?(\d+)", req_id)
        if opt_match:
            opt_val = int(opt_match.group(1))
            return [d for d in doors if d.get("opt") == opt_val]
        return []

    focus = ws.get("focus") if isinstance(ws.get("focus"), Mapping) else {}
    pending = ws.get("pending") if isinstance(ws.get("pending"), Mapping) else {}
    candidates = list(doors)

    anaphora = str(args.get("anaphora") or "none").strip().lower()
    if anaphora == "this":
        salient_opt = focus.get("salient_door_opt")
        if salient_opt is None and pending.get("door_opt") is not None:
            salient_opt = pending.get("door_opt")
        salient_id = focus.get("salient_door_id")
        if salient_opt is not None:
            candidates = [d for d in candidates if d.get("opt") == salient_opt]
        elif salient_id is not None and any(d.get("id") is not None for d in candidates):
            candidates = [d for d in candidates if str(d.get("id")) == str(salient_id)]
        elif len(candidates) > 1:
            candidates = []
    elif anaphora == "other":
        rejected_opts = set(focus.get("rejected_door_opts") or ())
        if not rejected_opts and focus.get("salient_door_opt") is not None:
            rejected_opts = {focus.get("salient_door_opt")}
        rejected_ids = {str(x) for x in (focus.get("rejected_door_ids") or ()) if x is not None}
        if not rejected_ids and focus.get("salient_door_id") is not None:
            rejected_ids = {str(focus.get("salient_door_id"))}
        if rejected_opts:
            candidates = [d for d in candidates if d.get("opt") not in rejected_opts]
        elif rejected_ids and any(d.get("id") is not None for d in candidates):
            candidates = [d for d in candidates if str(d.get("id")) not in rejected_ids]
        else:
            candidates = []

    option = args.get("option")
    if isinstance(option, int) and not isinstance(option, bool):
        candidates = [d for d in candidates if d.get("opt") == option]

    side = str(args.get("side") or "unspecified").strip().lower()
    if side not in {"", "unspecified"}:
        candidates = [d for d in candidates if str(d.get("side") or "").strip().lower() == side]

    door_state = str(args.get("door_state") or "unspecified").strip().lower()
    if door_state not in {"", "unspecified", "any"}:
        candidates = [
            d for d in candidates
            if _door_matches_requested_state(_door_entry_state(d), door_state)
            or (door_state == "narrow" and _door_is_narrow_width(d))
        ]

    proximity = str(args.get("proximity") or "unspecified").strip().lower()
    if proximity in {"nearest", "farthest"} and len(candidates) > 1:
        dists = [d.get("dist_m", d.get("distance_m")) for d in candidates]
        if all(_is_finite_num(v) for v in dists):
            num_dists = [float(v) for v in dists]  # type: ignore[arg-type]
            ref_d = min(num_dists) if proximity == "nearest" else max(num_dists)
            candidates = [
                d for d, dv in zip(candidates, num_dists)
                if abs(dv - ref_d) + 1e-9 < TIE_BREAK_M
            ]

    return candidates


def _singularize_token(tok: str) -> str:
    if tok in {"corrimoes", "corrimoe", "corrimaos"}:
        return "corrimao"
    if tok in {"balcoes", "balcoe"}:
        return "balcao"
    if tok in {"elevadores", "elevadore"}:
        return "elevador"
    if tok in {"corredores", "corredore"}:
        return "corredor"
    if tok in {"paineis", "painei"}:
        return "painel"
    if len(tok) >= 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _canonical_landmark_token_list(label: str) -> list[str]:
    raw_tokens = [tok for tok in re.findall(r"\w+", _fold_text(label)) if tok not in _QUALIFIER_WORDS]
    if not raw_tokens:
        return []
    singular = [_singularize_token(tok) for tok in raw_tokens]
    joined = " ".join(singular)
    if joined in _BILINGUAL_LANDMARK_EQUIV:
        return [tok for tok in _BILINGUAL_LANDMARK_EQUIV[joined].split() if tok not in _LANDMARK_STOPWORDS]

    # Longest-match multi-word phrase normalization (e.g. "sala de descanso", "area de servico", "emergency exit")
    phrase_out: list[str] = []
    idx = 0
    n = len(singular)
    while idx < n:
        matched_span = 0
        matched_val = ""
        for span in (3, 2):
            if idx + span <= n:
                cand = " ".join(singular[idx : idx + span])
                if cand in _BILINGUAL_LANDMARK_EQUIV:
                    matched_span = span
                    matched_val = _BILINGUAL_LANDMARK_EQUIV[cand]
                    break
        if matched_span > 0:
            phrase_out.extend(sub for sub in matched_val.split() if sub not in _LANDMARK_STOPWORDS)
            idx += matched_span
        else:
            tok = singular[idx]
            if tok not in _LANDMARK_STOPWORDS:
                mapped = _BILINGUAL_LANDMARK_EQUIV.get(tok, tok)
                phrase_out.extend(sub for sub in mapped.split() if sub not in _LANDMARK_STOPWORDS)
            idx += 1

    if not phrase_out:
        return []
    phrase_joined = " ".join(phrase_out)
    if phrase_joined in _BILINGUAL_LANDMARK_EQUIV:
        return [tok for tok in _BILINGUAL_LANDMARK_EQUIV[phrase_joined].split() if tok not in _LANDMARK_STOPWORDS]
    return phrase_out


def _canonical_landmark_tokens(label: str) -> str:
    return " ".join(_canonical_landmark_token_list(label))


def _label_alternatives(text: str) -> list[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    parts = [p.strip() for p in re.split(r"[/|;]+", raw) if p.strip()]
    if len(parts) > 1:
        return [raw, *parts]
    return [raw]


def landmark_matches_query(lm: Mapping[str, Any], raw_label: str) -> bool:
    """Match an observed landmark/ramp dict against a PT-BR or EN query using whole-token synonyms."""
    q_tokens = _canonical_landmark_token_list(raw_label)
    if not q_tokens:
        return False
    q_set = set(q_tokens)
    raw_aliases = lm.get("aliases") or lm.get("label_aliases") or ()
    labels = [str(lm.get("label") or lm.get("name") or ""), *(str(a) for a in raw_aliases if a)]
    for item in labels:
        for alt in _label_alternatives(item):
            i_tokens = _canonical_landmark_token_list(alt)
            if not i_tokens:
                continue
            i_set = set(i_tokens)
            if q_set <= i_set or i_set <= q_set:
                return True
    return False


_landmark_matches_query = landmark_matches_query


def resolve_grounded_place(query: str, world_state: Mapping[str, Any] | Any) -> list[dict[str, Any]]:
    """Resolve a place ID or bilingual indoor room synonym strictly against observed <world_state>.places."""
    ws_dict = _to_mapping(world_state)
    req_place = str(query or "").strip()
    if not req_place:
        return []
    places = [dict(p) for p in (ws_dict.get("places") or []) if isinstance(p, Mapping) and p.get("id")]
    if not places:
        return []

    # 1. Exact target_id match (case-sensitive, then case-insensitive)
    exact = [p for p in places if str(p.get("id")) == req_place]
    if exact:
        return exact
    req_cf = req_place.casefold()
    ci_exact = [p for p in places if str(p.get("id") or "").casefold() == req_cf]
    if ci_exact:
        return ci_exact

    # 2. Grounded bilingual room/landmark synonym match (every query token must be supported by the place)
    q_tokens = _canonical_landmark_token_list(req_place)
    if not q_tokens:
        return []
    q_set = set(q_tokens)
    matched: list[dict[str, Any]] = []
    for place in places:
        raw_aliases = place.get("aliases") or ()
        texts = [
            str(place.get("name") or ""),
            str(place.get("room_type") or ""),
            *(str(a) for a in raw_aliases if a),
        ]
        hit = False
        for txt in texts:
            for alt in _label_alternatives(txt):
                i_tokens = _canonical_landmark_token_list(alt)
                if i_tokens and q_set <= set(i_tokens):
                    hit = True
                    break
            if hit:
                break
        if hit:
            matched.append(place)
    return matched


def _filter_landmarks(args: Mapping[str, Any], ws: Mapping[str, Any]) -> list[dict[str, Any]]:
    landmarks = [dict(lm) for lm in (ws.get("landmarks") or []) if isinstance(lm, Mapping)]
    ramps = [dict(r) for r in (ws.get("ramps") or []) if isinstance(r, Mapping)]
    seen_ids = {str(lm.get("id")) for lm in landmarks if lm.get("id") is not None}
    combined = list(landmarks)
    for idx, ramp in enumerate(ramps, start=1):
        rid = str(ramp.get("id") or f"ramp-{idx}")
        if rid not in seen_ids:
            entry = dict(ramp)
            entry.setdefault("label", "rampa")
            entry.setdefault("aliases", ["rampa", "ramp"])
            combined.append(entry)
    if not combined:
        return []

    req_id = str(args.get("target_id") or args.get("landmark_id") or "").strip()
    if req_id:
        lms_with_id = [lm for lm in combined if lm.get("id") is not None]
        if lms_with_id:
            by_id = [lm for lm in lms_with_id if str(lm.get("id")) == req_id]
            if by_id:
                return by_id
            # Fall back to option/label match only when req_id did not match any known ID and landmarks have no id
            return []
        opt_match = re.fullmatch(r"(?:lm[_-]?)?(\d+)", req_id)
        if opt_match:
            opt_val = int(opt_match.group(1))
            return [lm for lm in combined if lm.get("opt") == opt_val]
        return [lm for lm in combined if _landmark_matches_query(lm, req_id)]

    label = str(args.get("label") or "").strip()
    if not label:
        return []
    candidates = [lm for lm in combined if _landmark_matches_query(lm, label)]
    if not candidates:
        return []

    focus = ws.get("focus") if isinstance(ws.get("focus"), Mapping) else {}
    anaphora = str(args.get("anaphora") or "none").strip().lower()
    if anaphora == "this":
        sal_opt = focus.get("salient_landmark_opt")
        sal_id = focus.get("salient_landmark_id")
        if sal_opt is not None:
            candidates = [lm for lm in candidates if lm.get("opt") == sal_opt]
        elif sal_id is not None and any(lm.get("id") is not None for lm in candidates):
            candidates = [lm for lm in candidates if str(lm.get("id")) == str(sal_id)]
        elif len(candidates) > 1:
            candidates = []
    elif anaphora == "other":
        sal_opt = focus.get("salient_landmark_opt")
        sal_id = focus.get("salient_landmark_id")
        if sal_opt is not None:
            candidates = [lm for lm in candidates if lm.get("opt") != sal_opt]
        elif sal_id is not None and any(lm.get("id") is not None for lm in candidates):
            candidates = [lm for lm in candidates if str(lm.get("id")) != str(sal_id)]
        else:
            candidates = []

    option = args.get("option")
    if isinstance(option, int) and not isinstance(option, bool):
        candidates = [lm for lm in candidates if lm.get("opt") == option]

    side = str(args.get("side") or "unspecified").strip().lower()
    if side not in {"", "unspecified"}:
        candidates = [lm for lm in candidates if str(lm.get("side") or "").strip().lower() == side]

    proximity = str(args.get("proximity") or "unspecified").strip().lower()
    if proximity in {"nearest", "farthest"} and len(candidates) > 1:
        dists = [lm.get("dist_m", lm.get("distance_m")) for lm in candidates]
        if all(_is_finite_num(v) for v in dists):
            num_dists = [float(v) for v in dists]  # type: ignore[arg-type]
            ref_d = min(num_dists) if proximity == "nearest" else max(num_dists)
            candidates = [
                lm for lm, dv in zip(candidates, num_dists)
                if abs(dv - ref_d) + 1e-9 < TIE_BREAK_M
            ]

    return candidates


def _move_targets_steep_ramp(args: Mapping[str, Any], ws: Mapping[str, Any]) -> bool:
    direction = _fold_text(str(args.get("direction") or ""))
    mapped_side = _MOVE_DIR_TO_SIDE.get(direction)
    if not mapped_side:
        return False
    raw_dist = args.get("distance_m")
    move_dist = float(raw_dist) if _is_finite_num(raw_dist) else 1.0  # type: ignore[arg-type]

    for key in ("ramp", "terrain"):
        obj = ws.get(key)
        if isinstance(obj, Mapping) and _is_steep_ramp(obj):
            obj_side = str(obj.get("side") or "front").strip().lower()
            if obj_side == mapped_side or (mapped_side == "front" and bool(obj.get("on_path") or obj.get("ahead"))):
                return True

    ramp_entries: list[Mapping[str, Any]] = []
    for r in (ws.get("ramps") or ()):
        if isinstance(r, Mapping):
            ramp_entries.append(r)
    for lm in (ws.get("landmarks") or ()):
        if isinstance(lm, Mapping) and _is_steep_ramp(lm):
            ramp_entries.append(lm)

    for r in ramp_entries:
        if not _is_steep_ramp(r):
            continue
        if mapped_side == "front" and bool(r.get("on_path") or r.get("ahead")):
            return True
        r_side = str(r.get("side") or "").strip().lower()
        if r_side == mapped_side or (not r_side and mapped_side == "front" and r.get("source") == "rgbd_geometric_fusion"):
            r_dist = r.get("dist_m", r.get("distance_m", r.get("depth_m")))
            if r_dist is None or not _is_finite_num(r_dist):
                return True
            if float(r_dist) <= max(move_dist + 0.5, 2.5):  # type: ignore[arg-type]
                return True
    return False


def _place_targets_steep_ramp(place: Mapping[str, Any], ws: Mapping[str, Any]) -> bool:
    if _is_steep_ramp(place):
        return True
    pid = str(place.get("id") or "").strip()
    if pid:
        linked = [
            r for r in (ws.get("ramps") or ())
            if isinstance(r, Mapping) and str(r.get("place_id") or "").strip() == pid
        ]
        if linked and all(_is_steep_ramp(r) for r in linked):
            return True
    return False


def _reject(lang: str, reason: str, pt_msg: str, en_msg: str) -> GroundingGateResult:
    msg = en_msg if lang == "en-US" else pt_msg
    return GroundingGateResult(
        allowed=False,
        tool_name="clarify",
        arguments={"question": msg},
        reason=reason,
        message=msg,
    )


def enforce_grounding_gate(
    tool_name: str,
    args: Mapping[str, Any] | Any,
    world_state: Mapping[str, Any] | Any,
) -> GroundingGateResult:
    """Deterministic <world_state> precondition & grounding gate before accepting LLM motion.

    Enforces:
    1. Never blocks ``stop`` or read-only / conversational tools.
    2. ``'estop_latched'``: blocks any motion tool when emergency stop is latched.
    3. ``'manual_door_interlock'``: blocks unrelated base motion during active physical handle stages.
    4. ``'ungrounded_target'``: blocks actions referencing non-existent doors, landmarks, places, or detours.
    5. ``'door_not_open'``: blocks ``cross_door`` whenever targeted doorway state is not ``'open'``
       (e.g. ``'closed_glass'``, ``'closed_solid'``, ``'narrow'``, or ``'uncertain'``).
    """
    name = str(tool_name or "").strip()
    args_dict = _to_mapping(args)
    ws_dict = _to_mapping(world_state)
    lang = _resolve_lang(ws_dict)

    # L0 STOP and non-actuating conversational/read-only tools are never blocked.
    if name == "stop" or name in {
        "chat",
        "clarify",
        "cancel_clarification",
        "query_visible_doors",
        "describe_scene",
        "query_sensors",
        "query_map",
        "observe_map",
        "export_3d_map",
    }:
        return GroundingGateResult(allowed=True, tool_name=name, arguments=args_dict)

    estop = _extract_estop(ws_dict)
    pending = ws_dict.get("pending") if isinstance(ws_dict.get("pending"), Mapping) else {}
    focus = ws_dict.get("focus") if isinstance(ws_dict.get("focus"), Mapping) else {}

    if name == "assist_door":
        choice = str(args_dict.get("choice") or "").strip()
        if choice in {"status", "cancel"}:
            return GroundingGateResult(allowed=True, tool_name=name, arguments=args_dict)
        if estop and choice in PHYSICAL_ASSIST_MOTION_CHOICES:
            return _reject(
                lang,
                "estop_latched",
                "A parada de emergência está ativa na cadeira; libere o controle antes de solicitar movimentação.",
                "Emergency stop is latched on the wheelchair; please release stop before requesting motion.",
            )
        doors = [d for d in (ws_dict.get("doors") or []) if isinstance(d, Mapping)]
        req_id = str(args_dict.get("door_id") or args_dict.get("target_id") or "").strip()
        if req_id:
            pending_tid = str(pending.get("target_id") or pending.get("door_id") or "").strip()
            if req_id != pending_tid and not _filter_doors({"door_id": req_id}, ws_dict):
                return _reject(
                    lang,
                    "ungrounded_target",
                    "Essa porta não consta nas observações atuais dos sensores. Qual porta visível você deseja verificar?",
                    "That doorway is not present in my current sensor observations. Which visible doorway would you like to check?",
                )
        else:
            has_manual_target = bool(
                (pending.get("type") == "manual_door" and (pending.get("target_id") or pending.get("door_opt") is not None))
                or focus.get("salient_door_opt") is not None
                or focus.get("salient_door_id")
                or len(doors) == 1
            )
            if not has_manual_target:
                return _reject(
                    lang,
                    "ungrounded_target",
                    "Não há porta selecionada para assistência nos sensores atuais. Qual porta você deseja verificar?",
                    "There is no doorway selected for assistance in my current sensors. Which doorway would you like to check?",
                )
        return GroundingGateResult(allowed=True, tool_name=name, arguments=args_dict)

    if estop and name in MOTION_TOOL_NAMES:
        return _reject(
            lang,
            "estop_latched",
            "A parada de emergência está ativa na cadeira; libere o controle antes de iniciar movimento.",
            "Emergency stop is latched on the wheelchair; please release stop before starting movement.",
        )

    if (
        pending.get("type") == "manual_door"
        and str(pending.get("stage") or "") in ACTIVE_PHYSICAL_HANDLE_STAGES
        and name in MOTION_TOOL_NAMES
    ):
        return _reject(
            lang,
            "manual_door_interlock",
            "A assistência física ao puxador está ativa na cadeira; cancele ou recolha o braço antes de outro movimento.",
            "Physical door-handle assistance is active on the wheelchair; please cancel or release the handle before moving.",
        )

    if name in {"move_relative", "backward"}:
        if _extract_single_lidar_or_real_chair(ws_dict) and _is_reverse_move(name, args_dict):
            return _reject(
                lang,
                "single_lidar_reverse_blocked",
                "Ré bloqueada por segurança: com LiDAR único 360° o cone traseiro fica ocluído pelo encosto da cadeira. Posso girar 180° para seguir de frente se você confirmar.",
                "Reverse motion is blocked for safety: with a single 360° LiDAR, the rear cone is occluded by the wheelchair backrest. I can rotate 180° to drive forward with clear frontal coverage if you confirm.",
            )
        if _move_targets_steep_ramp(args_dict, ws_dict):
            return _reject(
                lang,
                "steep_ramp_blocked",
                "Movimento bloqueado por segurança: há uma rampa íngreme fora do limite NBR 9050 (8,33%) na direção solicitada.",
                "Movement blocked for safety: there is a steep ramp exceeding the NBR 9050 (8.33%) slope limit in the requested direction.",
            )
        return GroundingGateResult(allowed=True, tool_name=name, arguments=args_dict)

    if name in {"approach_door", "cross_door"}:
        matched_doors = _filter_doors(args_dict, ws_dict)
        if not matched_doors and name == "cross_door" and str(args_dict.get("door_state") or "").strip().lower() == "open":
            relaxed_args = {**args_dict, "door_state": "unspecified"}
            relaxed = _filter_doors(relaxed_args, ws_dict)
            raw_open_blocked = [
                d for d in relaxed
                if str(d.get("state") or "").strip().lower() in {"open", "open_confirmed", "open_measured", "confirmed_open", "open_passage"}
                and (_door_is_narrow_width(d) or _door_human_blocked(d, ws_dict) or bool(d.get("needs_approach")) or bool(d.get("glass_hypothesis")))
            ]
            if raw_open_blocked:
                matched_doors = raw_open_blocked
        if not matched_doors:
            return _reject(
                lang,
                "ungrounded_target",
                "Não encontrei essa porta nas leituras atuais da câmera e do LiDAR. Posso observar o ambiente antes de mover a cadeira?",
                "I do not see that doorway in my current camera and LiDAR readings. Would you like me to observe the area before moving the wheelchair?",
            )
        if name == "cross_door":
            if len(matched_doors) == 1:
                door = matched_doors[0]
                if _door_is_narrow_width(door):
                    w = _door_observed_width_m(door)
                    w_txt = f"{w:.2f} m" if w is not None else "< 0.80 m"
                    return _reject(
                        lang,
                        "narrow_door_blocked",
                        f"Travessia bloqueada por segurança: o vão medido ({w_txt}) é menor que 0,80 m para a largura de 0,75 m da cadeira. Solicite auxílio humano ou escolha uma rota alternativa.",
                        f"Crossing blocked for safety: the measured doorway width ({w_txt}) is narrower than the 0.80 m clearance required for the 0.75 m wheelchair footprint. Please request human assistance or choose an alternative route.",
                    )
                if _door_human_blocked(door, ws_dict):
                    return _reject(
                        lang,
                        "human_blocking_doorway",
                        "Travessia bloqueada por segurança: há uma pessoa obstruindo o vão dessa porta. Aguarde a passagem ficar livre ou peça licença antes de atravessar.",
                        "Crossing blocked for safety: a person is currently blocking that doorway. Please wait until the threshold is clear before crossing.",
                    )
                st = _door_entry_state(door)
                if st != "open":
                    if st == "narrow":
                        return _reject(
                            lang,
                            "door_not_open",
                            "O vão dessa porta é estreito demais para a largura de segurança da cadeira; avise se precisar de auxílio humano. Posso me aproximar a 1,5 m da porta sem atravessar?",
                            "That doorway is too narrow for the wheelchair safety envelope; let me know if you need human assistance. I can position myself 1.5 m in front of the doorway without crossing if you confirm.",
                        )
                    if st == "closed_glass":
                        return _reject(
                            lang,
                            "door_not_open",
                            "Não posso atravessar uma porta de vidro fechada por segurança; avise se precisar de auxílio para abri-la. Posso me aproximar a 1,5 m da porta?",
                            "I cannot cross a closed glass doorway safely; let me know if you need help opening it. I can position myself 1.5 m in front of the doorway if you confirm.",
                        )
                    if st == "closed_solid":
                        return _reject(
                            lang,
                            "door_not_open",
                            "Não posso atravessar uma porta fechada com a cadeira; avise se precisar de auxílio para abri-la. Posso me aproximar a 1,5 m da porta?",
                            "I cannot drive the wheelchair through a closed doorway; let me know if you need help opening it. I can position myself 1.5 m in front of the doorway if you confirm.",
                        )
                    return _reject(
                        lang,
                        "door_not_open",
                        "A abertura dessa porta ainda não está confirmada pelos sensores. Posso me aproximar a 1,5 m da porta para verificar com a câmera e o LiDAR?",
                        "That doorway is not confirmed open by my sensors yet. I can approach 1.5 m in front of the doorway to check with my camera and LiDAR if you confirm.",
                    )
            else:
                if all(_door_is_narrow_width(d) for d in matched_doors):
                    return _reject(
                        lang,
                        "narrow_door_blocked",
                        "Todas as portas compatíveis têm vão abaixo de 0,80 m para a largura de segurança da cadeira; não posso atravessar.",
                        "All matching doorways are narrower than the 0.80 m wheelchair safety clearance; I cannot cross them.",
                    )
                if all(_door_human_blocked(d, ws_dict) for d in matched_doors):
                    return _reject(
                        lang,
                        "human_blocking_doorway",
                        "As portas compatíveis estão obstruídas por pessoas no momento; aguarde a passagem ficar livre.",
                        "All matching doorways are currently blocked by people; please wait until a passage is clear.",
                    )
                cand_states = [_door_entry_state(d) for d in matched_doors]
                if all(st != "open" for st in cand_states):
                    return _reject(
                        lang,
                        "door_not_open",
                        "Nenhuma das portas compatíveis está confirmada aberta nos sensores atuais. Posso me aproximar a 1,5 m de uma delas ou solicitar ajuda?",
                        "None of the matching doorways is confirmed open in my current sensors. Would you like me to approach 1.5 m in front of one or request help?",
                    )
                if all(
                    _door_is_narrow_width(d) or _door_human_blocked(d, ws_dict) or _door_entry_state(d) != "open"
                    for d in matched_doors
                ):
                    return _reject(
                        lang,
                        "door_not_open",
                        "Nenhuma das portas compatíveis está livre e segura para travessia no momento (vão estreito, fechado ou obstruído por pessoa).",
                        "None of the matching doorways is clear and safe to cross right now (narrow width, closed, or obstructed by a person).",
                    )
        return GroundingGateResult(allowed=True, tool_name=name, arguments=args_dict)

    if name == "navigate_to_landmark":
        matched_lms = _filter_landmarks(args_dict, ws_dict)
        if not matched_lms:
            return _reject(
                lang,
                "ungrounded_target",
                "Não localizei esse objeto nas observações atuais dos sensores. Posso observar o ambiente com a câmera antes de deslocar a cadeira?",
                "I have not localized that object in my current sensor observations. Would you like me to inspect the scene with my camera before moving the wheelchair?",
            )
        if (len(matched_lms) == 1 and _is_steep_ramp(matched_lms[0])) or (
            len(matched_lms) > 1 and all(_is_steep_ramp(lm) for lm in matched_lms)
        ):
            return _reject(
                lang,
                "steep_ramp_blocked",
                "Não posso navegar até essa rampa porque a inclinação excede o limite seguro NBR 9050 (8,33%). Deseja usar uma rota alternativa?",
                "I cannot navigate onto that ramp because its slope exceeds the safe NBR 9050 limit (8.33%). Would you like an alternative route?",
            )
        return GroundingGateResult(allowed=True, tool_name=name, arguments=args_dict)

    if name == "navigate_to_place":
        req_place = str(args_dict.get("target_id") or args_dict.get("place_id") or args_dict.get("place") or "").strip()
        matched_places = resolve_grounded_place(req_place, ws_dict)
        if not matched_places:
            return _reject(
                lang,
                "ungrounded_target",
                "Esse local não consta no mapa semântico atual da cadeira. Deseja consultar os locais mapeados primeiro?",
                "That place is not registered in the wheelchair semantic map yet. Would you like me to list the mapped places first?",
            )
        if len(matched_places) > 1:
            return _reject(
                lang,
                "ungrounded_target",
                "Há mais de um local mapeado compatível com esse nome. Pode especificar qual local do mapa você deseja?",
                "Multiple mapped places match that name. Could you specify which mapped place you would like?",
            )
        chosen_place = matched_places[0]
        if _place_targets_steep_ramp(chosen_place, ws_dict):
            return _reject(
                lang,
                "steep_ramp_blocked",
                "Não posso navegar até essa rampa porque a inclinação excede o limite NBR 9050 (8,33%). Posso buscar uma rota acessível alternativa.",
                "I cannot navigate to that ramp because its slope exceeds the NBR 9050 limit (8.33%). I can look for an accessible alternative route.",
            )
        resolved_args = dict(args_dict)
        resolved_args["target_id"] = str(chosen_place["id"])
        return GroundingGateResult(allowed=True, tool_name=name, arguments=resolved_args)

    if name == "resume_navigation":
        req_detour = str(args_dict.get("target_id") or "").strip()
        valid_detour = str(pending.get("target_id") or pending.get("id") or "").strip()
        if not req_detour or pending.get("type") != "detour" or req_detour != valid_detour:
            return _reject(
                lang,
                "ungrounded_target",
                "Não há desvio de navegação pendente com esse identificador na cadeira. Pode informar o destino desejado?",
                "There is no pending navigation detour matching that identifier on the wheelchair. Could you state your desired destination?",
            )
        return GroundingGateResult(allowed=True, tool_name=name, arguments=args_dict)

    return GroundingGateResult(allowed=True, tool_name=name, arguments=args_dict)
