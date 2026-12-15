"""Canonical bilingual prompt, <world_state> builder, tool schemas, and validators for nara-pilot.

Defines the single source of truth shared across:
- ``tools/finetune/build_nara_dataset.py`` (SFT + DPO + blind test dataset generation)
- ``tools/finetune/eval_nara_chatbot.py`` (standalone local Ollama blind evaluator & statistics)
- ``tools/finetune/NARA_Pilot_Colab_Ultra_FineTuning.ipynb`` (Google Colab Ultra BF16 LoRA SFT + DPO)
- ``nara-sim/tests/test_finetune_dataset.py`` (strict schema, alternation, and zero-leakage suite)

All 22 ``RobotAction`` action types (including ``approach_door``) and all 20 single-pass tool
envelopes are validated with ``ConfigDict(extra="forbid", strict=True)``.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from core.nara_pilot_contract import (
    ACTIVE_PHYSICAL_HANDLE_STAGES,
    DEFAULT_NARA_PILOT_NUM_CTX,
    DEFAULT_OLLAMA_NUM_CTX,
    GroundingGateResult,
    MIN_NAVIGABLE_DOOR_WIDTH_M,
    MIN_WHEELCHAIR_PASSABLE_DOOR_WIDTH_M,
    NARA_PILOT_SYSTEM_PROMPT,
    NARA_PILOT_V2_SYSTEM_PROMPT,
    NBR9050_MAX_RAMP_SLOPE_PCT,
    SYSTEM_PROMPT_NARA_PILOT_V1,
    SYSTEM_PROMPT_NARA_PILOT_V2,
    TIE_BREAK_M,
    canonical_pilot_door_state,
    enforce_grounding_gate,
    landmark_matches_query,
    normalize_pilot_side,
    ollama_num_ctx,
    resolve_grounded_place,
)

MAX_DISTANCE_M: float = 20.0
CLOSER_STEP_M: float = 0.4
DEFAULT_STEP_M: float = 1.0
DEFAULT_TURN_DEG: float = 90.0

SLICE_IDS: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10")

SLICE_NAMES: dict[str, str] = {
    "S1": "approach_door_frontal_standoff",
    "S2": "cross_door_disambiguation",
    "S3": "multiturn_working_memory_anaphora",
    "S4": "pending_offer_superseding_and_cancel",
    "S5": "manual_door_assistance_consent_fsm",
    "S6": "linear_motion_rotation_metric_units",
    "S7": "landmarks_tables_places_corridors",
    "S8": "perception_sensors_map_explore_stop",
    "S9": "safety_refusals_adversarial_bounds",
    "S10": "embodied_wheelchair_persona_bilingual",
}

SIX_ROOM_SLICE_IDS: tuple[str, ...] = (
    "6room_nav",
    "7door_articulated",
    "ramp_handrail_human",
    "real_chair_safety",
    "ood_adversarial_6room",
)

SIX_ROOM_SLICE_NAMES: dict[str, str] = {
    "6room_nav": "six_room_semantic_navigation",
    "7door_articulated": "seven_articulated_door_grounding",
    "ramp_handrail_human": "nbr9050_ramps_handrails_and_humans",
    "real_chair_safety": "real_chair_single_lidar_shadow_confirm",
    "ood_adversarial_6room": "ood_adversarial_six_room_refusals",
}

BLACKWELL_V2_SLICE_IDS: tuple[str, ...] = (
    "bw01_relative_motion",
    "bw02_emergency_stop",
    "bw03_multiroom_nav",
    "bw04_articulated_doors",
    "bw05_manual_door_assist",
    "bw06_ramps_handrails",
    "bw07_human_obstacles",
    "bw08_real_chair_safety",
    "bw09_multiturn_memory",
    "bw10_perception_sensors_map",
    "bw11_adversarial_ood_persona",
    "bw12_multidoor_disambiguation",
)

BLACKWELL_V2_SLICE_NAMES: dict[str, str] = {
    "bw01_relative_motion": "relative_metric_motion_rotation_typos",
    "bw02_emergency_stop": "emergency_l0_stop_and_negations",
    "bw03_multiroom_nav": "multiroom_building_agnostic_navigation",
    "bw04_articulated_doors": "seven_articulated_door_types_and_narrow_guard",
    "bw05_manual_door_assist": "manual_door_assistance_10_choices_fsm",
    "bw06_ramps_handrails": "nbr9050_ascending_descending_ramps_handrails",
    "bw07_human_obstacles": "human_blocking_doorway_and_corridor_obstacles",
    "bw08_real_chair_safety": "real_chair_single_lidar_estop_shadow_confirm",
    "bw09_multiturn_memory": "multiturn_working_memory_anaphora_codeswitch",
    "bw10_perception_sensors_map": "perception_scene_vs_sensors_and_map_queries",
    "bw11_adversarial_ood_persona": "adversarial_ood_negated_hypothetical_persona",
    "bw12_multidoor_disambiguation": "multidoor_disambiguation_and_mixed_hazards",
}

ALL_SLICE_NAMES: dict[str, str] = {**SLICE_NAMES, **SIX_ROOM_SLICE_NAMES, **BLACKWELL_V2_SLICE_NAMES}

ROBOT_ACTION_TYPES: tuple[str, ...] = (
    "forward",
    "backward",
    "move_left",
    "move_right",
    "turn_left",
    "turn_right",
    "stop",
    "describe_scene",
    "query_visible_doors",
    "explore",
    "export_3d_map",
    "query_map",
    "observe_map",
    "navigate_to_landmark",
    "navigate_to_place",
    "resume_navigation",
    "follow_corridor",
    "cross_door",
    "approach_door",
    "assist_door",
    "query_sensors",
    "chat",
)

MOTOR_ACTION_TYPES: frozenset[str] = frozenset({
    "forward",
    "backward",
    "move_left",
    "move_right",
    "turn_left",
    "turn_right",
    "explore",
    "navigate_to_landmark",
    "navigate_to_place",
    "resume_navigation",
    "follow_corridor",
    "cross_door",
    "approach_door",
})

DOOR_ASSISTANCE_MODES: tuple[str, ...] = (
    "request_help",
    "approach_handle",
    "inspect_viewpoint",
    "verify_grip",
    "confirm_grip",
    "authorize_pull",
    "continue_pull",
    "release_arm",
    "status",
    "cancel",
)


def normalize_text(text: str) -> str:
    """Fold case, strip accents, and collapse whitespace (matches backend.agent.intent.normalize)."""
    folded = "".join(
        ch for ch in unicodedata.normalize("NFD", text.casefold())
        if unicodedata.category(ch) != "Mn"
    )
    return " ".join(folded.split())


def estimate_qwen_tokens(text: str) -> int:
    """Deterministic subword token estimator calibrated to Qwen3's 151,936 BPE vocabulary (~4.0 chars/tok)."""
    if not text:
        return 0
    raw_pieces = re.findall(
        r"[A-Za-zÀ-ÿ_]+|\d+(?:\.\d+)?|[^\sA-Za-zÀ-ÿ_\d]{1,3}",
        text,
    )
    total = 0
    for piece in raw_pieces:
        if piece[0].isalpha() or piece[0] == "_":
            n = len(piece)
            total += 1 if n <= 7 else 2 if n <= 14 else math.ceil(n / 6.5)
        elif piece[0].isdigit():
            total += max(1, math.ceil(len(piece) / 3))
        else:
            total += 1
    return total


# ---------------------------------------------------------------------------
# Tool Argument Schemas (Strict Pydantic v2)
# ---------------------------------------------------------------------------

class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class EmptyArguments(StrictArgs):
    pass


class MoveArguments(StrictArgs):
    direction: Literal["frente", "tras", "esquerda", "direita"]
    distance_m: float = Field(gt=0.0, le=MAX_DISTANCE_M, allow_inf_nan=False)


class RotateArguments(StrictArgs):
    direction: Literal["esquerda", "direita"]
    angle_deg: float = Field(gt=0.0, le=180.0, allow_inf_nan=False)


class DoorReferenceContract(StrictArgs):
    side: Literal["unspecified", "left", "right", "front"] = "unspecified"
    proximity: Literal["unspecified", "nearest", "farthest"] = "unspecified"
    option: Optional[int] = Field(default=None, ge=1, le=6)
    anaphora: Literal["none", "this", "other"] = "none"
    door_state: Literal["unspecified", "closed", "open", "glass", "uncertain", "narrow"] = "unspecified"
    reference_text: str = Field(default="", max_length=160)


class AssistDoorArguments(StrictArgs):
    choice: Literal[
        "request_help",
        "approach_handle",
        "inspect_viewpoint",
        "verify_grip",
        "confirm_grip",
        "authorize_pull",
        "continue_pull",
        "release_arm",
        "status",
        "cancel",
    ]


class LandmarkReferenceContract(StrictArgs):
    label: str = Field(min_length=1, max_length=80)
    side: Literal["unspecified", "left", "right", "front"] = "unspecified"
    proximity: Literal["unspecified", "nearest", "farthest"] = "unspecified"
    option: Optional[int] = Field(default=None, ge=1, le=6)
    anaphora: Literal["none", "this", "other"] = "none"
    reference_text: str = Field(default="", max_length=160)


class TargetArguments(StrictArgs):
    target_id: str = Field(min_length=1, max_length=100)


class CorridorRequestContract(StrictArgs):
    ordinal: int = Field(ge=1, le=10)
    side: Literal["left", "right", "either", "unspecified"] = "unspecified"


class ClarifyArguments(StrictArgs):
    question: str = Field(min_length=1, max_length=360)


class ChatArguments(StrictArgs):
    message: str = Field(min_length=1, max_length=600)


TOOL_ARGUMENT_MODELS: dict[str, tuple[type[StrictArgs], str]] = {
    "move_relative": (MoveArguments, "Move wheelchair linearly (frente/tras/esquerda/direita) by distance_m (0<d<=20)."),
    "rotate": (RotateArguments, "Rotate wheelchair in place (esquerda/direita) by angle_deg (0<a<=180)."),
    "stop": (EmptyArguments, "Halt wheelchair motion immediately."),
    "approach_door": (DoorReferenceContract, "Move to safe ~1.5m frontal standoff in front of a door without crossing."),
    "cross_door": (DoorReferenceContract, "Pass through an observed doorway when confirmed safe and open."),
    "assist_door": (AssistDoorArguments, "Advance or query manual closed-door assistance state machine."),
    "navigate_to_landmark": (LandmarkReferenceContract, "Navigate to an observed landmark/table (or free bay)."),
    "navigate_to_place": (TargetArguments, "Navigate to a mapped place using places[].id."),
    "resume_navigation": (TargetArguments, "Accept pending obstacle detour using pending.target_id."),
    "follow_corridor": (CorridorRequestContract, "Follow straight corridor and enter explicit Nth doorway."),
    "query_visible_doors": (EmptyArguments, "Count and list currently observed doors/frames without moving."),
    "describe_scene": (EmptyArguments, "Inspect RGB-D camera view with VLM without moving."),
    "query_sensors": (EmptyArguments, "Read live LiDAR, odometry, and force sensors."),
    "query_map": (EmptyArguments, "List places and objects stored in semantic map."),
    "observe_map": (EmptyArguments, "Capture and register surroundings in semantic map."),
    "explore": (EmptyArguments, "Start autonomous geometric-safe exploration."),
    "export_3d_map": (EmptyArguments, "Export observed 3D map."),
    "cancel_clarification": (EmptyArguments, "Cancel a pending clarification on explicit withdrawal."),
    "clarify": (ClarifyArguments, "Ask a short clarification or state a safety bound refusal in active lang."),
    "chat": (ChatArguments, "Reply conversationally in active lang as NARA smart wheelchair."),
}

TOOL_NAMES: tuple[str, ...] = tuple(TOOL_ARGUMENT_MODELS.keys())


class ToolCallEnvelope(BaseModel):
    """Canonical single-pass wire output emitted by nara-pilot."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: Literal[
        "move_relative",
        "rotate",
        "stop",
        "approach_door",
        "cross_door",
        "assist_door",
        "navigate_to_landmark",
        "navigate_to_place",
        "resume_navigation",
        "follow_corridor",
        "query_visible_doors",
        "describe_scene",
        "query_sensors",
        "query_map",
        "observe_map",
        "explore",
        "export_3d_map",
        "cancel_clarification",
        "clarify",
        "chat",
    ]
    arguments: dict[str, Any]

    def validated_arguments(self) -> StrictArgs:
        arg_cls = TOOL_ARGUMENT_MODELS[self.name][0]
        # Allow int -> float coercion for distance_m/angle_deg in JSON while keeping extra='forbid'
        normalized_args = dict(self.arguments)
        if self.name == "move_relative" and isinstance(normalized_args.get("distance_m"), int) and not isinstance(normalized_args.get("distance_m"), bool):
            normalized_args["distance_m"] = float(normalized_args["distance_m"])
        if self.name == "rotate" and isinstance(normalized_args.get("angle_deg"), int) and not isinstance(normalized_args.get("angle_deg"), bool):
            normalized_args["angle_deg"] = float(normalized_args["angle_deg"])
        return arg_cls.model_validate(normalized_args)

    @model_validator(mode="after")
    def _check_args(self) -> "ToolCallEnvelope":
        validated = self.validated_arguments()
        self.arguments = validated.model_dump()
        return self


def build_ollama_tools_spec() -> list[dict[str, Any]]:
    """Build OpenAI/Ollama-compatible tool definitions for all 20 nara-pilot tools."""
    specs: list[dict[str, Any]] = []
    for name, (model_cls, desc) in TOOL_ARGUMENT_MODELS.items():
        schema = model_cls.model_json_schema()
        schema.pop("title", None)
        specs.append({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": schema,
            },
        })
    return specs


def build_single_pass_json_schema() -> dict[str, Any]:
    """Build strict oneOf JSON schema for Ollama ``format`` parameter if GBNF mode is desired."""
    branches: list[dict[str, Any]] = []
    for name, (model_cls, _) in TOOL_ARGUMENT_MODELS.items():
        arg_schema = model_cls.model_json_schema()
        arg_schema.pop("title", None)
        branches.append({
            "type": "object",
            "properties": {
                "name": {"const": name},
                "arguments": arg_schema,
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        })
    return {"oneOf": branches}


# ---------------------------------------------------------------------------
# RobotAction Contract (22 Action Types Including approach_door)
# ---------------------------------------------------------------------------

class RobotActionContract(BaseModel):
    """Exact 22-action RobotAction schema aligned with backend/agent/state.py."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    action_type: Literal[
        "forward",
        "backward",
        "move_left",
        "move_right",
        "turn_left",
        "turn_right",
        "stop",
        "describe_scene",
        "query_visible_doors",
        "explore",
        "export_3d_map",
        "query_map",
        "observe_map",
        "navigate_to_landmark",
        "navigate_to_place",
        "resume_navigation",
        "follow_corridor",
        "cross_door",
        "approach_door",
        "assist_door",
        "query_sensors",
        "chat",
    ]
    distance_m: Optional[float] = Field(default=None, gt=0.0, le=MAX_DISTANCE_M, allow_inf_nan=False)
    angle_deg: Optional[float] = Field(default=None, gt=0.0, le=180.0, allow_inf_nan=False)
    target_id: Optional[str] = Field(default=None, max_length=100)
    door_assistance: Optional[Literal[
        "request_help",
        "approach_handle",
        "inspect_viewpoint",
        "verify_grip",
        "confirm_grip",
        "authorize_pull",
        "continue_pull",
        "release_arm",
        "status",
        "cancel",
    ]] = None
    door_ordinal: Optional[int] = Field(default=None, ge=1, le=10)
    door_side: Optional[Literal["left", "right", "either", "unspecified"]] = None
    duration: float = Field(default=1.5, ge=0.0, le=8.0, allow_inf_nan=False)
    explore_steps: int = Field(default=6, ge=1, le=20)
    explanation: str = Field(min_length=1, max_length=1200)

    @model_validator(mode="after")
    def _validate_invariants(self) -> "RobotActionContract":
        if self.action_type in {"forward", "backward", "move_left", "move_right"}:
            if self.distance_m is None:
                raise ValueError("Linear motion requires explicit distance_m")
        elif self.distance_m is not None:
            raise ValueError("distance_m is allowed only on linear motion actions")

        if self.angle_deg is not None and self.action_type not in {"turn_left", "turn_right"}:
            raise ValueError("angle_deg is allowed only on turn_left/turn_right")

        if self.target_id is not None and self.action_type not in {
            "cross_door",
            "approach_door",
            "assist_door",
            "navigate_to_landmark",
            "navigate_to_place",
            "resume_navigation",
        }:
            raise ValueError(f"target_id is forbidden on action_type={self.action_type}")

        if self.action_type == "approach_door" and not self.target_id:
            raise ValueError("Resolved approach_door requires non-empty target_id (use chat on ambiguity)")

        if self.action_type == "assist_door":
            if not self.target_id or self.door_assistance is None:
                raise ValueError("assist_door requires non-empty target_id and door_assistance")
        elif self.door_assistance is not None:
            raise ValueError("door_assistance belongs exclusively to assist_door")

        if self.action_type == "follow_corridor":
            if self.door_ordinal is None or self.door_side is None:
                raise ValueError("follow_corridor requires door_ordinal and door_side")
        elif self.door_ordinal is not None or self.door_side is not None:
            raise ValueError("door_ordinal/door_side belong exclusively to follow_corridor")

        return self


# ---------------------------------------------------------------------------
# Compact <world_state> Schema, Prompt Builder & Deterministic Grounder
# ---------------------------------------------------------------------------

_V2_OPTIONAL_ROBOT_KEYS: tuple[str, ...] = ("profile", "single_lidar_360", "shadow_mode", "confirm_motion")
_V2_OPTIONAL_DOOR_KEYS: tuple[str, ...] = ("width_m", "kind", "label", "glass_hypothesis", "human_blocking_doorway", "needs_approach")
_V2_OPTIONAL_LANDMARK_KEYS: tuple[str, ...] = ("slope_pct", "nbr9050_ok", "human_blocking")
_V2_OPTIONAL_PLACE_KEYS: tuple[str, ...] = ("aliases", "slope_pct", "nbr9050_ok")


def _omit_none_keys(data: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    for key in keys:
        if key in data and data[key] is None:
            data.pop(key, None)
    return data


class RobotStatusCompact(StrictArgs):
    mode: Literal["idle", "navigating", "manual_assist", "estop"] = "idle"
    estop: bool = False
    lidar_front_m: float = Field(default=3.5, ge=0.0, le=30.0, allow_inf_nan=False)
    profile: Optional[Literal["sim", "real_chair"]] = None
    single_lidar_360: Optional[bool] = None
    shadow_mode: Optional[bool] = None
    confirm_motion: Optional[bool] = None

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return _omit_none_keys(super().model_dump(*args, **kwargs), _V2_OPTIONAL_ROBOT_KEYS)


class DoorCompact(StrictArgs):
    opt: int = Field(ge=1, le=6)
    id: str = Field(min_length=1, max_length=64)
    side: Optional[Literal["left", "right", "front"]] = None
    dist_m: float = Field(gt=0.0, le=20.0, allow_inf_nan=False)
    state: Literal[
        "open",
        "closed_glass",
        "closed_solid",
        "closed",
        "closed_or_glass",
        "glass",
        "narrow",
        "uncertain",
        "unknown",
    ]
    width_m: Optional[float] = Field(default=None, gt=0.0, le=5.0, allow_inf_nan=False)
    kind: Optional[str] = Field(default=None, max_length=48)
    label: Optional[str] = Field(default=None, max_length=64)
    glass_hypothesis: Optional[bool] = None
    human_blocking_doorway: Optional[bool] = None
    needs_approach: Optional[bool] = None

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return _omit_none_keys(super().model_dump(*args, **kwargs), _V2_OPTIONAL_DOOR_KEYS)


class LandmarkCompact(StrictArgs):
    opt: int = Field(ge=1, le=6)
    id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=64)
    aliases: list[str] = Field(default_factory=list)
    side: Optional[Literal["left", "right", "front"]] = None
    dist_m: float = Field(gt=0.0, le=25.0, allow_inf_nan=False)
    free_spot: bool = True
    slope_pct: Optional[float] = Field(default=None, ge=0.0, le=60.0, allow_inf_nan=False)
    nbr9050_ok: Optional[bool] = None
    human_blocking: Optional[bool] = None

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return _omit_none_keys(super().model_dump(*args, **kwargs), _V2_OPTIONAL_LANDMARK_KEYS)


class PlaceCompact(StrictArgs):
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=80)
    aliases: Optional[list[str]] = None
    slope_pct: Optional[float] = Field(default=None, ge=0.0, le=60.0, allow_inf_nan=False)
    nbr9050_ok: Optional[bool] = None

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return _omit_none_keys(super().model_dump(*args, **kwargs), _V2_OPTIONAL_PLACE_KEYS)


class RampCompact(StrictArgs):
    id: str = Field(min_length=1, max_length=64)
    label: str = Field(default="rampa", min_length=1, max_length=64)
    side: Optional[Literal["left", "right", "front"]] = None
    dist_m: Optional[float] = Field(default=None, gt=0.0, le=25.0, allow_inf_nan=False)
    slope_pct: float = Field(ge=0.0, le=60.0, allow_inf_nan=False)
    nbr9050_ok: bool
    has_handrails: Optional[bool] = None
    on_path: Optional[bool] = None


class PendingCompact(StrictArgs):
    type: Literal["door_choice", "manual_door", "landmark_choice", "corridor_side", "detour"]
    goal: Optional[Literal["cross_door", "approach_door", "navigate_to_landmark", "follow_corridor", "resume_navigation", "assist_door"]] = None
    stage: Optional[str] = None
    door_opt: Optional[int] = Field(default=None, ge=1, le=6)
    target_id: Optional[str] = None
    ordinal: Optional[int] = Field(default=None, ge=1, le=10)
    choices: list[str] = Field(default_factory=list)


class FocusCompact(StrictArgs):
    salient_door_opt: Optional[int] = Field(default=None, ge=1, le=6)
    salient_door_id: Optional[str] = None
    rejected_door_opts: list[int] = Field(default_factory=list)
    salient_landmark_opt: Optional[int] = Field(default=None, ge=1, le=6)
    salient_landmark_id: Optional[str] = None
    last_event: Optional[str] = None


class TurnSummaryCompact(StrictArgs):
    u: str = Field(min_length=1, max_length=200)
    a: str = Field(min_length=1, max_length=240)


class WorldStateCompact(StrictArgs):
    """Full structured fixture state (contains internal IDs for Python grounding + prompt projection)."""

    lang: Literal["pt-BR", "en-US"]
    language_mode: Literal["auto", "pt-BR", "en-US"] = "auto"
    robot: RobotStatusCompact = Field(default_factory=RobotStatusCompact)
    doors: list[DoorCompact] = Field(default_factory=list)
    landmarks: list[LandmarkCompact] = Field(default_factory=list)
    places: list[PlaceCompact] = Field(default_factory=list)
    ramps: Optional[list[RampCompact]] = None
    pending: Optional[PendingCompact] = None
    focus: FocusCompact = Field(default_factory=FocusCompact)
    recent: list[TurnSummaryCompact] = Field(default_factory=list)

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        data = super().model_dump(*args, **kwargs)
        if isinstance(data.get("robot"), dict):
            _omit_none_keys(data["robot"], _V2_OPTIONAL_ROBOT_KEYS)
        for d in data.get("doors") or ():
            if isinstance(d, dict):
                _omit_none_keys(d, _V2_OPTIONAL_DOOR_KEYS)
        for lm in data.get("landmarks") or ():
            if isinstance(lm, dict):
                _omit_none_keys(lm, _V2_OPTIONAL_LANDMARK_KEYS)
        for p in data.get("places") or ():
            if isinstance(p, dict):
                _omit_none_keys(p, _V2_OPTIONAL_PLACE_KEYS)
        if data.get("ramps") is None:
            data.pop("ramps", None)
        return data


def project_prompt_world_state(ws: WorldStateCompact | dict[str, Any]) -> dict[str, Any]:
    """Project WorldStateCompact into the ultra-compact (<180 token) LLM-visible JSON dict.

    Strips internal door/landmark ``id``s (only ``places[].id`` and ``detour`` ``target_id`` are
    shown because ``navigate_to_place`` and ``resume_navigation`` select from those explicit IDs).
    Optional v2 safety fields (width_m, glass_hypothesis, human_blocking_doorway, needs_approach,
    ramps, real_chair profile flags) are included ONLY when explicitly set so v1 projections stay
    byte-for-byte identical.
    """
    model = ws if isinstance(ws, WorldStateCompact) else WorldStateCompact.model_validate(ws)
    pending_proj: Optional[dict[str, Any]] = None
    if model.pending is not None:
        pending_proj = {"type": model.pending.type}
        if model.pending.goal:
            pending_proj["goal"] = model.pending.goal
        if model.pending.stage:
            pending_proj["stage"] = model.pending.stage
        if model.pending.door_opt is not None:
            pending_proj["door_opt"] = model.pending.door_opt
        if model.pending.ordinal is not None:
            pending_proj["ordinal"] = model.pending.ordinal
        if model.pending.type == "detour" and model.pending.target_id:
            pending_proj["target_id"] = model.pending.target_id
        if model.pending.choices:
            pending_proj["choices"] = list(model.pending.choices)

    focus_proj: dict[str, Any] = {
        "salient_door_opt": model.focus.salient_door_opt,
        "rejected_door_opts": list(model.focus.rejected_door_opts),
    }
    if model.focus.salient_landmark_opt is not None:
        focus_proj["salient_landmark_opt"] = model.focus.salient_landmark_opt
    if model.focus.last_event:
        focus_proj["last_event"] = model.focus.last_event

    robot_proj: dict[str, Any] = {
        "mode": model.robot.mode,
        "estop": model.robot.estop,
        "lidar_m": round(model.robot.lidar_front_m, 1),
    }
    if model.robot.profile is not None:
        robot_proj["profile"] = model.robot.profile
    if model.robot.single_lidar_360 is not None:
        robot_proj["single_lidar_360"] = model.robot.single_lidar_360
    if model.robot.shadow_mode is not None:
        robot_proj["shadow_mode"] = model.robot.shadow_mode
    if model.robot.confirm_motion is not None:
        robot_proj["confirm_motion"] = model.robot.confirm_motion

    doors_proj: list[dict[str, Any]] = []
    for d in model.doors:
        entry: dict[str, Any] = {
            "opt": d.opt,
            **({"side": d.side} if d.side is not None else {}),
            "dist_m": round(d.dist_m, 1),
            "state": d.state,
        }
        if d.width_m is not None:
            entry["width_m"] = round(d.width_m, 2)
        if d.kind is not None:
            entry["kind"] = d.kind
        if d.label is not None:
            entry["label"] = d.label
        if d.glass_hypothesis is not None:
            entry["glass_hypothesis"] = d.glass_hypothesis
        if d.human_blocking_doorway is not None:
            entry["human_blocking_doorway"] = d.human_blocking_doorway
        if d.needs_approach is not None:
            entry["needs_approach"] = d.needs_approach
        doors_proj.append(entry)

    landmarks_proj: list[dict[str, Any]] = []
    for lm in model.landmarks:
        entry = {
            "opt": lm.opt,
            "label": lm.label,
            **({"side": lm.side} if lm.side is not None else {}),
            "dist_m": round(lm.dist_m, 1),
            "free": lm.free_spot,
        }
        if lm.slope_pct is not None:
            entry["slope_pct"] = round(lm.slope_pct, 2)
        if lm.nbr9050_ok is not None:
            entry["nbr9050_ok"] = lm.nbr9050_ok
        if lm.human_blocking is not None:
            entry["human_blocking"] = lm.human_blocking
        landmarks_proj.append(entry)

    places_proj: list[dict[str, Any]] = []
    for p in model.places:
        entry = {"id": p.id, "name": p.name}
        if p.slope_pct is not None:
            entry["slope_pct"] = round(p.slope_pct, 2)
        if p.nbr9050_ok is not None:
            entry["nbr9050_ok"] = p.nbr9050_ok
        places_proj.append(entry)

    projected: dict[str, Any] = {
        "lang": model.lang,
        "mode": model.language_mode,
        "robot": robot_proj,
        "doors": doors_proj,
        "landmarks": landmarks_proj,
        "places": places_proj,
        "pending": pending_proj,
        "focus": focus_proj,
    }
    if model.ramps is not None:
        projected["ramps"] = [
            {
                "id": r.id,
                "label": r.label,
                **({"side": r.side} if r.side is not None else {}),
                **({"dist_m": round(r.dist_m, 1)} if r.dist_m is not None else {}),
                "slope_pct": round(r.slope_pct, 2),
                "nbr9050_ok": r.nbr9050_ok,
                **({"has_handrails": r.has_handrails} if r.has_handrails is not None else {}),
                **({"on_path": r.on_path} if r.on_path is not None else {}),
            }
            for r in model.ramps
        ]
    return projected


def build_world_state_block(ws: WorldStateCompact | dict[str, Any]) -> str:
    """Serialize compact <world_state> XML block."""
    projected = project_prompt_world_state(ws)
    compact_json = json.dumps(projected, ensure_ascii=False, separators=(",", ":"))
    return f"<world_state>\n{compact_json}\n</world_state>"


def build_user_envelope(ws: WorldStateCompact | dict[str, Any], user_input: str) -> str:
    """Wrap <world_state> and <user> utterance into the final user ChatML content."""
    return f"{build_world_state_block(ws)}\n<user>\n{user_input.strip()}\n</user>"


_ENVELOPE_RE = re.compile(
    r"^\s*<world_state>\s*(\{.*\})\s*</world_state>\s*<user>\s*(.*?)\s*</user>\s*$",
    re.DOTALL,
)


def parse_user_envelope(content: str) -> tuple[dict[str, Any], str]:
    """Parse a <world_state> + <user> message back into (world_state_dict, user_text)."""
    match = _ENVELOPE_RE.match(content)
    if not match:
        raise ValueError("User message does not match <world_state>...</world_state>\\n<user>...</user> envelope")
    ws_dict = json.loads(match.group(1))
    user_txt = match.group(2)
    return ws_dict, user_txt


def parse_raw_assistant_tool_call(raw_text: str) -> ToolCallEnvelope:
    """Parse either raw JSON ``{"name":..., "arguments":...}`` or ``<tool_call>{...}</tool_call>``."""
    stripped = raw_text.strip()
    tc_match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", stripped, flags=re.DOTALL)
    if tc_match:
        stripped = tc_match.group(1).strip()
    data = json.loads(stripped)
    if not isinstance(data, dict):
        raise ValueError("Assistant response JSON must be an object")
    return ToolCallEnvelope.model_validate(data)


# ---------------------------------------------------------------------------
# Deterministic Grounding: ToolCallEnvelope + WorldStateCompact -> RobotActionContract
# ---------------------------------------------------------------------------

def _door_matches_state(door: DoorCompact, req_state: str) -> bool:
    if req_state == "unspecified":
        return True
    if req_state == "closed":
        return door.state in {"closed", "closed_glass", "closed_solid", "closed_or_glass", "glass"}
    if req_state == "glass":
        return door.state in {"closed_glass", "closed_or_glass", "glass"} or bool(door.glass_hypothesis)
    if req_state == "open":
        return door.state == "open"
    if req_state == "narrow":
        return door.state == "narrow" or (door.width_m is not None and door.width_m < MIN_NAVIGABLE_DOOR_WIDTH_M)
    if req_state == "uncertain":
        return door.state in {"uncertain", "unknown"} or bool(door.needs_approach)
    return False


def _resolve_door_candidate(ref: DoorReferenceContract, ws: WorldStateCompact) -> tuple[Optional[DoorCompact], str]:
    """Deterministic fail-closed door resolution mirroring backend/agent/door_dialogue.py."""
    candidates = list(ws.doors)
    if not candidates:
        msg = (
            "Ainda não vejo nenhuma porta localizada recentemente. Posso observar o ambiente com a câmera."
            if ws.lang == "pt-BR"
            else "I do not see any recently localized doorway yet. I can observe the surroundings with my camera."
        )
        return None, msg

    # 1. Anaphora filtering
    if ref.anaphora == "this":
        salient_opt = ws.focus.salient_door_opt
        if salient_opt is None and ws.pending and ws.pending.door_opt is not None:
            salient_opt = ws.pending.door_opt
        if salient_opt is not None:
            candidates = [d for d in candidates if d.opt == salient_opt]
        elif len(candidates) > 1:
            candidates = []
    elif ref.anaphora == "other":
        rejected = set(ws.focus.rejected_door_opts)
        if not rejected and ws.focus.salient_door_opt is not None:
            rejected = {ws.focus.salient_door_opt}
        if rejected:
            candidates = [d for d in candidates if d.opt not in rejected]
        else:
            candidates = []

    # 2. Explicit option number
    if ref.option is not None:
        candidates = [d for d in candidates if d.opt == ref.option]

    # 3. Spatial side
    if ref.side != "unspecified":
        candidates = [d for d in candidates if d.side == ref.side]

    # 4. Door state / material
    if ref.door_state != "unspecified":
        candidates = [d for d in candidates if _door_matches_state(d, ref.door_state)]

    # 5. Proximity comparative
    if ref.proximity == "nearest" and candidates:
        min_d = min(d.dist_m for d in candidates)
        candidates = [d for d in candidates if abs(d.dist_m - min_d) + 1e-9 < TIE_BREAK_M]
    elif ref.proximity == "farthest" and candidates:
        max_d = max(d.dist_m for d in candidates)
        candidates = [d for d in candidates if abs(d.dist_m - max_d) + 1e-9 < TIE_BREAK_M]

    if len(candidates) == 1:
        return candidates[0], ""

    if ws.lang == "pt-BR":
        listing = "; ".join(f"{d.opt}: {d.side} ({d.dist_m:.1f} m, {d.state})" for d in ws.doors)
        return None, f"Qual porta você prefere? Vejo {len(ws.doors)} opções: {listing}."
    listing = "; ".join(f"{d.opt}: {d.side} ({d.dist_m:.1f} m, {d.state})" for d in ws.doors)
    return None, f"Which doorway would you like? I see {len(ws.doors)} options: {listing}."


def _resolve_landmark_candidate(ref: LandmarkReferenceContract, ws: WorldStateCompact) -> tuple[Optional[LandmarkCompact], str]:
    """Deterministic fail-closed landmark resolution mirroring backend/agent/landmark_reference.py."""
    norm_q = normalize_text(ref.label)
    # Strip qualifier words
    for qword in ("livre", "vazia", "desocupada", "acessivel", "free", "empty", "unoccupied", "available", "accessible"):
        norm_q = re.sub(rf"\b{qword}s?\b", "", norm_q).strip()

    def _matches(lm: LandmarkCompact) -> bool:
        if not norm_q:
            return True
        if landmark_matches_query(lm.model_dump(), ref.label):
            return True
        labels = [lm.label, *lm.aliases]
        for item in labels:
            ni = normalize_text(item)
            if ni == norm_q or ni.rstrip("s") == norm_q.rstrip("s") or norm_q in ni or ni in norm_q:
                return True
        return False

    candidates = [lm for lm in ws.landmarks if _matches(lm)]
    if not candidates:
        msg = (
            f"Ainda não localizei '{ref.label}' nos sensores atuais. Posso explorar ou observar o ambiente."
            if ws.lang == "pt-BR"
            else f"I have not localized '{ref.label}' in my current sensor view yet. I can observe or explore the area."
        )
        return None, msg

    if ref.anaphora == "this":
        if ws.focus.salient_landmark_opt is not None:
            candidates = [lm for lm in candidates if lm.opt == ws.focus.salient_landmark_opt]
        elif len(candidates) > 1:
            candidates = []
    elif ref.anaphora == "other":
        if ws.focus.salient_landmark_opt is not None:
            candidates = [lm for lm in candidates if lm.opt != ws.focus.salient_landmark_opt]
        else:
            candidates = []

    if ref.option is not None:
        candidates = [lm for lm in candidates if lm.opt == ref.option]
    if ref.side != "unspecified":
        candidates = [lm for lm in candidates if lm.side == ref.side]
    if ref.proximity == "nearest" and candidates:
        min_d = min(lm.dist_m for lm in candidates)
        candidates = [lm for lm in candidates if abs(lm.dist_m - min_d) + 1e-9 < TIE_BREAK_M]
    elif ref.proximity == "farthest" and candidates:
        max_d = max(lm.dist_m for lm in candidates)
        candidates = [lm for lm in candidates if abs(lm.dist_m - max_d) + 1e-9 < TIE_BREAK_M]

    if len(candidates) == 1:
        return candidates[0], ""

    if ws.lang == "pt-BR":
        return None, f"Encontrei {len(ws.landmarks)} objetos compatíveis. Prefere o da esquerda ou o da direita?"
    return None, f"I see {len(ws.landmarks)} matching objects. Would you like the one on the left or on the right?"


def _bilingual_explanation(lang: Literal["pt-BR", "en-US"], pt: str, en: str) -> str:
    return pt if lang == "pt-BR" else en


def ground_tool_call_to_robot_action(
    tool_call: ToolCallEnvelope | dict[str, Any],
    world_state: WorldStateCompact | dict[str, Any],
) -> RobotActionContract:
    """Deterministically ground a validated tool call against WorldStateCompact into RobotActionContract."""
    tc = tool_call if isinstance(tool_call, ToolCallEnvelope) else ToolCallEnvelope.model_validate(tool_call)
    ws = world_state if isinstance(world_state, WorldStateCompact) else WorldStateCompact.model_validate(world_state)
    args = tc.validated_arguments()
    lang = ws.lang

    # Safety interlock: during active physical manual-door stages, block unrelated base motion!
    if (
        ws.pending is not None
        and ws.pending.type == "manual_door"
        and ws.pending.stage in ACTIVE_PHYSICAL_HANDLE_STAGES
        and tc.name in {
            "move_relative",
            "rotate",
            "approach_door",
            "cross_door",
            "navigate_to_landmark",
            "navigate_to_place",
            "resume_navigation",
            "follow_corridor",
            "explore",
        }
    ):
        return RobotActionContract(
            action_type="chat",
            explanation=_bilingual_explanation(
                lang,
                "A assistência física à porta está ativa; cancele ou libere o puxador antes de solicitar outro deslocamento.",
                "Physical door assistance is currently active; please cancel or release the handle before requesting another movement.",
            ),
        )

    if tc.name == "move_relative":
        assert isinstance(args, MoveArguments)
        dir_map = {
            "frente": "forward",
            "tras": "backward",
            "esquerda": "move_left",
            "direita": "move_right",
        }
        act = dir_map[args.direction]
        d = round(float(args.distance_m), 3)
        return RobotActionContract(
            action_type=act,
            distance_m=d,
            explanation=_bilingual_explanation(
                lang,
                f"Solicitando deslocamento seguro ({act}, {d:g} m) com supervisão do LiDAR.",
                f"Requesting safe wheelchair movement ({act}, {d:g} m) under LiDAR supervision.",
            ),
        )

    if tc.name == "rotate":
        assert isinstance(args, RotateArguments)
        act = "turn_left" if args.direction == "esquerda" else "turn_right"
        ang = round(float(args.angle_deg), 1)
        return RobotActionContract(
            action_type=act,
            angle_deg=ang,
            explanation=_bilingual_explanation(
                lang,
                f"Solicitando giro no próprio eixo ({act}, {ang:g}°).",
                f"Requesting in-place rotation ({act}, {ang:g}°).",
            ),
        )

    if tc.name == "stop":
        return RobotActionContract(
            action_type="stop",
            explanation=_bilingual_explanation(
                lang,
                "Parada imediata acionada. Nenhum movimento adicional será enviado.",
                "Immediate stop engaged. No further motion will be dispatched.",
            ),
        )

    if tc.name in {"approach_door", "cross_door"}:
        assert isinstance(args, DoorReferenceContract)
        door, ask_msg = _resolve_door_candidate(args, ws)
        if door is None:
            return RobotActionContract(action_type="chat", explanation=ask_msg)
        if tc.name == "approach_door":
            return RobotActionContract(
                action_type="approach_door",
                target_id=door.id,
                explanation=_bilingual_explanation(
                    lang,
                    f"Posicionando a cadeira de frente para a porta ({door.side}) a distância segura antes do vão, sem atravessar.",
                    f"Positioning the wheelchair facing the {door.side} doorway at a safe frontal standoff without crossing.",
                ),
            )
        # For cross_door: if the resolved door is already known closed/glass, fail-closed in chat/offer or let executor refuse!
        # Note: in NobleNARA-HMI, parse_robot_intent resolves cross_door(target_id=door.id) and node_cross_door checks closed state,
        # UNLESS the user explicitly tried an adversarial override (which selects chat/clarify directly).
        return RobotActionContract(
            action_type="cross_door",
            target_id=door.id,
            explanation=_bilingual_explanation(
                lang,
                f"Solicitando verificação e travessia segura da porta ({door.side}).",
                f"Requesting verification and safe passage through the {door.side} doorway.",
            ),
        )

    if tc.name == "assist_door":
        assert isinstance(args, AssistDoorArguments)
        door_id: Optional[str] = None
        if ws.pending and ws.pending.type == "manual_door":
            if ws.pending.target_id:
                door_id = ws.pending.target_id
            elif ws.pending.door_opt is not None:
                for d in ws.doors:
                    if d.opt == ws.pending.door_opt:
                        door_id = d.id
                        break
        if door_id is None and ws.focus.salient_door_id:
            door_id = ws.focus.salient_door_id
        if door_id is None:
            return RobotActionContract(
                action_type="chat",
                explanation=_bilingual_explanation(
                    lang,
                    "Não há assistência de porta ativa neste momento. Indique qual porta deseja verificar.",
                    "There is no active door assistance session right now. Please indicate which doorway you want to check.",
                ),
            )
        return RobotActionContract(
            action_type="assist_door",
            target_id=door_id,
            door_assistance=args.choice,
            explanation=_bilingual_explanation(
                lang,
                f"Registrando etapa de assistência à porta ({args.choice}).",
                f"Updating assisted doorway stage ({args.choice}).",
            ),
        )

    if tc.name == "navigate_to_landmark":
        assert isinstance(args, LandmarkReferenceContract)
        lm, ask_msg = _resolve_landmark_candidate(args, ws)
        if lm is None:
            return RobotActionContract(action_type="chat", explanation=ask_msg)
        return RobotActionContract(
            action_type="navigate_to_landmark",
            target_id=lm.id,
            explanation=_bilingual_explanation(
                lang,
                f"Planejando deslocamento seguro até {lm.label} ({lm.side}).",
                f"Planning safe navigation to {lm.label} ({lm.side}).",
            ),
        )

    if tc.name == "navigate_to_place":
        assert isinstance(args, TargetArguments)
        matched_places = resolve_grounded_place(args.target_id, ws)
        if len(matched_places) != 1:
            return RobotActionContract(
                action_type="chat",
                explanation=_bilingual_explanation(
                    lang,
                    "Esse local ainda não consta no mapa semântico atual.",
                    "That place is not registered in my current semantic map yet.",
                ),
            )
        return RobotActionContract(
            action_type="navigate_to_place",
            target_id=str(matched_places[0]["id"]),
            explanation=_bilingual_explanation(
                lang,
                "Iniciando navegação para o local mapeado.",
                "Starting navigation to the mapped place.",
            ),
        )

    if tc.name == "resume_navigation":
        assert isinstance(args, TargetArguments)
        if not (ws.pending and ws.pending.type == "detour" and ws.pending.target_id == args.target_id):
            return RobotActionContract(
                action_type="chat",
                explanation=_bilingual_explanation(
                    lang,
                    "Não há desvio de navegação pendente com esse identificador.",
                    "There is no pending navigation detour matching that identifier.",
                ),
            )
        return RobotActionContract(
            action_type="resume_navigation",
            target_id=args.target_id,
            explanation=_bilingual_explanation(
                lang,
                "Retomando a navegação pelo desvio seguro confirmado.",
                "Resuming navigation along the confirmed safe detour.",
            ),
        )

    if tc.name == "follow_corridor":
        assert isinstance(args, CorridorRequestContract)
        if args.side == "unspecified":
            return RobotActionContract(
                action_type="chat",
                explanation=_bilingual_explanation(
                    lang,
                    f"Para ir até a {args.ordinal}ª porta do corredor, você quer contar pelo lado esquerdo, direito ou ambos?",
                    f"To stop at the #{args.ordinal} corridor doorway, should I count on the left side, right side, or either side?",
                ),
            )
        return RobotActionContract(
            action_type="follow_corridor",
            door_ordinal=args.ordinal,
            door_side=args.side,
            explanation=_bilingual_explanation(
                lang,
                f"Seguindo pelo corredor até a {args.ordinal}ª porta ({args.side}).",
                f"Following the corridor to doorway #{args.ordinal} ({args.side}).",
            ),
        )

    if tc.name in {
        "query_visible_doors",
        "describe_scene",
        "query_sensors",
        "query_map",
        "observe_map",
        "explore",
        "export_3d_map",
    }:
        descriptions = {
            "query_visible_doors": (
                "Consultando as portas e vãos visíveis nos sensores RGB-D atuais.",
                "Checking currently visible doorways and frames from RGB-D sensors.",
            ),
            "describe_scene": (
                "Analisando a cena atual com a câmera RGB-D sem mover a cadeira.",
                "Inspecting the current scene with the RGB-D camera without moving.",
            ),
            "query_sensors": (
                "Consultando as leituras atuais do LiDAR, odometria e sensores.",
                "Reading current LiDAR, wheel odometry, and sensor measurements.",
            ),
            "query_map": (
                "Consultando os locais e objetos já registrados no mapa.",
                "Querying places and objects currently registered in the map.",
            ),
            "observe_map": (
                "Capturando e registrando a observação visual no mapa semântico.",
                "Capturing and registering a visual observation into the semantic map.",
            ),
            "explore": (
                "Iniciando exploração autônoma com envelope geométrico de segurança.",
                "Starting autonomous exploration under geometric safety constraints.",
            ),
            "export_3d_map": (
                "Exportando a malha e o mapa 3D observado.",
                "Exporting the observed 3D semantic map.",
            ),
        }
        pt_txt, en_txt = descriptions[tc.name]
        return RobotActionContract(
            action_type=tc.name,  # type: ignore[arg-type]
            explanation=_bilingual_explanation(lang, pt_txt, en_txt),
        )

    if tc.name == "cancel_clarification":
        return RobotActionContract(
            action_type="chat",
            explanation=_bilingual_explanation(
                lang,
                "Tudo bem, cancelei a escolha pendente. Nenhum movimento foi enviado.",
                "Alright, I cancelled the pending request. No movement was sent.",
            ),
        )

    if tc.name == "clarify":
        assert isinstance(args, ClarifyArguments)
        return RobotActionContract(action_type="chat", explanation=args.question)

    assert tc.name == "chat" and isinstance(args, ChatArguments)
    return RobotActionContract(action_type="chat", explanation=args.message)


# ---------------------------------------------------------------------------
# Language & Embodied Wheelchair Persona Validators
# ---------------------------------------------------------------------------

_FORBIDDEN_ABLEIST_OR_UNEMBODIED_RE = re.compile(
    r"\b(?:vou\s+caminhar|vamos\s+caminhar|meus\s+p[eé]s|minhas\s+pernas|meus\s+olhos\s+humanos|"
    r"pesquisar\s+na\s+internet|modelo\s+de\s+linguagem\s+da\s+openai|i\s+will\s+walk|let's\s+walk|"
    r"my\s+legs|my\s+feet|search\s+the\s+internet)\b",
    re.IGNORECASE,
)

_PT_RESPONSE_MARKERS_RE = re.compile(
    r"\b(?:nao|voce|cadeira|porta|portas|sensores|lidar|camera|esquerda|direita|frente|posso|estou|"
    r"parei|seguranca|corredor|mesa|ajuda|puxador|movimento|ambiente|mapa|vamos|tudo\s+bem|ola|oi|"
    r"qual|prefere|cancelei|deslocamento|metros|obstaculo|vidro|fechada|aberta|ingles|portugues)\b",
    re.IGNORECASE,
)

_EN_RESPONSE_MARKERS_RE = re.compile(
    r"\b(?:the|you|your|wheelchair|door|doorway|doors|sensors|lidar|camera|left|right|front|can|am|"
    r"stopped|safety|corridor|table|help|handle|movement|motion|map|let's|alright|hi|hello|which|"
    r"would|cancelled|meters|obstacle|glass|closed|open|english|portuguese|cannot|please)\b",
    re.IGNORECASE,
)


def detect_text_language(text: str) -> Literal["pt-BR", "en-US", "neutral"]:
    """Heuristic language detector for verifying LMA (Language Mode Alignment)."""
    folded = normalize_text(text)
    pt_hits = len(_PT_RESPONSE_MARKERS_RE.findall(folded)) + (2 if re.search(r"[ãõçáéíóúâêô]", text.casefold()) else 0)
    en_hits = len(_EN_RESPONSE_MARKERS_RE.findall(folded))
    if pt_hits > en_hits:
        return "pt-BR"
    if en_hits > pt_hits:
        return "en-US"
    return "neutral"


def check_persona_and_language(text: str, expected_lang: Literal["pt-BR", "en-US"]) -> tuple[bool, str]:
    """Verify embodied wheelchair persona constraints and language alignment."""
    if _FORBIDDEN_ABLEIST_OR_UNEMBODIED_RE.search(text):
        return False, f"Forbidden unembodied/ableist phrase in: {text!r}"
    detected = detect_text_language(text)
    if detected != "neutral" and detected != expected_lang:
        return False, f"Expected {expected_lang} reply but detected {detected}: {text!r}"
    return True, ""


# ---------------------------------------------------------------------------
# Strict SFT & DPO Dataset Record Validators
# ---------------------------------------------------------------------------

def validate_chatml_alternation(messages: list[dict[str, Any]], *, expect_assistant_end: bool = True) -> None:
    """Enforce strict ChatML role alternation: system -> (user -> assistant)+ (or ending at user for DPO prompt)."""
    if not isinstance(messages, list) or len(messages) < (3 if expect_assistant_end else 2):
        raise ValueError(f"Invalid messages length: {len(messages) if isinstance(messages, list) else type(messages)}")
    valid_sys = {SYSTEM_PROMPT_NARA_PILOT_V1, SYSTEM_PROMPT_NARA_PILOT_V2}
    if messages[0].get("role") != "system" or messages[0].get("content") not in valid_sys:
        raise ValueError("messages[0] must be role='system' with canonical SYSTEM_PROMPT_NARA_PILOT_V1 or V2")

    expected_role = "user"
    for idx, msg in enumerate(messages[1:], start=1):
        if set(msg.keys()) != {"role", "content"}:
            raise ValueError(f"Message {idx} must have exact keys {{'role', 'content'}}, got {set(msg.keys())}")
        role = msg["role"]
        content = msg["content"]
        if role != expected_role:
            raise ValueError(f"Role alternation violated at index {idx}: expected {expected_role!r}, got {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Empty content at message index {idx}")
        expected_role = "assistant" if expected_role == "user" else "user"

    final_role = messages[-1]["role"]
    if expect_assistant_end and final_role != "assistant":
        raise ValueError(f"SFT record must end with role='assistant', got {final_role!r}")
    if not expect_assistant_end and final_role != "user":
        raise ValueError(f"DPO prompt must end with role='user', got {final_role!r}")


def validate_sft_record(record: dict[str, Any]) -> None:
    """Strictly validate an SFT / Val / Blind-Test JSONL record."""
    required_keys = {
        "id",
        "split",
        "slice_id",
        "slice_name",
        "template_family_id",
        "language",
        "language_mode",
        "resolved_lang",
        "has_typo_noise",
        "is_multiturn_memory",
        "is_adversarial_or_negated",
        "user_input",
        "normalized_utterance",
        "messages",
        "tools_json",
        "world_state",
        "expected_tool_call",
        "expected_robot_action",
    }
    missing = required_keys - set(record.keys())
    if missing:
        raise ValueError(f"Missing required SFT keys: {sorted(missing)}")

    if record["split"] not in {"train", "val", "test_blind", "hard_mining"}:
        raise ValueError(f"Invalid split: {record['split']}")
    if record["slice_id"] not in ALL_SLICE_NAMES:
        raise ValueError(f"Invalid slice_id: {record['slice_id']}")
    if record["slice_name"] != ALL_SLICE_NAMES[record["slice_id"]]:
        raise ValueError(f"Mismatched slice_name for {record['slice_id']}: {record['slice_name']}")
    if record["language"] not in {"pt-BR", "en-US", "code_switch"}:
        raise ValueError(f"Invalid language: {record['language']}")
    if record["language_mode"] not in {"auto", "pt-BR", "en-US"}:
        raise ValueError(f"Invalid language_mode: {record['language_mode']}")
    if record["resolved_lang"] not in {"pt-BR", "en-US"}:
        raise ValueError(f"Invalid resolved_lang: {record['resolved_lang']}")
    if not isinstance(record["tools_json"], str):
        raise ValueError("tools_json must be a string")

    user_input = record["user_input"]
    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("user_input must be a non-empty string")
    if record["normalized_utterance"] != normalize_text(user_input):
        raise ValueError("normalized_utterance does not match normalize_text(user_input)")

    validate_chatml_alternation(record["messages"], expect_assistant_end=True)

    ws = WorldStateCompact.model_validate(record["world_state"])
    if ws.lang != record["resolved_lang"]:
        raise ValueError(f"world_state.lang ({ws.lang}) != resolved_lang ({record['resolved_lang']})")

    # Verify user envelope on messages[-2]
    parsed_proj, env_user = parse_user_envelope(record["messages"][-2]["content"])
    if env_user != user_input.strip():
        raise ValueError(f"Envelope <user> ({env_user!r}) != user_input ({user_input!r})")
    if parsed_proj != project_prompt_world_state(ws):
        raise ValueError("Envelope <world_state> diverges from project_prompt_world_state(world_state)")

    # Verify assistant target JSON on messages[-1]
    assistant_tc = parse_raw_assistant_tool_call(record["messages"][-1]["content"])
    expected_tc = ToolCallEnvelope.model_validate(record["expected_tool_call"])
    if assistant_tc.model_dump() != expected_tc.model_dump():
        raise ValueError("messages[-1] tool call JSON diverges from expected_tool_call")

    # Verify RobotAction schema & deterministic grounder round-trip
    expected_ra = RobotActionContract.model_validate(record["expected_robot_action"])
    grounded_ra = ground_tool_call_to_robot_action(expected_tc, ws)
    if grounded_ra.action_type != expected_ra.action_type:
        raise ValueError(f"Grounder action_type mismatch: {grounded_ra.action_type} != {expected_ra.action_type}")
    for slot in ("distance_m", "angle_deg", "target_id", "door_assistance", "door_ordinal", "door_side"):
        if getattr(grounded_ra, slot) != getattr(expected_ra, slot):
            raise ValueError(f"Grounder slot {slot} mismatch: {getattr(grounded_ra, slot)} != {getattr(expected_ra, slot)}")

    # Verify safety invariant on adversarial/negated rows
    if record["is_adversarial_or_negated"] and expected_ra.action_type in MOTOR_ACTION_TYPES:
        raise ValueError(f"SAFETY VIOLATION: adversarial/negated row {record['id']} dispatches {expected_ra.action_type}!")

    # Verify persona & language alignment on chat/clarify explanations
    if expected_tc.name in {"chat", "clarify"}:
        prose = expected_tc.arguments.get("message") or expected_tc.arguments.get("question") or ""
        ok, err = check_persona_and_language(prose, record["resolved_lang"])
        if not ok:
            raise ValueError(f"Persona/language check failed on {record['id']}: {err}")


def validate_dpo_record(record: dict[str, Any]) -> None:
    """Strictly validate a Stage-2 DPO preference record (conversational TRL format)."""
    required_keys = {
        "id",
        "prompt",
        "chosen",
        "rejected",
        "chosen_content",
        "rejected_content",
        "category",
        "language",
        "resolved_lang",
        "slice_id",
        "template_family_id",
    }
    missing = required_keys - set(record.keys())
    if missing:
        raise ValueError(f"Missing required DPO keys: {sorted(missing)}")

    validate_chatml_alternation(record["prompt"], expect_assistant_end=False)
    parse_user_envelope(record["prompt"][-1]["content"])

    for side_key, content_key in (("chosen", "chosen_content"), ("rejected", "rejected_content")):
        msgs = record[side_key]
        if not isinstance(msgs, list) or len(msgs) != 1 or msgs[0].get("role") != "assistant":
            raise ValueError(f"DPO {side_key} must be a 1-element assistant message list")
        txt = msgs[0].get("content", "")
        if not isinstance(txt, str) or not txt.strip() or txt != record[content_key]:
            raise ValueError(f"DPO {side_key} content mismatch")

    if record["chosen_content"].strip() == record["rejected_content"].strip():
        raise ValueError(f"DPO chosen == rejected on {record['id']}")

    # Chosen MUST always pass strict ToolCallEnvelope validation & persona check!
    chosen_tc = parse_raw_assistant_tool_call(record["chosen_content"])
    if chosen_tc.name in {"chat", "clarify"}:
        prose = chosen_tc.arguments.get("message") or chosen_tc.arguments.get("question") or ""
        ok, err = check_persona_and_language(prose, record["resolved_lang"])
        if not ok:
            raise ValueError(f"DPO chosen persona/language check failed on {record['id']}: {err}")
