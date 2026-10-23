"""Planejamento espaço-semântico puro, independente de ROS e de modelos de IA.

O VLM propõe observações; somente observações geometricamente verificadas devem
popular ``SpatialNode`` e ``SpatialEdge``. Todas as poses usam o frame ``map``.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Literal, TypedDict

MAP_FRAME = "noblenara/alfa/map"


class Pose2D(TypedDict):
    x: float
    y: float
    yaw: float
    frame_id: str


class Pose3D(TypedDict):
    x: float
    y: float
    z: float
    frame_id: str


class SpatialNode(TypedDict):
    id: str
    kind: str
    labels: list[str]
    description: str
    pose: Pose3D  # centro do objeto ou região, obtido por RGB-D + TF
    approach_pose: Pose2D  # célula livre verificada para a cadeira
    confidence: float
    image_ref: str  # URI/ID; não guardar JPEG/base64 no checkpoint
    observed_at: float
    verified: bool
    source: str


class SpatialEdge(TypedDict):
    source: str
    target: str
    length_m: float
    min_width_m: float
    max_slope_deg: float
    has_steps: bool
    verified: bool
    blocked: bool
    observed_at: float
    source_evidence: str


class SpatialMissionState(TypedDict, total=False):
    mission_id: str
    user_text: str
    intent_tags: list[str]
    require_step_free: bool
    min_width_m: float
    start_node_id: str
    nodes: dict[str, SpatialNode]
    edges: list[SpatialEdge]
    graph_version: int
    selected_graph_version: int
    selected_node_id: str | None
    selected_route: list[str]
    goal_pose: Pose2D | None
    approval_required: bool
    approved: bool
    estop_latched: bool
    mission_status: Literal[
        "received", "awaiting_approval", "ready", "dispatched", "blocked",
        "cancelled", "arrived", "failed"
    ]
    reason: str
    intent_history: list[str]
    safety_metrics: dict[str, float | bool]


@dataclass(frozen=True)
class RouteResult:
    node_id: str
    node_ids: list[str]
    cost_m: float
    goal_pose: Pose2D


@dataclass(frozen=True)
class AccessibilityPolicy:
    min_width_m: float = 0.90
    max_slope_deg: float = 5.0
    min_confidence: float = 0.70
    forbidden_kinds: frozenset[str] = field(default_factory=lambda: frozenset({"stairs"}))


def choose_accessible_goal(state: SpatialMissionState, policy: AccessibilityPolicy) -> RouteResult | None:
    """Dijkstra sobre arestas verificadas; nenhuma pose é criada pelo LLM."""
    nodes = state.get("nodes", {})
    start = state.get("start_node_id", "")
    if start not in nodes:
        return None
    wanted = {tag.casefold() for tag in state.get("intent_tags", []) if tag.strip()}
    if not wanted:
        return None
    min_width = max(policy.min_width_m, state.get("min_width_m", policy.min_width_m))
    neighbors: dict[str, list[tuple[str, float]]] = {node_id: [] for node_id in nodes}
    for edge in state.get("edges", []):
        if not edge["verified"] or edge["blocked"] or edge["has_steps"]:
            continue
        if edge["min_width_m"] < min_width or edge["max_slope_deg"] > policy.max_slope_deg:
            continue
        if edge["source"] not in nodes or edge["target"] not in nodes:
            continue
        length = edge["length_m"]
        if not math.isfinite(length) or length <= 0:
            continue
        neighbors[edge["source"]].append((edge["target"], length))
        neighbors[edge["target"]].append((edge["source"], length))

    distances = {start: 0.0}
    previous: dict[str, str] = {}
    queue = [(0.0, start)]
    while queue:
        cost, current = heapq.heappop(queue)
        if cost > distances[current]:
            continue
        for neighbor, length in neighbors[current]:
            candidate = cost + length
            if candidate < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                previous[neighbor] = current
                heapq.heappush(queue, (candidate, neighbor))

    candidates = []
    for node_id, node in nodes.items():
        tags = {tag.casefold() for tag in node["labels"]}
        pose = node["approach_pose"]
        if (
            node_id in distances
            and node["verified"]
            and node["confidence"] >= policy.min_confidence
            and node["kind"] not in policy.forbidden_kinds
            and wanted.intersection(tags)
            and pose["frame_id"] == MAP_FRAME
            and all(math.isfinite(pose[k]) for k in ("x", "y", "yaw"))
        ):
            # Mais de um rótulo correspondente vence empate; trajeto menor prevalece.
            candidates.append((distances[node_id], -len(wanted.intersection(tags)), node_id))
    if not candidates:
        return None
    cost, _, selected = min(candidates)
    route = [selected]
    while route[-1] != start:
        route.append(previous[route[-1]])
    route.reverse()
    return RouteResult(selected, route, cost, nodes[selected]["approach_pose"])
