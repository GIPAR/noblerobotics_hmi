#!/usr/bin/env python3
# ==============================================================================
# NARA Web Server - FastAPI + WebSocket + Three.js 3D Map + LangGraph Visualizer
# Dashboard em Tempo Real para Navegação Autônoma, Percepção VLM e Mapeamento 3D
# Projeto NARA (PIBIC IC - IHC para Agentes Autônomos com LLMs)
# ==============================================================================
import os
import sys
import time
import json
import math
import base64
import hashlib
import asyncio
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from urllib.parse import quote
import requests
from typing import List, Dict, Any, Optional, Literal

import cv2
import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, Query, WebSocket, WebSocketDisconnect, Request, Response, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from backend.auth import (
    _check_origin,
    auth_enforced,
    require_admin_if_configured,
    require_session_if_configured,
    websocket_authorized,
)
from backend.agent.explainability import ExplainabilityLedger, build_cognitive_explain

EXPLAIN_LEDGER = ExplainabilityLedger(maxlen=128)
TELEMETRY_TASK: Optional[asyncio.Task] = None


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        return obj.model_dump()
    if hasattr(obj, "value") and isinstance(getattr(obj, "value"), (str, int, float, bool)):
        return obj.value
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _dumps_json_bytes(obj: Any, *, sort_keys: bool = False) -> bytes:
    return json.dumps(
        obj,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=sort_keys,
        separators=(",", ":"),
        default=_json_default,
    ).encode("utf-8")


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "::ffff:127.0.0.1"})
_ESTOP_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="nara-estop")


async def _run_urgent_estop(func):
    """Run emergency stop off the event loop via a bounded dedicated executor."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_ESTOP_EXECUTOR, func)


def _authorize_explore_stop(request: Request) -> None:
    """Enforce session + same-origin when auth is configured, except loopback non-browser CLI stop."""
    if not auth_enforced():
        return
    client_host = (request.client.host if request.client and request.client.host else "").strip().lower()
    has_browser_headers = (
        bool(request.headers.get("origin"))
        or "origin" in request.headers
        or "sec-fetch-site" in request.headers
        or "referer" in request.headers
    )
    if client_host in _LOOPBACK_HOSTS and not has_browser_headers:
        return
    if not _check_origin(request.headers):
        raise HTTPException(403, "Origem cruzada bloqueada nesta operação")
    require_session_if_configured(request)


def _build_telemetry_message(ros_node) -> Optional[str]:
    if ros_node is None:
        return None
    # Read manual_pull snapshot OUTSIDE ros_node.lock to prevent AB-BA deadlocks
    # with adapter operations (canonical order: node.lock -> adapter.lock -> session.lock).
    pull_snap = _manual_pull_snapshot(ros_node)
    # Battery/profile/proposal readers take their own locks; never nest them under ros_node.lock.
    battery = _battery_public(ros_node)
    runtime_profile = _runtime_profile_public(ros_node)
    mission_proposal = _mission_proposal_public(ros_node)
    with getattr(ros_node, "lock", nullcontext()):
        payload: Dict[str, Any] = {
            "battery": battery,
            "runtime_profile": runtime_profile,
            "mission_proposal": mission_proposal,
            "stop_latched": ros_node.stop_requested,
            "motion_epoch": ros_node.motion_epoch,
            "route_mission": dict(getattr(ros_node, "route_mission", {})),
            "x": round(ros_node.current_x, 3),
            "y": round(ros_node.current_y, 3),
            "yaw": round(ros_node.current_yaw, 3),
            "laser": {
                "front": round(ros_node.frontal_distance, 2),
                "left": round(ros_node.left_distance, 2),
                "right": round(ros_node.right_distance, 2),
            },
        }
    if pull_snap is not None:
        payload["manual_pull"] = {
            "active": pull_snap.get("active", False),
            "stage": pull_snap.get("stage", "idle"),
            "fsm_state": pull_snap.get("fsm_state"),
            "door_id": pull_snap.get("door_id"),
            "grip_confirmed": pull_snap.get("grip_confirmed", False),
            "force_n": pull_snap.get("force_n"),
            "torque_nm": pull_snap.get("torque_nm"),
            "travel_m": pull_snap.get("travel_m"),
            "opening_m": pull_snap.get("opening_m"),
            "arm_interlock_reason": pull_snap.get("arm_interlock_reason"),
            "segment_index": pull_snap.get("segment_index", 0),
        }
    return json.dumps(
        {"type": "TELEMETRY", "payload": payload},
        ensure_ascii=False,
        separators=(",", ":"),
        default=_json_default,
    )


def record_explain_event(
    *,
    layer: str,
    verdict: str,
    veto_code: Optional[str] = None,
    human_explanation_pt: str = "",
    measured_evidence: Optional[Dict[str, Any]] = None,
    motion_epoch: Optional[int] = None,
    navigation_token: Optional[int] = None,
    map_id: Optional[str] = None,
    generation: Optional[int] = None,
) -> Dict[str, Any]:
    """Append a bounded read-only explainability record (zero actuation)."""
    return EXPLAIN_LEDGER.record(
        layer=layer,
        verdict=verdict,
        veto_code=veto_code,
        human_explanation_pt=human_explanation_pt,
        measured_evidence=measured_evidence,
        motion_epoch=motion_epoch,
        navigation_token=navigation_token,
        map_id=map_id,
        generation=generation,
    )


async def _telemetry_task():
    try:
        while True:
            await asyncio.sleep(1 / 15)  # telemetry independent of inference
            if not connected_clients:
                continue
            ros_node = SHARED_STATE.get("ros_node")
            if not ros_node:
                continue
            try:
                msg = await asyncio.to_thread(_build_telemetry_message, ros_node)
            except asyncio.CancelledError:
                raise
            except Exception:
                continue
            if not msg:
                continue
            await _broadcast_text(msg, timeout=1.0)
    except asyncio.CancelledError:
        return


class _SecurityHeadersMiddleware:
    """Pure ASGI middleware attaching baseline security headers without buffering streams."""

    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", ()))
                present = {k.lower() for k, _ in headers}
                for key, val in (
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"same-origin"),
                    (b"x-frame-options", b"SAMEORIGIN"),
                ):
                    if key not in present:
                        headers.append((key, val))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global SERVER_LOOP, TELEMETRY_TASK
    SERVER_LOOP = asyncio.get_running_loop()
    task = asyncio.create_task(_telemetry_task())
    TELEMETRY_TASK = task
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        TELEMETRY_TASK = None
        SERVER_LOOP = None


app = FastAPI(title="NARA Autonomous Robotic System", version="2.0.0", lifespan=lifespan)
try:
    from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES as _GZIP_EXCLUDED_TYPES
    try:
        app.add_middleware(
            GZipMiddleware,
            minimum_size=1024,
            compresslevel=5,
            thread_minimum_size=16384,
            exclude_content_types=(*_GZIP_EXCLUDED_TYPES, "multipart/x-mixed-replace"),
        )
    except TypeError:
        app.add_middleware(
            GZipMiddleware,
            minimum_size=1024,
            compresslevel=5,
            exclude_content_types=(*_GZIP_EXCLUDED_TYPES, "multipart/x-mixed-replace"),
        )
except (ImportError, TypeError):
    app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(_SecurityHeadersMiddleware)
app.mount("/research-assets", StaticFiles(directory=Path(__file__).resolve().parent / "research_assets"), name="research-assets")
app.mount('/robot-meshes', StaticFiles(directory=Path(__file__).resolve().parents[1]/'meshes'), name='robot-meshes')

@app.get('/api/research/robot-model')
def robot_model():
    # Static URDF visuals for the viewer only; no navigation uses this endpoint.
    import xml.etree.ElementTree as ET
    root=ET.parse(Path(__file__).resolve().parents[1]/'urdf/narawheelchair.xacro').getroot()
    material_root=ET.parse(Path(__file__).resolve().parents[1]/'urdf/materials.xacro').getroot()
    palette={m.get('name'):[float(x) for x in m.find('color').get('rgba').split()]
             for m in list(material_root.findall('material'))+list(root.findall('material')) if m.find('color') is not None}
    def origin(element):
        value=element.find('origin')
        return {k:[float(x) for x in (value.get(k,'0 0 0') if value is not None else '0 0 0').split()] for k in ('xyz','rpy')}
    links=[]
    for link in root.findall('link'):
        visuals=[]
        for visual in link.findall('visual'):
            mesh=visual.find('geometry/mesh')
            if mesh is not None and mesh.get('filename','').endswith('.stl'):
                material=visual.find('material');color=visual.find('material/color')
                rgba=[float(x) for x in color.get('rgba').split()] if color is not None else palette.get(material.get('name') if material is not None else '',[.7,.7,.7,1])
                visuals.append(dict(origin(visual),url='/robot-meshes/'+mesh.get('filename').split('/')[-1],
                                    scale=[float(x) for x in mesh.get('scale','1 1 1').split()],rgba=rgba))
        links.append({'name':link.get('name'),'visuals':visuals})
    joints=[dict(origin(j),parent=j.find('parent').get('link'),child=j.find('child').get('link')) for j in root.findall('joint')]
    return {'links':links,'joints':joints,'source':'NARA URDF CAD visuals'}

from backend.people import router as people_router, PEOPLE
from nara_orchestration import REGISTRY
app.include_router(people_router)
from backend.robots import router as robots_router, configure as configure_robots
app.include_router(robots_router)
configure_robots(lambda:SHARED_STATE.get('ros_node'))
from backend.doors import router as doors_router,configure as configure_doors
app.include_router(doors_router)
configure_doors(lambda:SHARED_STATE.get('ros_node'))

@app.get('/api/health')
async def health():
    """Unauthenticated minimal readiness probe (zero sensitive telemetry)."""
    return {'status': 'ok'}

@app.get('/api/orchestration', dependencies=[Depends(require_session_if_configured)])
def orchestration():return REGISTRY.snapshot()

@app.get('/api/system', dependencies=[Depends(require_session_if_configured)])
def system_info():
    return {'topics':['/noblenara/alfa/scan','/noblenara/alfa/camera_link/image','/noblenara/alfa/cmd_vel/raw','/noblenara/alfa/cmd_vel/safe','/noblenara/alfa/cmd_vel'],
            'services':['/api/chat','/api/motion','/api/navigation/goal','/api/explore/start','/api/explore/stop','/api/cognitive/explain','/api/assistance/manual-pull','/api/mapping/surface.json','/api/mapping/surface.ply'],
            'nodes':['nara_agent_node','nara_safety_bridge','bt_navigator','collision_monitor'],
            'source':'configured_architecture_not_live_ros_graph'}

HMI_DIST=Path(__file__).resolve().parents[4]/'frontend/dist'
if (HMI_DIST/'assets').exists():app.mount('/assets',StaticFiles(directory=HMI_DIST/'assets'),name='hmi-assets')

@app.get('/langgraph',response_class=HTMLResponse)
async def graph_page():return await index_html()

# Referência global compartilhada com o nó ROS 2 e com o LangGraph
SHARED_STATE = {
    "ros_node": None,
    "agent_system": None,
    "active_state_node": "IDLE",
    "state_history": [],
    "last_chat_messages": []
}

# Clientes WebSocket conectados
MAX_WS_CLIENTS = 32
MAX_PLY_TRIANGLES = 500_000
_STATE_LOCK = threading.RLock()
_RESET_LOCK = threading.RLock()
connected_clients: List[WebSocket] = []
SERVER_LOOP = None
RESET_SERVICE = None


def simulation_reset():
    global RESET_SERVICE
    node=SHARED_STATE.get('ros_node');agent=SHARED_STATE.get('agent_system')
    if node is None or agent is None:raise HTTPException(503,'Gateway ROS indisponível')
    with _RESET_LOCK:
        if RESET_SERVICE is None:
            from nara_simulation import SimulationReset
            RESET_SERVICE=SimulationReset(node,agent.exploration)
        return RESET_SERVICE


@app.get('/api/simulation/reset', dependencies=[Depends(require_session_if_configured)])
async def reset_status():
    service = simulation_reset()
    return await asyncio.to_thread(service.snapshot)


@app.post('/api/simulation/reset', status_code=202, dependencies=[Depends(require_admin_if_configured)])
async def reset_simulation():
    service = simulation_reset()
    accepted, detail = await asyncio.to_thread(service.start)
    if not accepted:
        raise HTTPException(409, detail)
    return {'accepted': True, 'detail': detail}


from backend.agent.voice_steering import VoiceProsody


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[str] = Field(default=None,min_length=16,max_length=64,pattern=r'^[a-zA-Z0-9_-]+$')
    language_mode: Optional[Literal['auto', 'pt-BR', 'en-US']] = Field(default=None)
    voice_prosody: Optional[VoiceProsody] = Field(default=None)


class ChatEventsRequest(BaseModel):
    conversation_id: str = Field(min_length=16,max_length=64,pattern=r'^[a-zA-Z0-9_-]+$')


class DoorHelpAcknowledgement(BaseModel):
    id: str = Field(pattern=r'^[a-f0-9]{32}$')


class ManualPullConsentRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    conversation_id: str = Field(min_length=16, max_length=64, pattern=r'^[a-zA-Z0-9_-]+$')
    operation_id: str = Field(min_length=8, max_length=64, pattern=r'^[a-zA-Z0-9_-]+$')
    revision: int = Field(ge=1)
    choice: Literal['confirm_grip', 'authorize_pull', 'continue_pull', 'release_arm', 'cancel']


class MotionRequest(BaseModel):
    motion_epoch: int = Field(ge=0)
    linear: float = Field(default=0.0, ge=-.25, le=.35, allow_inf_nan=False)
    angular: float = Field(default=0.0, ge=-.5, le=.5, allow_inf_nan=False)
    duration: float = Field(default=1.0, ge=0, le=8, allow_inf_nan=False)


class ObserveRequest(BaseModel):
    model: str = Field(default="qwen3.5:2b", min_length=1, max_length=100, pattern=r"^[a-zA-Z0-9_.:\-/]+$")


class ReviewRequest(BaseModel):
    decision: Literal["human_confirmed", "human_rejected"]
    label: str | None = Field(default=None, min_length=1, max_length=80)


class NavigationGoal(BaseModel):
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)
    yaw: float = Field(default=0.0, ge=-math.pi, le=math.pi, allow_inf_nan=False)


def navigation_service():
    node = SHARED_STATE.get("ros_node")
    if node is None or getattr(node, "navigation", None) is None:
        raise HTTPException(503, "Gateway ROS indisponível")
    return node.navigation


def exploration_active():
    agent=SHARED_STATE.get("agent_system")
    return bool(agent and hasattr(agent, "exploration") and agent.exploration.active)


def manual_pull_active():
    node = SHARED_STATE.get("ros_node")
    session = getattr(node, "manual_pull_session", None) if node is not None else None
    return bool(session is not None and session.active)


def _manual_pull_snapshot(ros_node):
    if ros_node is None:
        return None
    adapter = getattr(ros_node, "manual_pull_adapter", None)
    if adapter is not None and callable(getattr(adapter, "telemetry_snapshot", None)):
        return adapter.telemetry_snapshot()
    session = getattr(ros_node, "manual_pull_session", None)
    if session is not None and callable(getattr(session, "telemetry_snapshot", None)):
        return session.telemetry_snapshot()
    return None


_BATTERY_DEFAULT: Dict[str, Any] = {"voltage": None, "percentage": None, "status": "Sem dados", "source": None}
_SIM_PROFILE_DEFAULTS: Dict[str, Any] = {
    "mode": "sim",
    "shadow_mode": False,
    "confirm_motion": False,
    "use_sim_time": True,
    "ros_domain_id": 0,
    "single_lidar_360": False,
    "actuation_owner": "safety_bridge",
    "push_to_talk_default": False,
}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _finite_or_none(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _battery_public(ros_node) -> Dict[str, Any]:
    """Real battery telemetry when the node exposes battery_snapshot(); never invents 0 %."""
    fn = getattr(ros_node, "battery_snapshot", None) if ros_node is not None else None
    if callable(fn):
        try:
            snap = fn()
        except Exception:
            snap = None
        if isinstance(snap, dict):
            voltage = _finite_or_none(snap.get("voltage"))
            pct = _finite_or_none(snap.get("percentage"))
            if pct is not None:
                pct = round(min(100.0, max(0.0, pct)), 1)
            status = snap.get("status")
            source = snap.get("source")
            out: Dict[str, Any] = {
                "voltage": round(voltage, 2) if voltage is not None else None,
                "percentage": pct,
                "status": status[:80] if isinstance(status, str) and status.strip() else "Sem dados",
                "source": source[:120] if isinstance(source, str) and source.strip() else None,
            }
            age = _finite_or_none(snap.get("age_s"))
            if age is not None:
                out["age_s"] = round(max(0.0, age), 2)
            return out
    return dict(_BATTERY_DEFAULT)


def _runtime_profile_public(ros_node) -> Dict[str, Any]:
    """Public runtime profile (real ros_node.runtime_profile, else safe sim defaults + env flags)."""
    profile = getattr(ros_node, "runtime_profile", None) if ros_node is not None else None
    fn = getattr(profile, "to_public_dict", None) if profile is not None else None
    if callable(fn):
        try:
            raw = fn()
        except Exception:
            raw = None
        if isinstance(raw, dict):
            out = dict(_SIM_PROFILE_DEFAULTS)
            for key, val in raw.items():
                if isinstance(key, str) and (val is None or isinstance(val, (bool, int, str))):
                    out[key] = val
                elif isinstance(key, str) and isinstance(val, float) and math.isfinite(val):
                    out[key] = val
            return out
    out = dict(_SIM_PROFILE_DEFAULTS)
    out["shadow_mode"] = _env_flag("NARA_SHADOW_MODE")
    out["confirm_motion"] = _env_flag("NARA_CONFIRM_MOTION")
    return out


def _shadow_mode_active(ros_node=None) -> bool:
    node = ros_node if ros_node is not None else SHARED_STATE.get("ros_node")
    profile = getattr(node, "runtime_profile", None) if node is not None else None
    raw = getattr(profile, "shadow_mode", None) if profile is not None else None
    return raw if isinstance(raw, bool) else _env_flag("NARA_SHADOW_MODE")


def _raise_if_shadow_mode(ros_node=None) -> None:
    if _shadow_mode_active(ros_node):
        raise HTTPException(409, "[MODO SOMBRA] Cadeira em modo somente leitura; nenhum movimento é enviado.")


def _bridge_ack_required(ros_node) -> bool:
    """True only when local SafetyNavigationBridge owns cmd_vel and publishes /safety/ack."""
    profile = getattr(ros_node, "runtime_profile", None) if ros_node is not None else None
    if profile is not None:
        may = getattr(profile, "may_publish_cmd_vel", None)
        if isinstance(may, bool):
            return may
        owner = getattr(profile, "actuation_owner", None)
        if isinstance(owner, str):
            return owner == "safety_bridge" and getattr(profile, "shadow_mode", False) is False
    if os.getenv("NARA_ACTUATION_OWNER", "").strip() == "base_nav2":
        return False
    return not _env_flag("NARA_SHADOW_MODE")


def _mission_proposal_public(ros_node) -> Optional[Dict[str, Any]]:
    """Sanitized public view of the held motion proposal (no internal dispatch/scene fields)."""
    if ros_node is None:
        return None
    with getattr(ros_node, "lock", nullcontext()):
        raw = getattr(ros_node, "mission_proposal", None)
        proposal = dict(raw) if isinstance(raw, dict) else None
    if proposal is None:
        return None
    if proposal.get("proposal_id"):
        expires = _finite_or_none(proposal.get("expires_at"))
        if expires is None:
            return None
        remaining = expires - time.monotonic()
        if remaining <= 0:
            return None
        summary = proposal.get("summary")
        return {
            "proposal_id": str(proposal["proposal_id"])[:32],
            "action_type": str(proposal.get("action_type") or "")[:40],
            "summary": summary[:300] if isinstance(summary, str) else "",
            "remaining_s": int(math.ceil(min(remaining, 20.0))),
            "language": proposal.get("language") if proposal.get("language") in {"pt-BR", "en-US"} else "pt-BR",
            "kind": "motion_confirmation",
        }
    legacy_id = proposal.get("id")
    if not isinstance(legacy_id, str) or not legacy_id:
        return None
    expires = _finite_or_none(proposal.get("expires_at"))
    remaining = (expires - time.time()) if expires is not None else None
    if remaining is not None and remaining <= 0:
        return None
    label = proposal.get("label") or proposal.get("object_id") or ""
    return {
        "proposal_id": legacy_id[:64],
        "action_type": "navigate_to",
        "summary": str(label)[:300],
        "remaining_s": int(math.ceil(remaining)) if remaining is not None else None,
        "language": "pt-BR",
        "kind": "semantic_goal",
    }


def _assisted_fsm_snapshot(ros_node):
    if ros_node is None:
        return None
    adapter = getattr(ros_node, "manual_pull_adapter", None)
    fsm = getattr(adapter, "fsm", None) if adapter is not None else None
    if fsm is not None and callable(getattr(fsm, "snapshot", None)):
        return fsm.snapshot()
    return None


def _handle_preflight_snapshot(ros_node):
    if ros_node is None:
        return None
    preflight = getattr(ros_node, "handle_preflight", None)
    if preflight is None or not callable(getattr(preflight, "snapshot", None)):
        return None
    raw = preflight.snapshot()
    if not isinstance(raw, dict):
        return None
    verdict = str(raw.get("verdict") or "")
    stage_metrics = raw.get("stage_metrics") if isinstance(raw.get("stage_metrics"), dict) else {}
    surface_samples = 0
    unknown_samples = 0
    for stage in ("preparation", "approach"):
        metrics = stage_metrics.get(stage)
        if isinstance(metrics, dict):
            surface_samples += int(metrics.get("surface_samples", 0) or 0)
            unknown_samples += int(metrics.get("unknown_samples", 0) or 0)
    veto_code = raw.get("veto_code")
    return {
        **raw,
        "status": verdict or ("approved" if not veto_code or veto_code == "none" else "vetoed"),
        "reason": None if veto_code in (None, "", "none") else veto_code,
        "surface_samples": surface_samples,
        "unknown_samples": unknown_samples,
    }


def _format_handle_telemetry(
    obs: Dict[str, Any],
    doors: List[Dict[str, Any]],
    freshness_helper=None,
) -> Optional[Dict[str, Any]]:
    door_id = obs.get("door_id") if isinstance(obs.get("door_id"), str) else None
    door = None
    if isinstance(doors, list):
        if door_id:
            door = next((d for d in doors if isinstance(d, dict) and d.get("id") == door_id), None)
        if door is None:
            door = next(
                (d for d in doors if isinstance(d, dict) and isinstance(d.get("handle"), dict)),
                None,
            )
            if door is not None and door_id is None:
                door_id = door.get("id")
    fresh = {}
    if door_id and callable(freshness_helper):
        try:
            fresh = freshness_helper(door_id, doors) or {}
        except Exception:
            fresh = {}

    handle = door.get("handle") if isinstance(door, dict) and isinstance(door.get("handle"), dict) else {}
    obs_state = obs.get("state")
    stage = obs.get("stage") or obs_state
    obs_views = obs.get("active_views")
    if obs_views is None:
        obs_views = obs.get("multi_view_count", obs.get("views_confirmed"))
    multi_view_count = int(
        fresh.get("active_views")
        if fresh.get("active_views") is not None
        else (obs_views if obs_views is not None else handle.get("multi_view_count", 0))
        or 0
    )
    required_views = int(
        fresh.get("required_views")
        or obs.get("required_views")
        or obs.get("views_required")
        or 3
    )
    oldest_age = fresh.get("oldest_view_age_s")
    if oldest_age is None:
        oldest_age = obs.get("oldest_view_age_s", handle.get("oldest_view_age_s", handle.get("visual_age_s")))
    newest_age = fresh.get("newest_view_age_s")
    if newest_age is None:
        newest_age = obs.get("newest_view_age_s", handle.get("newest_view_age_s"))
    visual_age = handle.get("visual_age_s")
    if visual_age is None:
        visual_age = obs.get("visual_age_s")
    if visual_age is None:
        visual_age = oldest_age
    freshness_basis = fresh.get("freshness_basis") or obs.get("freshness_basis") or handle.get("freshness_basis")
    ttl_s = 240.0 if freshness_basis in {"active_mission_drift_bounded", "chain_of_custody"} else 120.0
    remaining = fresh.get("remaining_freshness_s")
    if remaining is None:
        remaining = obs.get("remaining_freshness_s", handle.get("remaining_freshness_s"))
    if remaining is None and isinstance(oldest_age, (int, float)) and math.isfinite(oldest_age):
        remaining = round(max(0.0, ttl_s - float(oldest_age)), 2)
    diversity = handle.get("view_diversity") if isinstance(handle.get("view_diversity"), dict) else {}
    obs_diversity = obs.get("view_diversity") if isinstance(obs.get("view_diversity"), dict) else {}
    max_baseline_m = diversity.get("max_baseline_m")
    if max_baseline_m is None:
        max_baseline_m = fresh.get("max_baseline_m", obs_diversity.get("max_baseline_m", obs.get("max_baseline_m")))
    max_parallax_deg = diversity.get("max_parallax_deg")
    if max_parallax_deg is None:
        max_parallax_deg = fresh.get("max_parallax_deg", obs_diversity.get("max_parallax_deg", obs.get("max_parallax_deg")))
    if max_parallax_deg is None:
        max_parallax_rad = diversity.get("max_parallax_rad")
        if max_parallax_rad is None:
            max_parallax_rad = fresh.get("max_parallax_rad", obs_diversity.get("max_parallax_rad", obs.get("max_parallax_rad")))
        if isinstance(max_parallax_rad, (int, float)) and not isinstance(max_parallax_rad, bool) and math.isfinite(max_parallax_rad):
            max_parallax_deg = round(math.degrees(float(max_parallax_rad)), 2)
    has_conflict = bool(
        fresh.get("handle_conflict")
        or obs.get("handle_conflict")
        or obs.get("has_conflict")
        or (isinstance(door, dict) and door.get("handle_conflict_stamp_s") is not None)
    )
    active = bool(
        door_id
        or multi_view_count > 0
        or has_conflict
        or (isinstance(obs_state, str) and obs_state not in {"", "idle", "none"})
    )
    if not active:
        return None
    detail = fresh.get("detail") or obs.get("detail") or handle.get("detail")
    return {
        "active": active,
        "door_id": door_id,
        "observation_state": obs_state,
        "state": obs_state or "idle",
        "stage": stage or "idle",
        "multi_view_count": multi_view_count,
        "views_confirmed": multi_view_count,
        "required_views": required_views,
        "views_required": required_views,
        "visual_age_s": round(float(visual_age), 2) if isinstance(visual_age, (int, float)) and math.isfinite(visual_age) else None,
        "oldest_view_age_s": round(float(oldest_age), 2) if isinstance(oldest_age, (int, float)) and math.isfinite(oldest_age) else None,
        "oldest_confirmed_view_age_s": round(float(oldest_age), 2) if isinstance(oldest_age, (int, float)) and math.isfinite(oldest_age) else None,
        "newest_view_age_s": round(float(newest_age), 2) if isinstance(newest_age, (int, float)) and math.isfinite(newest_age) else None,
        "remaining_freshness_s": round(float(remaining), 2) if isinstance(remaining, (int, float)) and math.isfinite(remaining) else None,
        "ttl_s": ttl_s,
        "freshness_window_s": ttl_s,
        "freshness_basis": freshness_basis,
        "max_baseline_m": max_baseline_m,
        "max_parallax_deg": max_parallax_deg,
        "has_conflict": has_conflict,
        "handle_conflict": has_conflict,
        "detail": detail,
        "vlm_fallback_active": bool(fresh.get("vlm_fallback_active", obs.get("vlm_fallback_active", False))),
        "vlm_provider": fresh.get("vlm_provider") or obs.get("vlm_provider"),
    }


def _handle_telemetry_snapshot(ros_node):
    """Lightweight O(1) scalar handle freshness summary (no 3D point clouds; lock released before deepcopy)."""
    if ros_node is None:
        return None
    mapping = getattr(ros_node, "mapping", None)
    if mapping is None:
        return None
    with getattr(mapping, "lock", nullcontext()):
        status = getattr(mapping, "status", None)
        obs = status.get("handle_observation") if isinstance(status, dict) else None
        obs = dict(obs) if isinstance(obs, dict) else {}
        poses = dict(getattr(mapping, "slam_poses", {}) or {})
        closed_doors_store = getattr(mapping, "closed_doors", None)
        snap_helper = getattr(mapping, "_closed_doors_snapshot", None)
        freshness_helper = getattr(mapping, "_handle_freshness_telemetry", None)

    doors = []
    if closed_doors_store is not None and callable(getattr(closed_doors_store, "snapshot", None)):
        try:
            doors = snap_helper(poses) if callable(snap_helper) else closed_doors_store.snapshot(poses)
            if not isinstance(doors, list):
                doors = []
        except Exception:
            doors = []
    return _format_handle_telemetry(obs, doors, freshness_helper)


_ACTIVE_INSPECTION_STAGES = frozenset({
    "approaching",
    "approaching_to_verify",
    "advancing_toward_standoff",
    "approaching_standoff",
    "inspecting_frontal",
    "aligning_crossing",
    "crossing_threshold",
    "measuring_aperture",
    "verifying",
    "inspecting",
    "queued",
    "in_flight",
    "running",
    "crossing",
    "aligning",
})
_IDLE_INSPECTION_STAGES = frozenset({
    "",
    "idle",
    "none",
    "done",
    "completed",
    "complete",
    "canceled",
    "cancelled",
    "failed",
    "aborted",
    "interrupted",
    "blocked",
    "closed",
    "rejected",
})
_OPENING_TO_DOOR_STATUS = {
    "open_confirmed": "open",
    "verifying": "verifying",
    "closed_or_glass": "closed",
    "needs_approach": "uncertain",
}


def _normalize_door_inspection(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    status = str(raw.get("status") or "").strip().lower()
    stage = str(raw.get("stage") or status or "").strip()
    stage_low = stage.lower()
    explicit_active = raw.get("active")
    if isinstance(explicit_active, bool):
        active = explicit_active
    elif status in _IDLE_INSPECTION_STAGES and stage_low in _IDLE_INSPECTION_STAGES:
        active = False
    else:
        active = status in _ACTIVE_INSPECTION_STAGES or stage_low in _ACTIVE_INSPECTION_STAGES
    if not active:
        return None
    target_id = raw.get("target_id") or raw.get("resolved_target_id") or raw.get("door_id")
    if not isinstance(target_id, str) or not target_id.strip():
        target_id = None
    resolved_id = raw.get("resolved_target_id")
    if not isinstance(resolved_id, str) or not resolved_id.strip():
        resolved_id = None
    detail = raw.get("detail")
    if not isinstance(detail, str) or not detail.strip():
        detail = None
    dist = raw.get("distance_m")
    if isinstance(dist, (int, float)) and not isinstance(dist, bool) and math.isfinite(dist):
        dist = round(float(dist), 2)
    else:
        dist = None
    out: Dict[str, Any] = {
        "active": True,
        "target_id": target_id,
        "stage": stage or None,
        "detail": detail,
        "distance_m": dist,
    }
    if resolved_id and resolved_id != target_id:
        out["resolved_target_id"] = resolved_id
    return out


def _door_inspection_snapshot(
    ros_node,
    *,
    mapping_status: Optional[Dict[str, Any]] = None,
    mapping_inspections: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Read-only real-sensor active door inspection / crossing telemetry (None when idle)."""
    agent = SHARED_STATE.get("agent_system")
    if agent is not None:
        snap_fn = getattr(agent, "door_inspection_snapshot", None)
        if callable(snap_fn):
            try:
                norm = _normalize_door_inspection(snap_fn())
                if norm is not None:
                    return norm
            except Exception:
                pass
        raw_active = getattr(agent, "active_door_inspection", None)
        if isinstance(raw_active, dict):
            with getattr(agent, "_door_inspection_lock", nullcontext()):
                copied = dict(raw_active) if isinstance(getattr(agent, "active_door_inspection", None), dict) else None
            norm = _normalize_door_inspection(copied)
            if norm is not None:
                return norm

    mapping = getattr(ros_node, "mapping", None) if ros_node is not None else None
    if mapping_status is None and mapping is not None:
        with getattr(mapping, "lock", nullcontext()):
            raw_status = getattr(mapping, "status", None)
            mapping_status = dict(raw_status) if isinstance(raw_status, dict) else {}
            if mapping_inspections is None:
                raw_ins = getattr(mapping, "door_inspections", None)
                mapping_inspections = dict(raw_ins) if isinstance(raw_ins, dict) else {}
    if isinstance(mapping_status, dict):
        norm = _normalize_door_inspection(mapping_status.get("door_inspection"))
        if norm is not None:
            return norm
    if isinstance(mapping_inspections, dict) and mapping_inspections:
        for rec in reversed(list(mapping_inspections.values())):
            if not isinstance(rec, dict):
                continue
            done_ev = rec.get("done_event")
            if done_ev is not None and callable(getattr(done_ev, "is_set", None)) and done_ev.is_set():
                continue
            norm = _normalize_door_inspection(rec)
            if norm is not None:
                return norm

    if ros_node is not None:
        with getattr(ros_node, "lock", nullcontext()):
            node_ins = getattr(ros_node, "door_inspection", None)
            node_ins = dict(node_ins) if isinstance(node_ins, dict) else None
            route = getattr(ros_node, "route_mission", None)
            route = dict(route) if isinstance(route, dict) else None
        norm = _normalize_door_inspection(node_ins)
        if norm is not None:
            return norm
        if isinstance(route, dict):
            kind = str(route.get("kind") or "").strip().lower()
            stage = str(route.get("stage") or "").strip().lower()
            if kind in {"door_inspection", "door_crossing"} or stage in {
                "approaching_to_verify", "measuring_aperture", "door_inspection", "door_crossing", "crossing"
            }:
                norm = _normalize_door_inspection(route)
                if norm is not None:
                    return norm
    return None


def _extract_closed_door_ids(closed_doors: List[Dict[str, Any]]) -> set[str]:
    closed_ids: set[str] = set()
    for door in closed_doors:
        if not isinstance(door, dict):
            continue
        state = str(door.get("state") or "").strip().lower()
        kind = str(door.get("kind") or "").strip().lower()
        if (
            state in {"closed_hypothesis", "closed_measured", "closed", "closed_or_glass"}
            or door.get("blocking_surface_measured") is True
            or "glass" in kind
        ):
            for key in ("id", "observed_portal_id"):
                val = door.get(key)
                if isinstance(val, str) and val.strip():
                    closed_ids.add(val)
    return closed_ids


def _validate_session_record(
    rec: Any,
    *,
    generation: Any,
    map_id: Optional[str],
    now: float,
    ttl_s: float = 30.0,
) -> Optional[Dict[str, Any]]:
    if not isinstance(rec, dict):
        return None
    rec_gen = rec.get("generation")
    if generation is not None and rec_gen is not None and rec_gen != generation:
        return None
    rec_map = rec.get("map_id")
    if map_id and rec_map and rec_map != map_id:
        return None
    received_at = rec.get("received_at")
    if isinstance(received_at, (int, float)) and not isinstance(received_at, bool):
        if now - float(received_at) > ttl_s or now - float(received_at) < -5.0:
            return None
    return rec


def _enrich_door_entry(
    item: Any,
    *,
    door_inspection: Optional[Dict[str, Any]],
    door_opening_states: Dict[str, Any],
    door_verdicts: Dict[str, Any],
    closed_door_ids: set[str],
    generation: Any,
    map_id: Optional[str],
    now: float,
) -> Any:
    """Fail-closed passthrough of real-sensor door opening states without mutating cached frames."""
    if not isinstance(item, dict):
        return item
    entry = dict(item)
    item_id = entry.get("id") if isinstance(entry.get("id"), str) else None

    raw_opening = str(
        entry.get("opening_state")
        or entry.get("aperture_state")
        or entry.get("opening_status")
        or ""
    ).strip().lower()
    raw_state = str(entry.get("state") or "").strip().lower()
    raw_leaf = str(entry.get("leaf_state") or "").strip().lower()
    raw_door_status = str(entry.get("door_status") or "").strip().lower()
    raw_component = str(entry.get("component") or "").strip().lower()
    raw_stage = str(entry.get("inspection_stage") or "").strip().lower()
    blocking = entry.get("blocking_surface_measured") is True
    entry_glass = entry.get("glass_detected") is True

    mapped_raw = door_opening_states.get(item_id) if item_id else None
    mapped_opening = ""
    mapped_blocking = False
    mapped_stage = ""
    if isinstance(mapped_raw, str):
        mapped_opening = mapped_raw.strip().lower()
    else:
        mapped_dict = _validate_session_record(mapped_raw, generation=generation, map_id=map_id, now=now)
        if mapped_dict is not None:
            mapped_opening = str(
                mapped_dict.get("opening_state")
                or mapped_dict.get("aperture_state")
                or mapped_dict.get("opening_status")
                or ""
            ).strip().lower()
            if not mapped_opening and mapped_dict.get("confirmed") is True and mapped_dict.get("blocking_surface_measured") is not True:
                mapped_opening = "open_confirmed"
            mapped_blocking = mapped_dict.get("blocking_surface_measured") is True
            mapped_stage = str(mapped_dict.get("inspection_stage") or "").strip().lower()
            if mapped_dict.get("door_status") and not raw_door_status:
                raw_door_status = str(mapped_dict["door_status"]).strip().lower()

    observed_portal_id = str(entry.get("observed_portal_id") or "").strip()
    closed_leaf_id = str(entry.get("closed_leaf_id") or "").strip()
    raw_verdict = (
        (door_verdicts.get(item_id) if item_id else None)
        or (door_verdicts.get(observed_portal_id) if observed_portal_id else None)
        or (door_verdicts.get(closed_leaf_id) if closed_leaf_id else None)
    )
    verdict = _validate_session_record(
        raw_verdict,
        generation=generation,
        map_id=map_id,
        now=now,
    )
    verdict_opening = ""
    verdict_visual = ""
    verdict_blocking = False
    verdict_glass = False
    if verdict is not None:
        verdict_opening = str(
            verdict.get("opening_state")
            or verdict.get("aperture_state")
            or verdict.get("opening_status")
            or ""
        ).strip().lower()
        verdict_visual = str(verdict.get("visual_state") or verdict.get("passage_class") or "").strip().lower()
        verdict_blocking = (
            verdict.get("blocking_surface_measured") is True
            or verdict_visual in {"closed_solid", "closed_glass"}
        )
        verdict_glass = (
            (verdict.get("glass_detected") is True)
            or (verdict.get("glass_cues_visible") is True)
            or (verdict_visual == "closed_glass")
            or ("glass" in str(verdict.get("kind") or "").lower())
        )

    is_inspection_target = bool(
        door_inspection
        and door_inspection.get("active")
        and any(
            cid and cid in {door_inspection.get("target_id"), door_inspection.get("resolved_target_id")}
            for cid in (item_id, observed_portal_id, closed_leaf_id)
        )
    )
    live_explicit_open = (
        raw_opening in {"open_confirmed", "open_measured"}
        or raw_state in {"open_measured", "open_confirmed"}
        or raw_leaf in {"open", "open_confirmed"}
        or raw_door_status in {"open", "open_confirmed"}
    )
    is_in_closed_doors = bool(
        (item_id and item_id in closed_door_ids)
        or (closed_leaf_id and closed_leaf_id in closed_door_ids)
    )

    # Strict fail-closed precedence:
    # 1. Closed / obstructed / glass always takes precedence over any optimistic flag.
    if (
        blocking
        or entry_glass
        or mapped_blocking
        or verdict_blocking
        or raw_opening in {"closed_or_glass", "closed", "closed_hypothesis", "obstructed"}
        or mapped_opening in {"closed_or_glass", "closed", "closed_hypothesis", "obstructed"}
        or verdict_opening in {"closed_or_glass", "closed", "closed_hypothesis", "obstructed"}
        or raw_state in {"closed_hypothesis", "closed_measured", "closed", "closed_or_glass"}
        or raw_component == "door_leaf"
        or raw_leaf in {"closed", "closed_or_glass"}
        or raw_door_status in {"closed", "closed_or_glass"}
        or verdict_visual == "closed"
        or verdict_glass
        or (is_in_closed_doors and not live_explicit_open)
    ):
        opening_state = "closed_or_glass"
    # 2. Explicitly confirmed open by calibrated real-sensor aperture pipeline (never from width_m/frame_span_m alone).
    elif (
        live_explicit_open
        or mapped_opening in {"open_confirmed", "open_measured"}
        or verdict_opening in {"open_confirmed", "open_measured"}
        or (verdict is not None and str(verdict.get("state") or "").strip().lower() in {"open_measured", "open_confirmed"})
    ):
        opening_state = "open_confirmed"
    # 3. Active approach / aperture verification in progress.
    elif (
        is_inspection_target
        or raw_opening == "verifying"
        or mapped_opening == "verifying"
        or verdict_opening == "verifying"
        or raw_state == "verifying"
        or raw_door_status == "verifying"
        or raw_stage in _ACTIVE_INSPECTION_STAGES
        or mapped_stage in _ACTIVE_INSPECTION_STAGES
    ):
        opening_state = "verifying"
    # 4. Fail-closed default: requires closer frontal approach/verification.
    else:
        opening_state = "needs_approach"

    entry["opening_state"] = opening_state
    entry["aperture_state"] = opening_state
    entry["door_status"] = _OPENING_TO_DOOR_STATUS[opening_state]
    if is_inspection_target and door_inspection.get("stage") and not entry.get("inspection_stage"):
        entry["inspection_stage"] = door_inspection["stage"]
    return entry


class _DetachedMappingProxy:
    """Shallow read-only view of MappingService fields so NumPy reprojection runs outside mapping.lock."""

    __slots__ = ("_mapping", "_overrides")

    def __init__(self, mapping, overrides: Dict[str, Any]):
        self._mapping = mapping
        self._overrides = overrides

    def __getattr__(self, name: str):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._mapping, name)


def _perception_queue_snapshot(ros_node):
    mapping = getattr(ros_node, "mapping", None) if ros_node is not None else None
    events = getattr(mapping, "events", None) if mapping is not None else None
    if events is None or not callable(getattr(events, "snapshot", None)):
        return None
    try:
        snap = events.snapshot()
        if isinstance(snap, dict):
            pending = snap.get("pending", 0)
            if isinstance(pending, int) and not isinstance(pending, bool):
                count = pending
            elif isinstance(pending, (list, tuple, set, dict)):
                count = len(pending)
            else:
                count = 0
            return {
                "pending_count": count,
                "pending_by_tier": dict(snap.get("pending_by_tier", {})) if isinstance(snap.get("pending_by_tier"), dict) else {},
            }
    except Exception:
        return None
    return None


_NAVIGATION_JSON_CACHE_LOCK = threading.RLock()
_NAVIGATION_JSON_CACHE: Dict[int, tuple[tuple[Any, ...], str, bytes]] = {}
_NAVIGATION_PNG_ETAG_LOCK = threading.RLock()
_NAVIGATION_PNG_ETAG: Dict[int, tuple[Any, bytes, str]] = {}
_UNHASHABLE_SENTINEL = object()
_NAV_STANDARD_KEYS = frozenset({
    "status", "detail", "active", "token", "stop_latched", "requires_stop",
    "server_ready", "goal", "feedback", "grid", "plan", "map_to_odom",
    "action_name", "waypoints", "events",
})


def _normalize_etag_token(raw: str) -> str:
    token = raw.strip()
    if token.startswith("W/") or token.startswith("w/"):
        token = token[2:].strip()
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        token = token[1:-1]
    return token


def _if_none_match_hit(if_none_match: Optional[str], current_etag: str) -> bool:
    if not if_none_match:
        return False
    target = _normalize_etag_token(current_etag)
    for candidate in if_none_match.split(","):
        cleaned = candidate.strip()
        if not cleaned:
            continue
        if cleaned == "*":
            return True
        if _normalize_etag_token(cleaned) == target:
            return True
    return False


def _freeze_nav_value(value: Any, *, depth: int = 0) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if depth >= 3:
        return _UNHASHABLE_SENTINEL
    if isinstance(value, (list, tuple)):
        if len(value) > 16:
            return _UNHASHABLE_SENTINEL
        items = tuple(_freeze_nav_value(v, depth=depth + 1) for v in value)
        if _UNHASHABLE_SENTINEL in items:
            return _UNHASHABLE_SENTINEL
        return items
    if isinstance(value, dict):
        if len(value) > 16:
            return _UNHASHABLE_SENTINEL
        items = []
        for k in sorted(value.keys(), key=str):
            fv = _freeze_nav_value(value[k], depth=depth + 1)
            if fv is _UNHASHABLE_SENTINEL:
                return _UNHASHABLE_SENTINEL
            items.append((str(k), fv))
        return tuple(items)
    return _UNHASHABLE_SENTINEL


def _navigation_cache_key(service: Any, snap: Dict[str, Any]) -> Optional[tuple[Any, ...]]:
    """Build a lightweight composite cache key from grid version, status, token, plan length, and state fields."""
    if not isinstance(snap, dict) or not set(snap.keys()).issubset(_NAV_STANDARD_KEYS):
        return None
    grid_sig = _freeze_nav_value(snap.get("grid"))
    goal_sig = _freeze_nav_value(snap.get("goal"))
    feedback_sig = _freeze_nav_value(snap.get("feedback"))
    map_to_odom_sig = _freeze_nav_value(snap.get("map_to_odom"))
    if _UNHASHABLE_SENTINEL in (grid_sig, goal_sig, feedback_sig, map_to_odom_sig):
        return None

    plan = snap.get("plan")
    if isinstance(plan, (list, tuple)):
        n_plan = len(plan)
        if n_plan == 0:
            plan_sig: Any = (0,)
        else:
            p0 = _freeze_nav_value(plan[0])
            pm = _freeze_nav_value(plan[n_plan // 2])
            pl = _freeze_nav_value(plan[-1])
            if _UNHASHABLE_SENTINEL in (p0, pm, pl):
                return None
            plan_sig = (n_plan, p0, pm, pl)
    else:
        plan_sig = _freeze_nav_value(plan)
        if plan_sig is _UNHASHABLE_SENTINEL:
            return None

    waypoints = snap.get("waypoints")
    if isinstance(waypoints, (list, tuple)):
        n_wp = len(waypoints)
        if n_wp == 0:
            wp_sig: Any = (0,)
        else:
            w0 = _freeze_nav_value(waypoints[0])
            wl = _freeze_nav_value(waypoints[-1])
            if _UNHASHABLE_SENTINEL in (w0, wl):
                return None
            wp_sig = (n_wp, w0, wl)
    else:
        wp_sig = _freeze_nav_value(waypoints)
        if wp_sig is _UNHASHABLE_SENTINEL:
            return None

    events = snap.get("events")
    if isinstance(events, (list, tuple)):
        n_ev = len(events)
        if n_ev == 0:
            ev_sig: Any = (0,)
        else:
            e0 = _freeze_nav_value(events[0])
            el = _freeze_nav_value(events[-1])
            if _UNHASHABLE_SENTINEL in (e0, el):
                return None
            ev_sig = (n_ev, e0, el)
    else:
        ev_sig = _freeze_nav_value(events)
        if ev_sig is _UNHASHABLE_SENTINEL:
            return None

    return (
        id(service),
        grid_sig,
        snap.get("status"),
        snap.get("detail"),
        snap.get("active"),
        snap.get("token"),
        snap.get("stop_latched"),
        snap.get("requires_stop"),
        snap.get("server_ready"),
        snap.get("action_name"),
        goal_sig,
        feedback_sig,
        map_to_odom_sig,
        plan_sig,
        wp_sig,
        ev_sig,
    )


def _prepare_navigation_json_response(
    service,
    *,
    if_none_match: Optional[str] = None,
) -> tuple[int, Optional[bytes], str]:
    """Snapshot navigation state off the event loop with lightweight caching and strong ETag/304."""
    snap = service.snapshot()
    cache_key = _navigation_cache_key(service, snap)
    service_id = id(service)
    if cache_key is not None:
        with _NAVIGATION_JSON_CACHE_LOCK:
            cached = _NAVIGATION_JSON_CACHE.get(service_id)
            if cached is not None and cached[0] == cache_key:
                etag, payload = cached[1], cached[2]
                if _if_none_match_hit(if_none_match, etag):
                    return 304, None, etag
                return 200, payload, etag
    payload = _dumps_json_bytes(snap)
    etag = f'"{hashlib.sha256(payload).hexdigest()[:24]}"'
    if cache_key is not None:
        with _NAVIGATION_JSON_CACHE_LOCK:
            if len(_NAVIGATION_JSON_CACHE) >= 16 and service_id not in _NAVIGATION_JSON_CACHE:
                _NAVIGATION_JSON_CACHE.clear()
            _NAVIGATION_JSON_CACHE[service_id] = (cache_key, etag, payload)
    if _if_none_match_hit(if_none_match, etag):
        return 304, None, etag
    return 200, payload, etag


def _prepare_navigation_map_png(
    service,
    *,
    if_none_match: Optional[str] = None,
) -> tuple[int, Optional[bytes], str]:
    """Read SLAM map PNG off the event loop with strong ETag/304 support."""
    with getattr(service, "lock", nullcontext()):
        content = getattr(service, "png", b"")
        version = getattr(service, "version", None)
    if not content:
        return 503, None, ""
    service_id = id(service)
    etag = ""
    with _NAVIGATION_PNG_ETAG_LOCK:
        cached = _NAVIGATION_PNG_ETAG.get(service_id)
        if cached is not None and cached[0] == version and cached[1] is content:
            etag = cached[2]
    if not etag:
        digest = hashlib.sha256(content).hexdigest()[:16]
        etag = f'"{version}-{len(content)}-{digest}"' if version is not None else f'"{len(content)}-{digest}"'
        with _NAVIGATION_PNG_ETAG_LOCK:
            if len(_NAVIGATION_PNG_ETAG) >= 16 and service_id not in _NAVIGATION_PNG_ETAG:
                _NAVIGATION_PNG_ETAG.clear()
            _NAVIGATION_PNG_ETAG[service_id] = (version, content, etag)
    if _if_none_match_hit(if_none_match, etag):
        return 304, None, etag
    return 200, content, etag


@app.get("/api/navigation", dependencies=[Depends(require_session_if_configured)])
async def navigation_state(request: Request):
    service = navigation_service()
    if_none_match = request.headers.get("if-none-match")
    status_code, payload, etag = await asyncio.to_thread(
        _prepare_navigation_json_response,
        service,
        if_none_match=if_none_match,
    )
    headers = {
        "ETag": etag,
        "Cache-Control": "private, no-cache",
    }
    if status_code == 304:
        return Response(status_code=304, headers={**headers, "Vary": "Accept-Encoding"})
    return Response(content=payload, media_type="application/json", headers=headers)


@app.get("/api/navigation/map.png", dependencies=[Depends(require_session_if_configured)])
async def navigation_map(request: Request):
    service = navigation_service()
    if_none_match = request.headers.get("if-none-match")
    status_code, content, etag = await asyncio.to_thread(
        _prepare_navigation_map_png,
        service,
        if_none_match=if_none_match,
    )
    if status_code == 503 or (status_code == 200 and not content):
        raise HTTPException(503, "Aguardando mapa SLAM")
    headers = {
        "ETag": etag,
        "Cache-Control": "private, no-cache",
    }
    if status_code == 304:
        return Response(status_code=304, headers={**headers, "Vary": "Accept-Encoding"})
    return Response(content, media_type="image/png", headers=headers)


@app.post("/api/navigation/goal", dependencies=[Depends(require_session_if_configured)])
async def navigation_goal(req: NavigationGoal):
    service = navigation_service()
    agent = SHARED_STATE.get("agent_system")

    def _send_goal():
        _raise_if_shadow_mode()
        if manual_pull_active():
            raise HTTPException(409, "Assistência manual de porta ativa; solte e recolha o braço antes de enviar meta Nav2")
        if exploration_active() or (agent and agent.command_lock.locked()):
            raise HTTPException(409, "Aguarde o comando atual e pause a exploração")
        accepted, reason = service.send(req.x, req.y, req.yaw)
        if not accepted:
            raise HTTPException(409, reason)
        return {"status": "requested", "detail": reason}

    return await asyncio.to_thread(_send_goal)


@app.get("/api/navigation/export.zip", dependencies=[Depends(require_session_if_configured)])
async def export_navigation():
    try:
        content = await asyncio.to_thread(navigation_service().export_map)
    except ValueError as exc:
        raise HTTPException(503, str(exc))
    return Response(content, media_type="application/zip",
                    headers={"Content-Disposition":'attachment; filename="nara_slam_map.zip"'})


@app.post("/api/navigation/proposals/{proposal_id}/approve", dependencies=[Depends(require_session_if_configured)])
async def approve_semantic_goal(proposal_id: str):
    node = SHARED_STATE.get("ros_node")
    agent = SHARED_STATE.get("agent_system")
    if node is None or agent is None:
        raise HTTPException(503, "Gateway ROS ou agente indisponível")
    if getattr(node, "mapping", None) is None or getattr(node, "navigation", None) is None:
        raise HTTPException(503, "Serviços de mapeamento ou navegação indisponíveis")

    def _approve():
        if manual_pull_active():
            raise HTTPException(409, "Assistência manual de porta ativa; solte e recolha o braço antes de aprovar navegação")
        if agent.command_lock.locked() or exploration_active():
            raise HTTPException(409, "Aguarde o comando atual e pause a exploração")
        _raise_if_shadow_mode(node)
        with node.lock:
            proposal = dict(node.mission_proposal) if isinstance(node.mission_proposal, dict) else None
            if (not proposal or proposal.get("id") != proposal_id or
                not isinstance(proposal.get("expires_at"), (int, float)) or
                proposal["expires_at"] < time.time() or proposal.get("motion_epoch") != node.motion_epoch):
                raise HTTPException(409, "A proposta expirou ou foi cancelada; solicite outra")
            expected_epoch = node.motion_epoch
        # Snapshot objects OUTSIDE node.lock to enforce canonical lock DAG (never node.lock -> mapping.lock).
        objects = node.mapping.snapshot(0)["objects"]
        if not any(o["id"] == proposal["object_id"] and o["semantic_status"] in {"human_confirmed", "multi_view_supported"} for o in objects):
            raise HTTPException(409, "O marco já não está confirmado")
        with node.lock:
            current_proposal = node.mission_proposal
            if (not isinstance(current_proposal, dict) or current_proposal.get("id") != proposal_id or
                current_proposal["expires_at"] < time.time() or current_proposal["motion_epoch"] != node.motion_epoch or
                node.motion_epoch != expected_epoch):
                raise HTTPException(409, "A proposta expirou ou foi cancelada; solicite outra")
            accepted, reason = node.navigation.send(current_proposal["x"], current_proposal["y"], current_proposal["yaw"])
            if not accepted:
                raise HTTPException(409, reason)
            node.mission_proposal = None
        return {"status": "requested", "detail": reason}

    return await asyncio.to_thread(_approve)


@app.post("/api/mapping/objects/{object_id}/review", dependencies=[Depends(require_session_if_configured)])
async def review_object(object_id: str, req: ReviewRequest):
    service = mapping_service()
    found = await asyncio.to_thread(service.map.review, object_id, req.decision, req.label)
    if not found:
        raise HTTPException(404, "Marco não encontrado")
    return {"status": req.decision}


def mapping_service():
    node = SHARED_STATE.get("ros_node")
    if node is None or getattr(node, "mapping", None) is None:
        raise HTTPException(503, "Mapeador RGB-D indisponível")
    return node.mapping


def _strip_pose_heavy_fields(pose: Any) -> Any:
    if not isinstance(pose, dict):
        return pose
    if "visibility" not in pose and "odometry_camera" not in pose:
        return pose
    return {k: v for k, v in pose.items() if k not in {"visibility", "odometry_camera"}}


def _sanitize_mapping_http_payload(
    result: Dict[str, Any],
    *,
    include_images: bool = True,
    full: bool = False,
) -> Dict[str, Any]:
    """Return a non-mutating HTTP projection stripping heavy visibility rays and optional base64 images."""
    if not isinstance(result, dict):
        return result
    if include_images and full:
        return result
    projected = dict(result)
    obs = projected.get("visual_observation")
    if isinstance(obs, dict):
        obs_copy = dict(obs)
        if not include_images:
            had_image = any(k in obs_copy for k in ("image", "image_b64", "jpeg", "thumbnail"))
            for img_key in ("image", "image_b64", "jpeg", "thumbnail"):
                obs_copy.pop(img_key, None)
            kf_id = obs_copy.get("keyframe_id")
            if had_image and isinstance(kf_id, str) and kf_id.strip():
                obs_copy.setdefault(
                    "image_url",
                    f"/api/mapping/keyframes/{quote(kf_id, safe='')}/image",
                )
        if not full and isinstance(obs_copy.get("capture_pose"), dict):
            obs_copy["capture_pose"] = _strip_pose_heavy_fields(obs_copy["capture_pose"])
        projected["visual_observation"] = obs_copy

    mem = projected.get("semantic_memory")
    if isinstance(mem, dict):
        mem_copy = dict(mem)
        keyframes = mem_copy.get("keyframes")
        if isinstance(keyframes, list):
            clean_kfs = []
            for kf in keyframes:
                if not isinstance(kf, dict):
                    clean_kfs.append(kf)
                    continue
                kf_copy = dict(kf)
                if not include_images:
                    for img_key in ("image", "image_b64", "jpeg", "thumbnail"):
                        kf_copy.pop(img_key, None)
                if not full and isinstance(kf_copy.get("pose"), dict):
                    kf_copy["pose"] = _strip_pose_heavy_fields(kf_copy["pose"])
                clean_kfs.append(kf_copy)
            mem_copy["keyframes"] = clean_kfs
        regions = mem_copy.get("regions")
        if not full and isinstance(regions, list):
            clean_regions = []
            for reg in regions:
                if not isinstance(reg, dict):
                    clean_regions.append(reg)
                    continue
                reg_copy = dict(reg)
                for pose_key in ("last_independent_pose", "last_capture_pose", "pose"):
                    if isinstance(reg_copy.get(pose_key), dict):
                        reg_copy[pose_key] = _strip_pose_heavy_fields(reg_copy[pose_key])
                clean_regions.append(reg_copy)
            mem_copy["regions"] = clean_regions
        projected["semantic_memory"] = mem_copy
    return projected


def _prepare_mapping_json_response(
    service,
    *,
    limit: Optional[int] = None,
    pop_points: bool = False,
    include_images: bool = True,
    full: bool = False,
    if_none_match: Optional[str] = None,
) -> tuple[int, Optional[bytes], str]:
    """Snapshot mapping state, project HTTP payload, and serialize JSON off the event loop."""
    result = service.snapshot() if limit is None else service.snapshot(limit)
    if isinstance(result, dict):
        result = dict(result)
        if pop_points:
            result.pop("points", None)
        result = _sanitize_mapping_http_payload(
            result,
            include_images=include_images,
            full=full,
        )
    payload = _dumps_json_bytes(result)
    etag = f'"{hashlib.sha256(payload).hexdigest()[:24]}"'
    if _if_none_match_hit(if_none_match, etag):
        return 304, None, etag
    return 200, payload, etag


@app.get("/api/mapping", dependencies=[Depends(require_session_if_configured)])
async def get_mapping(
    request: Request,
    include_images: bool = True,
    full: bool = False,
):
    service = mapping_service()
    if_none_match = request.headers.get("if-none-match")
    status_code, payload, etag = await asyncio.to_thread(
        _prepare_mapping_json_response,
        service,
        limit=None,
        pop_points=False,
        include_images=include_images,
        full=full,
        if_none_match=if_none_match,
    )
    headers = {
        "ETag": etag,
        "Cache-Control": "private, no-cache",
    }
    if status_code == 304:
        return Response(status_code=304, headers={**headers, "Vary": "Accept-Encoding"})
    return Response(content=payload, media_type="application/json", headers=headers)


_SURFACE_JSON_CACHE_LOCK = threading.RLock()
_SURFACE_JSON_CACHE: Dict[bool, tuple[str, bytes]] = {}


def _surface_etag(result: Dict[str, Any], *, annotations: bool, generation: Any = None) -> str:
    """Compute a deterministic strong ETag from mesh + annotation metadata without serializing vertex arrays."""
    ann_digest = ""
    if annotations:
        ann_digest = hashlib.sha256(
            _dumps_json_bytes(result.get("annotations", []), sort_keys=True)
        ).hexdigest()[:24]
    vertices = result.get("vertices")
    triangles = result.get("triangles")
    patch_ranges = result.get("patch_ranges")
    sig = (
        int(bool(annotations)),
        generation,
        result.get("map_id"),
        result.get("version"),
        result.get("frame_id"),
        result.get("patches"),
        len(vertices) if isinstance(vertices, (list, tuple)) else result.get("vertex_count"),
        len(triangles) if isinstance(triangles, (list, tuple)) else None,
        result.get("total_triangles"),
        result.get("storage_bytes"),
        result.get("storage_full"),
        result.get("archive_error"),
        result.get("unavailable_patches"),
        result.get("elevation_bounds"),
        len(patch_ranges) if isinstance(patch_ranges, (list, tuple)) else 0,
        ann_digest,
    )
    digest = hashlib.sha256(_dumps_json_bytes(sig)).hexdigest()[:24]
    return f'"{digest}"'


def _prepare_surface_json_response(
    service,
    *,
    annotations: bool,
    if_none_match: Optional[str],
    since: Optional[str] = None,
) -> tuple[int, Optional[bytes], str]:
    """Fetch surface snapshot, check ETag before JSON serialization, and serialize off the event loop."""
    with getattr(service, "lock", nullcontext()):
        generation = getattr(service, "generation", None)
    result = service.surface_snapshot(annotations=annotations)
    if result is None:
        with _SURFACE_JSON_CACHE_LOCK:
            _SURFACE_JSON_CACHE.clear()
        return 409, None, ""
    etag = _surface_etag(result, annotations=annotations, generation=generation)
    raw_version = str(result.get("version") or "")
    since_hit = False
    if since is not None and since.strip():
        norm_since = _normalize_etag_token(since)
        since_hit = norm_since == _normalize_etag_token(etag) or (
            not annotations and bool(raw_version) and since.strip() == raw_version
        )
    if _if_none_match_hit(if_none_match, etag) or since_hit:
        return 304, None, etag
    cache_key = bool(annotations)
    with _SURFACE_JSON_CACHE_LOCK:
        cached = _SURFACE_JSON_CACHE.get(cache_key)
        if cached is not None and cached[0] == etag:
            return 200, cached[1], etag
    payload = _dumps_json_bytes(result)
    with _SURFACE_JSON_CACHE_LOCK:
        _SURFACE_JSON_CACHE[cache_key] = (etag, payload)
    return 200, payload, etag


def _render_surface_ply(
    service,
    *,
    color_mode: str = "rgb",
    full: bool = False,
    max_triangles: Optional[int] = None,
) -> tuple[int, Optional[str], Optional[str]]:
    """Export the triangulated RGB-D surface mesh as ASCII .PLY off the event loop."""
    from nara_surface_mesh import format_ascii_ply

    with getattr(service, "lock", nullcontext()):
        surface = getattr(service, "surface", None)
        poses = dict(getattr(service, "slam_poses", {}) or {})
        generation = getattr(service, "generation", None)
        persistence = getattr(service, "persistence_status", None)
        map_id = persistence.get("map_id") if isinstance(persistence, dict) else None

    if max_triangles is not None:
        budget = max(1, min(MAX_PLY_TRIANGLES, int(max_triangles)))
    elif full:
        budget = MAX_PLY_TRIANGLES
        if surface is not None:
            with getattr(surface, "lock", nullcontext()):
                archived_tris = sum(
                    int(p.get("triangles", 0) or 0)
                    for p in (getattr(surface, "archive", None) or ())
                )
                hot_tris = sum(
                    len(p.get("indices", ()))
                    for p in (getattr(surface, "patches", None) or ())
                )
                budget = min(MAX_PLY_TRIANGLES, max(120_000, archived_tris, hot_tris))
    else:
        budget = 120_000

    ply_text: Optional[str] = None
    if surface is not None:
        exporter = getattr(surface, "export_ascii_ply", None)
        if not callable(exporter):
            exporter = getattr(surface, "export_ply", None)
        if callable(exporter):
            try:
                ply_text = exporter(poses=poses, max_triangles=budget, color_mode=color_mode)
            except TypeError:
                try:
                    ply_text = exporter(poses=poses, color_mode=color_mode)
                except TypeError:
                    try:
                        ply_text = exporter(poses=poses)
                    except TypeError:
                        ply_text = exporter()
        elif callable(getattr(surface, "snapshot", None)):
            try:
                snap = surface.snapshot(poses, max_triangles=budget)
            except TypeError:
                snap = surface.snapshot(poses)
            if isinstance(snap, dict):
                ply_text = format_ascii_ply(snap, color_mode=color_mode)

    if ply_text is None:
        snap_fn = getattr(service, "surface_snapshot", None)
        if callable(snap_fn):
            snap = snap_fn(annotations=False)
            if snap is None:
                return 409, None, map_id
            if isinstance(snap, dict):
                ply_text = format_ascii_ply(snap, color_mode=color_mode)

    if ply_text is None:
        return 503, None, map_id

    if generation is not None and surface is not None:
        with getattr(service, "lock", nullcontext()):
            if getattr(service, "generation", None) != generation or getattr(service, "surface", None) is not surface:
                return 409, None, map_id

    return 200, ply_text, map_id


@app.get('/api/mapping/surface.json', dependencies=[Depends(require_session_if_configured)])
async def surface_mesh(
    request: Request,
    annotations: bool = False,
    since: Optional[str] = None,
):
    service = mapping_service()
    if_none_match = request.headers.get("if-none-match")
    status_code, payload, etag = await asyncio.to_thread(
        _prepare_surface_json_response,
        service,
        annotations=annotations,
        if_none_match=if_none_match,
        since=since,
    )
    if status_code == 409:
        raise HTTPException(409, 'O mapa mudou durante a leitura. Atualizando a malha.')
    headers = {
        "ETag": etag,
        "Cache-Control": "private, no-cache",
    }
    if status_code == 304:
        return Response(status_code=304, headers={**headers, "Vary": "Accept-Encoding"})
    return Response(content=payload, media_type="application/json", headers=headers)


@app.get('/api/mapping/surface.ply', dependencies=[Depends(require_session_if_configured)])
async def export_surface_ply(
    color_mode: Literal["rgb", "elevation", "confidence"] = "rgb",
    full: bool = False,
    max_triangles: Optional[int] = Query(default=None, ge=1, le=MAX_PLY_TRIANGLES),
):
    service = mapping_service()
    status_code, text, map_id = await asyncio.to_thread(
        _render_surface_ply,
        service,
        color_mode=color_mode,
        full=full,
        max_triangles=max_triangles,
    )
    if status_code == 409:
        raise HTTPException(409, "O mapa mudou durante a exportação. Tente novamente.")
    if status_code == 503 or text is None:
        raise HTTPException(503, "Malha de superfície RGB-D indisponível")
    safe_id = "".join(c for c in str(map_id or "") if c.isalnum() or c in "_-")[:12]
    filename = f"nara_surface_mesh_{safe_id}.ply" if safe_id else "nara_surface_mesh.ply"
    return Response(
        content=text,
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, no-cache",
        },
    )


@app.post('/api/mapping/save', dependencies=[Depends(require_session_if_configured)])
async def save_mapping():
    service=mapping_service()
    if service.suspended:raise HTTPException(409,'Aguarde o reset antes de salvar')
    return await asyncio.to_thread(service.save_bundle)


@app.post("/api/mapping/observe", dependencies=[Depends(require_session_if_configured)])
async def observe_mapping(req: ObserveRequest):
    service = mapping_service()
    result = await asyncio.to_thread(service.observe, req.model)
    if not isinstance(result, dict) or not result.get("accepted"):
        reason = (
            (result.get("reason") or result.get("detail"))
            if isinstance(result, dict)
            else None
        ) or "Observação recusada"
        raise HTTPException(409, reason)
    return result


@app.get("/api/mapping/keyframes/{keyframe_id}/image", dependencies=[Depends(require_session_if_configured)])
async def semantic_image(keyframe_id: str):
    service = mapping_service()

    def _load_image():
        image = service.memory.image(keyframe_id)
        if image is None:
            return None
        return base64.b64decode(image)

    raw = await asyncio.to_thread(_load_image)
    if raw is None:
        raise HTTPException(404, "Captura não encontrada nesta sessão")
    return Response(raw, media_type="image/jpeg")


@app.get("/api/explore/state", dependencies=[Depends(require_session_if_configured)])
async def exploration_state():
    agent = SHARED_STATE.get('agent_system')
    if not agent:
        raise HTTPException(503, 'Supervisor indisponível')
    return await asyncio.to_thread(agent.exploration.snapshot)


@app.get("/api/mapping/export.ply", dependencies=[Depends(require_session_if_configured)])
async def export_mapping():
    text = await asyncio.to_thread(mapping_service().export_ply)
    return Response(text, media_type="application/octet-stream",
                    headers={"Content-Disposition": 'attachment; filename="nara_rgbd_map.ply"'})


@app.get("/api/mapping/keyframe.npz", dependencies=[Depends(require_session_if_configured)])
async def export_keyframe():
    try:
        content=await asyncio.to_thread(mapping_service().export_keyframe)
    except ValueError as exc:
        raise HTTPException(503,str(exc))
    return Response(content,media_type="application/octet-stream",
                    headers={"Content-Disposition":'attachment; filename="nara_rgbd_keyframe.npz"'})


@app.get("/api/mapping/graph.json", dependencies=[Depends(require_session_if_configured)])
async def export_graph(
    request: Request,
    include_images: bool = True,
    full: bool = False,
):
    service = mapping_service()
    if_none_match = request.headers.get("if-none-match")
    status_code, payload, etag = await asyncio.to_thread(
        _prepare_mapping_json_response,
        service,
        limit=0,
        pop_points=True,
        include_images=include_images,
        full=full,
        if_none_match=if_none_match,
    )
    headers = {
        "Content-Disposition": 'attachment; filename="nara_observations.json"',
        "ETag": etag,
        "Cache-Control": "private, no-cache",
    }
    if status_code == 304:
        return Response(status_code=304, headers={**headers, "Vary": "Accept-Encoding"})
    return Response(content=payload, media_type="application/json", headers=headers)


@app.get("/api/research/environment")
async def research_environment():
    path = Path(__file__).resolve().parents[1] / "worlds/nara_research.json"
    return await asyncio.to_thread(lambda: json.loads(path.read_text()))


@app.get("/api/models", dependencies=[Depends(require_session_if_configured)])
async def get_models():
    def load():
        url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        result = requests.get(url + "/api/tags", timeout=3)
        result.raise_for_status()
        return {"models": [{"name": m["name"], "size_bytes": m.get("size"),
                             "capabilities": m.get("capabilities", [])} for m in result.json().get("models", [])]}
    try:
        return await asyncio.to_thread(load)
    except requests.RequestException:
        raise HTTPException(503, "Ollama não respondeu; tente novamente")


@app.post("/api/vision/model", dependencies=[Depends(require_admin_if_configured)])
async def configure_vision(req: ObserveRequest):
    agent = SHARED_STATE.get("agent_system")
    if agent is None:
        raise HTTPException(503, "Agente de visão indisponível")
    def validate():
        url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        response=requests.post(url+"/api/show",json={"model":req.model},timeout=5)
        response.raise_for_status()
        return "vision" in response.json().get("capabilities", [])
    try:
        capable=await asyncio.to_thread(validate)
    except requests.RequestException:
        raise HTTPException(503,"Não foi possível verificar o modelo instalado")
    if not capable:
        raise HTTPException(422,"Este modelo não recebe imagens")
    agent = SHARED_STATE.get("agent_system")
    if agent is None:
        raise HTTPException(503, "Agente de visão indisponível")
    agent.vision_model_name=req.model
    return {"model":req.model}


@app.post("/api/control/resume", dependencies=[Depends(require_session_if_configured)])
async def resume_control():
    node = SHARED_STATE.get("ros_node")
    _raise_if_shadow_mode(node)
    if node is None:
        raise HTTPException(409, "Aguarde o cancelamento da missão e dados recentes do LiDAR")

    def _try_resume():
        with getattr(node, "lock", nullcontext()):
            if not node.resume_robot():
                return None
            return node.motion_epoch

    epoch = await asyncio.to_thread(_try_resume)
    if epoch is None:
        raise HTTPException(409, "Aguarde o cancelamento da missão e dados recentes do LiDAR")
    if not _bridge_ack_required(node):
        return {"status": "ready", "motion_epoch": epoch}
    deadline = time.monotonic() + 2.
    while time.monotonic() < deadline:
        if node.stop_requested or node.motion_epoch != epoch:
            raise HTTPException(409, 'Liberação cancelada por outra intervenção')
        if (node.bridge_ack_epoch == epoch and node.bridge_ack_enabled and
                time.monotonic() - node.bridge_ack_time < .5):
            return {"status": "ready", "motion_epoch": epoch}
        await asyncio.sleep(.02)
    if node.motion_epoch == epoch:
        await _run_urgent_estop(node.stop_robot)
    raise HTTPException(409, 'A ponte de segurança não confirmou a liberação; parada mantida')


# ==============================================================================
# Endpoints da API REST & Streaming MJPEG da Câmera ZED 2i
# ==============================================================================
MAX_CAMERA_VIEWERS = 16
_CAMERA_STREAM_LOCK = threading.Lock()
_ACTIVE_CAMERA_VIEWERS = 0


def _mjpeg_fps_limit() -> int:
    raw = os.getenv("NARA_MJPEG_FPS")
    if raw is None:
        return 15
    try:
        return max(1, min(30, int(raw.strip())))
    except (TypeError, ValueError):
        return 15


def _read_camera_frame(ros_node):
    frame = getattr(ros_node, "latest_camera_frame", None)
    if isinstance(frame, tuple) and len(frame) == 2 and frame[1] is not None:
        return frame[0], frame[1]
    jpeg = getattr(ros_node, "latest_jpeg_bytes", None)
    with getattr(ros_node, "lock", nullcontext()):
        return getattr(ros_node, "camera_frame_seq", 0), jpeg


def _register_node_camera_viewer(ros_node, quality: Optional[int]) -> None:
    if ros_node is None:
        return
    reg = getattr(ros_node, "register_camera_viewer", None)
    if not callable(reg):
        return
    try:
        reg(quality=quality)
    except TypeError:
        reg()


def _unregister_node_camera_viewer(ros_node, quality: Optional[int]) -> None:
    if ros_node is None:
        return
    unreg = getattr(ros_node, "unregister_camera_viewer", None)
    if not callable(unreg):
        return
    try:
        unreg(quality=quality)
    except TypeError:
        unreg()
    except Exception:
        pass


class _CameraStreamingResponse(StreamingResponse):
    def __init__(self, content, *, on_release, **kwargs):
        super().__init__(content, **kwargs)
        self._on_release = on_release

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_release()


@app.get("/api/camera_stream", dependencies=[Depends(require_session_if_configured)])
async def camera_stream(fps: Optional[int] = None, quality: Optional[int] = None):
    """Stream de vídeo MJPEG sob demanda com controle adaptativo de FPS/qualidade e limite de clientes."""
    return await _stream_primary_camera(fps=fps, quality=quality)


async def _stream_primary_camera(
    fps: Optional[int] = None,
    quality: Optional[int] = None,
    *,
    node_provider=None,
):
    global _ACTIVE_CAMERA_VIEWERS
    max_fps = _mjpeg_fps_limit()
    req_fps = max_fps if fps is None else max(1, min(30, int(fps)))
    eff_fps = max(1, min(req_fps, max_fps))
    min_interval = 1.0 / float(eff_fps)
    req_quality = None if quality is None else max(45, min(95, int(quality)))

    def _resolve_node():
        if callable(node_provider):
            n = node_provider()
            if n is not None:
                return n
        return SHARED_STATE.get("ros_node")

    with _CAMERA_STREAM_LOCK:
        if _ACTIVE_CAMERA_VIEWERS >= MAX_CAMERA_VIEWERS:
            raise HTTPException(429, "Limite de visualizadores simultâneos atingido para a câmera")
        _ACTIVE_CAMERA_VIEWERS += 1

    state: Dict[str, Any] = {
        "released": False,
        "registered_node": None,
        "wakeup_node": None,
        "wake_cb": None,
        "req_quality": req_quality,
    }

    def _release_once() -> None:
        global _ACTIVE_CAMERA_VIEWERS
        with _CAMERA_STREAM_LOCK:
            if state["released"]:
                return
            state["released"] = True
            node_to_unreg = state["registered_node"]
            state["registered_node"] = None
            wake_node = state["wakeup_node"]
            wake_cb = state["wake_cb"]
            state["wakeup_node"] = None
            state["wake_cb"] = None
            _ACTIVE_CAMERA_VIEWERS = max(0, _ACTIVE_CAMERA_VIEWERS - 1)
        if wake_node is not None and wake_cb is not None:
            rem = getattr(wake_node, "remove_camera_wakeup", None)
            if callable(rem):
                try:
                    rem(wake_cb)
                except Exception:
                    pass
        _unregister_node_camera_viewer(node_to_unreg, state["req_quality"])

    initial_node = _resolve_node()
    try:
        _register_node_camera_viewer(initial_node, req_quality)
        with _CAMERA_STREAM_LOCK:
            state["registered_node"] = initial_node
    except Exception:
        _release_once()
        raise

    async def generate_frames():
        last_seq = -1
        last_sent = 0.0
        loop = asyncio.get_running_loop()
        frame_event = asyncio.Event()

        def _wake():
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(frame_event.set)
            except RuntimeError:
                pass

        def _detach_wakeup():
            with _CAMERA_STREAM_LOCK:
                wake_node = state["wakeup_node"]
                wake_cb = state["wake_cb"]
                state["wakeup_node"] = None
                state["wake_cb"] = None
            if wake_node is not None and wake_cb is not None:
                rem = getattr(wake_node, "remove_camera_wakeup", None)
                if callable(rem):
                    try:
                        rem(wake_cb)
                    except Exception:
                        pass

        try:
            while True:
                ros_node = _resolve_node()
                with _CAMERA_STREAM_LOCK:
                    if state["released"]:
                        return
                    cur_reg = state["registered_node"]
                    cur_wake_node = state["wakeup_node"]
                if ros_node is not cur_reg:
                    _detach_wakeup()
                    with _CAMERA_STREAM_LOCK:
                        if state["released"]:
                            return
                        prev_reg = state["registered_node"]
                        state["registered_node"] = None
                    _unregister_node_camera_viewer(prev_reg, req_quality)
                    _register_node_camera_viewer(ros_node, req_quality)
                    with _CAMERA_STREAM_LOCK:
                        if state["released"]:
                            # Racing release_once() ran while registering new node; roll back cleanly.
                            undo_node = ros_node
                        else:
                            state["registered_node"] = ros_node
                            undo_node = None
                    if undo_node is not None:
                        _unregister_node_camera_viewer(undo_node, req_quality)
                        return
                    cur_wake_node = None
                if ros_node is not None and cur_wake_node is not ros_node:
                    _detach_wakeup()
                    add_w = getattr(ros_node, "add_camera_wakeup", None)
                    if callable(add_w):
                        add_w(_wake)
                        with _CAMERA_STREAM_LOCK:
                            if state["released"]:
                                undo_wake = True
                            else:
                                state["wakeup_node"] = ros_node
                                state["wake_cb"] = _wake
                                undo_wake = False
                        if undo_wake:
                            rem = getattr(ros_node, "remove_camera_wakeup", None)
                            if callable(rem):
                                try:
                                    rem(_wake)
                                except Exception:
                                    pass
                            return
                        cur_wake_node = ros_node

                frame_event.clear()
                sent = False
                if ros_node is not None:
                    frame = getattr(ros_node, "latest_camera_frame", None)
                    if isinstance(frame, tuple) and len(frame) == 2 and frame[1] is not None:
                        curr_seq, jpeg_bytes = frame
                    else:
                        curr_seq, jpeg_bytes = await asyncio.to_thread(_read_camera_frame, ros_node)

                    if jpeg_bytes is not None and curr_seq != last_seq:
                        now = time.monotonic()
                        wait_pace = min_interval - (now - last_sent)
                        if last_sent > 0.0 and wait_pace > 0.0:
                            await asyncio.sleep(wait_pace)
                        fresh = getattr(ros_node, "latest_camera_frame", None)
                        if isinstance(fresh, tuple) and len(fresh) == 2 and fresh[1] is not None:
                            curr_seq, jpeg_bytes = fresh
                        last_seq = curr_seq
                        last_sent = time.monotonic()
                        sent = True
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                        )
                if not sent:
                    if cur_wake_node is not None:
                        try:
                            await asyncio.wait_for(frame_event.wait(), timeout=0.25)
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(0.25)
                elif cur_wake_node is not None:
                    try:
                        await asyncio.wait_for(frame_event.wait(), timeout=0.25)
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(min_interval)
        except (asyncio.CancelledError, GeneratorExit):
            return
        finally:
            _release_once()

    resp = _CameraStreamingResponse(
        generate_frames(),
        on_release=_release_once,
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
    weakref.finalize(resp, _release_once)
    return resp


def _build_detections_snapshot(node) -> Dict[str, Any]:
    if node is None:
        return {'ready': False, 'reason': 'Robô desconectado'}
    mapping = getattr(node, 'mapping', None)
    if mapping is None:
        return {'ready': False, 'reason': 'Aguardando imagem RGB-D sincronizada'}

    # Capture shallow references under mapping.lock and release IMMEDIATELY before
    # closed_doors deepcopy, memory.lock, map.lock, or NumPy reprojections.
    with getattr(mapping, 'lock', nullcontext()):
        frame = getattr(mapping, 'detection_preview', None)
        frame_copy = dict(frame) if isinstance(frame, dict) else None
        raw_frames = getattr(mapping, 'detection_frames', None)
        if raw_frames is not None:
            frames_copy = list(raw_frames)
        else:
            frames_copy = [frame_copy] if frame_copy is not None else []
        packet = getattr(mapping, 'packet', None)
        slam_poses = dict(getattr(mapping, 'slam_poses', {}) or {})
        persistence_status = dict(getattr(mapping, 'persistence_status', {}) or {})
        status_copy = dict(getattr(mapping, 'status', {}) or {})
        generation = getattr(mapping, 'generation', None)
        memory_ref = getattr(mapping, 'memory', None)
        map_ref = getattr(mapping, 'map', None)
        closed_doors_store = getattr(mapping, 'closed_doors', None)
        snap_helper = getattr(mapping, '_closed_doors_snapshot', None)
        freshness_helper = getattr(mapping, '_handle_freshness_telemetry', None)
        verdicts_copy: Dict[str, Any] = {}
        for attr_name in ('door_visual_states', 'frontal_door_verdicts', 'door_inspection_verdicts'):
            raw_map = getattr(mapping, attr_name, None)
            if isinstance(raw_map, dict):
                verdicts_copy.update(raw_map)
        inspections_raw = getattr(mapping, 'door_inspections', None)
        inspections_copy = dict(inspections_raw) if isinstance(inspections_raw, dict) else {}
        opening_states_copy: Dict[str, Any] = {}
        for attr_name in ('door_opening_evidence', 'door_opening_states'):
            raw_map = getattr(mapping, attr_name, None)
            if isinstance(raw_map, dict):
                opening_states_copy.update(raw_map)
        frontal_verdicts_raw = getattr(mapping, 'frontal_door_verdicts', None)
        frontal_verdicts_copy = dict(frontal_verdicts_raw) if isinstance(frontal_verdicts_raw, dict) else {}
        opening_evidence_raw = getattr(mapping, 'door_opening_evidence', None)
        opening_evidence_copy = dict(opening_evidence_raw) if isinstance(opening_evidence_raw, dict) else {}
        visual_states_raw = getattr(mapping, 'door_visual_states', None)
        visual_states_copy = dict(visual_states_raw) if isinstance(visual_states_raw, dict) else {}

    closed_doors: List[Dict[str, Any]] = []
    if closed_doors_store is not None and callable(getattr(closed_doors_store, 'snapshot', None)):
        try:
            closed_doors = snap_helper(slam_poses) if callable(snap_helper) else closed_doors_store.snapshot(slam_poses)
            if not isinstance(closed_doors, list):
                closed_doors = []
        except Exception:
            closed_doors = []

    obs = status_copy.get('handle_observation') if isinstance(status_copy.get('handle_observation'), dict) else {}
    handle_telemetry = _format_handle_telemetry(obs, closed_doors, freshness_helper)
    door_inspection = _door_inspection_snapshot(
        node,
        mapping_status=status_copy,
        mapping_inspections=inspections_copy,
    )

    if frame_copy is None:
        return {
            'ready': False,
            'reason': 'Aguardando imagem RGB-D sincronizada',
            'handle_telemetry': handle_telemetry,
            'door_inspection': door_inspection,
        }

    now = time.monotonic()
    age = now - frame_copy['received_at']
    detached_mapping = _DetachedMappingProxy(
        mapping,
        {
            'detection_preview': frame_copy,
            'detection_frames': frames_copy,
            'packet': packet,
            'slam_poses': slam_poses,
            'persistence_status': persistence_status,
            'status': status_copy,
            'memory': memory_ref,
            'map': map_ref,
            'closed_doors': closed_doors_store,
            'door_inspection_verdicts': verdicts_copy,
            'door_inspections': inspections_copy,
            'door_opening_states': opening_states_copy,
            'frontal_door_verdicts': frontal_verdicts_copy,
            'door_opening_evidence': opening_evidence_copy,
            'door_visual_states': visual_states_copy,
        },
    )

    from nara_detection_preview import (
        door_camera_view,
        merge_object_previews,
        project_grounded_objects,
    )

    view = door_camera_view(detached_mapping, now)
    valid = bool(view['valid'])
    map_id = persistence_status.get('map_id') if isinstance(persistence_status, dict) else None
    closed_door_ids = _extract_closed_door_ids(closed_doors)
    projected = [
        _enrich_door_entry(
            door,
            door_inspection=door_inspection,
            door_opening_states=opening_states_copy,
            door_verdicts=verdicts_copy,
            closed_door_ids=closed_door_ids,
            generation=generation,
            map_id=map_id,
            now=now,
        )
        for door in view['doors']
    ]
    candidate_projection = [
        _enrich_door_entry(
            cand,
            door_inspection=door_inspection,
            door_opening_states=opening_states_copy,
            door_verdicts=verdicts_copy,
            closed_door_ids=closed_door_ids,
            generation=generation,
            map_id=map_id,
            now=now,
        )
        for cand in view['door_candidates']
    ]

    data = {k: v for k, v in frame_copy.items() if k not in {'jpeg', 'received_at', 'capture_pose'}}
    data.update(doors=projected, door_candidates=candidate_projection)
    if not valid:
        data['objects'] = []
    grounded = []
    if (
        persistence_status.get('localization') != 'awaiting_slam_relocalization'
        and map_ref is not None
        and callable(getattr(map_ref, 'surface_objects', None))
    ):
        # Presentation can show a single measured surface as "label?".
        # This never upgrades memory confidence or authorizes navigation.
        surface_objs = map_ref.surface_objects()
        grounded = project_grounded_objects(
            surface_objs,
            packet,
            time.monotonic(),
            slam_poses,
            include_single_view=True,
        )
    data['objects'] = merge_object_previews(data.get('objects', []), grounded)
    # Door visibility/uncertainty is filtered once in door_camera_view.
    return {
        'ready': age < 3 or bool(projected) or bool(candidate_projection) or bool(grounded),
        'age_s': round(age, 2),
        'overlay_valid': valid or bool(projected) or bool(candidate_projection) or bool(grounded),
        'handle_telemetry': handle_telemetry,
        'door_inspection': door_inspection,
        **data,
    }


_VOLATILE_DETECTION_HANDLE_KEYS = frozenset({
    'visual_age_s',
    'oldest_view_age_s',
    'oldest_confirmed_view_age_s',
    'newest_view_age_s',
    'remaining_freshness_s',
})


def _round_opt_float(value: Any, ndigits: int = 2) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return round(float(value), ndigits)
    return value


def _door_entry_etag_sig(entry: Dict[str, Any]) -> tuple[Any, ...]:
    return (
        entry.get('id'),
        entry.get('observed_portal_id'),
        entry.get('closed_leaf_id'),
        entry.get('door_status'),
        entry.get('opening_state'),
        entry.get('aperture_state'),
        entry.get('state'),
        entry.get('leaf_state'),
        entry.get('inspection_stage'),
        entry.get('blocking_surface_measured'),
        entry.get('glass_detected'),
        _round_opt_float(entry.get('width_m'), 3),
        entry.get('bbox'),
        entry.get('frame_outline'),
    )


def _detections_etag(snap: Dict[str, Any]) -> str:
    doors = snap.get('doors')
    doors_sig = (
        len(doors),
        [_door_entry_etag_sig(d) for d in doors if isinstance(d, dict)],
    ) if isinstance(doors, list) else (0, [])

    cands = snap.get('door_candidates')
    cands_sig = (
        len(cands),
        [_door_entry_etag_sig(c) for c in cands if isinstance(c, dict)],
    ) if isinstance(cands, list) else (0, [])

    objs = snap.get('objects')
    objs_sig = (
        len(objs),
        [
            (
                o.get('id'),
                o.get('label'),
                o.get('bbox'),
                _round_opt_float(o.get('confidence'), 3),
                _round_opt_float(o.get('score'), 3),
                o.get('source'),
                _round_opt_float(o.get('depth_m'), 2),
                o.get('views'),
            )
            for o in objs
            if isinstance(o, dict)
        ],
    ) if isinstance(objs, list) else (0, [])

    insp = snap.get('door_inspection')
    insp_sig = (
        {k: insp[k] for k in sorted(insp.keys())}
        if isinstance(insp, dict)
        else insp
    )

    handle = snap.get('handle_telemetry')
    handle_sig = (
        {k: handle[k] for k in sorted(handle.keys()) if k not in _VOLATILE_DETECTION_HANDLE_KEYS}
        if isinstance(handle, dict)
        else handle
    )

    sig_obj = (
        bool(snap.get('ready', False)),
        bool(snap.get('overlay_valid', False)),
        snap.get('reason'),
        snap.get('stamp_s'),
        snap.get('image_size'),
        snap.get('object_detector_enabled'),
        snap.get('object_detector_error'),
        doors_sig,
        cands_sig,
        objs_sig,
        insp_sig,
        handle_sig,
    )
    return f'"{hashlib.sha256(_dumps_json_bytes(sig_obj)).hexdigest()[:24]}"'


def _prepare_detections_response(
    node,
    *,
    if_none_match: Optional[str] = None,
) -> tuple[int, Optional[bytes], str]:
    snap = _build_detections_snapshot(node)
    etag = _detections_etag(snap)
    if _if_none_match_hit(if_none_match, etag):
        return 304, None, etag
    return 200, _dumps_json_bytes(snap), etag


@app.get('/api/perception/detections', dependencies=[Depends(require_session_if_configured)])
async def detections(request: Request = None):
    node = SHARED_STATE.get('ros_node')
    if request is None:
        return await asyncio.to_thread(_build_detections_snapshot, node)
    if_none_match = request.headers.get('if-none-match')
    status_code, payload, etag = await asyncio.to_thread(
        _prepare_detections_response,
        node,
        if_none_match=if_none_match,
    )
    headers = {
        'ETag': etag,
        'Cache-Control': 'private, no-cache',
    }
    if status_code == 304:
        return Response(status_code=304, headers={**headers, 'Vary': 'Accept-Encoding'})
    return Response(content=payload, media_type='application/json', headers=headers)


def _read_annotated_detection_jpeg(node, stamp: float) -> Optional[bytes]:
    mapping = getattr(node, 'mapping', None) if node is not None else None
    if mapping is None:
        return None
    with getattr(mapping, 'lock', nullcontext()):
        frames = getattr(mapping, 'detection_frames', None) or ()
        frame = next((f for f in frames if f['stamp_s'] == stamp), None)
        if frame is None or frame['stamp_s'] != stamp or time.monotonic() - frame['received_at'] > 3:
            return None
        return frame['jpeg']


@app.get('/api/perception/annotated.jpg', dependencies=[Depends(require_session_if_configured)])
async def detection_image(stamp: float):
    node = SHARED_STATE.get('ros_node')
    if node is None or getattr(node, 'mapping', None) is None:
        raise HTTPException(503, 'Robô desconectado')
    jpeg = await asyncio.to_thread(_read_annotated_detection_jpeg, node, stamp)
    if jpeg is None:
        raise HTTPException(409, 'Esta captura expirou; solicite a análise mais recente')
    return Response(content=jpeg, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


def _build_state_snapshot(ros_node):
    if not ros_node:
        return {"status": "offline"}
    now = time.monotonic()
    agent = SHARED_STATE.get("agent_system")
    handle_telemetry = _handle_telemetry_snapshot(ros_node)
    door_inspection = _door_inspection_snapshot(ros_node)
    manual_pull = _manual_pull_snapshot(ros_node)
    assisted_fsm = _assisted_fsm_snapshot(ros_node)
    preflight = _handle_preflight_snapshot(ros_node)
    perception_queue = _perception_queue_snapshot(ros_node)
    exploration_snap = (
        agent.exploration.snapshot()
        if agent is not None and hasattr(agent, "exploration") and callable(getattr(agent.exploration, "snapshot", None))
        else {}
    )
    try:
        reset_snap = simulation_reset().snapshot() if agent is not None and hasattr(agent, "exploration") else {}
    except HTTPException:
        reset_snap = {}
    people_snap = PEOPLE.snapshot()
    is_exploring_flag = exploration_active()
    battery_snap = _battery_public(ros_node)
    runtime_profile_snap = _runtime_profile_public(ros_node)
    mission_proposal_snap = _mission_proposal_public(ros_node)
    lease_jitter_snap = None
    jitter_fn = getattr(ros_node, "lease_jitter_snapshot", None)
    if callable(jitter_fn):
        try:
            lease_jitter_snap = jitter_fn()
        except Exception:
            lease_jitter_snap = None
    with _STATE_LOCK:
        active_state_node = SHARED_STATE["active_state_node"]
        state_history_tail = list(SHARED_STATE["state_history"][-15:])
        chat_history_tail = list(SHARED_STATE["last_chat_messages"][-15:])
    with getattr(ros_node, "lock", nullcontext()):
        odom_received = getattr(ros_node, "odom_received", 0.0)
        odom_age = round(max(0.0, now - odom_received), 3) if odom_received else None
        bridge_payload = {
            "status": getattr(ros_node, "safety_bridge_status", "waiting"),
            "age_s": round(max(0.0, now - getattr(ros_node, "safety_bridge_time", 0.0)), 3),
            "epoch": getattr(ros_node, "bridge_ack_epoch", -1),
            "enabled": getattr(ros_node, "bridge_ack_enabled", False),
        }
        last_veto = getattr(ros_node, "safety_bridge_last_veto", None)
        if isinstance(last_veto, dict):
            bridge_payload["last_veto"] = dict(last_veto)
        bridge_ages = getattr(ros_node, "safety_bridge_sensor_ages", None)
        if isinstance(bridge_ages, dict) and bridge_ages:
            bridge_payload["sensor_ages_s"] = dict(bridge_ages)
        if lease_jitter_snap is not None:
            bridge_payload["lease_jitter"] = lease_jitter_snap

        scan_times = getattr(ros_node, "scan_times", {})
        state = {
            "status": "online",
            "route_mission": dict(getattr(ros_node, "route_mission", {})),
            "motion_epoch": getattr(ros_node, "motion_epoch", 0),
            "safety_bridge": bridge_payload,
            "people": people_snap,
            "stop_latched": bool(getattr(ros_node, "stop_requested", True)),
            "safety_reason": getattr(ros_node, "safety_reason", ""),
            "safety_scan_ages_s": {
                k: round(max(0.0, now - v), 3) if v else None
                for k, v in scan_times.items()
            },
            "odom_age_s": odom_age,
            "decision": getattr(ros_node, "last_decision", {}),
            "motion": dict(getattr(ros_node, "motion_progress", {})),
            "mission_proposal": mission_proposal_snap,
            "battery": battery_snap,
            "runtime_profile": runtime_profile_snap,
            "vision": getattr(ros_node, "last_vision", {}),
            "exploration": exploration_snap,
            "reset": reset_snap,
            "robot_codename": getattr(ros_node, "robot_codename", "alfa"),
            "x": round(getattr(ros_node, "current_x", 0.0), 3),
            "y": round(getattr(ros_node, "current_y", 0.0), 3),
            "yaw": round(getattr(ros_node, "current_yaw", 0.0), 3),
            "laser": {
                "front": round(getattr(ros_node, "frontal_distance", 999.0), 2),
                "back": round(getattr(ros_node, "rear_distance", 999.0), 2),
                "left": round(getattr(ros_node, "left_distance", 999.0), 2),
                "right": round(getattr(ros_node, "right_distance", 999.0), 2),
            },
            "active_state_node": active_state_node,
            "is_exploring": is_exploring_flag,
            "trajectory_count": len(getattr(ros_node, "trajectory_points", ())),
            "landmarks_count": len(getattr(ros_node, "semantic_landmarks", ())),
            "landmarks": list(getattr(ros_node, "semantic_landmarks", ())),
            "state_history": state_history_tail,
            "chat_history": chat_history_tail,
            "handle_telemetry": handle_telemetry,
            "handle_observation": handle_telemetry,
            "door_inspection": door_inspection,
            "manual_pull": manual_pull,
            "assisted_door_fsm": assisted_fsm,
            "handle_preflight": preflight,
        }
        if perception_queue is not None:
            state["perception_queue"] = perception_queue
        return state


@app.get("/api/state", dependencies=[Depends(require_session_if_configured)])
async def get_state():
    """Retorna estado completo do robô, marcos semânticos e nós ativos"""
    return await asyncio.to_thread(_build_state_snapshot, SHARED_STATE.get("ros_node"))


def _build_cognitive_explain_snapshot(
    ros_node,
    agent,
    *,
    layer: Optional[str] = None,
    limit: int = 20,
) -> Dict[str, Any]:
    state_snap = _build_state_snapshot(ros_node)
    if ros_node is not None:
        nav = getattr(ros_node, "navigation", None)
        if nav is not None and callable(getattr(nav, "snapshot", None)):
            try:
                state_snap["navigation"] = nav.snapshot()
            except Exception:
                pass
        mapping = getattr(ros_node, "mapping", None)
        if mapping is not None:
            with getattr(mapping, "lock", nullcontext()):
                persistence = getattr(mapping, "persistence_status", None)
                if isinstance(persistence, dict):
                    state_snap["localization"] = persistence.get("localization")
    if agent is not None:
        table_arrival = getattr(agent, "table_arrival", None)
        if isinstance(table_arrival, dict):
            last_clearance = table_arrival.get("last_clearance")
            if isinstance(last_clearance, dict):
                state_snap["table_knee_clearance"] = dict(last_clearance)

    pull_snap = state_snap.get("manual_pull")
    orch_snap = REGISTRY.snapshot()
    explained = build_cognitive_explain(state_snap, orch_snap, pull_snap)
    clamped_limit = max(1, min(128, int(limit)))
    top_veto = explained["active_vetoes"][0] if explained["active_vetoes"] else None
    veto_reasons = [v["reason_pt"] for v in explained["active_vetoes"]]
    authority_statement = explained["authority_boundary"]["statement_pt"]
    recommended = top_veto["remediation_pt"] if top_veto else None
    active_node = explained["langgraph_trace"]["active_node"]
    return {
        **explained,
        "summary": explained["summary_pt"],
        "why": explained["summary_pt"],
        "safety_reason": state_snap.get("safety_reason", ""),
        "recommended_action": recommended,
        "recovery": recommended,
        "veto_reasons_pt": veto_reasons,
        "vetoes": veto_reasons,
        "authority_statement_pt": authority_statement,
        "authority": authority_statement,
        "safety_bridge_status": (state_snap.get("safety_bridge") or {}).get("status"),
        "safety_bridge": state_snap.get("safety_bridge"),
        "active_node": active_node,
        "langgraph_node": active_node,
        "handle_telemetry": state_snap.get("handle_telemetry"),
        "door_inspection": state_snap.get("door_inspection"),
        "manual_pull": pull_snap,
        "assisted_door_fsm": state_snap.get("assisted_door_fsm"),
        "handle_preflight": state_snap.get("handle_preflight"),
        "perception_queue": state_snap.get("perception_queue"),
        "veto_timeline": EXPLAIN_LEDGER.snapshot(layer=layer, limit=clamped_limit),
    }


@app.get("/api/cognitive/explain", dependencies=[Depends(require_session_if_configured)])
async def cognitive_explain(layer: Optional[str] = None, limit: int = 20):
    """Read-only cognitive & safety explainability endpoint (zero actuation, zero secrets)."""
    ros_node = SHARED_STATE.get("ros_node")
    agent = SHARED_STATE.get("agent_system")
    return await asyncio.to_thread(
        _build_cognitive_explain_snapshot,
        ros_node,
        agent,
        layer=layer,
        limit=limit,
    )


@app.get("/api/cognitive/explain/export.jsonl", dependencies=[Depends(require_session_if_configured)])
async def cognitive_explain_export(layer: Optional[str] = None):
    content = await asyncio.to_thread(EXPLAIN_LEDGER.export_jsonl, layer=layer)
    return Response(
        content=content,
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/assistance/manual-pull", dependencies=[Depends(require_session_if_configured)])
async def manual_pull_status(conversation_id: Optional[str] = None):
    """Read-only manual-pull lifecycle status; never leaks single-use tokens."""
    ros_node = SHARED_STATE.get("ros_node")
    if ros_node is None:
        return {"configured": False, "active": False, "manual_pull": None, "assisted_door_fsm": None, "context": None}

    def _build_manual_pull():
        pull_snap = _manual_pull_snapshot(ros_node)
        fsm_snap = _assisted_fsm_snapshot(ros_node)
        preflight_snap = _handle_preflight_snapshot(ros_node)
        session_obj = getattr(ros_node, "manual_pull_session", None)
        owner_context = None
        if conversation_id and session_obj is not None and hasattr(ros_node, "mapping") and hasattr(ros_node, "navigation"):
            from backend.agent.context import scene_identity
            from backend.agent.manual_door import pull_scene
            try:
                snap = ros_node.mapping.snapshot(0)
                with getattr(ros_node, "lock", nullcontext()):
                    current = pull_scene(ros_node, scene_identity(ros_node, snap))
                ctx = session_obj.context(conversation_id, current)
                if isinstance(ctx, dict):
                    owner_context = {
                        k: v for k, v in ctx.items()
                        if k not in {"token", "consent_token", "mission_token"}
                    }
            except Exception:
                owner_context = None
        return {
            "configured": bool(pull_snap and pull_snap.get("configured", True)) if pull_snap is not None else False,
            "active": bool(session_obj is not None and session_obj.active),
            "manual_pull": pull_snap,
            "assisted_door_fsm": fsm_snap,
            "handle_preflight": preflight_snap,
            "context": owner_context,
        }

    return await asyncio.to_thread(_build_manual_pull)


@app.post("/api/assistance/manual-pull/consent", dependencies=[Depends(require_session_if_configured)])
async def manual_pull_consent(req: ManualPullConsentRequest):
    """Explicit human consent step for manual pull (never commands velocity or confirm_release)."""
    ros_node = SHARED_STATE.get("ros_node")
    if req.choice != "cancel":
        _raise_if_shadow_mode(ros_node)
    if ros_node is None or getattr(ros_node, "manual_pull_session", None) is None:
        raise HTTPException(409, "Nenhuma sessão de assistência manual configurada")

    def _apply_consent():
        from backend.agent.context import scene_identity
        from backend.agent.manual_door import pull_scene

        snapshot = ros_node.mapping.snapshot(0)
        with getattr(ros_node, "lock", nullcontext()):
            current = pull_scene(ros_node, scene_identity(ros_node, snapshot))
        try:
            result = ros_node.manual_pull_session.apply(
                req.conversation_id, current, req.operation_id, req.revision, req.choice
            )
            detail = result.get("prompt", "")
            if req.choice == "release_arm":
                release_hook = getattr(ros_node, "request_manual_pull_release", None)
                if callable(release_hook):
                    hook_detail = release_hook(req.conversation_id, req.operation_id, current)
                    if isinstance(hook_detail, str) and hook_detail.strip():
                        detail = hook_detail
        except (ValueError, KeyError) as exc:
            raise HTTPException(409, str(exc))
        record_explain_event(
            layer="manual_pull_supervisor",
            verdict="consent_" + req.choice,
            human_explanation_pt=detail,
            measured_evidence={
                "choice": req.choice,
                "stage": result.get("stage"),
                "door_id": result.get("door_id"),
                "revision": result.get("revision"),
            },
            motion_epoch=current.get("epoch"),
            navigation_token=current.get("navigation_token"),
            map_id=current.get("map_id"),
            generation=current.get("generation"),
        )
        return {
            "status": "ok",
            "detail": detail,
            "context": {k: v for k, v in result.items() if k not in {"token", "consent_token", "mission_token"}},
            "manual_pull": _manual_pull_snapshot(ros_node),
            "assisted_door_fsm": _assisted_fsm_snapshot(ros_node),
        }

    return await asyncio.to_thread(_apply_consent)


@app.post('/api/chat/events', dependencies=[Depends(require_session_if_configured)])
async def chat_events(req:ChatEventsRequest):
    if os.getenv('NARA_AI_ENABLED','0')!='1':return {'events':[]}
    agent=SHARED_STATE.get('agent_system')
    if agent is None:return {'events':[]}
    return {'events':await asyncio.to_thread(agent.assistance_events,req.conversation_id)}


@app.get('/api/assistance/door-help')
@app.post('/api/assistance/door-help')
def door_help(request: Request, acknowledgement: DoorHelpAcknowledgement | None = None):
    from backend.auth import session
    from backend.agent.context import scene_identity

    if session(request).get('role') != 'admin':
        raise HTTPException(403, 'O painel de auxílio exige uma sessão de operador')
    if request.method == 'POST' and acknowledgement is None:
        raise HTTPException(422, 'Informe o identificador do pedido')
    agent = SHARED_STATE.get('agent_system')
    dialogues = getattr(agent, 'manual_door_dialogues', None)
    if dialogues is None:
        if request.method == 'POST':
            raise HTTPException(409, 'O pedido expirou ou já foi recebido')
        return {'request':None}
    if request.method == 'GET':
        with dialogues.lock:
            if dialogues.operator_help is None:
                return {'request':None}
    node = agent.ros_node
    snapshot = node.mapping.snapshot(0)
    navigation = node.navigation.snapshot()
    with node.lock:
        scene = scene_identity(node, snapshot)
    if acknowledgement is not None and request.method == 'POST':
        if not dialogues.acknowledge_operator_help(acknowledgement.id, scene, navigation):
            raise HTTPException(409, 'O pedido expirou ou já foi recebido')
        return {'request':None}
    return {'request':dialogues.current_operator_help(scene, navigation)}


@app.post("/api/chat", dependencies=[Depends(require_session_if_configured)])
async def send_chat(req: ChatRequest, request: Request):
    """Envia comando de linguagem natural para o LangGraph e retorna a resposta"""
    if os.getenv('NARA_AI_ENABLED','0')!='1':raise HTTPException(409,'Controle por IA está desativado nesta etapa da interface')
    from backend.agent.locale import normalize_lang_mode, resolve_turn_language, tr
    effective_mode = normalize_lang_mode(req.language_mode)
    agent = SHARED_STATE["agent_system"]
    if not agent:
        return {"reply": "Agente LangGraph desconectado.", "language": "pt-BR", "language_mode": effective_mode}

    user_msg = req.message.strip()
    if not user_msg:
        return {"reply": "Mensagem vazia.", "language": "pt-BR", "language_mode": effective_mode}

    convs = getattr(agent, 'conversations', None)
    session_lang = (
        convs.active_language(req.conversation_id)
        if (req.conversation_id and convs is not None and hasattr(convs, 'active_language'))
        else 'pt-BR'
    )
    resolved_lang, _ = resolve_turn_language(user_msg, mode=effective_mode, session_lang=session_lang)

    from backend.agent.intent import STOP, normalize
    urgent_stop=bool(STOP.search(normalize(user_msg)))
    if urgent_stop:
        # Apply the latch before waiting for WebSockets or the command worker.
        ros_node = SHARED_STATE.get("ros_node")
        if ros_node is not None:
            try:
                ros_node.stop_requested = True
            except Exception:
                pass

        def _do_urgent_stop():
            if callable(getattr(agent, "cancel_pending_door_inspection", None)):
                agent.cancel_pending_door_inspection("estop")
            if callable(getattr(agent, "clear_mission_proposal", None)):
                agent.clear_mission_proposal()
            agent.stop_continuous_exploration()
            if ros_node is not None and callable(getattr(ros_node, "stop_robot", None)):
                ros_node.stop_robot()

        await _run_urgent_estop(_do_urgent_stop)
    from backend.auth import session
    try:
        can_request_operator_help = session(request).get('role') in {'usuario','admin'}
    except HTTPException:
        can_request_operator_help = False

    # Registra mensagem do usuário (bounded ring)
    user_entry = {
        "sender": "user",
        "text": user_msg,
        "time": time.strftime("%H:%M:%S")
    }
    with _STATE_LOCK:
        chat_log = SHARED_STATE["last_chat_messages"]
        chat_log.append(user_entry)
        if len(chat_log) > 100:
            del chat_log[:-100]
    await broadcast_event("CHAT_MESSAGE", user_entry)

    if urgent_stop:
        # Return deterministically on the event loop (< 50 ms) without waiting on
        # agent.command_lock, Ollama, or the default thread pool.
        reply = tr(
            resolved_lang,
            "Parada travada. Use Liberar controle para permitir uma nova missão.",
            "Emergency stop latched. Use Release Control to allow a new mission.",
        )
    else:
        # Executa LangGraph em thread assíncrona
        def run_graph():
            scope={'conversation_id':req.conversation_id} if req.conversation_id else {}
            if req.conversation_id and can_request_operator_help:
                scope['can_request_operator_help'] = True
            if req.language_mode is not None:
                scope['language_mode'] = req.language_mode
            if req.voice_prosody is not None:
                scope['voice_prosody'] = req.voice_prosody
            if not agent.command_lock.acquire(blocking=False):
                return agent.process_command(user_msg,conversation_only=True,**scope)
            try:
                return agent.process_command(user_msg,**scope)
            finally:
                agent.command_lock.release()

        reply = await asyncio.to_thread(run_graph)
    active_lang = getattr(agent, 'last_language', None) or resolved_lang
    active_mode = getattr(agent, 'last_language_mode', None) or effective_mode

    nara_entry = {
        "sender": "nara",
        "text": reply,
        "time": time.strftime("%H:%M:%S")
    }
    with _STATE_LOCK:
        chat_log = SHARED_STATE["last_chat_messages"]
        chat_log.append(nara_entry)
        if len(chat_log) > 100:
            del chat_log[:-100]
    await broadcast_event("CHAT_MESSAGE", nara_entry)

    return {"reply": reply, "language": active_lang, "language_mode": active_mode}


class ProposalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    proposal_id: Optional[str] = Field(default=None, min_length=6, max_length=32, pattern=r'^[a-f0-9]+$')


async def _record_nara_chat(reply: str) -> None:
    if not isinstance(reply, str) or not reply:
        return
    entry = {"sender": "nara", "text": reply, "time": time.strftime("%H:%M:%S")}
    with _STATE_LOCK:
        chat_log = SHARED_STATE["last_chat_messages"]
        chat_log.append(entry)
        if len(chat_log) > 100:
            del chat_log[:-100]
    await broadcast_event("CHAT_MESSAGE", entry)


def _proposal_agent(request: Request):
    if not _check_origin(request.headers):
        raise HTTPException(403, "Origem cruzada bloqueada nesta operação")
    agent = SHARED_STATE.get("agent_system")
    if agent is None or not callable(getattr(agent, "confirm_mission_proposal", None)):
        raise HTTPException(503, "Agente indisponível")
    return agent


@app.post("/api/agent/confirm-proposal", dependencies=[Depends(require_session_if_configured)])
async def confirm_motion_proposal(request: Request, req: Optional[ProposalDecisionRequest] = None):
    """1-click confirmation of the held motion proposal (fails closed: 409 if missing/expired/stop-latched)."""
    agent = _proposal_agent(request)
    proposal_id = req.proposal_id if req is not None else None

    def _confirm():
        if manual_pull_active():
            raise HTTPException(409, "Assistência manual de porta ativa; solte e recolha o braço antes de confirmar movimento")
        if _shadow_mode_active():
            agent.cancel_mission_proposal(None)
            raise HTTPException(409, "[MODO SOMBRA] Confirmações de movimento estão desativadas em modo somente leitura.")
        result = agent.confirm_mission_proposal(proposal_id)
        if not isinstance(result, dict) or not result.get("ok"):
            detail = result.get("reply") if isinstance(result, dict) else None
            raise HTTPException(409, detail or "A proposta expirou ou foi cancelada; solicite outra")
        return result

    result = await asyncio.to_thread(_confirm)
    await _record_nara_chat(result.get("reply", ""))
    return {
        "status": "confirmed",
        "proposal_id": result.get("proposal_id"),
        "action_type": result.get("action_type"),
        "reply": result.get("reply", ""),
        "safety_approved": bool(result.get("safety_approved", True)),
    }


@app.post("/api/agent/cancel-proposal", dependencies=[Depends(require_session_if_configured)])
async def cancel_motion_proposal(request: Request, req: Optional[ProposalDecisionRequest] = None):
    """Cancel the held motion proposal (409 if missing or already replaced)."""
    agent = _proposal_agent(request)
    proposal_id = req.proposal_id if req is not None else None
    result = await asyncio.to_thread(agent.cancel_mission_proposal, proposal_id)
    if not isinstance(result, dict) or not result.get("ok"):
        detail = result.get("reply") if isinstance(result, dict) else None
        raise HTTPException(409, detail or "Não há proposta de movimento pendente")
    await _record_nara_chat(result.get("reply", ""))
    return {"status": "canceled", "proposal_id": result.get("proposal_id"), "reply": result.get("reply", "")}


@app.post("/api/explore/start", dependencies=[Depends(require_session_if_configured)])
async def start_explore():
    """Inicia o modo de mapeamento e exploração autônoma contínua"""
    if os.getenv('NARA_AI_ENABLED','0') != '1':
        raise HTTPException(409,'Exploração cognitiva desativada nesta fase da HMI')
    ros_node = SHARED_STATE["ros_node"]
    agent = SHARED_STATE["agent_system"]
    if not ros_node or not agent:
        return {"status": "error", "message": "Nó ROS 2 indisponível"}

    def _start():
        _raise_if_shadow_mode(ros_node)
        if manual_pull_active():
            raise HTTPException(409, "Assistência manual de porta ativa; solte e recolha o braço antes de explorar")
        if agent.command_lock.locked():
            raise HTTPException(409, "Aguarde a interpretação atual antes de iniciar outra missão")
        accepted, reason = agent.exploration.start()
        if not accepted:
            raise HTTPException(409, reason)
        return reason

    reason = await asyncio.to_thread(_start)
    await broadcast_event("EXPLORATION_STATUS", {"is_exploring": True})
    return {"status": "started", "message": reason}


@app.post("/api/explore/stop", dependencies=[Depends(_authorize_explore_stop)])
async def stop_explore():
    """Pausa a exploração autônoma e para a cadeira de rodas"""
    ros_node = SHARED_STATE["ros_node"]
    agent = SHARED_STATE["agent_system"]
    if ros_node is not None:
        try:
            ros_node.stop_requested = True
        except Exception:
            pass

    def _do_stop():
        if agent:
            agent.stop_continuous_exploration()
        if ros_node:
            ros_node.stop_robot()

    if agent or ros_node:
        await _run_urgent_estop(_do_stop)
    await broadcast_event("EXPLORATION_STATUS", {"is_exploring": False})
    return {"status": "stopped"}


@app.post("/api/motion", dependencies=[Depends(require_session_if_configured)])
async def manual_motion(req: MotionRequest):
    """Comando direto de movimentação manual"""
    ros_node = SHARED_STATE["ros_node"]
    if not ros_node:
        return {"status": "error"}

    def _apply_motion():
        if req.linear or req.angular:
            _raise_if_shadow_mode(ros_node)
        with ros_node.lock:
            if req.motion_epoch is not None and req.motion_epoch != ros_node.motion_epoch:
                raise HTTPException(409, "Comando de uma sessão de controle anterior descartado")
            if manual_pull_active():
                raise HTTPException(409, "Assistência manual de porta ativa; solte e recolha o braço antes de usar o controle manual")
            agent = SHARED_STATE['agent_system']
            if agent and agent.command_lock.locked():
                raise HTTPException(409, 'Há um comando do assistente em execução; use Parar para cancelar')
            if ros_node.stop_requested and (req.linear or req.angular):
                raise HTTPException(409, "Parada ativa; movimento bloqueado")
            if exploration_active() and (req.linear or req.angular):
                raise HTTPException(409, "Pause a exploração antes de usar o controle manual")
            if ros_node.navigation.active:
                raise HTTPException(409, "Cancele a missão Nav2 antes de usar o controle manual")
            epoch = ros_node.motion_epoch
        if not ros_node.publish_twist(req.linear, req.angular, expected_epoch=epoch):
            raise HTTPException(409, ros_node.safety_reason)
        return {"status": "ok", "safety_reason": ros_node.safety_reason}

    return await asyncio.to_thread(_apply_motion)


# ==============================================================================
# WebSocket para Atualizações em Tempo Real (15 Hz)
# ==============================================================================
def _build_ws_initial_sync(ros_node) -> str:
    is_exploring_flag = exploration_active()
    with _STATE_LOCK:
        active_state_node = SHARED_STATE["active_state_node"]
        chat_history_tail = list(SHARED_STATE["last_chat_messages"][-15:])
        state_history_tail = list(SHARED_STATE["state_history"][-15:])
    with getattr(ros_node, "lock", nullcontext()):
        init_data = {
            "type": "INITIAL_SYNC",
            "x": round(ros_node.current_x, 3),
            "y": round(ros_node.current_y, 3),
            "yaw": round(ros_node.current_yaw, 3),
            "trajectory": list(ros_node.trajectory_points),
            "landmarks": list(ros_node.semantic_landmarks),
            "active_state": active_state_node,
            "is_exploring": is_exploring_flag,
            "chat_history": chat_history_tail,
            "state_history": state_history_tail,
        }
    return json.dumps(init_data, ensure_ascii=False, separators=(",", ":"), default=_json_default)


_WS_SEND_LOCKS: "weakref.WeakKeyDictionary[Any, tuple[asyncio.AbstractEventLoop, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)
_WS_SEND_LOCKS_FALLBACK: Dict[int, tuple[Any, asyncio.AbstractEventLoop, asyncio.Lock]] = {}


def _get_ws_send_lock(ws: Any) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    try:
        entry = _WS_SEND_LOCKS.get(ws)
        if entry is None or entry[0] is not loop:
            lock = asyncio.Lock()
            _WS_SEND_LOCKS[ws] = (loop, lock)
            return lock
        return entry[1]
    except TypeError:
        key = id(ws)
        fb = _WS_SEND_LOCKS_FALLBACK.get(key)
        if fb is None or fb[0] is not ws or fb[1] is not loop:
            if len(_WS_SEND_LOCKS_FALLBACK) >= MAX_WS_CLIENTS * 2:
                active_ids = {id(c) for c in connected_clients}
                for stale_id in [k for k in _WS_SEND_LOCKS_FALLBACK if k not in active_ids]:
                    _WS_SEND_LOCKS_FALLBACK.pop(stale_id, None)
            lock = asyncio.Lock()
            _WS_SEND_LOCKS_FALLBACK[key] = (ws, loop, lock)
            return lock
        return fb[2]


def _cleanup_ws_send_lock(ws: Any) -> None:
    try:
        _WS_SEND_LOCKS.pop(ws, None)
    except TypeError:
        pass
    _WS_SEND_LOCKS_FALLBACK.pop(id(ws), None)


async def _send_ws_text(ws: WebSocket, message: str, timeout: float) -> None:
    async def _locked_send() -> None:
        async with _get_ws_send_lock(ws):
            await ws.send_text(message)

    await asyncio.wait_for(_locked_send(), timeout=timeout)


async def _send_or_drop_ws(ws: WebSocket, message: str, timeout: float) -> None:
    try:
        await _send_ws_text(ws, message, timeout)
    except Exception:
        if ws in connected_clients:
            connected_clients.remove(ws)
        _cleanup_ws_send_lock(ws)
        try:
            await asyncio.wait_for(ws.close(code=1008), timeout=0.5)
        except Exception:
            pass


async def _broadcast_text(message: str, *, timeout: float = 1.5) -> None:
    clients = list(connected_clients)
    if not clients:
        return
    await asyncio.gather(
        *(_send_or_drop_ws(ws, message, timeout) for ws in clients),
        return_exceptions=True,
    )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    if not websocket_authorized(websocket):
        await websocket.close(code=4401)
        return
    if len(connected_clients) >= MAX_WS_CLIENTS:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    if len(connected_clients) >= MAX_WS_CLIENTS:
        await websocket.close(code=1008)
        return
    _get_ws_send_lock(websocket)
    connected_clients.append(websocket)
    try:
        ros_node = SHARED_STATE.get("ros_node")
        if ros_node:
            init_msg = await asyncio.to_thread(_build_ws_initial_sync, ros_node)
            await _send_ws_text(websocket, init_msg, 1.5)

        while True:
            data = await websocket.receive_text()
            try:
                cmd = json.loads(data)
                if isinstance(cmd, dict) and cmd.get("action") == "ping":
                    await _send_ws_text(websocket, json.dumps({"type": "pong"}), 1.5)
            except Exception:
                pass
    except (WebSocketDisconnect, asyncio.TimeoutError, Exception):
        pass
    finally:
        if websocket in connected_clients:
            connected_clients.remove(websocket)
        _cleanup_ws_send_lock(websocket)


async def broadcast_event(event_type: str, payload: Any):
    """Envia evento para todos os clientes conectados via WebSocket"""
    if not connected_clients:
        return
    message = json.dumps({"type": event_type, "payload": payload}, ensure_ascii=False, default=_json_default)
    await _broadcast_text(message, timeout=1.5)


def notify_state_transition(state_name: str, description: str = ""):
    """Função chamada pelo LangGraph para atualizar o nó ativo na interface"""
    event_entry = {
        "state": state_name,
        "description": description,
        "time": time.strftime("%H:%M:%S")
    }
    with _STATE_LOCK:
        SHARED_STATE["active_state_node"] = state_name
        history = SHARED_STATE["state_history"]
        history.append(event_entry)
        if len(history) > 50:
            del history[:-50]

    if SERVER_LOOP and SERVER_LOOP.is_running():
        asyncio.run_coroutine_threadsafe(
            broadcast_event("STATE_TRANSITION", event_entry), SERVER_LOOP
        )


def notify_new_landmark(landmark: Dict[str, Any]):
    """Função chamada quando um novo marco semântico é descoberto pelo VLM"""
    if SERVER_LOOP and SERVER_LOOP.is_running():
        asyncio.run_coroutine_threadsafe(
            broadcast_event("NEW_LANDMARK", landmark), SERVER_LOOP
        )


# ==============================================================================
# Servidor Web: Interface HTML/JS Single-Page Application (SPA)
# ==============================================================================
@app.get('/robos',response_class=HTMLResponse)
@app.get('/operacao',response_class=HTMLResponse)
@app.get('/codigo',response_class=HTMLResponse)
@app.get("/", response_class=HTMLResponse)
async def index_html():
    index = Path(__file__).resolve().parents[4] / "frontend/dist/index.html"
    content = await asyncio.to_thread(lambda: index.read_text() if index.exists() else None)
    if content is not None:
        return HTMLResponse(content)
    return HTMLResponse("Execute npm run build em frontend, ou abra o Vite em :5173.", status_code=503)


# ==============================================================================
# Função de Inicialização do Servidor em Thread Background
# ==============================================================================
def _resolve_bind_host(host: str) -> str:
    """Bind loopback when unauthenticated; refuse explicit non-loopback host without NARA_HMI_PASSWORD."""
    normalized = (host or "").strip() or "127.0.0.1"
    if normalized.lower() in _LOOPBACK_HOSTS or auth_enforced():
        return normalized
    if os.getenv("NARA_BIND_HOST", "").strip():
        raise RuntimeError(
            f"Refusing to bind non-loopback host {normalized!r} without NARA_HMI_PASSWORD or NARA_HMI_ADMIN_PASSWORD configured"
        )
    return "127.0.0.1"


def notify_async_chat_message(text: str):
    """Publica notificações assíncronas (ex.: frenagem por obstáculo no modo contínuo)."""
    if not isinstance(text, str) or not text.strip():
        return
    entry = {"sender": "nara", "text": text.strip(), "time": time.strftime("%H:%M:%S")}
    with _STATE_LOCK:
        chat_log = SHARED_STATE["last_chat_messages"]
        chat_log.append(entry)
        if len(chat_log) > 100:
            del chat_log[:-100]
    if SERVER_LOOP and SERVER_LOOP.is_running():
        asyncio.run_coroutine_threadsafe(
            broadcast_event("CHAT_MESSAGE", entry), SERVER_LOOP
        )


def start_web_server(ros_node, agent_system, host: str = "127.0.0.1", port: int = 8000):
    """Inicia o FastAPI + Uvicorn em uma thread daemon separada"""
    effective_host = _resolve_bind_host(host)
    SHARED_STATE["ros_node"] = ros_node
    SHARED_STATE["agent_system"] = agent_system
    if agent_system is not None and callable(getattr(agent_system, "set_async_chat_notifier", None)):
        agent_system.set_async_chat_notifier(notify_async_chat_message)

    def run():
        config = uvicorn.Config(app=app, host=effective_host, port=port, log_level="warning")
        server = uvicorn.Server(config)
        server.run()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    print(f"\n🌐 [NARA Web Dashboard] Rodando em: http://localhost:{port}")
    print(f"📊 [Three.js 3D & LangGraph Visualizer] Disponível em: http://localhost:{port}/\n")
    return thread
