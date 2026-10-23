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
import asyncio
import threading
from pathlib import Path
import requests
from typing import List, Dict, Any, Optional, Literal

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Response, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

app = FastAPI(title="NARA Autonomous Robotic System", version="2.0.0")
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

@app.get('/api/orchestration')
def orchestration():return REGISTRY.snapshot()

@app.get('/api/system')
def system_info():
    return {'topics':['/noblenara/alfa/scan','/noblenara/alfa/camera_link/image','/noblenara/alfa/cmd_vel/raw','/noblenara/alfa/cmd_vel/safe','/noblenara/alfa/cmd_vel'],
            'services':['/api/chat','/api/motion','/api/navigation/goal','/api/explore/start','/api/explore/stop'],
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
    "is_exploring": False,
    "last_chat_messages": []
}

# Clientes WebSocket conectados
connected_clients: List[WebSocket] = []
SERVER_LOOP = None
RESET_SERVICE = None


def simulation_reset():
    global RESET_SERVICE
    node=SHARED_STATE.get('ros_node');agent=SHARED_STATE.get('agent_system')
    if node is None or agent is None:raise HTTPException(503,'Gateway ROS indisponível')
    if RESET_SERVICE is None:
        from nara_simulation import SimulationReset
        RESET_SERVICE=SimulationReset(node,agent.exploration)
    return RESET_SERVICE


@app.get('/api/simulation/reset')
async def reset_status():
    return simulation_reset().snapshot()


@app.post('/api/simulation/reset', status_code=202)
async def reset_simulation():
    service=simulation_reset()
    accepted,detail=service.start()
    if not accepted:raise HTTPException(409,detail)
    return {'accepted':True,'detail':detail}


class ChatRequest(BaseModel):
    message: str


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
    if node is None:
        raise HTTPException(503, "Gateway ROS indisponível")
    return node.navigation


def exploration_active():
    agent=SHARED_STATE.get("agent_system")
    return bool(agent and agent.exploration.active)


@app.get("/api/navigation")
async def navigation_state():
    return navigation_service().snapshot()


@app.get("/api/navigation/map.png")
async def navigation_map():
    service = navigation_service()
    with service.lock:
        content = service.png
    if not content:
        raise HTTPException(503, "Aguardando mapa SLAM")
    return Response(content, media_type="image/png", headers={"Cache-Control":"no-store"})


@app.post("/api/navigation/goal")
async def navigation_goal(req: NavigationGoal):
    agent = SHARED_STATE.get("agent_system")
    if exploration_active() or (agent and agent.command_lock.locked()):
        raise HTTPException(409, "Aguarde o comando atual e pause a exploração")
    accepted, reason = navigation_service().send(req.x, req.y, req.yaw)
    if not accepted:
        raise HTTPException(409, reason)
    return {"status":"requested", "detail":reason}


@app.get("/api/navigation/export.zip")
async def export_navigation():
    try:
        content = await asyncio.to_thread(navigation_service().export_map)
    except ValueError as exc:
        raise HTTPException(503, str(exc))
    return Response(content, media_type="application/zip",
                    headers={"Content-Disposition":'attachment; filename="nara_slam_map.zip"'})


@app.post("/api/navigation/proposals/{proposal_id}/approve")
async def approve_semantic_goal(proposal_id: str):
    node=SHARED_STATE["ros_node"]
    agent=SHARED_STATE["agent_system"]
    if agent.command_lock.locked() or exploration_active():
        raise HTTPException(409,"Aguarde o comando atual e pause a exploração")
    with node.lock:
        proposal=node.mission_proposal
        if (not proposal or proposal["id"]!=proposal_id or
            proposal["expires_at"]<time.time() or proposal["motion_epoch"]!=node.motion_epoch):
            raise HTTPException(409,"A proposta expirou ou foi cancelada; solicite outra")
        objects=node.mapping.snapshot(1)["objects"]
        if not any(o["id"]==proposal["object_id"] and o["semantic_status"] in {"human_confirmed","multi_view_supported"} for o in objects):
            raise HTTPException(409,"O marco já não está confirmado")
        accepted,reason=node.navigation.send(proposal["x"],proposal["y"],proposal["yaw"])
        if not accepted:
            raise HTTPException(409,reason)
        node.mission_proposal=None
    return {"status":"requested","detail":reason}


@app.post("/api/mapping/objects/{object_id}/review")
async def review_object(object_id: str, req: ReviewRequest):
    found = mapping_service().map.review(object_id, req.decision, req.label)
    if not found:
        raise HTTPException(404, "Marco não encontrado")
    return {"status": req.decision}


def mapping_service():
    node = SHARED_STATE.get("ros_node")
    if node is None or not hasattr(node, "mapping"):
        raise HTTPException(503, "Mapeador RGB-D indisponível")
    return node.mapping


@app.get("/api/mapping")
async def get_mapping():
    return await asyncio.to_thread(mapping_service().snapshot)


@app.post('/api/mapping/save')
async def save_mapping():
    service=mapping_service()
    if service.suspended:raise HTTPException(409,'Aguarde o reset antes de salvar')
    return await asyncio.to_thread(service.save_bundle)


@app.post("/api/mapping/observe")
async def observe_mapping(req: ObserveRequest):
    result = mapping_service().observe(req.model)
    if not result["accepted"]:
        raise HTTPException(409, result["reason"])
    return result


@app.get("/api/mapping/keyframes/{keyframe_id}/image")
async def semantic_image(keyframe_id: str):
    image=await asyncio.to_thread(mapping_service().memory.image,keyframe_id)
    if image is None:raise HTTPException(404,"Captura não encontrada nesta sessão")
    return Response(base64.b64decode(image),media_type="image/jpeg")


@app.get("/api/explore/state")
async def exploration_state():
    agent=SHARED_STATE.get('agent_system')
    if not agent:raise HTTPException(503,'Supervisor indisponível')
    return agent.exploration.snapshot()


@app.get("/api/mapping/export.ply")
async def export_mapping():
    text = await asyncio.to_thread(mapping_service().export_ply)
    return Response(text, media_type="application/octet-stream",
                    headers={"Content-Disposition": 'attachment; filename="nara_rgbd_map.ply"'})


@app.get("/api/mapping/keyframe.npz")
async def export_keyframe():
    try:
        content=await asyncio.to_thread(mapping_service().export_keyframe)
    except ValueError as exc:
        raise HTTPException(503,str(exc))
    return Response(content,media_type="application/octet-stream",
                    headers={"Content-Disposition":'attachment; filename="nara_rgbd_keyframe.npz"'})


@app.get("/api/mapping/graph.json")
async def export_graph():
    result = await asyncio.to_thread(mapping_service().snapshot, 1)
    result.pop("points", None)
    return Response(json.dumps(result, ensure_ascii=False), media_type="application/json",
                    headers={"Content-Disposition": 'attachment; filename="nara_observations.json"'})


@app.get("/api/research/environment")
async def research_environment():
    path = Path(__file__).resolve().parents[1] / "worlds/nara_research.json"
    return json.loads(path.read_text())


@app.get("/api/models")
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


@app.post("/api/vision/model")
async def configure_vision(req: ObserveRequest):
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
    SHARED_STATE["agent_system"].vision_model_name=req.model
    return {"model":req.model}


@app.post("/api/control/resume")
async def resume_control():
    node = SHARED_STATE.get("ros_node")
    if node is None or not node.resume_robot():
        raise HTTPException(409, "Aguarde o cancelamento da missão e dados recentes do LiDAR")
    return {"status": "ready"}


# ==============================================================================
# Tarefa Periódica de Telemetria (15 Hz) via WebSocket
# ==============================================================================
@app.on_event("startup")
async def on_startup():
    global SERVER_LOOP
    SERVER_LOOP = asyncio.get_running_loop()

    async def telemetry_task():
        while True:
            await asyncio.sleep(1/15)  # telemetry independent of inference
            if not connected_clients:
                continue
            ros_node = SHARED_STATE.get("ros_node")
            if not ros_node:
                continue
            
            with ros_node.lock:
                msg = json.dumps({
                    "type": "TELEMETRY",
                    "payload": {
                        "stop_latched":ros_node.stop_requested,
                        "motion_epoch":ros_node.motion_epoch,
                        "x": round(ros_node.current_x, 3),
                        "y": round(ros_node.current_y, 3),
                        "yaw": round(ros_node.current_yaw, 3),
                        "laser": {
                            "front": round(ros_node.frontal_distance, 2),
                            "left": round(ros_node.left_distance, 2),
                            "right": round(ros_node.right_distance, 2),
                        }
                    }
                })

            for ws in list(connected_clients):
                try:
                    await asyncio.wait_for(ws.send_text(msg), timeout=1.0)
                except Exception:
                    if ws in connected_clients:
                        connected_clients.remove(ws)

    asyncio.create_task(telemetry_task())


# ==============================================================================
# Endpoints da API REST & Streaming MJPEG da Câmera ZED 2i
# ==============================================================================
@app.get("/api/camera_stream")
async def camera_stream():
    """Stream de vídeo MJPEG em alta taxa diretamente do buffer pre-codificado"""
    async def generate_frames():
        last_seq = -1
        try:
            while True:
                ros_node = SHARED_STATE.get("ros_node")
                if ros_node:
                    with ros_node.lock:
                        curr_seq = getattr(ros_node, "camera_frame_seq", 0)
                        jpeg_bytes = getattr(ros_node, "latest_jpeg_bytes", None)
                    
                    if jpeg_bytes is not None and curr_seq != last_seq:
                        last_seq = curr_seq
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                        )
                await asyncio.sleep(0.02)  # Até 50 FPS sem sobrecarregar a CPU
        except (asyncio.CancelledError, GeneratorExit):
            return

    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/api/state")
async def get_state():
    """Retorna estado completo do robô, marcos semânticos e nós ativos"""
    ros_node = SHARED_STATE["ros_node"]
    if not ros_node:
        return {"status": "offline"}

    with ros_node.lock:
        return {
            "status": "online",
            "motion_epoch":ros_node.motion_epoch,
            "safety_bridge":{"status":ros_node.safety_bridge_status,"age_s":round(time.monotonic()-ros_node.safety_bridge_time,3)},
            "people":PEOPLE.snapshot(),
            "stop_latched": ros_node.stop_requested,
            "safety_reason": ros_node.safety_reason,
            "safety_scan_ages_s": {k:round(time.monotonic()-v,3) if v else None
                                   for k,v in ros_node.scan_times.items()},
            "decision": ros_node.last_decision,
            "motion": dict(ros_node.motion_progress),
            "mission_proposal": ros_node.mission_proposal,
            "vision": ros_node.last_vision,
            "exploration": SHARED_STATE["agent_system"].exploration.snapshot(),
            "reset": simulation_reset().snapshot(),
            "robot_codename": ros_node.robot_codename,
            "x": round(ros_node.current_x, 3),
            "y": round(ros_node.current_y, 3),
            "yaw": round(ros_node.current_yaw, 3),
            "laser": {
                "front": round(ros_node.frontal_distance, 2),
                "left": round(ros_node.left_distance, 2),
                "right": round(ros_node.right_distance, 2),
            },
            "active_state_node": SHARED_STATE["active_state_node"],
            "is_exploring": exploration_active(),
            "trajectory_count": len(ros_node.trajectory_points),
            "landmarks_count": len(ros_node.semantic_landmarks),
            "landmarks": ros_node.semantic_landmarks,
            "state_history": SHARED_STATE["state_history"][-15:],
            "chat_history": SHARED_STATE["last_chat_messages"][-15:]
        }


@app.post("/api/chat")
async def send_chat(req: ChatRequest):
    """Envia comando de linguagem natural para o LangGraph e retorna a resposta"""
    if os.getenv('NARA_AI_ENABLED','0')!='1':raise HTTPException(409,'Controle por IA está desativado nesta etapa da interface')
    agent = SHARED_STATE["agent_system"]
    if not agent:
        return {"reply": "Agente LangGraph desconectado."}

    user_msg = req.message.strip()
    if not user_msg:
        return {"reply": "Mensagem vazia."}

    # Registra mensagem do usuário
    user_entry = {
        "sender": "user",
        "text": user_msg,
        "time": time.strftime("%H:%M:%S")
    }
    SHARED_STATE["last_chat_messages"].append(user_entry)
    await broadcast_event("CHAT_MESSAGE", user_entry)

    # Executa LangGraph em thread assíncrona
    def run_graph():
        if user_msg.casefold().strip(" .!") in {"pare", "parar", "stop", "nara pare", "parada de emergência"}:
            agent.stop_continuous_exploration()
            SHARED_STATE["is_exploring"] = False
            return "Parada travada. Use Liberar controle para permitir uma nova missão."
        if not agent.command_lock.acquire(blocking=False):
            return "Uma solicitação já está em andamento. A parada permanece disponível."
        try:
            return agent.process_command(user_msg)
        finally:
            agent.command_lock.release()

    reply = await asyncio.to_thread(run_graph)

    nara_entry = {
        "sender": "nara",
        "text": reply,
        "time": time.strftime("%H:%M:%S")
    }
    SHARED_STATE["last_chat_messages"].append(nara_entry)
    await broadcast_event("CHAT_MESSAGE", nara_entry)

    return {"reply": reply}


@app.post("/api/explore/start")
async def start_explore():
    """Inicia o modo de mapeamento e exploração autônoma contínua"""
    if os.getenv('NARA_AI_ENABLED','0') != '1':
        raise HTTPException(409,'Exploração cognitiva desativada nesta fase da HMI')
    ros_node = SHARED_STATE["ros_node"]
    agent = SHARED_STATE["agent_system"]
    if not ros_node or not agent:
        return {"status": "error", "message": "Nó ROS 2 indisponível"}
    if agent.command_lock.locked():
        raise HTTPException(409,"Aguarde a interpretação atual antes de iniciar outra missão")
    accepted,reason=agent.exploration.start()
    if not accepted:raise HTTPException(409,reason)
    await broadcast_event("EXPLORATION_STATUS", {"is_exploring": True})
    return {"status": "started", "message":reason}


@app.post("/api/explore/stop")
async def stop_explore():
    """Pausa a exploração autônoma e para a cadeira de rodas"""
    ros_node = SHARED_STATE["ros_node"]
    agent = SHARED_STATE["agent_system"]
    SHARED_STATE["is_exploring"] = False
    if agent:
        agent.stop_continuous_exploration()
    if ros_node:
        ros_node.stop_robot()
    await broadcast_event("EXPLORATION_STATUS", {"is_exploring": False})
    return {"status": "stopped"}


@app.post("/api/motion")
async def manual_motion(req: MotionRequest):
    """Comando direto de movimentação manual"""
    ros_node = SHARED_STATE["ros_node"]
    if not ros_node:
        return {"status": "error"}
    with ros_node.lock:
        if req.motion_epoch is not None and req.motion_epoch!=ros_node.motion_epoch:
            raise HTTPException(409,"Comando de uma sessão de controle anterior descartado")
        agent=SHARED_STATE['agent_system']
        if agent and agent.command_lock.locked():
            raise HTTPException(409,'Há um comando do assistente em execução; use Parar para cancelar')
        if ros_node.stop_requested and (req.linear or req.angular):
            raise HTTPException(409, "Parada ativa; movimento bloqueado")
        if exploration_active() and (req.linear or req.angular):
            raise HTTPException(409, "Pause a exploração antes de usar o controle manual")
        if ros_node.navigation.active:
            raise HTTPException(409, "Cancele a missão Nav2 antes de usar o controle manual")
    
        epoch=ros_node.motion_epoch
    if not ros_node.publish_twist(req.linear, req.angular,expected_epoch=epoch):
        raise HTTPException(409, ros_node.safety_reason)
    return {"status": "ok", "safety_reason": ros_node.safety_reason}


# ==============================================================================
# WebSocket para Atualizações em Tempo Real (15 Hz)
# ==============================================================================
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.append(websocket)
    try:
        ros_node = SHARED_STATE["ros_node"]
        if ros_node:
            with ros_node.lock:
                init_data = {
                    "type": "INITIAL_SYNC",
                    "x": round(ros_node.current_x, 3),
                    "y": round(ros_node.current_y, 3),
                    "yaw": round(ros_node.current_yaw, 3),
                    "trajectory": ros_node.trajectory_points,
                    "landmarks": ros_node.semantic_landmarks,
                    "active_state": SHARED_STATE["active_state_node"],
                    "is_exploring": exploration_active(),
                    "chat_history": SHARED_STATE["last_chat_messages"][-15:],
                    "state_history": SHARED_STATE["state_history"][-15:]
                }
            await websocket.send_text(json.dumps(init_data))

        while True:
            data = await websocket.receive_text()
            try:
                cmd = json.loads(data)
                if cmd.get("action") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except Exception:
                pass
    except WebSocketDisconnect:
        if websocket in connected_clients:
            connected_clients.remove(websocket)


async def broadcast_event(event_type: str, payload: Any):
    """Envia evento para todos os clientes conectados via WebSocket"""
    if not connected_clients:
        return
    message = json.dumps({"type": event_type, "payload": payload})
    for client in list(connected_clients):
        try:
            await asyncio.wait_for(client.send_text(message), timeout=1.5)
        except Exception:
            if client in connected_clients:
                connected_clients.remove(client)


def notify_state_transition(state_name: str, description: str = ""):
    """Função chamada pelo LangGraph para atualizar o nó ativo na interface"""
    SHARED_STATE["active_state_node"] = state_name
    event_entry = {
        "state": state_name,
        "description": description,
        "time": time.strftime("%H:%M:%S")
    }
    SHARED_STATE["state_history"].append(event_entry)
    if len(SHARED_STATE["state_history"]) > 50:
        SHARED_STATE["state_history"].pop(0)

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
@app.get('/research-legacy',response_class=HTMLResponse)
async def legacy_dashboard():return HTML_CONTENT

@app.get('/robos',response_class=HTMLResponse)
@app.get('/operacao',response_class=HTMLResponse)
@app.get('/codigo',response_class=HTMLResponse)
@app.get("/", response_class=HTMLResponse)
async def index_html():
    index=Path(__file__).resolve().parents[4]/"frontend/dist/index.html"
    if index.exists():return HTMLResponse(index.read_text())
    return HTMLResponse("Execute npm run build em frontend, ou abra o Vite em :5173.",status_code=503)


# ==============================================================================
# Conteúdo HTML + CSS Tailwind + Three.js + SVG State Machine Graph
# ==============================================================================
HTML_CONTENT = """<!DOCTYPE html>
<html lang="pt-BR" class="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>NARA — Exploração e supervisão</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">

  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          colors: {
            brand: { 500: '#06b6d4', 600: '#0891b2' },
            dark: { 950: '#040711', 900: '#070a12', 850: '#0c1322', 800: '#0f172a', 700: '#1e293b', 600: '#334155' }
          },
          fontFamily: {
            sans: ['Inter', 'sans-serif'],
            mono: ['JetBrains Mono', 'monospace']
          }
        }
      }
    }
  </script>

  <style>
    body { background-color: #070a12; color: #f8fafc; overflow: hidden; }
    ::-webkit-scrollbar { width: 5px; height: 5px; }
    ::-webkit-scrollbar-track { background: #0f172a; }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
    
    .node-card { transition: all 0.3s ease; }
    .node-card.active-state rect {
      stroke: #06b6d4 !important;
      stroke-width: 3px !important;
      fill: #083344 !important;
      filter: drop-shadow(0 0 10px rgba(6, 182, 212, 0.9));
      animation: pulse-border 1.2s infinite alternate;
    }
    @keyframes pulse-border {
      0% { filter: drop-shadow(0 0 3px rgba(6, 182, 212, 0.5)); }
      100% { filter: drop-shadow(0 0 12px rgba(6, 182, 212, 1)); }
    }
  </style>
</head>
<body class="flex flex-col h-screen font-sans select-none">

  <!-- CABEÇALHO SUPERIOR COMPACTO -->
  <header class="h-11 bg-dark-800 border-b border-dark-700 flex items-center justify-between px-4 z-20 shrink-0">
    <div class="flex items-center space-x-3">
      <div class="w-7 h-7 rounded-lg bg-cyan-500/20 border border-cyan-500/40 flex items-center justify-center text-cyan-400 font-bold text-sm">
        <i class="fa-solid fa-wheelchair"></i>
      </div>
      <div>
        <h1 class="text-xs font-bold tracking-wider text-slate-100 flex items-center gap-2">
          NOBLENARA <span class="text-[10px] font-mono px-1.5 py-0.2 rounded bg-cyan-950 text-cyan-400 border border-cyan-800">PIBIC IC</span>
        </h1>
      </div>
    </div>

    <!-- Status Chips -->
    <div class="flex items-center space-x-3 text-[11px] font-mono">
      <div class="flex items-center gap-1.5 px-2 py-0.5 rounded bg-dark-900 border border-dark-700">
        <span class="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
        <span class="text-slate-300">Gazebo Sim & ROS 2</span>
      </div>
      <div class="flex items-center gap-1.5 px-2 py-0.5 rounded bg-dark-900 border border-dark-700">
        <span class="w-2 h-2 rounded-full bg-cyan-400"></span>
        <span class="text-cyan-300">Qwen 2.5 (Modo Leve)</span>
      </div>
      <button onclick="emergencyStop()" class="px-2.5 py-1 rounded text-[11px] font-bold bg-rose-600 hover:bg-rose-500 text-white shadow transition flex items-center gap-1">
        <i class="fa-solid fa-hand"></i> PARADA DE EMERGÊNCIA
      </button>
    </div>
  </header>

  <!-- LAYOUT PRINCIPAL EM DOIS NÍVEIS -->
  <main class="flex-1 flex flex-col overflow-hidden">
    
    <!-- SEÇÃO SUPERIOR: TELA DO MUNDO COMPLETA (ESQ) + CÂMERA FRONTAL (DIR) -->
    <div class="flex-1 flex overflow-hidden border-b border-dark-700 min-h-0" style="flex: 1.4;">
      
      <!-- 1. TELA DO MUNDO COMPLETA (Three.js 3D Viewport) -->
      <div class="flex-1 relative bg-dark-950 overflow-hidden min-w-0" id="three-container" style="position: relative; width: 100%; height: 100%; min-height: 250px;">
        <canvas id="three-canvas" style="position: absolute; inset: 0; width: 100%; height: 100%; display: block;" class="cursor-grab active:cursor-grabbing"></canvas>

        <!-- HUD Flutuante com Métricas de Posição & Sensores -->
        <div class="absolute top-3 left-3 bg-dark-850/90 backdrop-blur border border-dark-700 rounded-lg p-2.5 shadow-xl flex flex-col gap-1.5 min-w-[200px] pointer-events-auto">
          <div class="flex items-center justify-between border-b border-dark-700 pb-1">
            <span class="text-[11px] font-bold text-slate-200 uppercase tracking-wide flex items-center gap-1">
              <i class="fa-solid fa-map-location-dot text-cyan-400"></i> Mundo Simulado
            </span>
            <span id="badge-mode" class="text-[9px] px-1.5 py-0.5 rounded bg-slate-700 text-slate-300 font-mono">ATIVO</span>
          </div>
          <div class="text-[11px] font-mono text-slate-300 flex items-center justify-between">
            <span class="text-slate-400">Posição (X, Y):</span>
            <span id="hud-pos" class="font-bold text-cyan-300">0.00m, 0.00m</span>
          </div>
          <div class="text-[11px] font-mono text-slate-300 flex items-center justify-between">
            <span class="text-slate-400">Orientação:</span>
            <span id="hud-yaw" class="font-bold text-slate-200">0.00 rad</span>
          </div>
          <div class="text-[11px] font-mono text-slate-300 flex items-center justify-between">
            <span class="text-slate-400">Waypoints:</span>
            <span id="stat-waypoints" class="font-bold text-emerald-400">0</span>
          </div>
          <!-- Controles de Câmera 3D -->
          <div class="flex items-center gap-1 pt-1.5 border-t border-dark-700/60 text-[9px] font-mono">
            <button onclick="setCameraView('follow')" class="flex-1 py-0.5 rounded bg-dark-700 hover:bg-dark-600 text-slate-200 text-center">Seguir</button>
            <button onclick="setCameraView('orbit')" class="flex-1 py-0.5 rounded bg-dark-700 hover:bg-dark-600 text-slate-200 text-center">3D Livre</button>
            <button onclick="setCameraView('top')" class="flex-1 py-0.5 rounded bg-dark-700 hover:bg-dark-600 text-slate-200 text-center">Topo</button>
          </div>
        </div>
      </div>

      <!-- 2. CÂMERA FRONTAL DA NARA (Lado Direito) -->
      <div class="w-[360px] md:w-[420px] xl:w-[480px] bg-dark-850 border-l border-dark-700 flex flex-col shrink-0">
        <div class="px-3 py-1.5 border-b border-dark-700 flex items-center justify-between bg-dark-800">
          <h2 class="text-xs font-bold text-slate-200 tracking-wider flex items-center gap-1.5 font-mono">
            <i class="fa-solid fa-camera text-cyan-400"></i> CÂMERA FRONTAL (ZED 2i)
          </h2>
          <span class="text-[10px] font-mono text-emerald-400 flex items-center gap-1 font-semibold">
            <span class="w-2 h-2 rounded-full bg-emerald-500 animate-ping"></span> AO VIVO
          </span>
        </div>

        <!-- Frame de Vídeo com Crosshair e Overlays -->
        <div class="flex-1 bg-black relative flex items-center justify-center overflow-hidden min-h-[220px]">
          <img id="camera-feed" src="/api/camera_stream" class="w-full h-full object-contain" alt="Câmera Frontal NARA" onerror="setTimeout(() => { this.src = '/api/camera_stream?t=' + Date.now(); }, 2000)">
          <div class="absolute inset-0 pointer-events-none flex items-center justify-center">
            <div class="w-8 h-8 border border-cyan-500/40 rounded-full flex items-center justify-center">
              <div class="w-1.5 h-1.5 bg-cyan-400 rounded-full"></div>
            </div>
          </div>
          <div class="absolute bottom-1 left-2 bg-black/70 backdrop-blur px-1.5 py-0.5 rounded text-[9px] font-mono text-cyan-300">
            /noblenara/alfa/camera_link/image
          </div>
        </div>

        <!-- Métricas Rápidas do LiDAR abaixo do vídeo -->
        <div class="p-2 bg-dark-900 border-t border-dark-700 grid grid-cols-3 gap-1.5 text-center text-xs font-mono">
          <div class="bg-dark-800 p-1 rounded border border-dark-700">
            <div class="text-[8px] text-slate-400">ESQUERDA</div>
            <div id="dist-left" class="font-bold text-emerald-400">-- m</div>
          </div>
          <div class="bg-dark-800 p-1 rounded border border-dark-700">
            <div class="text-[8px] text-slate-400">FRONTAL</div>
            <div id="dist-front" class="font-bold text-emerald-400">-- m</div>
          </div>
          <div class="bg-dark-800 p-1 rounded border border-dark-700">
            <div class="text-[8px] text-slate-400">DIREITA</div>
            <div id="dist-right" class="font-bold text-emerald-400">-- m</div>
          </div>
        </div>
      </div>

    </div>

    <!-- SEÇÃO INFERIOR: MENU DE COMANDOS / CHAT (ESQ) + GRAFOS FUNCIONAIS (DIR) -->
    <div class="flex overflow-hidden min-h-0" style="flex: 1.1;">
      
      <!-- 3. MENU DE COMANDOS PARA CONVERSAR COM A NARA (Esquerda) -->
      <div class="flex-1 bg-dark-850 flex flex-col border-r border-dark-700 min-w-0">
        <div class="px-3 py-1.5 border-b border-dark-700 flex items-center justify-between bg-dark-800 shrink-0">
          <div class="text-xs font-mono font-bold text-slate-200 flex items-center gap-1.5">
            <i class="fa-solid fa-comments text-cyan-400"></i> MENU DE COMANDOS & CHAT COM NARA
          </div>
          <div class="flex items-center gap-1.5">
            <button id="btn-explore" onclick="toggleExploration()" class="px-2 py-0.5 rounded text-[10px] font-semibold bg-cyan-700 hover:bg-cyan-600 text-white transition flex items-center gap-1">
              <i class="fa-solid fa-play"></i> Explorar
            </button>
            <button onclick="emergencyStop()" class="px-2 py-0.5 rounded text-[10px] font-semibold bg-rose-700 hover:bg-rose-600 text-white transition flex items-center gap-1">
              <i class="fa-solid fa-stop"></i> Parar
            </button>
          </div>
        </div>

        <!-- Histórico do Diálogo -->
        <div id="chat-box" class="flex-1 p-2.5 overflow-y-auto space-y-2 text-xs font-sans">
          <div class="bg-dark-800 p-2 rounded-lg border border-dark-700 text-slate-300">
            <strong class="text-cyan-400 font-mono text-[11px] block mb-0.5">🤖 NARA:</strong>
            Olá! Estou pronta para navegar no museu usando o raciocínio cognitivo do <strong>Qwen 2.5</strong> e travas de segurança do LiDAR. Digite um comando ou clique nos atalhos rápidos!
          </div>
        </div>

        <!-- Barra Inferior de Ações Rápidas + Input -->
        <div class="p-2 bg-dark-900 border-t border-dark-700 flex flex-col gap-1.5 shrink-0">
          <!-- Atalhos de Comando -->
          <div class="flex items-center gap-1 overflow-x-auto text-[10px] font-mono text-slate-300">
            <button onclick="sendQuickPrompt('ande para frente')" class="px-2 py-0.5 rounded bg-dark-800 hover:bg-cyan-950 hover:text-cyan-300 border border-dark-700 whitespace-nowrap transition">
              ⬆️ Frente
            </button>
            <button onclick="sendQuickPrompt('vire à esquerda')" class="px-2 py-0.5 rounded bg-dark-800 hover:bg-cyan-950 hover:text-cyan-300 border border-dark-700 whitespace-nowrap transition">
              ↩️ Virar Esq
            </button>
            <button onclick="sendQuickPrompt('vire à direita')" class="px-2 py-0.5 rounded bg-dark-800 hover:bg-cyan-950 hover:text-cyan-300 border border-dark-700 whitespace-nowrap transition">
              ↪️ Virar Dir
            </button>
            <button onclick="sendQuickPrompt('ande para trás')" class="px-2 py-0.5 rounded bg-dark-800 hover:bg-cyan-950 hover:text-cyan-300 border border-dark-700 whitespace-nowrap transition">
              ⬇️ Trás
            </button>
            <button onclick="sendQuickPrompt('o que você está vendo?')" class="px-2 py-0.5 rounded bg-dark-800 hover:bg-cyan-950 hover:text-cyan-300 border border-dark-700 whitespace-nowrap transition">
              👁️ O que vê?
            </button>
            <button onclick="sendQuickPrompt('explore o museu')" class="px-2 py-0.5 rounded bg-cyan-950 hover:bg-cyan-900 text-cyan-300 border border-cyan-800 whitespace-nowrap transition">
              🚀 Explorar
            </button>
            <button onclick="sendQuickPrompt('pare')" class="px-2 py-0.5 rounded bg-rose-950 hover:bg-rose-900 text-rose-300 border border-rose-800 whitespace-nowrap transition">
              🛑 Parar
            </button>
          </div>

          <!-- Caixa de Texto -->
          <div class="flex items-center gap-2">
            <input id="chat-input" type="text" placeholder="Converse com a NARA (ex: ande 2 metros, vire à direita)..."
                   onkeydown="if(event.key==='Enter') sendChatMessage()"
                   class="flex-1 bg-dark-800 border border-dark-700 rounded-lg px-3 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-cyan-500 font-sans">
            <button onclick="sendChatMessage()" class="px-3.5 py-1.5 bg-cyan-600 hover:bg-cyan-500 text-white rounded-lg text-xs font-semibold transition flex items-center gap-1">
              <i class="fa-solid fa-paper-plane"></i> <span>Enviar</span>
            </button>
          </div>
        </div>
      </div>

      <!-- 4. GRAFOS FUNCIONAIS (À direita do menu de comandos) -->
      <div class="w-[420px] lg:w-[480px] xl:w-[540px] bg-dark-850 flex flex-col shrink-0">
        <div class="px-3 py-1.5 border-b border-dark-700 flex items-center justify-between bg-dark-800 shrink-0">
          <div class="text-xs font-mono font-bold text-slate-200 flex items-center gap-1.5">
            <i class="fa-solid fa-diagram-project text-cyan-400"></i> GRAFOS FUNCIONAIS (LANGGRAPH)
          </div>
          <span id="active-state-tag" class="text-[9px] font-mono font-bold px-2 py-0.5 rounded bg-cyan-950 text-cyan-400 border border-cyan-800 uppercase animate-pulse">
            IDLE
          </span>
        </div>

        <!-- Diagrama SVG Funcional do Grafo -->
        <div class="flex-1 p-2 bg-dark-900 flex items-center justify-center overflow-hidden">
          <svg viewBox="0 0 460 140" class="w-full h-auto max-h-full">
            <defs>
              <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 0 L 10 5 L 0 10 z" fill="#475569" />
              </marker>
            </defs>

            <!-- Linhas de Fluxo -->
            <path d="M 75 40 L 115 40" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />
            <path d="M 185 40 L 225 40" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />
            <path d="M 295 40 L 335 40" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />
            
            <!-- Ramificação para Percepção / Exploração -->
            <path d="M 150 65 L 150 100" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />
            <path d="M 220 100 L 260 100" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />
            <path d="M 330 100 L 370 100 L 370 65" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />

            <!-- NÓS -->
            <!-- Input -->
            <g id="node-USER_INPUT" class="node-card">
              <rect x="5" y="18" width="70" height="42" rx="6" fill="#1e293b" stroke="#475569" stroke-width="1.5" />
              <text x="40" y="36" fill="#e2e8f0" font-size="9" font-family="Inter" font-weight="600" text-anchor="middle">Input</text>
              <text x="40" y="50" fill="#94a3b8" font-size="7" font-family="JetBrains Mono" text-anchor="middle">Comando</text>
            </g>

            <!-- Parse Intent -->
            <g id="node-PARSE_INTENT" class="node-card">
              <rect x="115" y="18" width="70" height="42" rx="6" fill="#1e293b" stroke="#475569" stroke-width="1.5" />
              <text x="150" y="36" fill="#e2e8f0" font-size="9" font-family="Inter" font-weight="600" text-anchor="middle">Qwen Router</text>
              <text x="150" y="50" fill="#94a3b8" font-size="7" font-family="JetBrains Mono" text-anchor="middle">Intenção</text>
            </g>

            <!-- Safety Guard -->
            <g id="node-SAFETY_GUARD" class="node-card">
              <rect x="225" y="18" width="70" height="42" rx="6" fill="#1e293b" stroke="#475569" stroke-width="1.5" />
              <text x="260" y="36" fill="#e2e8f0" font-size="9" font-family="Inter" font-weight="600" text-anchor="middle">Safety Guard</text>
              <text x="260" y="50" fill="#94a3b8" font-size="7" font-family="JetBrains Mono" text-anchor="middle">LiDAR 360°</text>
            </g>

            <!-- Motion Executor -->
            <g id="node-MOTION_EXECUTOR" class="node-card">
              <rect x="335" y="18" width="70" height="42" rx="6" fill="#1e293b" stroke="#475569" stroke-width="1.5" />
              <text x="370" y="36" fill="#e2e8f0" font-size="9" font-family="Inter" font-weight="600" text-anchor="middle">Atuador</text>
              <text x="370" y="50" fill="#94a3b8" font-size="7" font-family="JetBrains Mono" text-anchor="middle">cmd_vel</text>
            </g>

            <!-- Frontier Scan -->
            <g id="node-FRONTIER_SCAN" class="node-card">
              <rect x="115" y="80" width="70" height="40" rx="6" fill="#1e293b" stroke="#475569" stroke-width="1.5" />
              <text x="150" y="97" fill="#e2e8f0" font-size="8" font-family="Inter" font-weight="600" text-anchor="middle">Exploração</text>
              <text x="150" y="110" fill="#94a3b8" font-size="7" font-family="JetBrains Mono" text-anchor="middle">Fronteiras</text>
            </g>

            <!-- Percepção Sensorial -->
            <g id="node-VLM_PERCEPTION" class="node-card">
              <rect x="225" y="80" width="70" height="40" rx="6" fill="#1e293b" stroke="#475569" stroke-width="1.5" />
              <text x="260" y="97" fill="#e2e8f0" font-size="8" font-family="Inter" font-weight="600" text-anchor="middle">Percepção</text>
              <text x="260" y="110" fill="#94a3b8" font-size="7" font-family="JetBrains Mono" text-anchor="middle">Sensores + ZED</text>
            </g>

            <!-- Resposta -->
            <g id="node-GENERATE_RESPONSE" class="node-card">
              <rect x="335" y="80" width="70" height="40" rx="6" fill="#1e293b" stroke="#475569" stroke-width="1.5" />
              <text x="370" y="97" fill="#e2e8f0" font-size="8" font-family="Inter" font-weight="600" text-anchor="middle">Resposta</text>
              <text x="370" y="110" fill="#94a3b8" font-size="7" font-family="JetBrains Mono" text-anchor="middle">Síntese IHC</text>
            </g>
          </svg>
        </div>

        <!-- Log de Transições em Tempo Real -->
        <div id="state-log" class="h-16 bg-dark-950 border-t border-dark-700 p-2 text-[10px] font-mono text-slate-400 overflow-y-auto space-y-0.5 shrink-0">
          <div>[--:--:--] LangGraph pronto (Qwen 2.5 3B). Aguardando comandos.</div>
        </div>
      </div>

    </div>

  </main>

  <!-- SCRIPT THREE.JS + WEBSOCKET + SINCRONIZAÇÃO DE ESTADOS -->
  <script>
    const container = document.getElementById('three-container');
    const canvas = document.getElementById('three-canvas');

    function getContainerDimensions() {
      let w = container ? container.clientWidth : 0;
      let h = container ? container.clientHeight : 0;
      if (!w || w < 50) w = window.innerWidth * 0.65;
      if (!h || h < 50) h = window.innerHeight * 0.55;
      return { width: Math.floor(w), height: Math.floor(h) };
    }

    const dims = getContainerDimensions();
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0c1322); // Dark slate blue, sem neblina para máxima visibilidade

    const camera = new THREE.PerspectiveCamera(55, dims.width / dims.height, 0.1, 1000);
    camera.position.set(0, 7, 9);

    const renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, powerPreference: "high-performance" });
    renderer.setSize(dims.width, dims.height, false);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0.4, 0);

    // Iluminação Intensa e Cristalina
    const ambLight = new THREE.AmbientLight(0xffffff, 0.65);
    scene.add(ambLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.85);
    dirLight1.position.set(20, 40, 20);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0xffffff, 0.35);
    dirLight2.position.set(-20, 30, -20);
    scene.add(dirLight2);

    // Grade do Piso com Alta Visibilidade
    const grid = new THREE.GridHelper(100, 100, 0x06b6d4, 0x334155);
    grid.position.y = 0.0;
    scene.add(grid);

    // Eixos de referência (RGB = XYZ)
    const axes = new THREE.AxesHelper(1.5);
    axes.position.y = 0.01;
    scene.add(axes);

    // Representação 3D da NARA
    const robotGroup = new THREE.Group();

    // Chassi Base
    const baseGeo = new THREE.BoxGeometry(0.7, 0.22, 0.9);
    const baseMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.8, roughness: 0.2 });
    const baseMesh = new THREE.Mesh(baseGeo, baseMat);
    baseMesh.position.y = 0.22;
    robotGroup.add(baseMesh);

    // Contorno Neon Cyan no Robô
    const edgeGeo = new THREE.EdgesGeometry(baseGeo);
    const edgeMat = new THREE.LineBasicMaterial({ color: 0x06b6d4, linewidth: 2 });
    const edgeLines = new THREE.LineSegments(edgeGeo, edgeMat);
    edgeLines.position.y = 0.22;
    robotGroup.add(edgeLines);

    // Assento e Encosto
    const seatGeo = new THREE.BoxGeometry(0.55, 0.1, 0.55);
    const seatMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.9 });
    const seat = new THREE.Mesh(seatGeo, seatMat);
    seat.position.set(0, 0.38, 0.05);
    robotGroup.add(seat);

    const backGeo = new THREE.BoxGeometry(0.55, 0.6, 0.1);
    const back = new THREE.Mesh(backGeo, seatMat);
    back.position.set(0, 0.68, 0.22);
    robotGroup.add(back);

    // Rodas Traseiras
    const wheelGeo = new THREE.CylinderGeometry(0.22, 0.22, 0.08, 24);
    const wheelMat = new THREE.MeshStandardMaterial({ color: 0x0284c7, metalness: 0.7, roughness: 0.3 });
    const wheelL = new THREE.Mesh(wheelGeo, wheelMat);
    wheelL.rotation.z = Math.PI / 2;
    wheelL.position.set(-0.4, 0.22, 0.15);
    robotGroup.add(wheelL);

    const wheelR = wheelL.clone();
    wheelR.position.x = 0.4;
    robotGroup.add(wheelR);

    // Cone Direcional Frontal (Apontando para frente, -Z no Three.js)
    const coneGeo = new THREE.ConeGeometry(0.18, 0.4, 16);
    coneGeo.rotateX(-Math.PI / 2);
    const coneMat = new THREE.MeshBasicMaterial({ color: 0x06b6d4 });
    const dirCone = new THREE.Mesh(coneGeo, coneMat);
    dirCone.position.set(0, 0.45, -0.55);
    robotGroup.add(dirCone);

    // Farol Frontal da NARA (Spotlight)
    const spot = new THREE.SpotLight(0x38bdf8, 2.5, 12, Math.PI / 5, 0.4);
    spot.position.set(0, 0.4, -0.4);
    const spotTarget = new THREE.Object3D();
    spotTarget.position.set(0, 0.4, -4.0);
    robotGroup.add(spot);
    robotGroup.add(spotTarget);
    spot.target = spotTarget;

    scene.add(robotGroup);

    // Trajetória (Linha Neon Cyan)
    const MAX_TRAJ_POINTS = 5000;
    const trajPositions = new Float32Array(MAX_TRAJ_POINTS * 3);
    const trajGeometry = new THREE.BufferGeometry();
    trajGeometry.setAttribute('position', new THREE.BufferAttribute(trajPositions, 3));
    const trajMaterial = new THREE.LineBasicMaterial({ color: 0x06b6d4, linewidth: 2 });
    const trajectoryLine = new THREE.Line(trajGeometry, trajMaterial);
    scene.add(trajectoryLine);
    function clearTrajectory() {
      trajCount=0;trajGeometry.setDrawRange(0,0);
      trajGeometry.attributes.position.needsUpdate=true;
      document.getElementById('stat-waypoints').textContent='0';
    }
    let trajCount = 0;

    function addTrajectoryPoint(x, y) {
      if (trajCount && Math.hypot(x-trajPositions[(trajCount-1)*3], y+trajPositions[(trajCount-1)*3+2]) < .08) return;
      if (trajCount >= MAX_TRAJ_POINTS) return;
      trajPositions[trajCount * 3] = x;
      trajPositions[trajCount * 3 + 1] = 0.05;
      trajPositions[trajCount * 3 + 2] = -y;
      trajCount++;
      trajGeometry.setDrawRange(0, trajCount);
      trajGeometry.attributes.position.needsUpdate = true;
      const countElem = document.getElementById('stat-waypoints');
      if (countElem) countElem.innerText = trajCount;
    }

    // Marcadores Semânticos 3D
    const markerMeshes = [];
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    function addLandmarkPin(lm) {
      const pinGroup = new THREE.Group();
      pinGroup.position.set(lm.x, 0, -lm.y);

      const stemGeo = new THREE.CylinderGeometry(0.02, 0.02, 0.6);
      const stemMat = new THREE.MeshBasicMaterial({ color: 0xf43f5e });
      const stem = new THREE.Mesh(stemGeo, stemMat);
      stem.position.y = 0.3;
      pinGroup.add(stem);

      const headGeo = new THREE.SphereGeometry(0.18, 16, 16);
      const headMat = new THREE.MeshStandardMaterial({
        color: 0xf43f5e,
        emissive: 0xbe123c,
        emissiveIntensity: 0.8
      });
      const head = new THREE.Mesh(headGeo, headMat);
      head.position.y = 0.65;
      head.userData = lm;
      pinGroup.add(head);

      scene.add(pinGroup);
      markerMeshes.push(head);
    }

    let currentCameraView = 'follow';
    function setCameraView(view) {
      currentCameraView = view;
      if (view === 'follow') {
        controls.target.set(robotGroup.position.x, 0.4, robotGroup.position.z);
        camera.position.set(robotGroup.position.x, 7, robotGroup.position.z + 9);
      } else if (view === 'top') {
        camera.position.set(robotGroup.position.x, 25, robotGroup.position.z + 0.1);
        controls.target.set(robotGroup.position.x, 0, robotGroup.position.z);
      } else {
        controls.target.set(robotGroup.position.x, 0.4, robotGroup.position.z);
      }
      controls.update();
    }

    function onResize() {
      const { width, height } = getContainerDimensions();
      if (width > 50 && height > 50) {
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
        renderer.setSize(width, height, false);
      }
    }
    window.addEventListener('resize', onResize);
    if (window.ResizeObserver && container) {
      new ResizeObserver(() => onResize()).observe(container);
    }
    setTimeout(onResize, 100);
    setTimeout(onResize, 400);
    setTimeout(onResize, 1000);

    let hasCenteredOnRobot = false;

    function updateRobotPose(x, y, yaw) {
      robotGroup.position.set(x, 0, -y);
      robotGroup.rotation.y = yaw - Math.PI / 2;

      const pElem = document.getElementById('hud-pos');
      if (pElem) pElem.innerText = `${x.toFixed(2)}m, ${y.toFixed(2)}m`;
      const yElem = document.getElementById('hud-yaw');
      if (yElem) yElem.innerText = `${yaw.toFixed(2)} rad`;

      if (!hasCenteredOnRobot) {
        controls.target.set(x, 0.4, -y);
        camera.position.set(x, 7, -y + 9);
        controls.update();
        hasCenteredOnRobot = true;
      }

      addTrajectoryPoint(x, y);
    }

    function animate() {
      requestAnimationFrame(animate);
      if (currentCameraView === 'follow' && hasCenteredOnRobot) {
        controls.target.lerp(new THREE.Vector3(robotGroup.position.x, 0.4, robotGroup.position.z), 0.08);
      }
      controls.update();
      renderer.render(scene, camera);
    }
    animate();

    // Atualização de HUD do LiDAR
    function updateLaserHud(laser) {
      if (!laser) return;
      const lElem = document.getElementById('dist-left');
      const fElem = document.getElementById('dist-front');
      const rElem = document.getElementById('dist-right');
      if (lElem) lElem.innerText = (laser.left >= 900 ? '>10m' : laser.left.toFixed(2) + ' m');
      if (rElem) rElem.innerText = (laser.right >= 900 ? '>10m' : laser.right.toFixed(2) + ' m');
      if (fElem) {
        fElem.innerText = (laser.front >= 900 ? '>10m' : laser.front.toFixed(2) + ' m');
        if (laser.front < 0.8) {
          fElem.className = 'font-bold text-rose-300';
        } else if (laser.front < 1.4) {
          fElem.className = 'font-bold text-amber-400';
        } else {
          fElem.className = 'font-bold text-emerald-400';
        }
      }
    }

    // Grafos Funcionais LangGraph
    const allNodes = [
      'USER_INPUT', 'PARSE_INTENT', 'SAFETY_GUARD', 'MOTION_EXECUTOR',
      'FRONTIER_SCAN', 'VLM_PERCEPTION', 'SEMANTIC_MAPPER', 'GENERATE_RESPONSE'
    ];

    function highlightGraphNode(nodeKey) {
      const tag = document.getElementById('active-state-tag');
      if (tag) tag.innerText = nodeKey;

      allNodes.forEach(id => {
        const elem = document.getElementById(`node-${id}`);
        if (!elem) return;
        if (id === nodeKey) {
          elem.classList.add('active-state');
        } else {
          elem.classList.remove('active-state');
        }
      });
    }

    function appendStateLog(state, desc, timeStr) {
      const logBox = document.getElementById('state-log');
      if (!logBox) return;
      const div = document.createElement('div');
      div.className = "flex items-center gap-1.5";
      div.innerHTML = `<span class="text-cyan-400">[${timeStr}]</span> <span class="font-bold text-slate-200">${state}</span>: <span>${desc || ''}</span>`;
      logBox.appendChild(div);
      logBox.scrollTop = logBox.scrollHeight;
    }

    // Gerenciamento de Exploração
    let isExploring = false;
    function setExplorationState(active) {
      isExploring = active;
      const btn = document.getElementById('btn-explore');
      const badge = document.getElementById('badge-mode');
      if (active) {
        if (btn) {
          btn.innerHTML = '<i class="fa-solid fa-pause"></i> <span>Pausar</span>';
          btn.className = 'px-2 py-0.5 rounded text-[10px] font-semibold bg-amber-600 hover:bg-amber-500 text-white transition flex items-center gap-1';
        }
        if (badge) {
          badge.innerText = 'EXPLORANDO';
          badge.className = 'text-[9px] px-1.5 py-0.5 rounded bg-cyan-950 text-cyan-400 border border-cyan-800 font-mono animate-pulse';
        }
      } else {
        if (btn) {
          btn.innerHTML = '<i class="fa-solid fa-play"></i> <span>Explorar</span>';
          btn.className = 'px-2 py-0.5 rounded text-[10px] font-semibold bg-cyan-700 hover:bg-cyan-600 text-white transition flex items-center gap-1';
        }
        if (badge) {
          badge.innerText = 'ATIVO';
          badge.className = 'text-[9px] px-1.5 py-0.5 rounded bg-slate-700 text-slate-300 font-mono';
        }
      }
    }

    async function toggleExploration() {
      const button=document.getElementById('btn-explore');button.disabled=true;
      try {
        const response=await fetch(isExploring?'/api/explore/stop':'/api/explore/start',{method:'POST'});
        const data=await response.json();
        if(!response.ok)throw Error(data.detail||'Não foi possível iniciar a missão');
        setExplorationState(data.status==='started');
      } catch(error) {
        const status=document.getElementById('exploration-status');
        if(status)status.textContent=error.message;
      } finally {button.disabled=false;}
    }

    async function emergencyStop() {
      await fetch('/api/explore/stop', { method: 'POST' });
      await fetch('/api/motion', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ linear: 0.0, angular: 0.0 })
      });
    }

    // Histórico de Chat e Interação com Qwen 2.5
    const displayedChatSignatures = new Set();

    function escapeHtml(text) {
      const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
      return String(text).replace(/[&<>"']/g, m => map[m]);
    }

    function appendChatMessage(msg) {
      if (!msg || !msg.text) return;
      const sig = `${msg.sender}_${msg.time}_${msg.text.slice(0, 30)}`;
      if (displayedChatSignatures.has(sig)) return;
      displayedChatSignatures.add(sig);
      if (displayedChatSignatures.size > 200) {
        const first = displayedChatSignatures.values().next().value;
        displayedChatSignatures.delete(first);
      }

      const box = document.getElementById('chat-box');
      if (!box) return;
      const div = document.createElement('div');
      if (msg.sender === 'user') {
        div.className = "bg-cyan-950/70 p-2.5 rounded-lg border border-cyan-700/60 text-cyan-100 ml-4 shadow-sm";
        div.innerHTML = `<div class="flex items-center justify-between text-[11px] font-mono text-cyan-400 mb-1">
          <span class="font-bold flex items-center gap-1"><i class="fa-solid fa-user"></i> Você</span>
          <span class="text-[10px] text-cyan-500/80">${msg.time}</span>
        </div>
        <div class="text-xs leading-relaxed whitespace-pre-wrap">${escapeHtml(msg.text)}</div>`;
      } else {
        div.className = "bg-dark-800 p-2.5 rounded-lg border border-dark-700 text-slate-200 mr-4 shadow-sm";
        div.innerHTML = `<div class="flex items-center justify-between text-[11px] font-mono text-cyan-400 mb-1">
          <span class="font-bold flex items-center gap-1"><i class="fa-solid fa-robot"></i> NARA</span>
          <span class="text-[10px] text-slate-500">${msg.time}</span>
        </div>
        <div class="text-xs leading-relaxed whitespace-pre-wrap">${escapeHtml(msg.text)}</div>`;
      }
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }

    async function sendChatMessage() {
      const input = document.getElementById('chat-input');
      const text = input.value.trim();
      if (!text) return;
      input.value = '';

      const now = new Date();
      const timeStr = now.toLocaleTimeString('pt-BR', { hour: '2-digit', minute: '2-digit', second: '2-digit' });

      // Exibe imediatamente no histórico para feedback instantâneo
      appendChatMessage({ sender: 'user', text: text, time: timeStr });

      // Indicador de raciocínio
      const loadingId = 'loading-' + Date.now();
      const box = document.getElementById('chat-box');
      const loadDiv = document.createElement('div');
      loadDiv.id = loadingId;
      loadDiv.className = "bg-dark-800/80 p-2 rounded-lg border border-cyan-800/40 text-cyan-300 mr-4 flex items-center gap-2 text-xs font-mono";
      loadDiv.innerHTML = `<span class="w-2.5 h-2.5 rounded-full bg-cyan-400 animate-ping"></span> <span>NARA analisando intenção e checando LiDAR...</span>`;
      box.appendChild(loadDiv);
      box.scrollTop = box.scrollHeight;

      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: text })
        });
        
        const loadElem = document.getElementById(loadingId);
        if (loadElem) loadElem.remove();

        if (res.ok) {
          const data = await res.json();
          if (data && data.reply) {
            const replyTime = new Date().toLocaleTimeString('pt-BR', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
            appendChatMessage({ sender: 'nara', text: data.reply, time: replyTime });
          }
        } else {
          appendChatMessage({ sender: 'nara', text: '⚠️ Erro ao processar comando (HTTP ' + res.status + ').', time: timeStr });
        }
      } catch (e) {
        const loadElem = document.getElementById(loadingId);
        if (loadElem) loadElem.remove();
        console.error("Erro ao enviar chat:", e);
        appendChatMessage({ sender: 'nara', text: '⚠️ Falha ao enviar comando: ' + e.message, time: timeStr });
      }
    }

    function sendQuickPrompt(prompt) {
      const input = document.getElementById('chat-input');
      if (input) input.value = prompt;
      sendChatMessage();
    }

    // WebSocket e Sincronização em Tempo Real
    let ws;
    function connectWebSocket() {
      const loc = window.location;
      const wsUri = (loc.protocol === "https:" ? "wss:" : "ws:") + "//" + loc.host + "/ws";
      ws = new WebSocket(wsUri);

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          handleServerMessage(msg);
        } catch (e) {
          console.error("Erro parsing WS message:", e);
        }
      };

      ws.onclose = () => {
        setTimeout(connectWebSocket, 1500);
      };
    }
    connectWebSocket();

    function handleServerMessage(msg) {
      if (msg.type === "INITIAL_SYNC") {
        const p = msg;
        updateRobotPose(p.x, p.y, p.yaw);
        if (p.trajectory) p.trajectory.forEach(pt => addTrajectoryPoint(pt.x, pt.y));
        if (p.landmarks) p.landmarks.forEach(lm => addLandmarkPin(lm));
        if (p.active_state) highlightGraphNode(p.active_state);
        if (p.is_exploring !== undefined) setExplorationState(p.is_exploring);
        if (p.chat_history) p.chat_history.forEach(appendChatMessage);
      } 
      else if (msg.type === "TELEMETRY") {
        const p = msg.payload;
        updateRobotPose(p.x, p.y, p.yaw);
        if (p.laser) updateLaserHud(p.laser);
      }
      else if (msg.type === "STATE_TRANSITION") {
        const p = msg.payload;
        highlightGraphNode(p.state);
        appendStateLog(p.state, p.description, p.time);
      }
      else if (msg.type === "NEW_LANDMARK") {
        addLandmarkPin(msg.payload);
      }
      else if (msg.type === "EXPLORATION_STATUS") {
        setExplorationState(msg.payload.is_exploring);
      }
      else if (msg.type === "CHAT_MESSAGE") {
        appendChatMessage(msg.payload);
      }
    }

    // Fallback de Polling HTTP contínuo (Garante telemetria e estado 100% atualizados)
    setInterval(async () => {
      try {
        const res = await fetch('/api/state');
        if (res.ok) {
          const state = await res.json();
          if (state.status === "online") {
            updateRobotPose(state.x, state.y, state.yaw);
            if (state.laser) updateLaserHud(state.laser);
            if (state.active_state_node) highlightGraphNode(state.active_state_node);
            if (state.is_exploring !== undefined) setExplorationState(state.is_exploring);
          }
        }
      } catch (e) {}
    }, 1000);
  </script>
<script src="/research-assets/mapping.js"></script>
</body>
</html>
"""

# ==============================================================================
# Função de Inicialização do Servidor em Thread Background
# ==============================================================================
def start_web_server(ros_node, agent_system, host: str = "0.0.0.0", port: int = 8000):
    """Inicia o FastAPI + Uvicorn em uma thread daemon separada"""
    SHARED_STATE["ros_node"] = ros_node
    SHARED_STATE["agent_system"] = agent_system

    def run():
        config = uvicorn.Config(app=app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)
        server.run()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    print(f"\n🌐 [NARA Web Dashboard] Rodando em: http://localhost:{port}")
    print(f"📊 [Three.js 3D & LangGraph Visualizer] Disponível em: http://localhost:{port}/\n")
    return thread
