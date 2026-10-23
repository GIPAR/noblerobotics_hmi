"""Cognitive orchestration; hardware operations go through the injected robot adapter."""
import os, time, json, math, base64, threading, requests, uuid
import cv2
from typing import Any, Dict, List, Optional
import numpy as np
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END
from nara_orchestration import TracedStateGraph
from nara_exploration import ExplorationService
from nara_web_server import notify_state_transition, notify_new_landmark, SHARED_STATE
from backend.agent.state import AgentState, RobotAction, MapSelection
from backend.agent.units import linear_distance

class NaraAgentSystem:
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
            temperature=0.1,
            client_kwargs={"timeout": 30}
        )
        
        self.exploration = ExplorationService(self.ros_node, lambda: self.vision_model_name)
        self.ros_node.exploration = self.exploration
        self.command_lock = threading.Lock()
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
        builder.add_node("navigate_to_landmark", self.node_semantic_goal)
        
        builder.set_entry_point("parse_intent")
        
        def route_by_action(state: AgentState):
            plan = state.get("action_plan")
            if not plan:
                return "generate_response"
            if plan.action_type == "describe_scene":
                return "vision_describer"
            elif plan.action_type in ["query_map", "observe_map", "navigate_to_landmark"]:
                return plan.action_type
            elif plan.action_type == "explore":
                return "autonomous_explorer"
            elif plan.action_type == "export_3d_map":
                return "map_3d_exporter"
            elif plan.action_type in ["forward", "backward", "turn_left", "turn_right", "stop"]:
                return "safety_guard"
            else:
                return "generate_response"
                
        builder.add_conditional_edges(
            "parse_intent",
            route_by_action,
            {
                "vision_describer": "vision_describer",
                "autonomous_explorer": "autonomous_explorer",
                "map_3d_exporter": "map_3d_exporter",
                "safety_guard": "safety_guard",
                "generate_response": "generate_response",
                "query_map": "query_map", "observe_map": "observe_map", "navigate_to_landmark": "navigate_to_landmark"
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
        builder.add_edge("navigate_to_landmark", "generate_response")
        
        return builder.compile()

    # --- NÓ 1: Interpretação de Intenção ---
    def node_parse_intent(self, state: AgentState) -> Dict[str, Any]:
        user_input = state["user_input"]
        notify_state_transition("PARSE_INTENT", f"Interpretando comando: '{user_input}'")
        
        system_prompt = (
            "Você interpreta intenções para a cadeira robótica NARA. Escolha uma habilidade. "
            "Não gere velocidades nem coordenadas. O controlador define a atuação. "
            "Use forward para andar para frente; backward para trás; turn_left/esquerda; "
            "turn_right/direita; stop/parar; describe_scene/perguntas sobre o que a câmera vê; "
            "explore/explorar continuamente; export_3d_map/exportar; query_map/consultar objetos ou salas já mapeados; "
            "observe_map/analisar objetos na câmera e mapear; navigate_to_landmark/ir a um lugar descrito; "
            "chat/conversa geral. Para forward/backward use distance_m em metros; "
            "se o usuário não disser uma distância, use 1 metro. duration é somente para giros e no máximo 8 segundos. "
            "Retorne JSON, com explanation curta em português. Esquema: " +
            json.dumps(RobotAction.model_json_schema(),ensure_ascii=False))
        try:
            response=requests.post(self.ollama_base_url.rstrip("/")+"/api/chat",json={
                "model":self.text_model_name,"stream":False,"think":False,
                "format":RobotAction.model_json_schema(),
                "options":{"temperature":0,"num_predict":256,"num_ctx":4096},
                "messages":[{"role":"system","content":system_prompt},
                            {"role":"user","content":user_input}]},timeout=(5,30))
            response.raise_for_status()
            raw_plan=json.loads(response.json()["message"]["content"])
            if raw_plan.get('action_type') in {'forward','backward'}:
                try:
                    raw_plan['distance_m']=linear_distance(user_input)
                except ValueError as exc:
                    self.ros_node.last_decision={'action_type':'rejected','reason':str(exc)}
                    return {'action_plan':None,'execution_result':str(exc)}
            plan=RobotAction.model_validate(raw_plan)
            self.ros_node.last_decision=plan.model_dump()
            return {"action_plan":plan}
        except Exception as exc:
            self.ros_node.last_decision={'action_type':'rejected','error':type(exc).__name__}
            return {'action_plan':None,'execution_result':'Não consegui validar a instrução. Nenhum movimento foi autorizado.'}

    # --- NÓ 2: Trava de Segurança ---
    def node_safety_guard(self, state: AgentState) -> Dict[str, Any]:
        plan: RobotAction = state["action_plan"]
        with self.ros_node.lock:
            dist = self.ros_node.frontal_distance
            
        notify_state_transition("SAFETY_GUARD", f"Verificação LIDAR: {dist:.2f}m frontal")
        state["frontal_laser_dist"] = dist
        if plan.action_type != "stop" and (self.ros_node.stop_requested or state["motion_epoch"] != self.ros_node.motion_epoch):
            return {"safety_approved": False, "safety_reason": "Parada ativa; libere o controle explicitamente."}
        if plan.action_type != "stop" and self.ros_node.navigation.active:
            return {"safety_approved":False,"safety_reason":"Nav2 está navegando; o movimento manual foi bloqueado."}
        if plan.action_type != "stop" and self.exploration.active:
            return {"safety_approved":False,"safety_reason":"Pause a exploração antes de usar movimento manual."}
        
        if plan.action_type == "forward" and dist < 0.80:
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
            self.stop_continuous_exploration()
            self.ros_node.stop_robot()
            return {"execution_result": "Cadeira parada com sucesso."}
        # O modelo seleciona a habilidade; parâmetros de velocidade pertencem
        # ao controlador e não à saída generativa.
        linear, angular = {"forward": (.25, 0), "backward": (-.15, 0),
                           "turn_left": (0, .35), "turn_right": (0, -.35)}[plan.action_type]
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
        return {"execution_result": msg, "safety_approved": success,
                "safety_reason": msg if not success else state.get("safety_reason", "")}

    # --- NÓ 4: Percepção Sensorial e Visual (Modo Leve Qwen 2.5 + Sensores ROS 2) ---
    def node_observe_map(self, state):
        notify_state_transition("VLM_PERCEPTION", "Localizando propostas visuais com RGB-D + TF")
        result = self.ros_node.mapping.observe(self.vision_model_name)
        return {"execution_result": "Análise iniciada. Acompanhe o mapa RGB-D." if result["accepted"] else result["reason"]}

    def node_query_map(self, state):
        notify_state_transition("SEMANTIC_MAPPER", "Consultando somente objetos observados")
        memory=self.ros_node.mapping.memory.snapshot()
        if any(word in state['user_input'].casefold() for word in ('sala','cômodo','comodo','ambiente','mapeado')):
            if not memory['regions']:
                return {'execution_result':'Ainda não há capturas analisadas para propor cômodos.'}
            summaries=[f"{r['id']}: hipótese {r['room_type'].replace('_',' ')}, "
                       f"{r['independent_views']} vistas distintas, posição ({r['x']:.1f}, {r['y']:.1f}) em {r['frame_id']}; "
                       f"objetos propostos: {', '.join(r['labels'][:8]) or 'nenhum'}."
                       for r in memory['regions'][-8:]]
            return {'execution_result':' '.join(summaries)+' As classes são hipóteses e não comprovam acessibilidade.'}
        objects = [o for o in self.ros_node.mapping.snapshot(limit=1)["objects"]
                   if o["semantic_status"] in {"human_confirmed","multi_view_supported"}]
        if not objects:
            return {"execution_result": "Ainda não há marcos com suporte multivista. Continue explorando para reunir observações."}
        try:
            selection = self.llm.with_structured_output(MapSelection).invoke([
                SystemMessage(content="Escolha somente o ID de um objeto observado que corresponda ao pedido. "
                                      "Retorne null se não existir. Não invente objetos. Mapa: " + json.dumps(objects, ensure_ascii=False)),
                HumanMessage(content=state["user_input"])])
        except Exception as exc:
            return {"execution_result": f"Não foi possível consultar o modelo: {type(exc).__name__}. Nenhuma ação enviada."}
        obj = next((o for o in objects if o["id"] == selection.object_id), None)
        if obj is None:
            return {"execution_result": "Não encontrei uma observação correspondente no mapa."}
        return {"execution_result": f"{obj['label']}: ({obj['x']:.2f}, {obj['y']:.2f}, {obj['z']:.2f}) m, "
                                    f"frame {obj['frame_id']}. Estado do rótulo: {obj['semantic_status']}; acessibilidade ainda desconhecida."}

    def node_semantic_goal(self, state):
        """O LLM escolhe um ID; código geométrico propõe a pose. Exige aprovação."""
        if self.ros_node.navigation.active or self.exploration.active:
            return {"execution_result":"Cancele ou conclua a missão atual antes de propor outro destino."}
        mapping_status=self.ros_node.mapping.snapshot(1).get('persistence',{})
        if mapping_status.get('localization')=='awaiting_slam_relocalization':
            return {'execution_result':'Lugares salvos estão disponíveis para consulta, mas aguardam relocalização SLAM antes de serem usados como destino.'}
        from nara_navigation import footprint_is_free
        notify_state_transition("SEMANTIC_MAPPER", "Consultando marcos e validando uma pose de aproximação")
        objects=[o for o in self.ros_node.mapping.snapshot(1)["objects"]
                 if o["semantic_status"] in {"human_confirmed","multi_view_supported"}]
        if not objects:
            return {"execution_result":"Ainda não há marcos com suporte multivista. Continue explorando para reunir observações do destino."}
        try:
            selection=self.llm.with_structured_output(MapSelection).invoke([
                SystemMessage(content="Selecione somente um ID existente que corresponda ao destino pedido. "
                    "Use null se não corresponder. Não deduza acessibilidade. Marcos: "+json.dumps(objects,ensure_ascii=False)),
                HumanMessage(content=state["user_input"])])
            obj=next((o for o in objects if o["id"]==selection.object_id),None)
            if obj is None:
                return {"execution_result":"Não há um marco confirmado correspondente ao pedido."}
            if any(word in state["user_input"].casefold() for word in ("acessível","acessivel","sem degrau","rampa","estreit")):
                return {"execution_result":"Acessibilidade deste marco e da rota ainda não foi medida. Não posso autorizar esse requisito com uma legenda visual."}
            nav=self.ros_node.navigation
            tf=nav.snapshot()["map_to_odom"];c,s=math.cos(tf["yaw"]),math.sin(tf["yaw"])
            if obj['frame_id']==nav.frame:ox,oy=obj['x'],obj['y']
            else:
                dx,dy=obj["x"]-tf["x"],obj["y"]-tf["y"]
                ox,oy=c*dx+s*dy,-s*dx+c*dy
            candidates=[]
            with nav.lock:
                if nav.grid is None or nav.meta is None:
                    return {"execution_result":"O mapa SLAM ainda não está disponível."}
                for theta in np.linspace(-math.pi,math.pi,32,endpoint=False):
                    x,y=ox+1.8*math.cos(theta),oy+1.8*math.sin(theta)
                    yaw=math.atan2(oy-y,ox-x)
                    ok=footprint_is_free(nav.grid,nav.meta["origin"],nav.meta["resolution"],x,y,yaw)
                    if isinstance(ok,tuple):ok=ok[0]
                    if ok:
                        wx,wy=tf["x"]+c*x-s*y,tf["y"]+s*x+c*y
                        candidates.append((math.hypot(wx-self.ros_node.current_x,wy-self.ros_node.current_y),x,y,yaw))
            if not candidates:
                return {"execution_result":"Não há pose observada e livre para aproximar a cadeira deste marco."}
            _,x,y,yaw=min(candidates)
            with self.ros_node.lock:
                if state["motion_epoch"]!=self.ros_node.motion_epoch or self.ros_node.stop_requested:
                    return {"execution_result":"Parada ativa; a proposta foi descartada."}
                self.ros_node.mission_proposal={"id":uuid.uuid4().hex,"object_id":obj["id"],
                    "label":obj["label"],"x":x,"y":y,"yaw":yaw,
                    "expires_at":time.time()+120,"motion_epoch":self.ros_node.motion_epoch}
            return {"execution_result":f"Propus uma aproximação a {obj['label']}, em ({x:.2f}, {y:.2f}) no frame map. Confirme o destino na interface. Acessibilidade não certificada."}
        except Exception as exc:
            return {"execution_result":f"Não foi possível propor o destino: {type(exc).__name__}: {str(exc)[:120]}. Nenhuma ação enviada."}

    def node_vision_describer(self, state: AgentState) -> Dict[str, Any]:
        notify_state_transition("VLM_PERCEPTION", "Enviando a imagem frontal ao modelo visual")
        with self.ros_node.lock:
            if time.monotonic()-self.ros_node.last_camera_time > 2:
                return {"execution_result":"A câmera está sem imagem recente; não posso descrever a cena."}
            image = self.ros_node.get_latest_frame_b64(width=480, height=360)
            frame_seq=self.ros_node.camera_frame_seq
        started=time.monotonic()
        try:
            response=requests.post(self.ollama_base_url.rstrip("/")+"/api/chat", json={
                "model":self.vision_model_name, "stream":False, "think":False,
                "options":{"temperature":0,"num_predict":180,"num_ctx":4096},
                "messages":[{"role":"user","images":[image],"content":
                    "Descreva em português, em até três frases, apenas os objetos e a arquitetura "
                    "visíveis nesta imagem da câmera frontal de uma cadeira de rodas. "
                    "Não diga que um caminho é seguro nem estime medidas. Expresse dúvida quando necessário."}]},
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
        output_path = "/workspace/nara-sim/nara_semantic_map_3d.html"
        
        print("\n🌐 Gerando Mapa Semântico 3D Interativo (Three.js)...")
        notify_state_transition("SEMANTIC_MAPPER", "Exportando arquivo HTML 3D Three.js...")
        
        html_content = self._render_3d_html(trajectory, landmarks)
        
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html_content)
            res = (
                f"Mapa Semântico 3D exportado com sucesso em '{output_path}'!\n"
                f"Contém {len(trajectory)} pontos de trajetória e {len(landmarks)} marcos visuais geolocalizados. "
                f"Você também pode visualizá-lo em tempo real no dashboard: http://localhost:8000"
            )
        except Exception as e:
            # Fallback seguro para /tmp se der restrição de permissão
            tmp_path = "/tmp/nara_semantic_map_3d.html"
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    f.write(html_content)
                res = f"Mapa Semântico 3D salvo em '{tmp_path}' (devido a restrição em {output_path}). Visualize em http://localhost:8000"
            except Exception:
                res = f"Visualização em tempo real disponível no dashboard: http://localhost:8000"
            
        return {"execution_result": res}

    def _render_3d_html(self, trajectory: List[Dict[str, float]], landmarks: List[Dict[str, Any]]) -> str:
        traj_json = json.dumps(trajectory)
        landmarks_json = json.dumps(landmarks)
        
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
        
        if plan is None and result:
            reply=result
        elif plan and plan.action_type == "describe_scene":
            reply = f"👁️ Visão da NARA: {result}"
        elif plan and plan.action_type in ["explore", "export_3d_map", "query_map", "observe_map", "navigate_to_landmark"]:
            reply = f"🗺️ {result}"
        elif plan and not safety_ok:
            reply = f"⚠️ {result or safety_reason}"
        elif plan and plan.action_type in ["forward", "backward", "turn_left", "turn_right", "stop"]:
            # O executor mede odometria e informa a distância real. Não
            # repita a explicação do LLM como se ela fosse uma confirmação.
            reply = f"✅ {result}"
        else:
            raw = self.llm.invoke([
                SystemMessage(content="Você é a NARA, uma cadeira de rodas robótica inteligente amigável e prestativa. Responda sucintamente em português. " + "Contexto opcional de pessoa (hipótese, não autorização; só personalize se status=multi_frame_hypothesis): " + json.dumps(state.get("person_context",{}),ensure_ascii=False)),
                HumanMessage(content=state["user_input"])
            ]).content
            reply = raw
            
        notify_state_transition("IDLE", "Pronta para novo comando.")
        return {"final_reply": reply}

    def process_command(self, user_command: str) -> str:
        if os.getenv('NARA_AI_ENABLED','0') != '1':
            return 'Controle LLM desativado nesta fase da HMI.'
        notify_state_transition("USER_INPUT", f"Comando: '{user_command}'")
        initial_state: AgentState = {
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
        final_state = self.graph.invoke(initial_state)
        return final_state["final_reply"]
