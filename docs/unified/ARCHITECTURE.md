# NobleNARA unificada — AULO-LLM

Referência de requisitos: documento interno de requisitos `arquitetura.pdf` (exportação contendo as páginas numeradas 20–32). A versão recebida tem 13 páginas; afirmações do NotebookLM foram verificadas no código, não tomadas como resultados experimentais.

```mermaid
flowchart TB
  HMI[HMI React GIPAR: joystick, voz, chat, mapa e LangGraph] -->|HTTP JSON / WebSocket 15 Hz| API[FastAPI: gateway único]
  API --> Command[LangGraph de comandos]
  API --> Explore[LangGraph de exploração]
  Camera[RGB + Depth + CameraInfo + TF] --> CV[OpenCV: moldura e vão RGB-D]
  Camera --> Perception[LangGraph: captura → VLM → projeção → memória → síntese]
  CV --> Memory[Memória versionada: visitas por travessias confirmadas]
  Perception --> Memory
  Memory --> Explore
  Explore -->|NavigateToPose| Nav2
  Command -->|intenções estruturadas e regras| Adapter[Adaptador ROS]
  Adapter -->|manual autorizado| Raw[cmd_vel/raw]
  Nav2 --> Raw
  Raw --> CM[Collision Monitor]
  CM -->|cmd_vel/safe| Safety[SafetyNavigationBridge independente: 30 Hz]
  Adapter -->|lease com época e parada| Safety
  Scan[LiDAR + TF] --> CM
  Scan --> Safety
  Safety -->|único escritor: cmd_vel| Gazebo[Gazebo / NARA]
  Gazebo --> Camera
  Gazebo --> Scan
  Camera --> SLAM[RTAB-Map: localização e reconstrução]
  SLAM --> Nav2
  SLAM --> Memory
```

## Responsabilidades e caminhos
- `frontend/`: interface existente, sem SDK Gemini nem escrita DDS/rosbridge. GatewayAPI centraliza HTTP; ROS2Service é adaptador de compatibilidade dos componentes existentes.
- `backend/app.py`: entrada unificada. `backend/agent/state.py` e `graph.py`: estado e orquestração cognitiva separados do nó ROS.
- `backend/people.py`: perfis MongoDB opcionais e LBP local em trabalhador separado. Ausência de configuração e candidatos ambíguos são explícitos. Reconhecimento não concede privilégios administrativos.
- `core/safety_bridge.py`: processo independente, único publicador final; watchdog usa relógio monotônico. Expiração da autorização trava a época anterior, requerendo nova liberação.
- `nara-sim/`: pacotes ROS, modelos e launch preservados para compatibilidade dos recursos Gazebo/colcon. Não se copia uma árvore de build, logs ou banco de evidências para o Git.
- `nara_visit_memory.py`: identidade estável do lugar. Nome inferido e mudança na segmentação geométrica não mudam a visita. A foto conserva timestamp, pose, visita e origem; detecção atrasada de uma travessia reconcilia o histórico temporal.

## Contratos
`POST /api/chat {message}` retorna `{reply}`; o LLM retorna `RobotAction` validado por Pydantic. Comandos `forward`/`backward` usam `distance_m` em metros e terminam por odometria; `duration` fica reservado para giros e compatibilidade. O controlador rejeita uma distância acima de 10 m por comando, em vez de convertê-la silenciosamente em segundos. `POST /api/motion {linear, angular, motion_epoch}` passa pela arbitragem; não publica diretamente no atuador. `POST /api/explore/stop {}` trava e cancela. `POST /api/control/resume {}` abre nova época. `POST /api/navigation/goal {x,y,yaw}` exige footprint em espaço observado. `/api/mapping` entrega nuvem, objetos e `semantic_memory`; `/api/orchestration` expõe a topologia compilada e eventos emitidos pelos próprios nós executados. Câmera em `/api/camera_stream`.

Não há garantia de latência zero ou tempo real rígido em Python/Linux comum. RGB-D não mede automaticamente todas as condições de acessibilidade; porta detectada não implica passagem acessível. A largura mínima de navegação deve considerar footprint e margem, não apenas o limiar de detecção. O reconhecimento da moldura está calibrado para a paleta deste museu; não generaliza automaticamente a portas reais, portas sem moldura ou objetos de laboratório arbitrários.

## Grafos executáveis
- Comandos: interpretar, validar, despachar habilidade permitida, responder. Parada explícita não espera o LLM.
- Percepção: CaptureContext → VLMExtract → GroundAndStore → EvidenceGate → SynthesizePlace quando há evidência → PersistObservation.
- Exploração: PlacePolicy → SelectViewpoint → InspectDoor → DispatchGuard → DispatchNav2. Monitoramento e recuperação permanecem no laço assíncrono; o gráfico não apresenta esses callbacks como nós que não existem.

O número de nós não comprova robustez. As propriedades verificáveis são cancelamento, vínculo temporal, validação de parâmetros, tratamento de dados ausentes e isolamento da segurança.
