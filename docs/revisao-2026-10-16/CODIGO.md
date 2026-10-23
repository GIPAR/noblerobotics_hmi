# Como o código da HMI e da NARA funciona hoje

**Leitura do código em 16/10/2026, na branch `AULO-LLM`.** Este texto descreve a árvore de trabalho presente, incluindo arquivos ainda não versionados. Não descreve apenas o último commit. A auditoria foi estática: nenhum contêiner, simulador, gateway, missão ou modelo foi iniciado. O código prevalece sobre comentários antigos e relatórios anteriores.

O produto conectado hoje é uma HMI React com login, seleção de robô em um HTML dentro de iframe, cadastro administrativo, duas câmeras, mapa SLAM e controle manual. A NARA local usa um gateway Python com ROS 2, Nav2 e uma ponte de segurança em processo separado. Outros perfis podem usar ROSBridge. A pesquisa com LangGraph, LLM, VLM, detector, memória e exploração existe na árvore, mas a inicialização padrão usa `NARA_AI_ENABLED=0`. Existir uma função, uma rota ou um grafo compilado não comprova uma execução bem sucedida nem uma habilidade validada em cadeira real.

## 1. Por onde começar a ler

| Objetivo | Ordem sugerida | O que procurar |
|---|---|---|
| Entender o que o operador vê | [App.tsx](../../frontend/src/App.tsx) → [RobotSelection.tsx](../../frontend/src/Components/RobotSelection.tsx) → [Dashboard.tsx](../../frontend/src/Components/Dashboard/Dashboard.tsx) | Condições de renderização, perfil selecionado e montagem das telas |
| Entender a seleção 3D | [index.html](../../frontend/public/assets/selection/index.html) → [integration.js](../../frontend/public/assets/selection/integration.js) → [prototype.js](../../frontend/public/assets/selection/prototype.js) | HTML original, ponte com React, cadastro, carrossel e modelo NARA |
| Entender a conexão | [Store.ts](../../frontend/src/contexts/Store.ts) → [ROS2Service.ts](../../frontend/src/services/ROS2Service.ts) → [robots.py](../../backend/robots.py) | Perfil de robô como contrato; diferença entre gateway e ROSBridge |
| Entender movimento e parada | [TeleopService.tsx](../../frontend/src/services/TeleopService.tsx) → [nara_web_server.py](../../nara-sim/src/smartwheelchair/scripts/nara_web_server.py) → [nara_agent_node.py](../../nara-sim/src/smartwheelchair/scripts/nara_agent_node.py) → [safety_bridge.py](../../core/safety_bridge.py) | Autorização por época, veto sensorial e escritor final |
| Entender a pesquisa de IA | [state.py](../../backend/agent/state.py) → [graph.py](../../backend/agent/graph.py) → [nara_rgbd_mapping.py](../../nara-sim/src/smartwheelchair/scripts/nara_rgbd_mapping.py) → [nara_exploration.py](../../nara-sim/src/smartwheelchair/scripts/nara_exploration.py) | Saídas estruturadas, evidência de captura, execução dos três grafos |
| Entender execução e dependências | [run_unified.sh](../../run_unified.sh) → [start_research_stack.sh](../../nara-sim/tools/start_research_stack.sh) → [research_navigation.launch.py](../../nara-sim/src/smartwheelchair/launch/research_navigation.launch.py) | Processos, imagens Docker, SLAM, Nav2 e tópicos de velocidade |

A navegação arquitetural desta revisão começou por `graphify query`, conforme [CLAUDE.md](../../CLAUDE.md) e [knowledge-graph.md](../agent/knowledge-graph.md). O grafo foi usado para localizar relações; chamadas, condições, formatos e linhas foram conferidos nos fontes. [docs/interface/README.md](../interface/README.md) e [docs/unified/ARCHITECTURE.md](../unified/ARCHITECTURE.md) ajudam a entender a intenção e a evolução, mas não substituem esta conferência.

## 2. Os processos e as fronteiras

```mermaid
flowchart LR
    subgraph Navegador
        A[App React: sessão e navegação]
        I[iframe HTML: seleção 3D e cadastro]
        D[Dashboard: câmeras, mapa e WASD]
        R[ROS2Service: perfil e transporte]
        A --> I
        A --> D
        D --> R
        I <-->|postMessage validado| A
    end
    subgraph Gateway Python
        H[FastAPI: HTTP, MJPEG e WebSocket]
        N[NaraRosNode: ROS e autorização]
        C[NaraAgentSystem e serviços de pesquisa]
        H <--> N
        H -. IA habilitada .-> C
        C --> N
    end
    subgraph Robótica local
        S[SLAM e Nav2]
        M[Collision Monitor]
        B[SafetyNavigationBridge: processo separado]
        G[Gazebo e ros_gz_bridge]
        S -->|cmd_vel/raw| M
        N -->|cmd_vel/raw| M
        M -->|cmd_vel/safe| B
        N -->|safety/lease| B
        B -->|cmd_vel final| G
        G -->|LiDAR e TF| B
        G -->|sensores e odometria| N
        G -->|RGB-D, LiDAR, TF| S
    end
    R <-->|HTTP e WS| H
    D <-->|MJPEG| H
    R <-->|ROSBridge configurado| X[Outro robô e seu controle local]
    D <-->|web_video_server| X
```

`backend/app.py`, linhas 1–8, ajusta os caminhos de importação e chama `main` de `nara_agent_node`. Portanto, separar as pastas `core/`, `backend/` e `frontend/` ainda não significa que a robótica foi toda movida para `core/`: os adaptadores, launch, URDF, mapas e serviços principais continuam em `nara-sim/`. [core/README.md](../../core/README.md) documenta essa escolha.

`backend/main.py`, linhas 1–5, tornou-se um import de compatibilidade do objeto FastAPI. Iniciar somente esse objeto com um ASGI server não executa, por si só, a montagem de `NaraRosNode` e `NaraAgentSystem` feita por `backend/app.py`. Muitos endpoints dependem das referências de `SHARED_STATE` preenchidas por essa montagem.

### Responsabilidades por arquivo

| Arquivo ou conjunto | Responsabilidade atual | Evidência principal |
|---|---|---|
| `frontend/src/main.tsx` | Monta o React na página | Ponto de entrada frontend |
| `frontend/src/App.tsx` | Verifica sessão; decide login, seleção ou operação; escolhe perfil; controla WASD/parada | Linhas 15–40 |
| `Components/Intro.tsx` | Login manual; captura opcional da webcam; até três tentativas de reconhecimento visual | `HandleLogin`, `TryFaceLogin`, `applyLoginSuccess` |
| `Components/RobotSelection.tsx` | Hospeda o iframe e atende seu protocolo de mensagens | Linhas 13–67 |
| `public/assets/selection/` | Cena HTML/Three.js, panorama, plataformas, importadores e formulário | `index.html`, `prototype.js`, `integration.js`, `vendor/` |
| `services/RobotRegistry.ts` | API de perfis/modelos e descoberta ROSBridge | Linhas 2–29 |
| `contexts/Store.ts` | Estado de usuário, perfil, transporte, dados e URLs | Linhas 28–45 e 92–123 |
| `contexts/Molecule.ts` | Estados de apresentação, seleção de painéis, velocidade e log | Linhas 4–33 |
| `services/ROS2Service.ts` | WebSocket, reconexão, assinaturas e adaptação dos dois transportes | Linhas 8–95 |
| `Components/Dashboard/` | Layout principal/secundário; troca e recarga das câmeras; mapa e menu ROS | `Dashboard.tsx`, `SwitchCode.tsx` |
| `Components/Map.tsx` | Exibe grade; converte clique/teclado em destino | Linhas 14–46 |
| `services/TeleopService.tsx` | Joystick/WASD a 10 Hz e limpeza de entradas ao perder foco | Linhas 119–179 |
| `Components/Battery.tsx` | Interpreta `BatteryState`; distingue ausência de dados de carga zero | Linhas 23–40 |
| `backend/auth.py` | Cookie assinado e papel administrativo | Linhas 9–38 |
| `backend/people.py` | Login local e reconhecimento facial opcional, sem conceder sessão por similaridade | Linhas 11–89 |
| `backend/robots.py` | Schemas, persistência, autorização, descoberta ROS e streams por tópico | Linhas 16–196 |
| `backend/agent/state.py` | Contratos do plano de habilidade e do estado do grafo | Linhas 4–39 |
| `backend/agent/units.py` | Extrai e valida distância em metros/centímetros | Linhas 8–36 |
| `backend/agent/graph.py` | Orquestra intenção, habilidades, descrição visual e resposta | Linhas 15–505 |
| `nara_agent_node.py` | Adaptador ROS, sensores, autorização, movimento, threads e montagem do gateway | `NaraRosNode`, linhas 72–456; `main`, linhas 467–535 |
| `nara_web_server.py` | Rotas e WebSocket; serve build React e dashboard legado | Linhas 27–643 |
| `core/safety_bridge.py` | Recebe comando filtrado e lease; publica velocidade final ou zero | Linhas 25–97 |
| `nara_navigation.py` | Cliente assíncrono de ação Nav2 e mapa de ocupação | Linhas 39–240 |
| `nara_safety.py` | Teste geométrico de colisão sobre footprint projetado | `swept_collision`, linha 11 |
| `nara_rgbd_mapping.py` | Sincronização RGB-D/TF, fusão, persistência e pipeline de percepção | `MappingService`, linha 83 |
| `nara_mapping.py` | Projeção de pixels em 3D, voxels e objetos associados | `project_pixels`, linha 17; `RGBDMap`, linha 24 |
| `nara_object_detector.py` | YOLOX-s COCO via OpenCV DNN, propostas normalizadas | Linhas 30–82 |
| `nara_visit_memory.py` | Memória de lugares/visitas com travessia como identidade espacial | `VisitMemory`, linha 9 |
| `nara_semantic_memory.py` | Base de capturas, regiões, evidência, resumos e persistência | `SemanticMemory`, linha 48 |
| `nara_place_geometry.py`, `nara_door_vision.py` | Partição geométrica e hipótese visual de portas com RGB-D | Funções `partition_rooms`, `detect_doors` |
| `nara_exploration.py` | Escolhe vistas/fronteiras, envia metas e acompanha exploração | `ExplorationService`, linha 130 |
| `nara_recovery.py` | Enumera manobras medidas; opcionalmente ordena IDs por LLM | `RecoveryService`, linha 76 |
| `nara_map_store.py` | Identidade do mapa/mundo e gravação atômica por sessão | `MapStore`, linha 25 |
| `nara_session_odometry.py` | Origem de odometria por sessão e reset de referencial | `SessionOdometry`, linha 28 |
| `nara_simulation.py` | Reset coordenado de simulação, SLAM, mapa e observações | `SimulationReset`, linha 16 |
| `nara_orchestration.py` | Envolve nós LangGraph com eventos de execução reais | Linhas 10–64 |
| `nara_spatial_core.py`, `nara_spatial_reference.py` | Núcleo/protótipo de seleção de rota acessível; não é o fluxo unificado executado por `backend/app.py` | `choose_accessible_goal`, linha 100; `SpatialSupervisor`, linha 199 |

## 3. O fluxo visível: login → seleção → operação

### Sessão e login

Ao montar, `App` consulta `GET /api/session`. Somente depois encerra a tela “Verificando sessão”. O `localStorage` de `GlobalStore` conserva preferências/estado de apresentação, mas a restauração efetiva é conferida pelo backend; ele não é a prova de autenticidade. Sem sessão, `Intro` aparece. Com sessão e sem perfil selecionado, aparece a seleção. Com perfil e caminho `/operacao`, aparece o painel.

O formulário envia `multipart/form-data` para `/api/login-form`. `backend/people.py`, linhas 59–68, aceita os usuários locais `gipar` e `user`, com senha de `NARA_HMI_PASSWORD` ou o valor local de desenvolvimento presente no fonte. `gipar` recebe papel `admin`. `issue_session`, em `auth.py`, linhas 20–23, cria cookie `nara_hmi` com HMAC-SHA256, `HttpOnly`, `SameSite=strict`, prazo de 12 horas e `Secure` quando a requisição usa HTTPS. A chave vem de `NARA_HMI_SESSION_KEY` ou de arquivo local criado com permissão `0600`.

`Intro` ainda captura a webcam e tenta `/api/login-face`; o backend atual retorna `sucesso:false` mesmo quando encontra um candidato. Isso é deliberado: textura LBP semelhante não concede sessão nem papel administrativo (`people.py`, linhas 80–89). O reconhecimento contínuo opcional usa MongoDB e três observações coerentes para marcar `multi_frame_hypothesis`; continua sendo contexto, não autenticação. Sem configuração Mongo, o estado indica `not_configured`.

O corpo antigo de `Intro` ainda contém telas pós-login/configuração. No fluxo atual, porém, `App` deixa de renderizar `Intro` assim que `Login=true`; essas telas internas não são a passagem normal para a operação. Isso explica por que ler somente `Intro.tsx` dá uma visão incorreta da navegação.

### O iframe não é uma segunda aplicação backend

`RobotSelection` usa `/assets/selection/index.html?v=<revisão>`, linha 67. O HTML carrega bibliotecas locais e depois `integration.js` e `prototype.js` (`index.html`, linhas 51–59). A cena visual e o panorama vivem nesse HTML; sessão, APIs e escolha efetiva de perfil ficam no React.

```mermaid
sequenceDiagram
    participant HTML as HTML no iframe
    participant React as RobotSelection.tsx
    participant API as robots.py
    participant Store as ROStore e App
    HTML->>React: channel=nara-selection-v1, action=ready
    React->>API: GET /api/robots com cookie
    API-->>React: robots[] e ai_enabled
    React-->>HTML: action=init, perfis, isAdmin, gatewayBase
    HTML->>React: action=builtin
    React->>API: GET /api/research/robot-model
    API-->>HTML: visuais e juntas do URDF, via React
    HTML->>React: action=choose, payload.id
    React->>Store: selectRobot(perfil), caminho /operacao
    Store->>Store: configurar transporte, tópicos e URLs
```

O receptor valida **janela emissora**, **origem** e **canal**, antes de executar ações (`RobotSelection.tsx`, linhas 36–38). As mensagens possuem `id`, `action`, `payload`; as respostas usam o mesmo `id` com `result` ou `error`. As ações são `ready`, `builtin`, `choose`, `logout`, `discover`, `upload` e `save`. O React mantém um mapa dos perfis recebidos: a cena não consegue escolher um perfil arbitrário que não esteja nesse mapa.

`prototype.js` fornece carrossel, plataformas, a plataforma “+”, importadores de modelos, iluminação, panorama e renderização. `integration.js` adiciona os campos ROS e exporta o modelo importado para GLB quando necessário. A NARA embutida usa os visuais CAD do URDF devolvidos por `/api/research/robot-model`; isso representa a aparência, sem interferir em footprint, TF ou planejamento.

O panorama `lab_panorama.jpg` é uma fotografia ampla usada como fundo com deslocamento horizontal. Sua presença não representa um mapa métrico do ambiente e não entra na percepção da NARA. O cenário do seletor e o mundo Gazebo têm finalidades distintas.

### Cadastro e descoberta

O schema `RobotProfile` exige ID, nome, namespace, frame do mapa, transporte, URLs, modelo e tópicos (`robots.py`, linhas 16–61). Tópicos devem ser absolutos. Controle, câmera principal, mapa, pose e destino são obrigatórios; câmera secundária e bateria podem estar vazios. URLs de conexão validam esquema e ausência de credenciais. Modelos enviados são GLB/STL/OBJ de até 50 MB, com checagem básica do conteúdo e nome por SHA-256.

O backend grava `data/hmi/robots.json` por arquivo temporário e substituição atômica; modelos ficam em `data/hmi/models/`, salvo alteração de `NARA_HMI_DATA`. Na ausência de arquivo, gera o perfil `nara-alfa` usando o codinome real do nó (`robots.py`, linhas 67–87).

O cadastro administrativo possui validação no navegador e no servidor. `POST /api/robots`, `PUT /api/robots/{id}` e upload usam `Depends(admin)`; não basta mudar `isAdmin` no React. `GET /api/ros/topics` obtém os tópicos do grafo ROS vivo. No transporte ROSBridge, o navegador abre uma conexão temporária e chama `/rosapi/topics`, com timeout de 10 segundos (`RobotRegistry.ts`, linhas 17–29). Descobrir tópicos não instala assinantes, sensores ou controladores no outro robô.

**Limite da interface atual:** embora a API possua `PUT` e `saveRobot(..., editing=true)`, a ponte do iframe chama `saveRobot(payload.robot)` sem `editing` (`RobotSelection.tsx`, linhas 56–58). O formulário integrado registra perfis; não há aqui um fluxo completo de edição dos perfis existentes. O texto “Editar cadastro” em `Configuration.tsx`, linha 134, descreve uma possibilidade que a seleção atual não liga a essa API.

## 4. Um perfil selecionado define os canais

`ROStore.selectRobot` primeiro chama `ros.configure(profile)`, que desconecta o transporte anterior e limpa assinaturas. Depois troca dados e URLs e zera a bateria. Não há conexão ROS automática no login: `App.choose` configura o perfil e só então chama `ros.connect()`.

| Operação | Perfil `gateway` | Perfil `rosbridge` |
|---|---|---|
| Conectar | Consulta `/api/state`, confere `noblenara/{robot_codename}`, abre `/ws` | Abre `profile.bridge_url` |
| Telemetria | Evento `TELEMETRY`; adaptador emite pose derivada de x/y/yaw | Mensagem `op=publish` é distribuída aos assinantes do tópico |
| Assinar | Guarda callback local; não envia `subscribe` ao gateway | Envia `op=subscribe`, tipo, throttle de 100 ms, fila 1 |
| Movimento | `POST /api/motion` com `motion_epoch` | `op=publish` de `geometry_msgs/msg/Twist` no tópico escolhido |
| Parar | `POST /api/explore/stop`; revoga autorização e cancela missão | Publica `Twist` zero; comportamento do robô depende de seu controle local |
| Meta | `POST /api/navigation/goal` → ação Nav2 | `PoseStamped` no tópico configurado; requer consumidor no robô |
| Mapa | Estado HTTP + PNG gerado da grade local | Assinatura de `OccupancyGrid` e desenho no canvas |
| Vídeo | `/api/robots/{id}/camera/{main|secondary}` | `video_url/stream?topic=...&type=mjpeg` |
| Bateria | Não encaminhada atualmente | `BatteryState` é entregue ao componente pela assinatura |
| ROS API | `/api/ros/topics`; serviços e nós não são preenchidos | `/rosapi/topics`, `/rosapi/services`, `/rosapi/nodes` |

Fonte: [ROS2Service.ts](../../frontend/src/services/ROS2Service.ts), linhas 17–92; [Store.ts](../../frontend/src/contexts/Store.ts), linhas 117–121. A validação `validate_gateway` em [robots.py](../../backend/robots.py), linhas 93–98, impede usar o gateway local para tópicos arbitrários de controle de outro robô. A HMI aceita vários perfis; o gateway local atende uma NARA por processo.

O estado “conectado” significa WebSocket aberto. Não garante câmera recente, grade recebida, Nav2 ativo ou sensores de segurança válidos. Cada habilidade tem verificações adicionais. A reconexão do serviço ocorre após dois segundos e usa uma geração de conexão para descartar eventos de conexões antigas.

## 5. Câmeras, mapa e bateria

### Vídeo

`SwitchCode` associa `which=1` à câmera principal e `which=2` à secundária; `3` abre ROS API e `4` monta `Map`. O dashboard pode trocar câmeras e desmontar/remontar a fonte para recarga. `Store.computeLinks` monta URLs a partir do perfil. Se a câmera secundária estiver vazia, aparece um estado explícito em vez de duplicar a principal.

No gateway, `robot_camera` valida sessão, perfil, slot e existência do tópico no grafo ROS (`robots.py`, linhas 152–190). Uma assinatura `sensor_msgs/Image` por tópico mantém o último JPEG; contagem de consumidores permite destruir a assinatura quando o último stream fecha. Frames são enviados como MJPEG. Esse caminho é diferente do endpoint antigo `/api/camera_stream`, que lê o buffer frontal do próprio nó e permanece disponível sem a dependência de sessão.

Mensagens de erro de câmera incluem perfil, URL e slot; `SwitchCode`, linhas 15–23 e 35–42, remove um erro antigo quando aquela fonte carrega ou é substituída. Isso evita atribuir ao robô recém-selecionado um erro da câmera anterior.

### Grade e destinos

Em ROSBridge, `Map` recebe `OccupancyGrid`, inverte o eixo vertical para desenhar e usa resolução, origem e orientação para converter clique em `PoseStamped`. Recusa célula desconhecida ou ocupação igual/superior a 25. Só desenha o marcador de pose se `header.frame_id` coincide com `frame_map`; não transforma automaticamente odometria em mapa (`Map.tsx`, linhas 14–36).

No gateway, consulta `/api/navigation` a cada 1,5 segundo e exibe `/api/navigation/map.png?v=<version>`. A conversão é:

```text
x = origem_x + u × largura_em_células × resolução
y = origem_y + v × altura_em_células × resolução
```

`u` e `v` são frações normalizadas da imagem, com `v` invertido para a origem inferior. Nesse caminho, o backend aceita apenas uma grade alinhada: `NavigationService._map` descarta origem rotacionada (`nara_navigation.py`, linhas 79–94). Portanto, a fórmula gateway sem rotação corresponde a esse contrato. O destino usa yaw zero, sem interação para escolher orientação final.

`NavigationService.send` revalida parada, reset/backup, missão em curso, LiDAR recente, ação e lifecycle Nav2, localização recente e footprint inteiro em área observada (`nara_navigation.py`, linhas 121–158). Receber HTTP de solicitação não equivale a alcançar o destino: aceitação, feedback e resultado chegam por callbacks de ação. Uma meta aceita depois de uma parada é cancelada pela comparação de token e época, linhas 160–176.

### Bateria

`BatteryView` trata porcentagem ROS no intervalo 0–1, converte para 0–100 e guarda valores desconhecidos como `null`. Limpa a leitura ao trocar conexão/perfil (`Battery.tsx`, linhas 23–40). Isso é uma implementação útil, mas a integração gateway está incompleta: a telemetria não contém bateria e `ROS2Service.receive` só emite pose, linhas 47–51. Assim, com o gateway atual, a tela pode ficar “Sem dados” mesmo conectada. Não é evidência de 0% nem comprovação de sensor de bateria no Gazebo.

## 6. Movimento manual e segurança determinística

O botão WASD só monta `Teleoperation` após conexão; para gateway, tenta primeiro `/api/control/resume`. WASD define velocidades máximas de `SpeedLimitAtom`, hoje 0,25 m/s e 0,4 rad/s. O joystick usa o mesmo serviço. A cada 100 ms o componente publica o comando; evita atalhos do navegador e eventos de campos editáveis. Espaço pede parada. Ao perder foco ou ocultar a página, limpa entradas e solicita parada se havia movimento (`TeleopService.tsx`, linhas 119–179).

No gateway, `ROS2Service` impede múltiplas requisições de movimento simultâneas e anexa a última `motion_epoch` recebida. A época é uma autorização de controle; não é autenticação de usuário. Uma parada incrementa a época e torna comandos/planos antigos inválidos.

```mermaid
sequenceDiagram
    participant UI as Operador e Teleoperation
    participant HTTP as FastAPI
    participant Node as NaraRosNode
    participant CM as Collision Monitor
    participant Bridge as Safety Bridge
    participant Motor as cmd_vel final
    UI->>HTTP: POST /api/control/resume
    HTTP->>Node: resume_robot()
    Node->>Bridge: lease enabled, nova epoch
    Node-->>UI: epoch por TELEMETRY
    loop a cada 100 ms enquanto há entrada
        UI->>HTTP: POST /api/motion {linear, angular, motion_epoch}
        HTTP->>Node: validar época, conflitos e parada
        Node->>Node: clamp, LiDAR/TF recente, swept_collision
        Node->>CM: cmd_vel/raw
        CM->>Bridge: cmd_vel/safe
        Bridge->>Bridge: lease, sensores, limites e colisão
        Bridge->>Motor: comando permitido ou Twist zero
    end
    UI->>HTTP: POST /api/explore/stop
    HTTP->>Node: stop_robot e cancelamento
    Node->>Bridge: lease disabled
    Bridge->>Motor: Twist zero
```

São camadas complementares:

1. `MotionRequest` limita valores finitos e faixa de velocidade (`nara_web_server.py`, linhas 122–126). `/api/motion` rejeita época antiga, parada, exploração, ação Nav2 e comando do assistente em curso, linhas 528–550.
2. `publish_twist` limita velocidade a −0,25…0,35 m/s e −0,5…0,5 rad/s. `guarded_command` exige scans/TF recentes e calcula colisão no volume varrido (`nara_agent_node.py`, linhas 192–210 e 326–348).
3. O timer ROS repete a avaliação a 30 Hz, zera comando manual envelhecido e deixa o caminho Nav2 responsável enquanto há ação ativa, linhas 234–248.
4. O launch direciona controlador Nav2 e comportamentos para `cmd_vel/raw`; `nav2_collision_monitor` consome esse tópico e produz `cmd_vel/safe` (`research_navigation.launch.py`, linhas 116–146).
5. `core/safety_bridge.py` roda separado do gateway, recebe `safe` e lease, lê LiDAR/TF por conta própria e publica `cmd_vel` final. Rejeita lease com mais de 0,3 s, comando com mais de 0,25 s, sensor com mais de 0,5 s, excesso de velocidade ou colisão, linhas 69–92. A lease é emitida por thread própria do gateway a cada 50 ms.

O processo inicia com parada travada. `stop_robot` revoga a lease, incrementa a época, cancela exploração/Nav2 e zera comando. `resume_robot` exige dados recentes e ponte respondendo; mesmo liberado, cada comando volta a ser verificado (`nara_agent_node.py`, linhas 350–372). A ponte possui pausa por perda de lease e espera estabilidade por 0,5 s ao recuperar comunicação. O desenho pretende manter um único escritor final no stack unificado; isso depende também de não iniciar publicadores legados ou externos diretamente no `cmd_vel` final.

Esses mecanismos são código de salvaguarda da plataforma, não uma certificação de segurança de cadeira de rodas. Nesta revisão não houve medição de frenagem física, teste de rede sob carga ou operação com pessoa embarcada. No transporte ROSBridge, a HMI publica no tópico que o perfil informa; o controle e as salvaguardas dessa outra plataforma precisam existir no próprio robô.

## 7. Onde LangGraph é realmente utilizado

Há três grafos efetivamente construídos pela montagem unificada. `TracedStateGraph` herda `StateGraph`, envolve as funções e registra topologia na compilação (`nara_orchestration.py`, linhas 58–64). Os eventos `running`, `completed` e `failed` são produzidos quando o wrapper executa, não por uma animação simulada. A topologia disponível e um evento real são evidências diferentes: grafo registrado pode ter zero nós executados.

| Grafo | Onde é construído | Onde recebe `invoke` | Condição de entrada |
|---|---|---|---|
| `commands` | `NaraAgentSystem._build_graph`, `backend/agent/graph.py:38` | `process_command`, linha 505 | `/api/chat` ou CLI; `NARA_AI_ENABLED=1` |
| `perception` | `MappingService._build_perception_graph`, `nara_rgbd_mapping.py:471` | `_infer`, linha 655, em worker | `observe` aceita RGB-D/TF recente e IA habilitada |
| `exploration` | `ExplorationService._build_graph`, `nara_exploration.py:152` | `_run`, linha 383 | Serviço de exploração iniciado e pré-condições satisfeitas |

`/api/chat` move a execução para `asyncio.to_thread` e serializa comandos com `command_lock`. Paradas textuais exatas têm atalho antes do lock quando IA está habilitada (`nara_web_server.py`, linhas 450–484). O endpoint de parada manual permanece disponível com IA desativada. O CLI também chama `process_command`, mas só existe loop de entrada quando `stdin.isatty()`; o contêiner desacoplado normalmente segue em modo servidor (`nara_agent_node.py`, linhas 505–525).

### Grafo de comandos e contratos

```mermaid
flowchart TD
    P[parse_intent: Ollama e RobotAction] --> R{action_type validado}
    R -->|forward/backward/turn/stop| S[safety_guard]
    S --> M[motion_executor]
    R -->|describe_scene| V[vision_describer]
    R -->|observe_map| O[observe_map]
    R -->|query_map| Q[query_map]
    R -->|navigate_to_landmark| N[navigate_to_landmark]
    R -->|explore| E[autonomous_explorer]
    R -->|export_3d_map| X[map_3d_exporter legado]
    R -->|chat ou falha de parse| G[generate_response]
    M --> G
    V --> G
    O --> G
    Q --> G
    N --> G
    E --> G
    X --> G
    G --> F[Fim]
```

O LLM escolhe um `action_type` de enum fechado. `RobotAction` proíbe campos extras; distância é finita entre 0 e 10 m, duração entre 0 e 8 s, explicação tem tamanho limitado (`state.py`, linhas 4–22). A instrução ao modelo pede que não gere velocidade nem coordenadas (`graph.py`, linhas 102–112). Para avanço/recuo, a distância retornada é substituída por `linear_distance(user_input)`, de forma determinística, linhas 122–128. “Ande 4 metros” não vira quatro segundos.

`node_motion_executor` escolhe velocidades fixas por habilidade: avanço 0,25 m/s, ré −0,15 m/s, giro ±0,35 rad/s, linhas 178–192. `execute_motion` termina avanço pela projeção da odometria no eixo inicial, monitora atualização, falta de progresso e parada; giros continuam temporizados (`nara_agent_node.py`, linhas 374–456). A distância solicitada não prova a distância percorrida: o resultado informa o progresso medido e eventual interrupção.

Para consultas e destinos semânticos, o LLM recebe uma lista de objetos já observados e devolve somente `object_id` ou `null`. O código filtra para `human_confirmed` ou `multi_view_supported`. Para aproximar, amostra poses a 1,8 m do objeto e valida footprint; cria uma proposta com ID, época e expiração de 120 s, em vez de enviar imediatamente ao Nav2 (`graph.py`, linhas 231–281). A rota `/api/navigation/proposals/{id}/approve` volta a validar a proposta e o objeto antes de enviar a meta (`nara_web_server.py`, linhas 192–210). A HMI operacional atual não monta um painel dessa aprovação; a rota sozinha não fecha a experiência de navegação semântica.

### O que `NARA_AI_ENABLED=0` faz e o que continua

`run_unified.sh`, linha 38, passa `NARA_AI_ENABLED` com padrão `0`. Com isso:

- `/api/chat` e `/api/explore/start` rejeitam a entrada (`nara_web_server.py`, linhas 453 e 500).
- `process_command` retorna antes de invocar o grafo (`graph.py`, linhas 488–490).
- `MappingService.observe` rejeita percepção cognitiva e `_schedule_summary` não agenda síntese (`nara_rgbd_mapping.py`, linhas 439–441 e 629–630).
- Os objetos Python, grafos, subscriptions e workers ainda são construídos. As importações de ROS, LangGraph, LangChain e bibliotecas de visão continuam sendo dependências de inicialização.
- Sincronização/fusão RGB-D, recepção da nuvem RTAB-Map, persistência, partição e o worker geométrico de portas continuam implementados e agendados. O worker de portas usa um perfil visual específico do museu; não é uma inferência VLM geral.
- A HMI atual não monta `Chat`, `MissionBar`, `GraphPage`, `SceneView` nem `ArchitecturePage` em `App`. Alterar somente a variável de ambiente não faz esses painéis aparecerem.

O protocolo de perfis retorna `ai_enabled`, mas `RobotSelection.initialize` usa apenas `robots`; não constrói navegação de pesquisa a partir desse campo. Isso é compatível com a etapa atual de HMI, mas relevante para uma retomada da IC.

## 8. Como percepção e memória foram projetadas

`MappingService` recebe RGB, profundidade e calibração sincronizados com tolerância de 80 ms. A transformação TF é buscada no instante da profundidade, não na hora de terminar uma inferência lenta. Um pacote fica pendente por até um segundo se TF ainda não chegou. Profundidade `16UC1` é convertida de milímetros para metros; `32FC1` já é interpretada em metros. `CameraInfo` precisa corresponder à resolução. Ausência de TF não autoriza inventar uma pose (`nara_rgbd_mapping.py`, linhas 330–385).

```mermaid
flowchart TD
    A[RGB + Depth + CameraInfo sincronizados] --> B[TF no instante de captura]
    B --> C[Pacote imutável de captura e pose]
    C --> G[Fusão geométrica em worker]
    C -->|observe aceito| P[CaptureContext: salva imagem pendente]
    P --> D[ObjectDetector: caixas YOLOX]
    D --> V[VLMExtract: descrição e hipóteses]
    V --> L[GroundAndStore: depth + K + TF]
    L --> E[EvidenceGate]
    E -->|evidência suficiente| S[SynthesizePlace]
    E -->|ainda insuficiente| F[PersistObservation]
    S --> F
    G --> M[Mapa métrico e voxels]
    F --> N[VisitMemory: capturas, objetos, lugares e visitas]
```

O detector atual é **YOLOX-s pré-treinado no COCO**, inferência CPU por OpenCV DNN, com pesos ONNX locais e limiar padrão 0,65 (`nara_object_detector.py`, linhas 30–61). Não há nesta etapa treinamento de um YOLO novo. Se os pesos faltam, o retorno é vazio com `status=unavailable`; não é um detector funcional por apenas existir a classe.

O VLM fornece descrição, tipo de ambiente e propostas visuais sob schema. O pipeline atual preserva propostas VLM como contexto e usa **caixas do detector** para criar pins de objetos; RGB-D e TF localizam essas caixas (`nara_rgbd_mapping.py`, linhas 526–529 e 581–609). Portas são medidas em worker independente de visão/geometria; o texto do VLM não vira automaticamente portal confirmado. O perfil `museum_bluegrey_frames_v1`, linha 687, evidencia uma dependência do cenário de pesquisa.

Uma indisponibilidade VLM produz `analysis_status=detector_only`, conserva a captura e as evidências do detector e controla novas tentativas. O status de falha é diferente de uma classificação positiva. Evidência multivista pode promover objeto para `multi_view_supported`; confirmação/rejeição humana está disponível em API. Nenhum desses estados mede por si só largura de passagem, inclinação, degrau ou acessibilidade.

`VisitMemory` herda `SemanticMemory` e acrescenta identidade de lugares por travessia de portais, histórico de visitas e seleção de evidência por tempo. Partição geométrica e tipo semântico são conceitos distintos: duas vistas semelhantes não provam que pertencem ao mesmo cômodo. O armazenamento associa capturas a pose, tempo, frame e, quando disponível, âncora do grafo SLAM. Ajustes do pose graph podem reposicionar evidências. Carregar observações persistidas entra em `awaiting_slam_relocalization`, evitando tratar um mapa antigo como localização atual (`nara_rgbd_mapping.py`, linhas 99–119; `graph.py`, linhas 235–237).

`nara_exploration.py` usa mapa observado, memória e candidatos geométricos para escolher vistas/fronteiras. A etapa `DispatchGuard` e `NavigationService.send` revalidam autorização e geometria. A exploração agenda percepções em paralelo conforme distância/ângulo/tempo; o modelo visual não pilota o robô quadro a quadro. `RecoveryService` enumera manobras com LiDAR duplo e veto RGB-D; opcionalmente deixa o LLM escolher um ID dentre candidatos já medidos e depois revalida a escolha (`nara_recovery.py`, linhas 81–169).

Esses são mecanismos implementados de pesquisa, com testes e evidências históricos no repositório. Esta leitura não demonstra cobertura de todo o museu, robustez em mobiliário real, qualidade dos rótulos ou autonomia confiável. O padrão atual bloqueia a entrada cognitiva.

## 9. O que é legado, protótipo ou desconectado da tela atual

| Elemento | Situação real | Consequência para leitura |
|---|---|---|
| `backend/main.py` | Compatibilidade de import FastAPI | Não é a montagem completa ROS do gateway |
| HTML grande em `nara_web_server.py` | Servido em `/research-legacy` | A raiz `/` serve React de `frontend/dist` |
| `/langgraph`, `/codigo` no backend | Retornam o mesmo index React | `App` atual não roteia esses caminhos para uma página específica; tende a exibir seleção |
| `GraphPage`, `MissionBar`, `SceneView`, `ArchitecturePage` | Fontes preservados; sem montagem no `App` atual | Existência do componente não prova que está acessível no produto |
| `Chat.tsx`, `SpeechService.ts`, `LLMService.ts` | Caminho de chat/voz preservado | `SwitchCode` atual não renderiza chat; voz não integra o fluxo operacional atual |
| `AssistantContextService.ts` | Constrói prompt com contexto e histórico da HMI | `Chat.tsx` envia pergunta diretamente a `LLMService`, sem chamar esse construtor |
| `semantic_landmarks` do nó | Lista antiga usada por exportação HTML e estado legado | A memória ativa de pesquisa usa `mapping.map.objects` e `VisitMemory`; não confundir listas |
| `map_3d_exporter` | Gera HTML com trajetória e `semantic_landmarks` | Não é a exportação RGB-D `.ply` ou o mapa SLAM `.zip` |
| `nara_spatial_reference.py` | Supervisor/ponte de referência independentes | Não são a ponte `core/safety_bridge.py` iniciada pelo script unificado |
| `nara_spatial_core.py` | Dijkstra e política para arestas verificadas | Não há aqui produção automática dessas medidas de acessibilidade conectada à HMI |
| Launch `nav2_launch.py`, `slam.launch.py`, outros launch históricos | Alternativas preservadas | O caminho auditado de pesquisa é `research_navigation.launch.py` |

Referências decisivas: `nara_web_server.py`, linhas 633–643; `App.tsx`, linhas 33–40; `SwitchCode.tsx`, linhas 24–26; `graph.py`, linhas 331–345; `nara_spatial_core.py`, linhas 100–160. O núcleo espacial consegue filtrar arestas por largura, inclinação, degraus e verificação **quando esses dados já são fornecidos**; isso não implementa um sensor automático de acessibilidade nem uma rota de produção para “leve-me a um lugar acessível”.

## 10. Contratos HTTP mais relevantes

| Endpoint | Entrada/saída resumida | Dependência de sessão no código atual | Uso |
|---|---|---|---|
| `POST /api/login-form` | Form `username`, `password`; sucesso e cookie | Entrada pública | Ativo |
| `POST /api/login-face` | Imagem; hipótese, sem autorizar login | Entrada pública | Preservado no login |
| `GET /api/session` | Usuário e papel | Valida cookie | Ativo |
| `GET /api/robots` | `{robots, ai_enabled}` | `session` | Ativo |
| `POST /api/robots`, `PUT /api/robots/{id}` | `RobotProfile` | `admin` | Cadastro/API de edição |
| `POST /api/robot-models` | Multipart GLB/STL/OBJ | `admin` | Cadastro |
| `GET /api/robots/{id}/camera/{slot}` | MJPEG | `session` | Câmeras ativas gateway |
| `GET /api/ros/topics` | Tópicos e tipos observados | `session` | Descoberta/menu |
| `GET /api/state` | Estado, época, sensores, missão e memória resumida | Não | Conexão e diagnóstico |
| `WS /ws` | `INITIAL_SYNC`, `TELEMETRY`, eventos | Não | Telemetria a 15 Hz |
| `POST /api/control/resume` | Libera nova época quando possível | Não | Ativo |
| `POST /api/motion` | `{motion_epoch, linear, angular, duration?}` | Não | WASD/joystick gateway |
| `POST /api/explore/stop` | Para, trava e cancela | Não | Parada ativa |
| `GET /api/navigation`, `.../map.png` | Estado da ação e grade | Não | Mapa ativo |
| `POST /api/navigation/goal` | `{x,y,yaw}` no frame map local | Não | Clique no mapa |
| `POST /api/chat` | `{message}` → `{reply}` | Não; exige IA habilitada | Pesquisa preservada |
| `POST /api/explore/start` | Inicia supervisor | Não; exige IA habilitada | Pesquisa preservada |
| `POST /api/mapping/observe` | `{model}` → aceite/status | Não; serviço bloqueia com IA=0 | Pesquisa; inconsistência de erro abaixo |
| `POST /api/mapping/objects/{id}/review` | Decisão e rótulo opcional | Não | Revisão humana por API |
| `POST /api/navigation/proposals/{id}/approve` | Aprova proposta semântica | Não | Pesquisa por API |
| `POST /api/simulation/reset` | Reset assíncrono, HTTP 202 | Não | API preservada; afeta a simulação |
| Exportações `navigation/export.zip`, `mapping/export.ply`, `mapping/graph.json` | Artefatos diferentes de mapa | Não | Pesquisa/exportação |

As proteções de sessão estão nos routers de `people.py` e `robots.py`. Não há middleware global ou dependência de sessão equivalente na aplicação principal. Logo, o login atual protege o cadastro e parte da leitura; **não protege todos os comandos ROS e endpoints de pesquisa**. A época de movimento combate comandos antigos, mas não identifica o solicitante. A checagem de origem do `postMessage` também não substitui autorização HTTP ou WebSocket.

## 11. Exemplos ponta a ponta

### Exemplo A — entrar e visualizar a NARA sem IA

1. O navegador carrega o build React servido por `index_html`.
2. `App` consulta a sessão; sem cookie válido, mostra `Intro`.
3. O login manual emite cookie; o React marca o papel e passa à seleção.
4. O iframe solicita `ready`; React lê perfis e envia `init`.
5. O modelo `builtin:nara` é reconstruído a partir dos visuais do URDF. O operador escolhe seu ID.
6. `ROStore` configura o perfil; `App` navega para `/operacao` e abre o transporte gateway.
7. `/api/state` confirma o codinome; o WebSocket abre e passa a entregar telemetria. As duas imagens MJPEG e o mapa usam caminhos próprios.

Resultado esperado pelo código: painel operacional conectado e canais reais quando suas fontes estão disponíveis. Não depende de um LLM responder. Câmera, mapa e bateria podem ter disponibilidades diferentes.

### Exemplo B — WASD, perda de foco e retomada

1. “Controle WASD” solicita liberação; a ponte e os sensores precisam responder.
2. A próxima telemetria entrega a nova época. Tecla `W` gera 0,25 m/s no frontend, sob os limites do controlador.
3. `/api/motion` verifica época e conflitos. Nó, Collision Monitor e ponte podem vetar o movimento mesmo que HTTP esteja conectado.
4. Ao mudar de aba durante movimento, o componente limpa teclas e chama parada.
5. A parada revoga autorização e incrementa a época. Um pacote que estava em trânsito é rejeitado.
6. A retomada exige nova liberação explícita, dados recentes e comando novo.

Resultado esperado pelo código: comandos antigos não reativam uma missão parada. Esta revisão não mediu latência física de frenagem.

### Exemplo C — cadastrar outro robô com ROSBridge

1. Administrador abre “+”, informa namespace, frame, URLs, tópicos e modelo.
2. A descoberta consulta ROSBridge; sugestões por tipo/namespace continuam sujeitas à revisão do operador.
3. Importação URDF/GLTF/DAE pode ser convertida para GLB no navegador; upload grava um recurso por hash.
4. O backend valida papel e `RobotProfile`, persiste e devolve o perfil.
5. Escolher o perfil fecha a conexão antiga e abre seu ROSBridge. O vídeo vem de `web_video_server` no endereço informado.
6. WASD publica `Twist`; clicar no mapa publica `PoseStamped`. A plataforma remota precisa consumir esses tópicos e oferecer sua própria segurança.

Resultado esperado pelo código: HMI configurável. Isso não demonstra integração de um segundo robô físico nem cancelamento de ação Nav2 remota ao publicar velocidade zero.

### Exemplo D — “ande 4 metros”, somente em retomada de pesquisa

1. Com IA habilitada e controle liberado, `/api/chat` adquire `command_lock` e chama `process_command` em thread.
2. `parse_intent` pede `RobotAction` estruturado. O parser determinístico lê 4 m do texto.
3. `safety_guard` verifica a autorização/época e conflito com exploração/Nav2.
4. `motion_executor` escolhe velocidade fixa, sem aceitar velocidade generativa.
5. `execute_motion` acompanha odometria e sensores, terminando por distância ou interrupção.
6. `generate_response` usa o resultado medido; falha não deve ser descrita como sucesso.

Com a configuração padrão atual, a sequência para antes do passo 1: `/api/chat` responde 409. Não há chat montado no dashboard operacional.

### Exemplo E — pergunta visual e objeto no mapa

“O que você vê?” pode usar `vision_describer`, que envia a imagem frontal recente para o VLM e retorna uma descrição. Esse caminho não cria automaticamente objetos 3D. Já `observe_map` chama `MappingService.observe`, registra imagem/pose de captura e executa o grafo de percepção em worker, com detector, VLM, grounding RGB-D e persistência. A descrição visual não equivale a uma posição métrica; a posição precisa de profundidade, calibração e TF. Uma consulta posterior só seleciona IDs sustentados pela memória.

## 12. Inicialização e dados persistidos

`start_research_stack.sh` verifica `AULO-LLM`, executa `colcon build`, prepara o volume de mapas e inicia/reutiliza contêineres `nara_research_sim` e `nara_navigation_stack`; depois chama `run_unified.sh`. Não é um comando de simples leitura: pode compilar e iniciar serviços. Ele **não foi executado nesta revisão**.

`sim_all.launch.py` abre o mundo e agenda spawn da NARA. `noblenara.launch.py` configura URDF, bridge Gazebo/ROS, sensores e `nara_session_odometry`. `research_navigation.launch.py` escolhe RTAB-Map RGB-D por padrão, com alternativa LiDAR; também monta planner, controller, behavior server, BT navigator, costmaps e Collision Monitor. O modo RGB-D atribui a RTAB-Map a autoridade `map→odom`; a odometria de rodas fornece outra informação, não uma segunda autoridade SLAM.

`run_unified.sh` exige build frontend e imagem `nara-hmi:jazzy`, e exige o contêiner de simulação já rodando. Reinicia gateway/ponte quando necessário e inicia `core/safety_bridge.py` e `backend/app.py` em processos separados. Não faz reset do mundo. Os avisos de Ollama/pesos ausentes não constituem falha automática da HMI manual. O script informa `/codigo`, mas o roteamento React atual não monta essa página; essa mensagem precisa acompanhar a navegação efetiva.

| Dado | Local padrão | Observação |
|---|---|---|
| Sessão/registro HMI | `data/hmi/` | Chave e perfis; configurável por `NARA_HMI_DATA` |
| Modelos enviados | `data/hmi/models/` | Arquivo por hash |
| Mapas/observações | `nara-sim/evidence/maps/` no volume de execução | `MapStore` separa sessões e identidade do mundo |
| Banco RTAB-Map | `rtabmap-<hash-do-mundo>.db` no diretório de mapas | Persistência SLAM depende do mundo e relocalização |
| Estado visual | `localStorage` e stores em memória | Não substitui cookie de sessão |
| Chat/histórico de estados | `SHARED_STATE` no processo | Não é memória conversacional persistente nem checkpointer LangGraph |

O reset de pesquisa é uma operação distinta: para/cancela, arquiva, pausa RTAB-Map, reposiciona Gazebo, redefine odometria, reseta SLAM/costmaps e aguarda sensores; termina com parada travada (`nara_simulation.py`, linhas 94–166). O serviço assume RTAB-Map nesses passos, embora exista launch alternativo LiDAR. Compatibilidade de reset com toda configuração alternativa não foi comprovada.

## 13. Achados de integração que precisam acompanhar um commit

| Prioridade | Achado | Evidência e implicação |
|---|---|---|
| Alta | A sessão não cobre a API de atuação nem o WebSocket principal | Rotas de movimento/liberação/meta/reset e `/ws` não usam `session`; login não deve ser descrito como autorização completa do gateway |
| Alta | Grande parte da aplicação unificada ainda não está no commit | No início desta revisão, `backend/app.py`, `backend/auth.py`, `backend/robots.py`, `backend/agent/`, `core/`, `nara-sim/`, seleção HTML e `run_unified.sh` apareciam não rastreados; um commit só dos arquivos modificados já rastreados omite dependências essenciais |
| Média | Bloqueio de percepção retorna chave incompatível com a rota | `MappingService.observe`, linhas 440–441, retorna `detail` com IA=0; `/api/mapping/observe`, linhas 242–244, acessa `result['reason']`. Esse caminho tende a `KeyError`/500 em vez do 409 pretendido |
| Média | Bateria não chega no transporte gateway | `BatteryView` assina corretamente, mas o gateway não emite `BatteryState` e `ROS2Service.receive` só adapta pose |
| Média | Mensagens de rotas de documentação não correspondem a página montada | `/codigo` e `/langgraph` entregam o index; `App` atual não escolhe esses componentes. `run_unified.sh` anuncia `/codigo` |
| Média | Fluxo visual de edição não chama a API de atualização | `saveRobot` suporta PUT, mas `RobotSelection` chama a variante de criação; texto “Editar cadastro” é inconsistente |
| Média | Dependências cognitivas continuam obrigatórias com IA desligada | Imports/construção LangGraph, ChatOllama e serviços ocorrem antes do gate; desativar inferência não permite usar imagem Python mínima sem essas libs |
| Média | Recuperação usa variável de URL diferente do restante | `nara_recovery.py:137` usa `OLLAMA_URL`; graph/mapping usam `OLLAMA_BASE_URL`. Configuração remota pode alcançar serviços diferentes |
| Média | Reset implementado para RTAB-Map, apesar de alternativa LiDAR no launch | Chamadas de pause/reset/resume usam serviços RTAB-Map em `nara_simulation.py`; esse contrato deve ser explícito |
| A verificar em execução | Nova época após “Liberar” chega por telemetria assíncrona | O retorno de resume não inclui época; comandos enviados antes da próxima telemetria podem receber 409. Não houve teste de latência nesta revisão |

O `git status` foi consultado sem alteração de branch, índice ou referências. O HEAD observado no início era `dc937f2` (`Merge pull request #14...`), enquanto a árvore contém um trabalho substancial posterior. O estado completo, a seleção de arquivos e o eventual commit local da entrega devem ser conferidos no inventário principal da revisão. Esta auditoria de código escreveu somente este documento.

### Verificação realizada e limite de evidência

Foi executado apenas o teste puro de unidades de distância, sem ROS ou serviços:

```text
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s nara-sim/tests -p test_motion_units.py -v
Resultado: 2 testes aprovados; 14 subcasos de entradas aceitas/rejeitadas.
```

O parser preservou números, decimais, centímetros e uma grafia imperfeita de “metros”; rejeitou unidade desconhecida, múltiplas medidas, distância negativa, zero e acima do limite. Esse resultado verifica o parser, não odometria, movimento real ou integração LLM.

Há testes unitários/contratuais e scripts de verificação no repositório: `nara-sim/tests/test_unified_gateway.py` cobre watchdog/épocas e eventos de grafo com objetos simulados; `tools/test_robot_registry.py` usa diretório temporário e cliente FastAPI; `test_perception_resilience.py` contém cenários de falha visual/detector. Relatórios em `docs/interface/` e `docs/unified/` registram testes anteriores. **A existência desses arquivos não é, por si só, um novo resultado de execução em 16/10/2026.**

Na verificação consolidada desta entrega, o responsável pela revisão executou com sucesso o build frontend, **4 testes de API** e **104 testes unittest**, em Docker isolado com `--network none` e repositório somente leitura, sem iniciar servidor ou Gazebo. O relatório principal registra os comandos e o escopo. Essa evidência cobre compilação e os cenários automatizados executados; não demonstra a simulação ao vivo ou a cadeira física. Não houve percurso físico, missão autônoma nem retomada da simulação nesta revisão.

Também foi declarada a dependência de desenvolvimento Playwright e criado `tools/playwright.cjs`, retirando a dependência dos scripts CommonJS de um diretório externo de outro projeto. Arquivos de ambiente de agentes, evidências volumosas, pesos, builds e dados locais foram tratados na preparação do commit; isso não resolve as pendências de integração ROS/IA descritas acima. A divergência `detail`/`reason` da percepção permanece registrada para correção acompanhada de teste específico na retomada da IA.

## 14. O que está implementado e o que a IC ainda precisa demonstrar

| Camada | Implementação encontrada | Afirmação que ainda exige evidência |
|---|---|---|
| HMI | Login, seleção HTML, cadastro, perfis, câmeras, mapa e WASD conectados | Operação de segunda plataforma física, estabilidade prolongada e usabilidade com público alvo |
| Controle | Épocas, stop/resume, watchdogs, geometria, Nav2 e ponte independente | Desempenho de frenagem e segurança física sob falhas reais |
| LangGraph | Três grafos compilados e pontos reais de chamada/telemetria | Ganho sobre uma máquina de estados simples; rastreio de execuções completas em avaliação |
| LLM | Parse de habilidade, consulta por ID, resposta e ordenação opcional de candidatos | Acurácia de intenção, ambiguidade, rejeição correta e custo/latência em português |
| VLM | Descrição frontal e extração estruturada condicionadas à habilitação | Qualidade das descrições e hipóteses em dados do laboratório real |
| Detector/RGB-D | Detector COCO, projeção calibrada, voxels e evidência multivista | Precisão/recall por classe, erro métrico e comportamento em oclusões |
| Memória | Captura com pose/tempo, visitas, regiões, persistência e âncoras SLAM | Consistência entre visitas, relocalização e taxa de associação incorreta |
| Exploração | Fronteiras/vistas, monitoramento, recuperação e cancelamento | Cobertura, colisões, repetição, taxa de sucesso e comparação com baseline geométrica |
| Acessibilidade | Política de referência para arestas já medidas e verificadas | Aquisição/validação das medidas e integração dessa política com o produto |
| Voz | Serviço/browser e componente de chat preservados | Fluxo atual montado, avaliação STT/TTS, confirmação e tratamento de comandos ambíguos |

O ponto de extensão mais coerente com o código presente é manter o controle determinístico responsável por autorização, geometria e motores; usar LLM/VLM para intenções, descrição e seleção entre entidades sustentadas por evidência. A avaliação da IC precisa distinguir uma hipótese visual, um objeto localizado, um lugar associado, uma meta aceita e um destino alcançado. Hoje essas distinções já aparecem em partes dos contratos; terminar a integração e medir cada transição é o trabalho necessário para transformar os módulos preservados em uma contribuição demonstrada.
