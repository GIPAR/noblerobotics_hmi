"""Gera o relatório v3 a partir das fontes e evidências locais; não move a NARA."""
from pathlib import Path
import html
import json
import re
import markdown

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'
EVIDENCE = DOCS / 'evidence/rgbd-v3'
SCRIPTS = ROOT / 'nara-sim/src/smartwheelchair/scripts'

def evidence(name):
    return json.loads((EVIDENCE / name).read_text())

def figure(path, caption, cls=''):
    return f'<figure class="{cls}"><img src="{path}" alt="{html.escape(caption)}"><figcaption>{caption}</figcaption></figure>'

def architecture():
    """C4 em SVG nativo: componentes dentro das quatro fronteiras de execução."""
    rows = [
        ('1 · Navegador / IHC local', [
            ['Chat / comando / parada', 'Intenção, confirmação, intervenção'],
            ['Three.js / mapa / rota', 'Nuvem observada; referência opcional'],
            ['Evidência e revisão VLM', 'Foto, caixas, rótulos e decisão JSON']],
         'HTTP JSON · /ws: eventos JSON · MJPEG · PLY / PNG / NPZ'),
        ('2 · Processo nara_agent_app / Python', [
            ['FastAPI / sessões / telemetria', 'API explícita; parada sem inferência'],
            ['LangGraph / LLM local', 'Habilidades; consultas; seleção de ID'],
            ['MappingService / workers', 'RGB-D + TF; VLM; nuvem RTAB-Map']],
         'Ollama localhost:11434 · JSON Schema + images · ActionClient rclpy'),
        ('3 · ROS 2 Jazzy / processo de navegação', [
            ['RTAB-Map / SLAM RGB-D', 'Rodas + imagem + depth + scan'],
            ['Nav2 / Navfn / DWB', 'Costmaps, rota, feedback, cancelamento'],
            ['Collision Monitor + gateway', 'raw → safe → trava → cmd_vel']],
         'map / plan / cloud_map · map→odom · NavigateToPose · GetState'),
        ('4 · Gazebo Harmonic / ros_gz_bridge', [
            ['Mundo 36 × 28 m / seis áreas', 'Piso texturizado, móveis, desafios'],
            ['NARA / DiffDrive / física', 'Twist → juntas; odom e TF'],
            ['RGB-D / LiDAR / LiDAR rear', 'Image / CameraInfo / LaserScan']],
         '/clock · odom→robot_footprint→sensores · sensores sobem por ROS DDS'),
    ]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="704" viewBox="0 0 900 704">',
           '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3z" fill="#176877"/></marker></defs><rect width="900" height="704" fill="white"/>']
    for i,(title,boxes,flow) in enumerate(rows):
        y=8+i*175
        parts.append(f'<rect x="8" y="{y}" width="884" height="146" rx="8" fill="#eef5f7" stroke="#95adb6"/><text x="24" y="{y+25}" font-family="Arial" font-size="17" font-weight="bold" fill="#163a48">{html.escape(title)}</text>')
        for j,lines in enumerate(boxes):
            x=24+j*288
            parts.append(f'<rect x="{x}" y="{y+39}" width="272" height="69" rx="5" fill="white" stroke="#218594"/>')
            for n,line in enumerate(lines):
                parts.append(f'<text x="{x+10}" y="{y+66+n*23}" font-family="Arial" font-size="{14 if n==0 else 12}" fill="#243c47">{html.escape(line)}</text>')
        parts.append(f'<text x="24" y="{y+130}" font-family="Arial" font-size="13" fill="#526971">{html.escape(flow)}</text>')
        if i<3:parts.append(f'<path d="M450,{y+147} L450,{y+169}" stroke="#176877" stroke-width="2" marker-end="url(#arrow)"/>')
    parts.append('</svg>')
    (DOCS/'figures/architecture-rgbd-v3.svg').write_text(''.join(parts))

def active_graph():
    blocks=[('Intenção → parse_intent', 'LLM + JSON validado / duração limitada'),
            ('Roteamento por action_type', 'Movimento / visão / mapa / proposta / chat'),
            ('Habilidade selecionada', 'safety_guard → motion_executor | vision_describer'),
            ('Habilidade de mapa', 'query_map | observe_map | navigate_to_landmark'),
            ('generate_response → END', 'Proposta aguarda aprovação HTTP; sem interrupt persistente')]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="436" viewBox="0 0 900 436"><rect width="900" height="436" fill="white"/>']
    for i,(title,detail) in enumerate(blocks):
        y=8+84*i
        parts.append(f'<rect x="70" y="{y}" width="760" height="64" rx="6" fill="#eef5f7" stroke="#218594"/><text x="90" y="{y+25}" font-family="Arial" font-size="17" font-weight="bold" fill="#163a48">{html.escape(title)}</text><text x="90" y="{y+49}" font-family="Arial" font-size="14" fill="#435866">{html.escape(detail)}</text>')
        if i<4:parts.append(f'<path d="M450,{y+65} v14 m-5,-5 l5,5 l5,-5" fill="none" stroke="#176877" stroke-width="2"/>')
    parts.append('</svg>');(DOCS/'figures/state-rgbd-v3.svg').write_text(''.join(parts))

def code_excerpt(filename, start, end):
    source=(SCRIPTS/filename).read_text()
    return source[source.index(start):source.index(end,source.index(start))].rstrip()

def build():
    architecture();active_graph()
    nav=evidence('integration.json');browser=evidence('browser.json')
    mapping=evidence('mapping-state-final.json');robot=evidence('robot-state-final.json')
    rear=evidence('rear-obstacle.json');front=evidence('front-obstacle.json')
    state=code_excerpt('nara_spatial_core.py','class Pose2D','@dataclass(frozen=True)')
    stop=code_excerpt('nara_agent_node.py','    def stop_robot','    def resume_robot')
    guard=code_excerpt('nara_agent_node.py','    def guarded_command','    def scan_callback')
    body='''
# Supervisão semântica e navegação da NARA com RGB-D, VLM e LangGraph

**Relatório técnico de desenvolvimento e proposta experimental para PIBIC**  
Versão 3 · 26 de setembro de 2026 · Repositório `noblenara` · Branch `AULO-LLM`

## Resumo

Este relatório documenta a evolução de uma interface local de supervisão da cadeira
NARA simulada em Gazebo Harmonic e ROS 2 Jazzy. Foram separados o controle reativo,
a navegação métrica e a interpretação semântica; corrigido o caminho que descrevia
a câmera sem enviar uma imagem; acrescentados contratos estruturados de comando,
trava de parada, validação de volume percorrido e percepção traseira na simulação.
O novo modo RGB-D executa RTAB-Map com odometria e LiDAR complementar, disponibiliza
geometria 3D e integra propostas do VLM à revisão humana. Nav2 executa metas métricas;
o LLM seleciona habilidades e IDs conhecidos, sem produzir velocidades ou coordenadas
inventadas. Ensaios curtos de integração e testes automatizados verificaram chegada,
cancelamento, bloqueios e percepção real. O trabalho ainda não constitui um estudo
com usuários, um mapa completo do campus nem validação de segurança embarcada.
Apresenta-se um protocolo para medir a contribuição de IHC e separar benefícios de
semântica, interface, sensores e navegação.

**Palavras-chave:** IHC; agente incorporado; LangGraph; RGB-D SLAM; VLM; navegação semântica; ROS 2.

## 1. Problema de pesquisa e aderência ao projeto

O documento oficial consultado foi “Desenvolvimento de uma Interface
Humano-Computador para controle e acompanhamento de agentes autônomos utilizando
LLMs”, da pasta de documentos oficiais da pesquisa. Seus objetivos incluem controle
e acompanhamento de agentes, telemetria, suporte conversacional, segurança e avaliação
em simulação antes de testes reais. O recorte aqui adotado é avaliar como linguagem
natural, evidências visuais e supervisão humana ajudam a comandar e compreender uma
missão de navegação. Criar um novo algoritmo de SLAM não é uma condição para atender
esse recorte.

A pergunta científica proposta é: **a supervisão semântica com evidência visual reduz
o esforço de interação e melhora a compreensão da missão, mantendo o desempenho de
navegação e os critérios experimentais de segurança?** O LLM é útil quando resolve
referências como “a mesa perto do painel”, consulta o que foi observado, propõe um
destino verificável e explica recusas. Apenas acrescentar um chatbot sem vínculo com
o mapa não demonstra essa contribuição.

O robô é o agente incorporado; o supervisor é software com percepção de estado e
ações por ferramentas. LangGraph é um mecanismo de orquestração, e um modelo isolado
é uma função de inferência: nenhum deles se torna automaticamente um agente autônomo.
Também não é necessário chamar cada callback ou worker de “agente”. A separação em
papéis facilita implementação e avaliação sem multiplicar artificialmente agentes.

O repositório da HMI definitiva, `noblerobotics_hmi`, não foi modificado. A interface
local preserva seu visual escuro e ciano; a extensão de pesquisa usa APIs HTTP para
facilitar uma integração posterior, que ainda não foi realizada. O CAD e a cinemática
da NARA foram conservados, com adições explícitas de sensores e configuração.

## 2. Odometria, SLAM, Nav2 e VLM: responsabilidades

| Bloco | Informação que produz | Limitação relevante |
|---|---|---|
| Odometria diferencial | Deslocamento e orientação estimados pelas rodas | Acumula deriva; não mede onde estão os objetos |
| SLAM | Mapa e estimativa de localização, com restrições entre poses | Depende de observabilidade, calibração e associação corretas |
| Nav2 | Rota, controle local, progresso e resultado da missão | Não entende sozinho descrições abstratas do usuário |
| VLM | Descrições, rótulos e regiões propostas na imagem | Pode errar rótulos e caixas; não certifica distância ou acessibilidade |
| LLM + regras | Interpretação, consulta, seleção e explicação | Precisa de limites, estado e validação externos |

Para distância entre rodas b, o incremento diferencial é Δs = (ΔsD + ΔsE)/2 e
Δθ = (ΔsD − ΔsE)/b. Encoders reais são estimadores, sujeitos a escorregamento e erros
de parâmetros. O plugin DiffDrive da simulação publica a odometria, que não deve ser
confundida com a pose absoluta de referência do mundo.

SLAM significa *Simultaneous Localization and Mapping*: estimar mapa e localização
em conjunto. RTAB-Map mantém um grafo de poses e pode adicionar restrições ao reconhecer
revisitas; sua configuração aceita sensores visuais e de distância [1]. A integração
atual fornece RGB, profundidade, calibração, odometria de rodas e LiDAR. Não foi
demonstrada quantitativamente uma redução de deriva por fechamento de loop neste ensaio.

Nav2 recebe `NavigateToPose`, calcula uma rota e gera velocidades com feedback e
cancelamento. No protótipo, Navfn usa A* sem atravessar regiões desconhecidas; DWB
opera nominalmente a 20 Hz, com v máximo de 0,25 m/s e ω de 0,4 rad/s. O gateway final
opera nominalmente a 30 Hz. Chamadas de modelos são assíncronas, sob demanda, com
latências de segundos; a observação automática opcional tem intervalo mínimo de 15 s.
Essas taxas são configurações, não garantias medidas de tempo real rígido.

## 3. Arquitetura C4 no nível de componentes
'''
    body+=figure('figures/architecture-rgbd-v3.svg','Figura 1 — Componentes e quatro fronteiras de execução. Setas verticais resumem os canais bidirecionais; o caminho de parada não depende do LLM.')
    body+='''
O navegador envia intenções e intervenções por HTTP; recebe eventos JSON em `/ws`
a 15 Hz nominais e vídeo em MJPEG. FastAPI chama o grafo e expõe estado, propostas e
revisão. O executor ROS recebe sensores e actions; workers separados tratam geometria
e inferência. A inferência não é realizada dentro do callback de segurança. Nav2 e
RTAB-Map executam no processo da pilha de navegação. `ros_gz_bridge` traduz transporte
e tipos Gazebo/ROS; o plugin Gazebo DiffDrive aplica o comando às juntas.

Há um único responsável por `map→odom`: RTAB-Map no modo `rgbd`, SLAM Toolbox no
modo `lidar`. `odom→robot_footprint` vem da odometria; os frames dos sensores derivam
da descrição do robô. A árvore é:

```text
noblenara/alfa/map
  → noblenara/alfa/odom
    → noblenara/alfa/robot_footprint
      → base_link / sensores / camera_optical_link
```

Frames ROS não têm barra inicial. Transformações de imagens usam o carimbo da
captura; o frame óptico segue a convenção de eixo z à frente, x à direita e y para
baixo. RGB, profundidade e CameraInfo são sincronizados com tolerância de 80 ms.
A ponte atual exige recepção RELIABLE para as imagens grandes; uma câmera física
BEST_EFFORT requer configurar e verificar QoS. A nuvem RTAB-Map é recebida como
TRANSIENT_LOCAL, com uma tentativa posterior de TF quando o mapa chega antes das
transformações, permitindo reiniciar o gateway sem mover o robô.

### 3.1 Tópicos, actions e serviços implementados

O prefixo de todos os canais da tabela seguinte é **`/noblenara/alfa`**.

| Sufixo | Tipo ROS | Produtor → consumidor / função |
|---|---|---|
| `/scan` | `sensor_msgs/msg/LaserScan` | Gazebo/bridge → guard, filtro e percepção; LiDAR frontal de 720 feixes |
| `/scan_rear` | `sensor_msgs/msg/LaserScan` | LiDAR auxiliar simulado → guard de ré e giro; 181 feixes |
| `/scan_filtered` | `LaserScan` | Filtro de auto-oclusão → RTAB-Map, costmaps e Collision Monitor |
| `/odom` | `nav_msgs/msg/Odometry` | DiffDrive/bridge → localização, Nav2 e backend |
| `/camera_link/image` | `sensor_msgs/msg/Image` | RGB simulado → SLAM, JPEG do chat e mapeamento |
| `/camera_link/depth_image` | `Image` | Profundidade → SLAM, nuvem e localização de propostas |
| `/camera_link/camera_info` | `sensor_msgs/msg/CameraInfo` | Calibração → projeção métrica e SLAM |
| `/camera_link/points` | `sensor_msgs/msg/PointCloud2` | Ponte da nuvem do sensor; não é o mapa global |
| `/cloud_map` | `PointCloud2` | RTAB-Map → visualização e exportação de nuvem otimizada |
| `/map` | `nav_msgs/msg/OccupancyGrid` | SLAM → Nav2 e validação; resolução de 0,05 m |
| `/plan` | `nav_msgs/msg/Path` | Planejador Nav2 → rota na interface |
| `/cmd_vel/raw` | `geometry_msgs/msg/Twist` | Nav2 → Collision Monitor |
| `/cmd_vel/safe` | `Twist` | Collision Monitor → gateway |
| `/cmd_vel` | `Twist` | Gateway único previsto → bridge / DiffDrive |
| `/navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | ActionClient → BT Navigator; goal, feedback, resultado, cancelamento |
| `/bt_navigator/get_state` | `lifecycle_msgs/srv/GetState` | Backend verifica ativação real, com timeout |

Além destes, `/tf` e `/tf_static` usam `tf2_msgs/msg/TFMessage`, e `/clock` usa
`rosgraph_msgs/msg/Clock`. Uma action não é um simples tópico de PoseStamped: o
goal contém a pose e o protocolo possui confirmação, feedback, resultado e cancelamento.
Não execute outro publicador de velocidade no tópico final, pois isso contorna a arbitragem.

### 3.2 Contratos web

| Rota | Contrato e comportamento |
|---|---|
| `POST /api/chat` | `{"message":"o que você está vendo?"}`; resposta e rastro da habilidade |
| `GET /api/state` | Pose, decisão JSON, evidência visual, parada, motivo e idade dos scans |
| `POST /api/motion` | `{"linear":0.1,"angular":0}`; guard aplicado, HTTP 409 quando recusado |
| `POST /api/explore/stop` | Trava imediata de software e cancelamento, sem inferência |
| `POST /api/control/resume` | Libera nova autorização se sensores/estado permitirem |
| `POST /api/mapping/observe` | `{"model":"qwen3.5:2b"}`; agenda uma inferência de imagem recente |
| `GET /api/mapping` | Nuvem, fonte geométrica, propostas, estado e captura com caixas |
| `POST /api/mapping/objects/{id}/review` | Corrige rótulo e confirma/rejeita; não comprova acessibilidade |
| `POST /api/navigation/goal` | `{"x":1.3,"y":0,"yaw":0}` em map; valida área da cadeira |
| `POST /api/navigation/proposals/{id}/approve` | Confirma proposta com ID, época e prazo; revalida o despacho |
| `/api/mapping/export.ply` e `/graph.json` | Nuvem amostrada e registros semânticos |
| `/api/mapping/keyframe.npz` | RGB, depth em metros, intrínsecas, TF e carimbo |
| `/api/navigation/export.zip` | Grade `map.pgm`, `map.yaml` e metadados; não inclui o pose graph |

## 4. Grafo de execução e grafo espacial

É necessário distinguir **o StateGraph**, que organiza a sequência de funções, do
**grafo espacial**, que representa lugares, objetos e relações. Na aplicação ativa,
o `AgentState` contém a solicitação, plano, avaliação de segurança, resultado e época;
o serviço de mapeamento mantém a geometria e observações. Ainda não existe uma única
memória persistente com todas as arestas de acessibilidade pedidas na arquitetura ideal.
'''
    body+=figure('figures/state-rgbd-v3.svg','Figura 2 — Fluxo ativo simplificado. A exploração e a exportação são outras habilidades disponíveis; a aprovação da missão é um endpoint independente.')
    body+='''
O fluxo ativo começa em `parse_intent`. Conforme a habilidade, segue para
`vision_describer`, `query_map`, `observe_map`, `navigate_to_landmark`,
`autonomous_explorer`, `map_3d_exporter` ou `safety_guard→motion_executor`.
Todos convergem para `generate_response→END`. Movimento recusado não é executado
pelo executor. Parada também pode entrar diretamente pela API ou por frases explícitas,
sem aguardar esse grafo. A exploração existente é heurística local e não implementa
frontier planning Nav2 ou VLFM completo.

### 4.1 Modelo formal de referência

Defina Gₛ = (V, E, A, version), com atributos métricos e semânticos. Um objeto
observado tem pose, evidência e origem; a pose de aproximação é diferente do centro
do objeto. Uma aresta só pode representar navegabilidade acessível quando há medição
de largura, inclinação, desníveis e bloqueios. A ausência de um valor não equivale a
zero nem a “seguro”. Para evolução, valores devem poder ser desconhecidos e incluir
intervalos de incerteza, carimbo e identidade da evidência.

O contrato de referência existente em `nara_spatial_core.py` é reproduzido abaixo.
É um modelo tipado e um planejador testado com fixtures; **não descreve todas as
estruturas da aplicação ativa e não comprova que as arestas foram medidas no campus**.
`TypedDict` apoia tipagem estática; Pydantic e verificações determinísticas fazem a
validação de entradas em execução. Não armazene base64 de imagens em checkpoints.

```python
__STATE_CODE__
```

O planejador de referência executa Dijkstra sobre arestas verificadas, sem degraus,
não bloqueadas, com largura e inclinação compatíveis com a política. Após filtrar
candidatos, usa o custo de percurso e correspondência de rótulos. O LLM só deve
selecionar IDs ou atributos do catálogo. Os limiares experimentais de 0,90 m e 5°
do exemplo não são apresentados como norma de acessibilidade ou autorização clínica.

Na arquitetura futura, um grafo supervisor pode ter `IntentParser → SnapshotGraph →
SafetyPolicyGuard → TopologicalGoalPlanner → HumanInTheLoopGate → DispatchNav2 →
ExecutionMonitor`. Uma falha leva a `Replan` com orçamento de tentativas e nova
validação; uma observação passa por `VisualPerceptionExtractor → SpatialGraphUpdater`.
Cada aprovação deve vincular a versão do mapa e da proposta. O LangGraph fornece
`interrupt()` com checkpointer para pausas persistentes [7]; encerrar em `END` não
equivale a essa pausa. A versão atual usa confirmação HTTP, memória da sessão e
expiração, sem persistência de missão entre reinícios.

## 5. LLM → JSON → habilidade → atuação

Uma instrução como “ande para trás durante três segundos” produz:

```json
{
  "action_type": "backward",
  "duration": 3.0,
  "explore_steps": 6,
  "explanation": "NARA irá andar para trás durante 3 segundos."
}
```

O contrato Pydantic rejeita chaves extras e habilidades desconhecidas; duração é
finita entre 0 e 8 s, exploração entre 1 e 20 passos. Falhas de parsing não autorizam
ação. `linear_speed` e `angular_speed` foram retirados do contrato do LLM. O código
determina forward = 0,25 m/s, backward = −0,15 m/s e giros = ±0,35 rad/s; o trace
mostra esses parâmetros reais em `controller_parameters`. Esses limites são da
habilidade discreta; a exploração legada tem parâmetros próprios, também submetidos
ao gateway. Nenhuma habilidade pode desativar a trava ou validar uma distância por texto.

Para “leve-me até a mesa”, o fluxo ativo consulta somente marcos `human_confirmed`,
pede ao LLM um ID existente e calcula por código até 32 poses a 1,8 m do marco.
Cada candidata deve acomodar o footprint em células conhecidas e livres. A mais próxima
ao robô vira proposta com UUID, época e validade de 120 s. Confirmar na interface
revalida parada, objeto e navegação e envia a action. A pose candidata não prova que
há uma rota acessível; Nav2 ainda precisa planejar o caminho. Solicitações explícitas
de acessibilidade são recusadas enquanto faltarem medidas de arestas.

Esse uso diferencia mediação semântica de controle motor. Futuras missões podem
pedir explicações por evidência, comparar destinos de descanso e identificar onde
faltam observações. Respostas sobre objetos ausentes devem expressar “não observado”,
evitando transformar falta de dado em inexistência do objeto.

## 6. Segurança independente da inferência

O caminho Nav2 é `cmd_vel/raw → Collision Monitor → cmd_vel/safe → gateway → cmd_vel`.
O Collision Monitor agrega uma camada de abordagem/tempo até colisão [2]. O gateway
arbitra Nav2 e controle manual, verifica freshness, trava e interseção geométrica.
Publicar zero uma única vez enquanto outro nó continua publicando velocidade seria
insuficiente. O controle manual não é aceito durante uma missão Nav2.

O footprint assimétrico da NARA no eixo de tração é x ∈ [−0,21; 0,97] e
y ∈ [−0,33; 0,42] m. Um filtro amostra 25 poses do corpo ao longo de 1,2 s, com
margem de 0,12 m, incluindo translação, ré e rotação. A forma não é apenas um ponto
frontal: girar também desloca a extremidade dianteira. Esses parâmetros devem ser
reavaliados com frenagem medida; a amostragem finita não é prova formal de colisão zero.

O LiDAR frontal tem oclusões da própria cadeira. Foi acrescentado um LiDAR traseiro
auxiliar **apenas na simulação**, em `/scan_rear`, com 181 feixes, abertura de 180°,
30 Hz e alcance de 6 m. Não é ultrassom e não pressupõe esse hardware na NARA física.
Ré e giro exigem ambos os scans/TF recentes; avançar exige o frontal recente.
O watchdog de scan é 0,5 s e o deadman manual é 0,3 s. Comando Nav2 antigo também
é descartado. Dados inválidos e indisponibilidade de TF não conferem autorização.

Trechos da implementação ativa:

```python
__GUARD_CODE__

__STOP_CODE__
```

A parada incrementa `motion_epoch`, invalida inferências/propostas antigas, publica
zero e solicita cancelamento assíncrono. Aceitação tardia de uma action recebe novo
cancelamento; há timeout de envio de 5 s e de consulta lifecycle de 2 s. A inferência
tem timeout de conexão/leitura e não mantém o lock ROS durante a chamada. Isso reduz
dependência do modelo, mas Python, o executor, DDS e o sistema operacional não oferecem
garantia de ausência de bloqueio ou prazo máximo certificado.

Pontos de auto-oclusão são removidos dentro do footprint. Sensores em um plano não
observam todos os objetos baixos, suspensos ou degraus descendentes, e esse filtro
pode ocultar interseções instantâneas dentro do corpo. Não foram medidos tempo de
frenagem física, desaceleração real nem segurança com ocupante. O protocolo de parada
é um mecanismo experimental de software; no hardware requer cadeia independente
de watchdog/atuação, cobertura sensorial e parada física.

## 7. RGB-D + VLM: reconstrução e ancoragem

A geometria vem de profundidade, intrínsecas e transformações. Para pixel (u,v),
profundidade z e intrínsecas fx, fy, cx, cy:

```text
p_camera = [ (u−cx)z/fx, (v−cy)z/fy, z, 1 ]ᵀ
p_fixed  = T_fixed←camera(stamp) · p_camera
```

O VLM propõe rótulos e bbox; profundidade robusta na região localiza o candidato.
O adaptador rejeita bbox fora da imagem, regiões sem amostras suficientes e dispersão
de profundidade acima do limite. O Qwen utiliza caixas inteiras 0–1000, normalizadas
por código para 0–1. Converter unidades não corrige uma caixa semanticamente errada.

RTAB-Map é instalado no Docker e executado em `research_navigation.launch.py`.
`Grid/Sensor=2` combina profundidade e scan para a grade; o LiDAR cobre pontos cegos
próximos da câmera e continua nos costmaps e na segurança. A nuvem `/cloud_map` tem
geometria resultante das poses do RTAB-Map; a interface a prefere ao fallback RGB-D
acumulado em odom. Exportação PLY é amostrada para limitar volume. O fallback usa voxel
de 7 cm, stride 4 e limite de 100 mil voxels. **A entrega é uma nuvem de pontos,
não uma malha 3D fechada e texturizada de todo o ambiente.**

A câmera frontal usada pelo chat agora é enviada ao Ollama no campo `images` de
`/api/chat`; antes esse caminho recebia apenas texto com distâncias LiDAR. O sistema
salva modelo, número da captura, latência e JPEG analisado e informa falha/ausência
de imagem recente. A inferência de objetos usa worker próprio; a geometria tem outro
worker. O checkbox “Observar enquanto navega” limita chamadas a novas poses/intervalos;
não realiza inferência sobre cada frame nem transforma VLM em detector reflexivo.

Uma captura de sala de aula identificou mesas e cadeiras azuis no texto. Nas propostas
de bbox, “porta”, “piso” e “mesa” foram retornados; só uma passou pelo filtro geométrico.
A porta ocupa uma região ampla da imagem e exige revisão. O filtro rejeitar duas
propostas não estabelece precisão semântica; uma aceita também pode estar incorreta.
'''
    body+=figure('evidence/rgbd-v3/visual-proposals.png','Figura 3 — Captura real do Gazebo com regiões propostas pelo VLM. A porta ampla e as caixas imprecisas ilustram a necessidade de revisão; não são anotações de referência.')
    body+='''
Marcos semânticos ainda são ancorados em odom. Uma otimização posterior das poses
geométricas não os corrige automaticamente. Para evoluir: vincular cada observação
a keyframe e pose, associar instâncias multivista, reaplicar poses otimizadas, versionar
o grafo e medir relações. ConceptGraphs apresenta uma direção para objetos e relações
3D [5]; VLFM orienta exploração por pistas semânticas com RGB-D [6]. Nenhum dos dois
foi implementado integralmente neste protótipo.

“Mapear antes” é uma alternativa viável: coletar RGB-D e poses, reconstruir, revisar
marcos, medir passagens e congelar a versão para missões. Obstáculos novos continuam
exigindo percepção online. O banco RTAB-Map guarda geometria/keyframes; a lista do
chat fica na memória da sessão e não é uma base persistente de conhecimento. A etapa
de relocalização em mapa congelado e a correção global dos marcos permanecem futuras.

## 8. Ambiente de pesquisa e interface

O cenário possui 36 × 28 m (1008 m²), seis áreas e 85 modelos estáticos. Há sala de
aula, galeria, laboratório, descanso, área de rampas e depósito. Mesas, cadeiras e
bancos possuem peças de visual e colisão; foram adicionados molduras de portas,
monitores, um satélite e painéis com texturas próprias. Rampas, degraus, porta estreita
e objeto pequeno são desafios para avaliação, não caminhos já validados.

O piso foi texturizado e elevado 1 cm para evitar coincidência com a grade do editor;
as demais geometrias foram ajustadas na mesma altura. `<scene><grid>false>` desativa
a grade do mundo Gazebo. Os materiais usam caminhos válidos no workspace do Docker;
execução nativa em outra pasta exige ajustar os URIs. A referência completa do campus
na interface fica desativada por padrão e é rotulada como verdade de referência:
não pode alimentar o VLM ou a seleção de destinos no experimento de exploração.
'''
    body+=figure('evidence/rgbd-v3/chairs-closeup.png','Figura 4 — Móveis compostos na referência do cenário. Esta figura é geometria de projeto; não representa reconstrução inferida pelo VLM.')
    body+=figure('evidence/rgbd-v3/interface-desktop.png','Figura 5 — Interface local v3: fonte geométrica, missão Nav2, câmera, parada e chat. O mapa observado é parcial.', 'wide')
    body+='''
A extensão acrescenta seleção do modelo visual, nuvem, grade e rota, formulários de
meta, revisão de rótulos, evidência de caixas e inspeção da decisão JSON. Em celular,
as áreas são empilhadas e o vídeo/mapa continuam acessíveis. O grafo SVG da interface
é uma visualização resumida de papéis: não inclui todas as transições reais mostradas
no código. A HMI definitiva pode consumir os mesmos endpoints; voz e WASD existentes
nessa HMI precisam ser encaminhados à arbitragem segura durante sua futura integração.

## 9. Escolha de modelo: critério e sondagem local

Não existe um melhor VLM independente de tarefa, hardware, resolução, quantização e
objetos. O critério deste projeto deve combinar grounding visual, português, formato
válido, abstinência, latência e consumo. O cartão do Qwen3.5-2B o apresenta como modelo
compacto multimodal para prototipação/pesquisa [3]. O default prático nesta máquina
passou a `qwen3.5:2b`; isso é uma escolha provisória de engenharia.

Em uma sondagem com um único frame de corredor, JPEG 480×360, temperatura zero,
contexto 4096 e limite de 280 tokens, foram obtidos:

| Modelo | Tempo total observado | Resultado específico desta chamada |
|---|---:|---|
| Moondream | 2,87 s | Repetiu porta três vezes; descrição em inglês |
| LLaVA-7B | 6,84 s | Repetiu corredor; região quase da imagem inteira |
| Qwen3-VL-2B | 4,95 s | Conteúdo final não pôde ser lido como JSON |
| Qwen3.5-2B | 4,66 s | Português; caixas 0–1000 no primeiro contrato 0–1 |

Os tempos incluem carregamento e não são p50/p95 ou throughput. O erro inicial de
unidade levou à correção do contrato Qwen. Não se pode concluir superioridade geral
ou que um modelo “não funciona” a partir deste frame. A máquina usada tem GPU AMD
RX 9060 XT e cerca de 15 GiB de RAM de host; o modelo instalado, a quantização e o
estado de carga devem constar de um benchmark futuro. A distribuição local é a do
Ollama [4], com capacidades de visão verificadas no seletor.

Faça uma avaliação com imagens anotadas do próprio Gazebo e imagens reais, incluindo
porta, mesa, rampa, painel, mochila e objeto pequeno. Separe descrição de cena de bbox:
um VLM pode descrever bem e localizar mal. Para reduzir custo, use detector/segmentador
dedicado para propostas de instâncias, com VLM sob demanda para conceitos/relações;
essa alternativa ainda não foi integrada. Meça cache quente/frio, inferência, fila,
ponta a ponta, memória e interferência no simulador. A percepção de segurança não
deve depender desse vencedor de benchmark.

## 10. Ultrassônicos e câmera de baixo custo

É possível pesquisar mapeamento com sonares e odometria; Yap e Shelton demonstram
SLAM com sensores esparsos e ruidosos usando partículas, segmentos e hipótese de
ortogonalidade [8]. Seu experimento usa uma matriz de 16 sonares, não prova que três
HC-SR04 reconstruam uma sala com qualidade equivalente à RGB-D. Trabalhos de mapa
probabilístico também distinguem construir mapa de estimar as poses [9].

Para um carrinho, uma primeira etapa seria encoders + sonares, grade 2D probabilística
e um modelo de cone/ruído/leituras inválidas. Para câmera RGB + sonares, mantenha a
imagem para rótulos e os sonares para informação de distância: a associação entre
um pixel e um eco largo é ambígua. Ultrapassar essa limitação exige múltiplas poses,
modelo probabilístico e avaliação, não um prompt para o modelo “estimar metros”.

Somente ultrassônicos, sem câmera, não fornecem entrada visual ao VLM. Uma ESP32-CAM
produz RGB monocular; não é uma câmera RGB-D calibrada. Reconstrução monocular
multivista pode ser estudada, mas requer movimento, estimação de escala, localização
e associação confiáveis. Uma legenda de uma imagem não constitui um mapa métrico 3D.

No Gazebo, represente cada sonar por `sensor_msgs/Range`, carimbo, pose, min/max range
e field_of_view. Um leque de raios pode aproximar cobertura geométrica, mas não
simula automaticamente propagação acústica, multipercurso, interferência ou ecos reais.
Não converta três distâncias em um falso LaserScan denso. Esta revisão **não implementa
nem valida um modo sonar-only**; entrega a fundamentação e um experimento isolado a
ser feito depois de estabilizar a NARA RGB-D.

O ESP32 pode manter a malha de sensores, PWM, watchdog e comunicação; o computador
executa LLM/VLM. Um TinyLLM demonstrativo em microcontrolador não substitui SLAM,
percepção visual e controle com cobertura física. Antes de CAD/impressão do carrinho,
congele interfaces, dimensões, estimador de odometria e testes de perda de comunicação.

## 11. Resultados de engenharia e seus limites

__RESULTS_TABLE__

O teste de chegada usou estimativa de odometria/transformação, não rastreador externo.
A missão era curta, após uma etapa de cancelamento, e não mede autonomia no campus
todo. Os testes de obstáculos utilizaram caixas estáticas inseridas no Gazebo,
removidas após a execução. Deslocamento zero foi observado na resolução de 1 mm da
API; não prova ausência de qualquer micromovimento nem de colisões em outros cenários.

Os 21 testes incluem projeção RGB-D, revisão, ocupação desconhecida sob o footprint,
velocidades inválidas/antigas, aceitação tardia, volume percorrido em giro/ré,
seleção de meta por ID e Dijkstra com restrições. A missão semântica foi testada com
fixture de marco confirmado, **não com aprovação humana de um marco VLM real**.
Os ensaios não sustentam taxa de sucesso estatística ou eficácia de IHC.

Diagnósticos preservados mostram problemas corrigidos: mapa estático considerado
“velho” por não republicar; blind spot de grade gerada só por profundidade perto da
câmera; tolerâncias DWB/checker divergentes; consulta lifecycle pendurada após reinício;
e reutilização inadequada de banco após reset. O launch agora cria banco próprio
por sessão e combina scan/depth. O banco antigo permanece como evidência diagnóstica.
Nada disso é contado como benchmark de um sistema final.

## 12. Metodologia para o relatório PIBIC

**H1 (IHC):** supervisão por linguagem e evidências reduz carga e intervenções para
tarefas semânticas, comparada à seleção puramente geométrica. **H2 (grounding):** usar
marcos visuais revisados melhora seleção de destino frente a retirar o VLM.
**H3 (segurança experimental):** a condição cognitiva atende uma margem de não
inferioridade pré-definida para sucesso/incidentes em relação ao baseline. A margem
e o protocolo devem ser fixados antes dos ensaios; não demonstrar diferença não prova
equivalência. **H4 (confiança):** evidências e recusas corretas melhoram compreensão
e calibração da confiança, não necessariamente “confiança máxima”.

Um desenho comparativo separa A: teleoperação; B: Nav2 por seleção geométrica;
C: Nav2 + LLM + mapa visual revisado; D: C sem VLM, com catálogo equivalente quando
possível. Uma condição adicional com seleção semântica por regras permite isolar
o benefício do LLM. Sensor, controlador, limites de velocidade, destinos, quantidade
de informação e políticas de parada devem ser equivalentes entre condições.

Use tarefas com busca por descrição, intenção ambígua, destino ausente, objeto
deslocado, corredor bloqueado, imagem perdida e timeout de inferência. Separe o
custo de construir/revisar o mapa do custo de usar o mapa. Contrabalanceie ordem e
cenário entre participantes; faça piloto e determine tamanho amostral por precisão
ou análise de poder. Respeite o processo ético institucional aplicável ao estudo.

| Dimensão | Medidas e operacionalização |
|---|---|
| Missão | Sucesso com critério fixo, motivo de falha, tempo, distância, paradas e recuperações |
| Segurança | Contatos simulados, menor folga, distância/tempo até parar, comandos recusados e scans vencidos |
| Semântica | ID correto, alucinações, abstinência correta, erro de bbox (IoU), precisão/recall e erro 3D |
| SLAM | ATE/RPE, cobertura, erro de ocupação e geometria contra referência independente |
| Sistema | Latência de intenção/inferência/aprovação/action e ponta a ponta, p50/p95, JSON inválido, memória |
| IHC | NASA-TLX, SUS, compreensão das decisões, intervenções por missão, entrevista e confiança calibrada |

NASA-TLX tem seis dimensões de carga [10]; declare uso ponderado ou Raw TLX, evitando
misturar escores. SUS avalia usabilidade percebida; entrevistas e observação ajudam
a explicar o resultado. Não reduza qualidade da interface à preferência por cores.
Registre participantes, tarefas e condições como unidades apropriadas de análise;
não conte centenas de frames correlacionados como centenas de sujeitos independentes.

Reporte distribuições e intervalos de confiança, efeitos pareados ou modelos com
efeitos por participante/cenário, além de análise qualitativa de falhas. Evite comparar
somente médias. Um estudo separado de sensores pode comparar LiDAR+odom, RGB-D+odom,
fusão e sonares+odom; não troque interface e sensor simultaneamente para atribuir
o ganho ao LLM. A verdade de referência do Gazebo serve à avaliação, não à navegação
do tratamento sem mapa prévio.

## 13. Reprodução e organização do código

Na raiz do repositório, em três terminais, **somente se as instâncias não estiverem
em execução**:

```bash
git branch --show-current  # deve indicar AULO-LLM
./nara-sim/run_sim.sh research alfa
./nara-sim/run_sim.sh agent alfa
./nara-sim/run_sim.sh autonomy alfa rgbd
# Alternativa: autonomy alfa lidar; não iniciar os dois SLAM juntos.
```

Abra `http://localhost:8000`; aguarde sensores e Nav2 ativo. A parada está inicialmente
travada; “Liberar controle” autoriza uma nova ação, sem retomar a antiga. Para visão,
pergunte “o que você está vendo?” ou use “Analisar cena”. Abra “Visão frontal e decisões”
para ver a foto enviada e propostas. Confirme/corrija um marco e depois peça um destino
por descrição. Só use esse marco se sua evidência sustentar a identificação. A revisão
humana não aprova acessibilidade. Toda navegação permanece experimental no simulador.

O runner compartilha rede, IPC e PID conforme esta máquina e usa um perfil DDS UDP.
O Docker inclui ROS 2 Jazzy, Gazebo Harmonic, Nav2, SLAM Toolbox, RTAB-Map, Pydantic,
LangGraph, FastAPI e dependências de imagem. Modelos usam o Ollama local. Bancos RGB-D
ficam em `nara-sim/evidence/rtabmap/`; reutilização via `database_path:=...` exige
compatibilidade do cenário e das poses, especialmente depois de resetar odometria.

| Arquivo | Responsabilidade |
|---|---|
| `scripts/nara_agent_node.py` | StateGraph, contrato, habilidades, guard, epoch, gateway e propostas |
| `scripts/nara_web_server.py` | API, eventos, câmera e shell da interface |
| `scripts/nara_rgbd_mapping.py` | Sincronização, TF, workers, chamadas VLM e nuvem RTAB-Map |
| `scripts/nara_mapping.py` | Voxels, propostas, projeção e revisão semântica |
| `scripts/nara_safety.py` | Teste geométrico do volume percorrido |
| `scripts/nara_navigation.py` | ActionClient, lifecycle, footprint livre, feedback e cancelamento |
| `scripts/nara_spatial_core.py` | Contratos e Dijkstra de referência, separados da pilha ativa |
| `launch/research_navigation.launch.py` | SLAM selecionável, Nav2 e Collision Monitor |
| `tools/generate_research_world.py` | Geometria de referência e texturas do campus |
| `scripts/research_assets/` | Extensão reutilizável da interface por API |

Os caminhos `scripts/` e `launch/` da tabela são relativos a
`nara-sim/src/smartwheelchair/`. Evidências v3 ficam em `docs/evidence/rgbd-v3/`:
`integration.json`, `front-obstacle.json`, `rear-obstacle.json`, `tests.log`,
`browser.json`, capturas de câmera/interface e `mapping-state-final.json`.
O relatório é gerado por `tools/build_rgbd_report.py` e `tools/render_rgbd_report.cjs`.
As versões anteriores foram preservadas como histórico e receberam notas de versão.

## 14. Trabalho restante e conclusão

A integração agora possui vínculo verificável entre linguagem, imagem real, geometria,
proposta de missão e navegação. Sua contribuição acadêmica depende da avaliação da
supervisão e da interface, não da alegação de que o modelo “entende tudo” ou controla
motores em tempo real. Uma recusa fundamentada quando a acessibilidade é desconhecida
é comportamento apropriado para medir, e não um resultado a esconder.

Ainda faltam: grafo multivista com relações e arestas medidas; marcos ancorados a
keyframes otimizados; persistência/versionamento semântico; carregamento e relocalização
em mapa congelado; exploração Nav2 por fronteiras; benchmark amplo de modelos;
modo sonar com modelo acústico/ruído; integração à HMI definitiva; e estudo com usuários.
Não há malha completa do campus, certificação física ou navegação garantida em qualquer
ambiente. A próxima prioridade é consolidar o mapa revisado de uma sala e executar
tarefas semânticas repetíveis antes de expandir para novos robôs ou prototipagem física.

## Referências

Fontes primárias consultadas em 26/09/2026. Os resultados deste relatório são os
ensaios locais; resultados dos artigos não foram transferidos para a NARA.

1. LABBÉ, M.; MICHAUD, F. RTAB-Map: documentação e publicações dos autores.
   [RTAB-Map](https://introlab.github.io/rtabmap/) e
   [integração ROS 2](https://github.com/introlab/rtabmap_ros).
2. NAV2. Collision Monitor, documentação Jazzy.
   [Configuração oficial](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/collision_monitor/).
3. QWEN TEAM. Qwen3.5-2B, cartão do modelo.
   [Modelo oficial](https://huggingface.co/Qwen/Qwen3.5-2B).
4. OLLAMA. Distribuição local Qwen3.5:2b.
   [Biblioteca do modelo](https://ollama.com/library/qwen3.5:2b).
5. GU, Q. et al. ConceptGraphs: Open-Vocabulary 3D Scene Graphs for Perception and Planning, 2023.
   [Artigo](https://arxiv.org/abs/2309.16650).
6. YOKOYAMA, N. et al. VLFM: Vision-Language Frontier Maps for Zero-Shot Semantic Navigation, 2023.
   [Artigo](https://arxiv.org/abs/2312.03275).
7. LANGGRAPH. `interrupt`: documentação de pausa e retomada com checkpoint.
   [Referência oficial](https://reference.langchain.com/python/langgraph/types/interrupt).
8. YAP, T. N.; SHELTON, C. R. SLAM in Large Indoor Environments with Low-Cost, Noisy, and Sparse Sonars. ICRA, 2009.
   [PDF dos autores](https://www.cs.ucr.edu/~cshelton/papers/docs/ICRA2009.pdf).
9. LIU, Y.; WANG, L.; LIU, M. Real Time Probabilistic Mapping for Sonar Sensor by Optimization. ROBIO, 2018.
   [PDF do laboratório](https://ram-lab.com/papers/2018/liu_robio18.pdf).
10. NASA. Task Load Index (NASA-TLX).
    [Instrumento oficial](https://www.nasa.gov/human-systems-integration-division/nasa-task-load-index-tlx/).
11. GAZEBO. Configuração da interface, Gazebo Sim 8.
    [Documentação oficial](https://gazebosim.org/api/sim/8/gui_config.html).
12. PROJETO PIBIC 2026–2027. Desenvolvimento de uma Interface Humano-Computador para controle e acompanhamento de agentes autônomos utilizando LLMs. Documento interno fornecido pelo pesquisador; não se publica informação administrativa pessoal neste relatório.
'''
    body=body.replace('__STATE_CODE__',state).replace('__GUARD_CODE__',guard).replace('__STOP_CODE__',stop)
    table=f'''| Verificação | Resultado observado | Escopo |
|---|---|---|
| Chegada Nav2 | {nav['arrival']['status']}; erro {nav['arrival_error_m']:.3f} m | Meta (1,3; 0) m; tolerância 0,25 m |
| Tempo da missão curta | {nav['duration_wall_s']:.2f} s | Segunda missão, após cancelamento |
| Cancelamento / concorrência | canceled; comando manual HTTP {nav['manual_during_nav_http']} | Action e arbitragem verificadas |
| Trava / região desconhecida | HTTP {nav['goal_while_stopped_http']} / {nav['unknown_goal_http']} | Meta recusada antes do despacho |
| Resposta HTTP de parada | {nav['stop_http_latency_ms']:.2f} ms | Não mede tempo físico de frenagem |
| Obstáculo frontal / ré | Ré: {rear['translation_m']:.3f} m; frontal: sem deslocamento na API | Dois obstáculos estáticos e poses específicas |
| Visão frontal, chamada final | {robot['vision'].get('latency_s')} s; imagem enviada | Qwen3.5-2B, captura local, não p95 |
| Propostas da captura final | {mapping['status']['proposals']} retornadas; {mapping['status']['objects_added']} localizada; {mapping['status']['rejected']} rejeitadas | Rótulo aceito geometricamente exige revisão |
| Nuvem após reiniciar gateway | {browser['geometry_source']} | Mapa latched e TF recebidos sem mover |
| Testes automatizados | 21 passaram | Testes no ambiente ROS, incluindo fixtures |
| Navegador desktop / celular | {len(browser['errors'])} erros JS; overflow horizontal {browser['desktop']['overflow']} / {browser['mobile']['overflow']} | Verificação funcional, não estudo de usabilidade |
'''
    body=body.replace('__RESULTS_TABLE__',table)
    (DOCS/'relatorio-nara-mapeamento-3d-v3.md').write_text(body)
    content=markdown.markdown(body,extensions=['tables','fenced_code','toc'])
    content=re.sub(r'<table>\s*<thead>', '<table><thead>', content)
    css='''@page{size:A4;margin:18mm 17mm 20mm}*{box-sizing:border-box}body{font:11.2pt/1.42 Arial,Helvetica,sans-serif;color:#23343e;margin:0}h1{font-size:23pt;line-height:1.16;color:#173e4c;margin:0 0 16pt}h2{font-size:15pt;color:#174f61;margin:20pt 0 8pt;break-after:avoid}h3{font-size:12pt;color:#174f61;margin:15pt 0 6pt;break-after:avoid}p{margin:7pt 0;orphans:3;widows:3}a{color:#166378;text-decoration:underline;text-underline-offset:2px}table{border-collapse:collapse;width:100%;font-size:9.1pt;line-height:1.35;margin:11pt 0;table-layout:fixed}th,td{border:1px solid #bdcdd2;text-align:left;padding:6pt;overflow-wrap:anywhere}th{background:#e9f2f5;color:#173e4c}thead{display:table-header-group}tr{break-inside:avoid}code{font:9pt/1.3 'DejaVu Sans Mono',monospace;overflow-wrap:anywhere}pre{background:#f1f5f7;border:1px solid #d5e0e5;padding:9pt;white-space:pre-wrap;overflow-wrap:anywhere;margin:10pt 0;font-size:9pt}pre code{font-size:8.5pt}figure{margin:13pt 0;break-inside:avoid}figure img{display:block;max-width:100%;max-height:190mm;margin:auto}figure.wide img{max-height:175mm}figcaption{font-size:9pt;line-height:1.35;color:#516771;margin-top:6pt}ul,ol{padding-left:18pt}li{margin:5pt 0}strong{color:#173e4c}'''
    page=f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>NARA — Relatório PIBIC v3</title><style>{css}</style></head><body>{content}</body></html>'
    (DOCS/'relatorio-nara-mapeamento-3d-v3.html').write_text(page)
    print('Relatório v3: Markdown, HTML e figuras gerados.')

if __name__=='__main__':
    build()
