# FASE 2 — Metas Nav2 e travessia de portas RGB-D

Implementação em `AULO-LLM`, sobre `ffd33e7`. A HMI visual, o login e a
seleção panorâmica permanecem preservados. A flag `NARA_AI_ENABLED` continua
desativada por padrão; a habilitação na HMI pertence à FASE 4.

## Caminho de uma meta semântica

```mermaid
flowchart LR
  Intent[RobotAction: navigate_to_landmark] --> Graph[node_semantic_goal]
  POIs[Marcos observados persistentes] --> Graph
  Graph --> ID[LLM seleciona ID existente]
  ID --> Resolve[Código: TF e pose de aproximação livre]
  Resolve --> Guard[Época / parada / sensores / SLAM / footprint]
  Guard --> Action[send_nav2_goal: NavigateToPose]
  Action --> Result[Callbacks: aceitação / feedback / resultado / cancelamento]
  Result --> Telemetry[GET /api/navigation]
```

`backend/agent/graph.py` consulta os objetos com estado `human_confirmed` ou
`multi_view_supported`. Essa é a tabela dinâmica de POIs: IDs, rótulos e
coordenadas vêm das observações persistidas, nunca do mundo SDF ou do LLM.
Não foram inventadas posições para `mesa_professora`, `porta_entrada` ou
`bancada_solda`: esses nomes precisam corresponder a marcos observados no mapa
real da sessão. A implementação atual navega até **objetos/marcos**, não
resolve ainda qualquer nome abstrato de cômodo sem um marco correspondente.

O modelo seleciona um ID; o código converte `odom` para `map` quando preciso,
rejeita frames desconhecidos/TF ausente e procura uma pose de aproximação a
1,8 m do objeto, com a projeção completa da cadeira em células livres e
conhecidas. O planejador do Nav2 decide a rota até essa pose; existir uma
pose livre não prova que uma rota exista. Pedidos de acessibilidade ainda
não medida são recusados.

Uma solicitação explícita para ir ao marco agora despacha a meta validada,
substituindo a antiga resposta que apenas criava uma proposta. O endpoint
legado de aprovação de propostas permanece compatível, mas esse fluxo
não cria uma proposta nem exige um segundo clique de confirmação.

## Action ROS 2 e parada

`NavigationService.send_nav2_goal(x, y, yaw, expected_epoch=...)` devolve
imediatamente `(accepted, reason)`, sem aguardar a chegada. Usa
`send_goal_async`, `get_result_async` e `cancel_goal_async` de `rclpy` Jazzy.

| Canal | Valor padrão / tipo |
| --- | --- |
| Action | `/noblenara/alfa/navigate_to_pose` · `nav2_msgs/action/NavigateToPose` |
| Pose | `noblenara/alfa/map` · `geometry_msgs/msg/PoseStamped` no Goal |
| Lifecycle | `/noblenara/alfa/bt_navigator/get_state` · `lifecycle_msgs/srv/GetState` |
| Estado HTTP | `GET /api/navigation` · JSON com status, feedback e últimos 16 eventos |
| Evento de resultado | `EVENT_NAVIGATION_RESULT`, com token, meta e status ROS recebido |

`STATUS_SUCCEEDED` → `succeeded`; `STATUS_CANCELED` → `canceled`;
`STATUS_ABORTED` → `failed`. Rejeição e falhas de transporte também são
explícitas. Uma falha de transporte registra `ros_status: null`, sem
inventar uma resposta ROS. A mensagem inicial informa **meta enviada**,
sem afirmar que a cadeira já chegou.

Token da missão e `motion_epoch` impedem que respostas de metas antigas
reativem uma missão. Cancelamento prevalece sobre sucesso simultâneo.
Cancelamentos repetidos não renovam o prazo: aceitação ou cancelamento sem
resposta expiram em 5 s. Falhas de resultado/cancelamento levantam
`requires_stop`; o executor de segurança revoga a autorização da ponte
independente por `stop_robot()`. Um `STATUS_ABORTED` recebido normalmente
permite que o explorador trate a falha, sem simular sucesso.

O cancelamento da Action é assíncrono e não equivale a uma garantia de
frenagem física instantânea. A parada explícita continua revogando a
autorização dos atuadores e cancelando o Nav2 por caminho independente do
LLM. LiDAR, Collision Monitor e watchdogs permanecem ativos.

Para um Nav2 instalado na raiz, a configuração admite:

```bash
export NARA_NAV2_ACTION=/navigate_to_pose
export NARA_NAV2_LIFECYCLE_SERVICE=/bt_navigator/get_state
# Somente se o SLAM/TF também usar esse frame:
export NARA_MAP_FRAME=map
```

Isso não altera automaticamente os namespaces dos tópicos da instalação.
Os padrões preservam o Nav2 já configurado para a NARA. `run_unified.sh`
repassa essas variáveis ao gateway quando exportadas.

## Visão de portas sem LiDAR

Entradas do detector:

- `/noblenara/alfa/camera_link/image` · `sensor_msgs/msg/Image` RGB;
- `/noblenara/alfa/camera_link/depth_image` · profundidade registrada em metros;
- `/noblenara/alfa/camera_link/camera_info` · intrínsecos;
- TF óptico → mapa no instante da captura.

O detector padrão continua sendo `museum_bluegrey_frames_v1`, baseado em
OpenCV: duas ombreiras e uma verga com o perfil de cor calibrado do museu.
A profundidade precisa medir as ombreiras e demonstrar espaço além do
batente. Parede lisa, painel fechado e profundidade ausente são rejeitados.
O cálculo agora usa as **bordas internas** do vão; um kernel morfológico
ímpar evita deslocar artificialmente essas bordas.

Vãos de 0,80–1,00 m recebem `target_width_80_100_cm: true`. Portas mais
largas da simulação continuam registradas; a API de detecção admite também
filtragem estrita com `max_width_m=1.0`. Medir a largura não certifica que
a cadeira consiga atravessar: footprint, margem, alinhamento, costmaps e
segurança continuam tendo poder de veto.

### Entrada opcional de YOLO treinado

`DoorVisionDetector` pode carregar **um arquivo local** informado por
`NARA_DOOR_YOLO_WEIGHTS`. O modelo deve conter classe `door`, `doorway` ou
`porta`, com caixas anotadas nas bordas internas do vão. Sua saída passa
pela mesma validação métrica RGB-D e de abertura; uma caixa sozinha não
confirma uma passagem.

Os pesos YOLOX/COCO existentes no projeto não incluem portas. **Nenhum novo
modelo foi treinado ou baixado nesta fase.** O uso opcional requer o pacote
`ultralytics` no ambiente, ainda ausente da imagem padrão, e pesos treinados
e avaliados para a tarefa. Arquivo inexistente, dependência ausente ou
classes incompatíveis são informados no status/log; usa-se a base OpenCV
calibrada. Não se atribui a ela desempenho de YOLO.

## Evento de mudança de ambiente

`MappingService` acompanha a pose TF a 10 Hz, independentemente de estar
explorando ou de já existir uma occupancy grid. O detector visual usa um
único worker, no máximo 2 Hz, sem acumular jobs simultâneos. Esses laços não
invocam VLM/LLM continuamente.

Uma porta só ganha autoridade após duas observações temporais distintas.
A mudança exige passar de um lado ao outro do plano do vão, com histerese
de 35 cm e interseção dentro da abertura. Apenas ver a porta, oscilar perto
do plano, passar por fora ou ter um salto de localização não cria um cômodo.
Ao retornar pela mesma porta, a região original é reutilizada.

O evento JSON é publicado em
`/noblenara/alfa/room_transitions` (`std_msgs/msg/String`), com os campos:

```text
event: EVENT_ROOM_TRANSITION
event_id: <map_id>:<portal_id>:<timestamp>
portal_id, from_region_id, target_region_id
stamp_s, direction, x, y, frame_id, width_m
source: vision_rgbd
```

`stamp_s` interpola a travessia entre poses; `x,y` são a pose observada do
lado de chegada. Histórico e identidades ficam em `observations.json` da
sessão do mapa. A fila entrega cada travessia uma vez durante a execução;
carregar o histórico não republica eventos antigos. Isso não é garantia
de entrega exatamente uma vez através de quedas de processo/rede. Um
consumidor persistente deve deduplicar pelo `event_id`.

O último evento também aparece em `mapping.status.last_room_transition`
na resposta do mapa, e o histórico em `semantic_memory.crossing_events`.
Havendo evidência suficiente do ambiente anterior, a síntese existente
pode ser agendada em background, respeitando `NARA_AI_ENABLED`; o registro
da travessia não espera a inferência. Capturas atrasadas conservam a
associação ao local no instante da captura.

## Validação reproduzível

```bash
docker run --rm --network none --read-only --tmpfs /tmp \
  -e ROS_LOG_DIR=/tmp/roslogs -e ROS_DOMAIN_ID=217 \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -v "$PWD:/workspace:ro" nara-hmi:jazzy bash -c \
  'python3 -m unittest discover -s /workspace/nara-sim/tests -v &&
   python3 -m unittest discover -s /workspace/tools -p "test_*.py" -v'
```

Cobertura adicionada: grafo LangGraph real até o despacho, transformação
map/odom com rotação, transporte ROS Action real contra servidor de teste,
sucesso/aborto/cancelamento, resposta tardia, exceções/timeouts, revogação de
autorização do gateway, vãos RGB-D de 80/90/100 cm, falsos positivos,
travessia/retorno, persistência e publicação sem LiDAR/LLM.

Resultado em 23/10/2026: **135 testes em `nara-sim/tests` + 18 em `tools`,
153/153 aprovados, sem testes ignorados.** O teste de transporte inicia
somente um cliente ROS e um servidor de teste no contêiner isolado.

O ensaio de Action usa um **servidor de teste NavigateToPose**, não a pilha
Nav2 com planejamento e física. As imagens são sintéticas; não há aqui
medida de precisão em um dataset real, de latência YOLO, de navegabilidade
de uma porta real ou de chegada física no Gazebo. Esses ensaios integrados
ainda são necessários antes de habilitar a operação na HMI. A FASE 3 de
recuperação visual e a FASE 4 de habilitação permanecem pendentes.

Referências técnicas: [Action Client oficial rclpy Jazzy](https://github.com/ros2/rclpy/blob/jazzy/rclpy/rclpy/action/client.py)
e [classes oficiais COCO do Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).
