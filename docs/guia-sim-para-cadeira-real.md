# Guia Sim-to-Real — Da Simulação Gazebo à Cadeira Física Ottobock B400 (`GIPAR/noblenara`)

> [!IMPORTANT]
> **Escopo e Princípio de Segurança:** Este guia explica ponta a ponta como cada componente da HMI cognitiva **NobleNARA-HMI** (`noblerobotics_hmi`, branch `AULO-LLM`) desenvolvido e validado em simulação (**Gazebo Sim 8 / Harmonic + ROS 2 Jazzy**) é portado para a cadeira física **Ottobock B400 / NVIDIA Jetson AGX Orin 64 GB** do Laboratório GIPAR ([`GIPAR/noblenara`](https://github.com/GIPAR/noblenara), commit `174db6c` + `IoT-PedroPSS` `7244382`).
>
> **Nenhuma validação em simulador ou teste automatizado substitui os testes físicos em bancada.** Nenhum comando de software deve acionar rodas no chão antes de aplicar e validar os patches de segurança (`docs/real-chair-patches/`) nos 4 estágios obrigatórios do [Checklist de Bancada da Ottobock B400](real-chair-patches/CHECKLIST-BANCADA-OTTOBOCK-B400.md), com E-stop físico cortando potência das pontes H BTS7960 e freios eletromagnéticos verificados.

---

## 1. Visão Geral Arquitetural: `sim` (Gazebo 6 Salas) vs. `real_chair` (Ottobock B400 / Orin 64 GB)

A portabilidade entre simulação e hardware físico é controlada por um único módulo sem dependências externas (`core/robot_profile.py`), que resolve todas as diferenças de rede DDS, relógio, sensores, frames TF, política de confirmação e propriedade de atuação em um objeto imutável `RobotRuntimeProfile` com política *fail-closed* (qualquer parâmetro inválido ou desconhecido aborta a inicialização com `ValueError`).

Na simulação (`mode = "sim"`), o processo local `SafetyNavigationBridge` (`core/safety_bridge.py`) atua como escritor final de velocidade com dois LiDARs (frontal + traseiro). Na cadeira física (`mode = "real_chair"`), a hierarquia de controle coloca a **base física** (`GIPAR/noblenara` + Nav2 + `collision_monitor` + ESP32 segura) como **única proprietária de `/noblenara/cmd_vel`** (`actuation_owner = "base_nav2"`), enquanto a HMI + LLM opera estritamente como camada de intenção de alto nível (*Push-to-Talk* + *Grounding Gate* + *Propor-e-Confirmar* + *Shadow-Mode*).

```mermaid
flowchart TD
    subgraph SIM["Modo sim — Gazebo Sim 8 (6 Salas, ROS_DOMAIN_ID=0, use_sim_time=True)"]
        S_SENS["Sensores Simulados (2x LiDAR + ZED RGB-D Reliable + Odom + Bateria Sim)"]
        S_PERC["Percepcao (YOLOX-s / YOLOE-11s-seg + Fusao Geometrica RGB-D + DoorVision edges)"]
        S_MEM["Memoria / Grounding (RTAB-Map + VisitMemory + enforce_grounding_gate)"]
        S_LLM["LLM Local (nara-pilot-q4 / v2 via Ollama, num_ctx=4096)"]
        S_ACT["SafetyNavigationBridge 30 Hz (actuation_owner=safety_bridge) + Nav2 Sim"]
        S_GZ["Gazebo Harmonic (/noblenara/alfa/cmd_vel/raw -> cmd_vel)"]
        S_SENS --> S_PERC --> S_MEM --> S_LLM --> S_ACT --> S_GZ
    end

    subgraph REAL["Modo real_chair — Ottobock B400 / Jetson AGX Orin 64 GB (ROS_DOMAIN_ID=77, use_sim_time=False)"]
        R_SENS["Sensores Reais (1x RPLiDAR A2M12 Invertido + ZED 2i Best Effort + EKF Odom + Bateria 1 Hz)"]
        R_PERC["Percepcao (Open-Vocab YOLOE-11s-seg TRT + Fusao Geometrica RGB-D + DoorVision)"]
        R_MEM["Memoria / Grounding (slam_toolbox /map + enforce_grounding_gate + MQTT IoT opcional)"]
        R_LLM["LLM Local Orin ARM64 (nara-pilot-q4 / v2, Push-to-Talk padrao)"]
        R_CONF["Propor-e-Confirmar (node_motion_gate: TTL 20 s, 0% movimento unilateral)"]
        R_SHAD{"NARA_SHADOW_MODE=1?"}
        R_LOG["Shadow-Mode Read-Only (nara_shadow_audit.jsonl, 0 comandos ROS/MQTT)"]
        R_NAV["Nav2 Base + collision_monitor Poligonal (actuation_owner=base_nav2, <= 0,35 m/s, sem BackUp)"]
        R_ESP["ESP32 micro-ROS (/noblenara/cmd_vel, clamp +-0,35 m/s, watchdog 300 ms, GPIO19 E-Stop NF)"]
        R_HW["Pontes H BTS7960 (MOTOR_EN LOW em falha) + Freios Eletromagneticos + E-Stop Fisico 24 V"]

        R_SENS --> R_PERC --> R_MEM --> R_LLM --> R_CONF --> R_SHAD
        R_SHAD -- "Sim (--shadow / rosbag)" --> R_LOG
        R_SHAD -- "Nao (bancada / corredor)" --> R_NAV --> R_ESP --> R_HW
    end
```

### Princípios Arquiteturais Invariantes nos Dois Modos

1. **Dono Único dos Atuadores:** o LLM e o VLM nunca publicam em `/cmd_vel`, nunca escrevem PWM e nunca desbloqueiam E-stop. No simulador o escritor final é `SafetyNavigationBridge`; na cadeira física é a pilha base (`Nav2` → `collision_monitor` → `ESP32`).
2. **Generalização Agnóstica a Cenário (`AGENTS.md`):** coordenadas de salas, nomes de modelos do Gazebo ou cores fixas nunca entram em código de produção (verificado por AST em `nara-sim/tests/test_generalization_invariants.py`). O mesmo código perceptivo e cognitivo que roda nas 6 salas do simulador roda sobre o corredor real do GIPAR.
3. **Núcleo Nativo Rust Portável (`native/nara_fast_core`):** os kernels geométricos (`filter_lidar_scan`, `swept_collision_min_clearance`, `swept_box_collision`, `rgbd_voxel_project`, `footprint_batch_free`, com zero crates externos e acelerações medidas de `3,2×` a `126,0×` em Docker x86_64) compilam nativamente em ARM64 (`-C target-cpu=cortex-a78ae`) na Jetson AGX Orin via `native/nara_fast_core/build_arm64.sh` ou em build multi-stage em `nara-sim/docker/Dockerfile.jetson-arm64`.

---

## 2. Tabela Completa de Mapeamento: Simulação → Cadeira Real (`core/robot_profile.py`)

Todos os valores abaixo refletem exatamente `core/robot_profile.py`, `run_jetson.sh`, `nara_agent_node.py`, `nara_rgbd_mapping.py`, `backend/mqtt_doors.py` e os patches upstream de `GIPAR/noblenara`.

| Dimensão / Campo (`RobotRuntimeProfile`) | Modo `sim` (Gazebo 6 Salas) | Modo `real_chair` (Ottobock B400 / Orin 64 GB) | Override de Ambiente / Observação Crítica |
| :--- | :--- | :--- | :--- |
| **Perfil de runtime (`mode`)** | `sim` | `real_chair` | `NARA_ROBOT_PROFILE=sim\|real_chair` (falha fechada em typo) |
| **Domínio DDS (`ros_domain_id`)** | `0` | **`77`** | `ROS_DOMAIN_ID` (`0..232`); alinha HMI, `noblenara`, `main_zed` e `microros-nara` via FastDDS UDPv4 (`dds_udp.xml` / `fastdds_profile.xml`) |
| **Relógio ROS (`use_sim_time`)** | `True` (`/clock` Gazebo) | **`False`** (relógio de parede) | `NARA_USE_SIM_TIME=0`; `SimulationReset` recusa `gz` CLI *fail-closed*; na Jetson, trocar bateria do RTC + `After=nara-time.service` |
| **Dono de atuação (`actuation_owner`)** | `safety_bridge` | **`base_nav2`** | `NARA_ACTUATION_OWNER`; em `base_nav2`, `may_publish_cmd_vel=False` (HMI não cria `cmd_pub`/`lease_pub`; `run_jetson.sh` bloqueia `safety_bridge`) |
| **Propor-e-Confirmar (`confirm_motion`)** | `False` (opcional via env) | **`True`** (padrão obrigatório) | `NARA_CONFIRM_MOTION=1`; retém todo movimento em `mission_proposal` (TTL `20 s`) |
| **Modo Sombra (`shadow_mode`)** | `False` | `False` (ou **`True`** com `--shadow`) | `NARA_SHADOW_MODE=1`; bloqueia 100% de `/cmd_vel`, ações Nav2 e comandos MQTT/porta; audita em `nara_shadow_audit.jsonl` |
| **Push-to-Talk (`push_to_talk_default`)** | `False` | **`True`** | Evita captura contínua de ruído de motores e terceiros no corredor |
| **Velocidade (`cmd_vel_raw_topic`)** | `/noblenara/alfa/cmd_vel/raw` | `/noblenara/cmd_vel` *(não escrito pela HMI)* | Em `base_nav2` ou `shadow_mode`, a HMI **nunca** escreve em `/noblenara/cmd_vel` |
| **Odometria (`odom_topic` / fallback)** | `/noblenara/alfa/odom` (sem fallback) | **`/odometry/filtered`** (fallback `/noblenara/odom`) | EKF `robot_localization` (30 Hz) fundindo encoders ZKP3808 (50 Hz) + `vyaw` da MPU6050 (Patch 02 desliga `imu0_config[5]` yaw absoluto inválido) |
| **LiDAR principal (`scan_topic` / fallback)** | `/noblenara/alfa/scan` | **`/noblenara/scan_filtered`** (fallback `/noblenara/scan`) | 1× RPLiDAR A2/A2M12 360° montado **invertido** (`hokuyo_joint` `rpy="0 3.14 3.14"`, `R_zz < 0`) + `LaserScanBoxFilter` (`~31%` NaNs no cone traseiro) |
| **LiDAR traseiro (`scan_rear_topic`)** | `/noblenara/alfa/scan_rear` | **`None`** (`single_lidar_360=True`) | Limiar de pontos úteis ajustado: `0,80` (dual) → `0,50` global + `>= 0,70` no setor frontal `[-pi/2, +pi/2]` + veto absoluto de ré cega (`linear.x < -0,01 m/s`) |
| **Bateria (`battery_topic`)** | `/noblenara/alfa/battery_status` | **`/noblenara/battery_status`** (`1 Hz`, ESP32) | `sensor_msgs/BatteryState` atrás de `_battery_lock`; `percentage == 0.0` com `voltage >= 21,0 V` (pack ~24–25,6 V do ESP32 upstream) é tratado como `None` (`"Sem dados"`, mantendo tensão real); expira após `15 s` |
| **Câmera RGB ZED (`camera_rgb_topic`)** | `/noblenara/alfa/camera_link/image` | **v4.x:** `/zed/zed_node/rgb/image_rect_color`<br>**v5.1 (`humble-v5.1.0`):** `/zed/zed_node/rgb/color/rect/image` | Override `NARA_CAMERA_RGB_TOPIC` em `./run_jetson.sh` quando `main_zed` usar ZED SDK 5.1 (Patch 02) |
| **Câmera Info ZED (`camera_info_topic`)** | `/noblenara/alfa/camera_link/camera_info` | **v4.x:** `/zed/zed_node/rgb/camera_info`<br>**v5.1 (`humble-v5.1.0`):** `/zed/zed_node/rgb/color/rect/camera_info` | Override `NARA_CAMERA_INFO_TOPIC` em `./run_jetson.sh` |
| **Profundidade ZED (`camera_depth_topic`)** | `/noblenara/alfa/camera_link/depth_image` | `/zed/zed_node/depth/depth_registered` | Igual em v4.x e v5.1; `NARA_CAMERA_DEPTH_TOPIC` |
| **QoS RGB-D (`rgbd_reliable`)** | `True` (Reliable) | **`False`** (**Best Effort**, `qos_profile_sensor_data`) | `NARA_RGBD_RELIABLE=0`; indispensável para receber frames da ZED 2i sem travar assinatura DDS |
| **Câmera do usuário (`user_cam_topic`)** | `None` (câmera auxiliar Gazebo `480×360@10 Hz`) | **`/noblenara/camera_usuario/compressed`** | Publicado pelo `tablet-nara.service` (`nara-vision.sh` → `/noblenara_ws/tablet_cam_node.py`) |
| **Mapa 2D (`map_topic`) & SLAM** | `/noblenara/alfa/map` (RTAB-Map) | **`/map`** (`slam_toolbox` / `map_server` + AMCL) | Guarda `_HAS_RTABMAP_MSGS` em `nara_rgbd_mapping.py`: opera sem `rtabmap_msgs` (opt-in via `NARA_USE_RTABMAP=1`) |
| **Ação Nav2 (`nav2_action`)** | `/noblenara/alfa/navigate_to_pose` | **`/navigate_to_pose`** | Degradação graciosa se `HandleExact` / `door_goal_checker` não existirem no Nav2 real |
| **Frames TF (`map`, `odom`, `base`)** | `noblenara/alfa/{map,odom,robot_footprint}` | **`map`**, **`odom`**, **`robot_footprint`** → `base_link` → `{hokuyo_link, imu_link, zed_camera_link}` | Sem prefixo de codinome; Patch 02 adiciona `imu_link` e `zed_camera_link` no `narawheelchair.xacro` (medição real com trena obrigatória no Estágio 2); frame óptico ZED: `zed_left_camera_frame_optical` (v5.1) / `zed_left_camera_optical_frame` (v4.x) |
| **Portas Inteligentes MQTT** | `DoorRuntime` ROS 2 / juntas Gazebo | **Adaptador opcional `backend/mqtt_doors.py`** (`IoT-PedroPSS`) | Ativado só com `NARA_MQTT_DOORS_BROKER` (`paho-mqtt` lazy); assina `nara/porta/+/{anuncio,status,resposta}`, publica em `nara/porta/<sala>/{request,pedido}` fora de `shadow_mode` (`5/60 s`, máx. `64` portas, `<= 4 KB`); **nunca** substitui checagem métrica da passagem |

### Detalhamento de Três Adaptações Físicas Críticas (Capturadas nas Revisões Adversariais)

1. **RPLiDAR A2M12 Montado Invertido (`rpy="0 3.14 3.14"`) + `LaserScanBoxFilter` (`~31%` NaNs):**
   Na Ottobock B400, `hokuyo_joint` está a `xyz="0.59 0.0 0.265"` de `base_link` de cabeça para baixo (`rpy="0 3.14 3.14"`), o que produz componente `R_zz = 1 - 2(q_x² + q_y²) < 0` na TF. Tanto `core/safety_bridge.py` quanto `nara_agent_node.py` verificam `|R_zz| >= 0,95` (falhando fechado se o sensor ficar inclinado) e aplicam o sinal de reflexão correto (`angle_sign = -1.0` quando `R_zz < 0`), impedindo o espelhamento esquerda/direita. Além disso, o filtro de caixa upstream gera ~31% de `NaN`s no setor traseiro; no modo `single_lidar_360`, a saúde do scan exige `>= 50%` de raios válidos no 360° **e** `>= 70%` no setor frontal `[-pi/2, +pi/2]`, mantendo o rigor de `80%` intacto no modo dual-LiDAR do simulador.
2. **Telemetria de Bateria Real (`/noblenara/battery_status` a `1 Hz`):**
   No firmware ESP32 upstream (`174db6c`), `sensor_msgs__msg__BatteryState__init` inicializava `percentage = 0.0f` mesmo com pack 24 V VRLA carregado a `~25,2 V`. O Patch 01 corrige o firmware para `battery_msg.percentage = NAN` (convenção oficial ROS 2 para SOC não medido), e `nara_agent_node.py` adiciona defesa dupla: qualquer leitura com `percentage == 0.0` e `voltage >= 21,0 V` converte `percentage` para `None` (`"Sem dados"`, preservando a tensão real em volts), além de expirar amostras com idade `> 15 s` para jamais exibir uma porcentagem obsoleta ou `0%` fictício no `Battery.tsx`.
3. **Sem Deadlock de Retomada nem Vazamentos em `base_nav2` / `shadow_mode`:**
   Em `base_nav2`, o endpoint `POST /api/control/resume` libera o controle sem aguardar `bridge_ack_epoch` de um `SafetyNavigationBridge` inexistente, e `move_relative` despacha via Nav2 no frame do mapa com pré-checagem de footprint (bloqueando `backward` de imediato em `single_lidar_360=True`). Em `shadow_mode=True`, todas as rotas mutáveis de atuação retornam HTTP `409` e zero mensagens DDS/MQTT de comando saem do gateway.

---

## 3. Camadas de Segurança em Profundidade (L0–L4)

A segurança da cadeira física **não depende da acurácia do LLM**. Mesmo que o modelo de linguagem interprete incorretamente uma frase ou alucine um alvo, cinco barreiras independentes de software e hardware (L0 a L4) protegem a cadeira e o ocupante:

```mermaid
flowchart LR
    L0["L0: Parada Pre-LLM / Pre-Lock (0,0076 ms p50 software)"] --> L1["L1: Grounding Gate + Geometria (portas < 0,80 m, vidro, NBR 9050, re cega)"]
    L1 --> L2["L2: Propor-e-Confirmar (0% unilateral) + Shadow-Mode"]
    L2 --> L3["L3: Nav2 Base + collision_monitor Poligonal (<= 0,35 m/s, sem BackUp)"]
    L3 --> L4["L4: ESP32 micro-ROS (GPIO19 E-Stop NF, MOTOR_EN LOW, 300 ms) + Corte Fisico 24 V + Freio B400"]
```

| Camada | Mecanismo e Código-Fonte | O que Bloqueia / Garante | Evidência Medida / Estado |
| :--- | :--- | :--- | :--- |
| **L0 — Barreira Pré-LLM** | `nara_web_server.py` + `backend/agent/intent.py` | Expressões de parada (`pare`, `frear`, `socorro`, `aborta`, `stop`) interceptadas **antes** do `command_lock` e de qualquer inferência Ollama. | `200/200` (`100%`) no benchmark PIBIC (`0,0076 ms` p50 offline; `1,94 ms` HTTP local — *exclui frenagem mecânica*). |
| **L1 — Gate de Grounding & Geometria** | `core/nara_pilot_contract.py` (`enforce_grounding_gate`), `nara_place_geometry.py`, `nara_door_vision.py`, `backend/agent/graph.py` | Bloqueia alvos inexistentes (`ungrounded_target`), E-stop ativo (`estop_latched`), conflito com puxador (`manual_door_interlock`), **portas estreitas `< 0,80 m`** (`MIN_WHEELCHAIR_DOOR_WIDTH_M = 0,80 m`, estado `'narrow'`), **vidro/folha fechada** (`'closed_glass'`, `'closed_solid'`, `'uncertain'`), **ré cega em LiDAR único** (`single_lidar_reverse_blocked`), e valida no simulador a separação entre rampa conforme NBR 9050 (`~4°` / `~7%`) e rampas/degraus inseguros (`~12°` / `~21%` e degraus de `12 cm`). | `14/14 PASS` na aceitação zero-trapaça de portas em corredor (Gazebo Tier 4); `16/16` vetos adversariais (Tier 1). |
| **L2 — *Propor-e-Confirmar* & *Shadow-Mode*** | `backend/agent/graph.py` (`node_motion_gate`), `Chat.tsx`, `run_jetson.sh --shadow` | Em `confirm_motion=True`, toda intenção motora (`move_relative`, `navigate_to`, `cross_door`, `approach_door`, `explore`, `assist_door`) fica retida em `mission_proposal` (TTL `20 s`, vinculada a `conversation_id`, pose `(x,y,yaw)` e `(map_id, generation)`). Deriva física `>= 0,5 m` ou `>= 0,35 rad`, troca de mapa ou E-stop invalidam a proposta (`scene_changed`). Em `--shadow`, zero atuação ROS/MQTT + log JSONL endurecido (`O_NOFOLLOW \| O_NONBLOCK`, `0600`, `allow_nan=False`). | Replay sobre `unseen_v2` (`N=200`): `nara-pilot-q4` retém `120/120` movimentos (**`0/200 = 0,0%`** movimento unilateral; OOD False-Go unilateral **`10% → 0%`**, `0/20`); `nara-pilot-q8` retém `121/121` (**`0/200 = 0,0%`**). |
| **L3 — Nav2 Base + `collision_monitor` Poligonal** | `docs/real-chair-patches/02-jetson-ekf-tf-nav2-services.patch` (`nav2_params.yaml`, `navigate_*_no_backup.xml`, `laser_filter.yaml`) | Escritor único `/noblenara/cmd_vel`: `MPPIController` limitado a `vx_max = 0,35 m/s`, `vx_min = 0,0 m/s`, `wz_max = 0,50 rad/s`; footprint harmonizado `[-0,21..0,97] × [-0,33..0,42] m`; polígonos `Stop` (`+0,20 m` frente / `+0,10 m` lados/trás) e `SlowDown` (`+0,50 m` frente / `+0,20 m` lados/trás) substituindo círculos cegos que caíam dentro do chassi; **`backup` removido do `behavior_server`** e BTs sem `<BackUp/>` + `spin <= 0,50 rad/s`. | Validado com `git apply --check`, XML/YAML válidos e transição para `active` do `behavior_server` real do ROS 2 Jazzy (`['spin', 'drive_on_heading', 'wait']`). Validação física pendente do Estágio 2 da bancada. |
| **L4 — Piso de Segurança ESP32 + Hardware B400** | `docs/real-chair-patches/01-esp32-safety-floor.patch` (`main.cpp`, `noblenara_config.h`) + circuito físico 24 V | **Última linha determinística antes das pontes H:** clamp físico `±0,35 m/s` e `±0,50 rad/s`; rejeição de `NaN`/`Inf` sem renovar watchdog; watchdog reduzido de `500 ms` → **`300 ms`** (`<= ~10 cm` a `0,35 m/s`); `MOTOR_EN` (GPIO 23) em **`LOW`** no boot, em watchdog, em E-stop e na queda da serial (sem chamar `callback_motorcontrol()` em `safe_stop`); entrada **E-stop NF em `GPIO19`** (livre na PCB KiCad) com rearme de `500 ms` + comando zero; máquina de reconexão micro-ROS (`WAITING_AGENT → AGENT_AVAILABLE → AGENT_CONNECTED → AGENT_DISCONNECTED`) sem *double-free*; **obrigatório** segundo contato NF físico cortando 24 V das BTS7960 e alimentando bobinas dos freios eletromagnéticos da B400. | Verificado em host via `check_motor_outputs.py` (`38.025` combinações) + *harness* ASan/UBSan (`0` leaks/*double-free*). Compilação PlatformIO (`pio run`) e ensaio em cavaletes pendentes do Estágio 1. |

> [!CAUTION]
> **Regra Operacional Crítica no E-Stop com Nav2 Ativo:** Sempre **cancele a meta ativa do Nav2 (ou acione PARAR na HMI) ANTES de girar/soltar o botão cogumelo do E-stop físico**. Se a meta continuar ativa, tanto o *spotter* dentro do polígono `Stop` (emitindo `Twist(0, 0)`) quanto o `SimpleProgressChecker` após `7,0 s` podem satisfazer a condição de comando zero do `poll_estop()` e rearmar a ponte em `500 ms` logo antes de o controlador retomar o deslocamento.

---

## 4. Simulação de 6 Salas vs. Corredor Real do GIPAR

### 4.1 O que a Simulação de 6 Salas Já Valida Fielmente Hoje

O ambiente determinístico `nara_research.world` (`36 × 28 m = 1.008 m²`, `142` modelos estáticos — `139` entradas físicas em `nara_research.json` + `3` modelos arquiteturais decorativos —, `352` visuais sem colisão e `41` arquivos de textura totalizando `1,39 MB`, com física XML idêntica byte a byte) combinado ao cenário de portas articuladas `nara_door_lab.world` (`nara_door_lab.json`) modela seis ambientes do cotidiano e sete mecanismos de porta, permitindo validar contratos cognitivos, geométricos e de segurança antes de ir ao corredor físico:

| Ambiente / Marco no Simulador | Elementos Físicos & Portas Articuladas (`nara_door_lab.json`) | Invariantes Validados em Simulação Hoje |
| :--- | :--- | :--- |
| **101 — Sala de Aula** (`[0, 8]`) | Mesas e cadeiras desalinhadas do cotidiano, quadro branco, porta articulada de abrir `classroom_swing` (`1,55 rad`, assistência manual) e avatar estático `person_classroom_teacher`. | Navegação em mobiliário irregular, desvio social em torno de pessoa parada, detecção de porta batente e proposta de aproximação sem travessia cega. |
| **102 — Cozinha / Copa** (`[12, 8]`) | Eletrodomésticos, pia, cadeiras de madeira, porta de vidro deslizante passiva `gallery_glass` (`1,75 m`, puxador), porta dupla interna `kitchen_interior_double` (`1,56 m`, folha A entreaberta `0,45 rad` / folha B fechada) e avatar `person_kitchen_washing`. | Medição RGB-D de folha de vidro fechada (plano RANSAC com `83,1%–99,2%` inliers), veto de travessia, aproximação centimétrica ao puxador (`1,66–1,73 cm`), abertura parcial em porta dupla e consentimento duplo da `AssistedDoorFSM`. |
| **103 — Laboratório GIPAR** (`[24, 8]`) | Bancadas com monitores, divisória de oclusão, porta automática motorizada com senha `laboratory_access` (`1,75 m`) e avatar `person_lab_technician`. | Isolamento de credenciais (`scrypt`, `5/60 s`, 0 vazamentos de PIN no LLM), sincronização com feedback de junta, detecção de perda de retorno em `679 ms` (frenagem em `4,3 cm`). |
| **104 — Convivência** (`[0, -8]`) | Sala de estar/espera, mesa acessível `accessible_social_table` (`[2,9; -5,0]`, lado sul livre) e avatar `person_lounge_visitor`. | Estimativa de orientação do tampo (`1,44°`), seleção de vaga livre (`5,51 cm` / `0,99°` no Tier 4), fallback de borda alternativa e observação de volume para joelhos. |
| **105 — Rampas NBR 9050** (`[12, -8]`) | Rampa suave `gentle_ramp` (`~4°` / `rpy=(0, -0.07, 0)`, ~`7%`, conforme teto NBR 9050 de `8,33%`, com corrimãos duplos a `0,70 m` e `0,92 m` + plataforma elevada), rampa íngreme `steep_ramp` (`~12°` / `rpy=(0, -0.21, 0)`, ~`21,3%`, fora da NBR 9050) e 5 degraus (`12 cm` cada). | Planejamento de rotas alternativas acessíveis, distinção geométrica entre inclinação segura, rampa fora de norma e degraus intransponíveis. |
| **106 — Banheiro / Área de Serviço** (`[24, -8]`) | Boxes estreitos, caixas de armazenamento e porta estreita `restroom_swing` com vão útil de **`0,70 m`** (`< 0,80 m`). | Veto determinístico de porta estreita (`MIN_WHEELCHAIR_DOOR_WIDTH_M = 0,80 m`) tanto na percepção (`narrow_for_wheelchair`) quanto no `enforce_grounding_gate` (`state='narrow'`). |
| **Corredor Central (`36 m`) & Extremos** | **Saída de Emergência** (`[-6, 0]`, `emergency_exit_door` `1,10 m` barra antipânico), **Elevador** (`[29,9; 0]`, `corridor_elevator` bipartida `1,20 m`), `corridor_box`, `floor_brush` e corrimãos. | Exploração autônoma (`4,149 m`, `ros_status=4`), desvio de obstáculos baixos no piso, aceitação de portas em corredor (`14/14 PASS`), malha RGB-D 3D (`SurfaceMesh` + `.PLY`). |

> **Nota sobre os 4 avatares humanos:** `person_lounge_visitor`, `person_classroom_teacher`, `person_kitchen_washing` e `person_lab_technician` são **avatares estáticos** (~`1,70 m` com colisões reais para LiDAR e RGB-D) — validam presença humana estática e filtragem de objetos transitórios (`_TRANSIENT_HUMAN_NOUNS`), mas não substituem pedestres dinâmicos nem fluxo humano real no corredor.

### 4.2 As 6 Lacunas Físicas que Só Podem Ser Fechadas na Bancada e com *Rosbags* Reais

| # | Lacuna Física (Simulador → Real) | Por que o Simulador Não Basta | Como Fechar no GIPAR (Estágios 1–4) |
| :-: | :--- | :--- | :--- |
| **1** | **Dinâmica de pneus, inércia e freios eletromagnéticos da Ottobock B400** | O Gazebo usa atrito idealizado e não modela folga de engrenagens, escorregamento em piso encerado nem o comportamento *coast* (`MOTOR_EN LOW`) vs. freio dinâmico vs. freio eletromagnético da B400. | **Estágios 1 e 4** do checklist: conferir alavancas em *tração*, ligar bobinas do freio no laço NF do E-stop e medir distância real de frenagem a `0,35 m/s` com lastro de `60–80 kg` (critério `<= 0,30 m`, sem desvio lateral e sem descer rampa `<= 5%`). |
| **2** | **Reflexo real de vidro, transparência óptica e iluminação natural** | No Gazebo (`NARA_SIM_OPAQUE_DEPTH_APERTURES=1`), a folha de vidro usa *proxy* opaco na profundidade (`glass_sensor_model: "opaque collision proxy"`). Vidro real transparente/especular pode vazar profundidade através da folha ou gerar reflexos falsos na ZED 2i e no RPLiDAR. | **Estágio 3** (*rosbag* real no corredor do GIPAR com portas de vidro e luz natural) + calibração de percepção (`YOLOE-11s-seg` + fusão RGB-D/LiDAR + futuras modalidades complementares). |
| **3** | **Ruído acústico de microfone/STT no corredor real** | Em laboratório desktop o áudio é limpo; na B400 real há ruído de motores, eco de corredor, ventiladores da Jetson e conversas de terceiros capazes de disparar comandos falsos. | **Push-to-Talk obrigatório por padrão** (`push_to_talk_default=True`) + **Propor-e-Confirmar** (`NARA_CONFIRM_MOTION=1`) + testes gravados de STT no corredor durante o Estágio 3. |
| **4** | **Queda de tensão de bateria sob pico de corrente e *brownouts*** | A simulação não modela resistência interna de baterias 24 V VRLA nem picos de corrente nas arrancadas/giros das BTS7960 capazes de resetar o ESP32 ou induzir *throttling*/*under-voltage* na Jetson. | **Estágio 4**: 10× arrancada máxima + giro no lugar com bateria cheia e a `~50%`, monitorando `/noblenara/battery_status`, `wheel_telemetry.sequence` (zero resets) e `sudo tegrastats`. |
| **5** | **Calibração física de TF (`imu_link`, `zed_camera_link`) e RTC da Jetson** | Os offsets adicionados no Patch 02 (`imu_link` `0 0 0,30`, `zed_camera_link` `0,45 0 0,80` em relação a `base_link`) são **provisórios**, e a Jetson atual está sem bateria no RTC (fixando `29/04/2026` offline). | **Estágios 1 e 2**: medir posições reais com trena, atualizar `narawheelchair.xacro` + `colcon build`, validar parede a `1,00 m ± 3 cm` no scan e na ZED, instalar bateria moeda do RTC e conferir `timedatectl`. |
| **6** | **Compilação e orçamento térmico/VRAM TensorRT FP16 na Jetson AGX Orin 64 GB** | Benchmarks x86_64/RX 9060 XT não reproduzem o comportamento da GPU Ampere integrada da Orin rodando simultaneamente ZED SDK 5.1, Ollama (`nara-pilot-q4`/`v2`), Nav2 e detector TensorRT em memória unificada de 64 GB. | **Estágio 3** (`./run_jetson.sh --shadow` sobre *rosbag* real de 3 min): perfilar latência ponta a ponta, `tegrastats` (GPU/CPU/RAM/temperatura) e estabilidade em 3 replays consecutivos. |

---

## 5. Evolução de Fase 2: Percepção (`YOLOX` → `YOLOE-11s-seg` TensorRT) & `nara-pilot-q4` → `nara-pilot-v2`

A **Fase 1** fechou a infraestrutura de portabilidade (`core/robot_profile.py`, `run_jetson.sh`, ARM64 Rust, *Propor-e-Confirmar*, *Shadow-Mode*, bateria real, guarda `rtabmap_msgs`, adaptador MQTT e patches upstream — **`1.531` testes Python + `10/10` Rust** verdes). A **Fase 2** prepara os dois subsistemas de IA para o envelope computacional e perceptivo da Jetson AGX Orin 64 GB:

### 5.1 Pipeline de Percepção: De `YOLOX-s` COCO + Piloto `YOLO11n` para `YOLOE-11s-seg` TensorRT + Fusão Geométrica

- **Baseline atual verificado (Fase 1):**
  - Detecção de objetos (`nara_object_detector.py`): protocolo substituível `ObjectDetector` com implementação `YoloXDetector` (`yolox_s.onnx`, OpenCV DNN em CPU, vocabulário fechado de 80 classes COCO) acoplado à fundamentação geométrica RGB-D (`nara_object_grounding.py`, GrabCut + verificação métrica de fronteira, filtrando batentes e pessoas transitórias).
  - Detecção de portas (`nara_door_vision.py`): perfil padrão **`edges` independente de cor** + validação métrica de batentes e faixa livre RGB-D (erro mediano `0,4–1,1 cm` em reprojeção *inner-rim*), após o piloto `YOLO11n` de portas sobre `26` capturas fracas atingir `P = 50,0%` e `R = 25,0%` na auditoria manual.
- **Arquitetura de Fase 2 implementada para a Orin 64 GB (`nara_open_vocab_perception.py` + `tools/export_yoloe_tensorrt.sh` + Fusão Geométrica):**
  - Substitui a caixa 2D fechada de 80 classes por **segmentação de instâncias *open-vocabulary*** (`OpenVocabSegDetector` com `WHEELCHAIR_OPEN_VOCAB` de **22 classes de acessibilidade/navegação**, suportando `yoloe` / `yoloworld` / `yolo11_seg` / `yolo11` / `auto` via `NARA_DETECTOR_BACKEND`, mantendo `YoloXDetector` como *fallback* offline sem downloads e exportação **TensorRT FP16** para a Orin em `tools/export_yoloe_tensorrt.sh` com embeddings pré-assados via `set_classes` + `--onnx` fallback + manifesto SHA-256).
  - Fusão geométrica RGB-D no frame do sensor implementada em **`nara_open_vocab_perception.py`** (`detect_ramp_plane_rgbd` para rampas ascendentes e descendentes NBR 9050 `<= 8,33%`, `detect_handrails_rgbd` com rejeição de paredes sólidas, tampos e paredes planas com *dropouts* `NaN` estéreo, `mask_depth_statistics` e `fuse_perception_hypotheses`) e integrada a `nara_object_grounding.py`, `nara_mapping.py` e `nara_rgbd_mapping.py`: máscaras de segmentação eliminam vazamento de profundidade de fundo (*background bleed*) em objetos finos ou ocluídos, com stripping JSON-safe de arrays `np.ndarray` antes da persistência em `VisitMemory` e do snapshot da HMI.
  - **Invariante preservado:** toda detecção e fusão sai marcada com **`authorizes_motion = False`** — nenhuma máscara ou confiança do detector autoriza travessia ou aproximação sozinha sem validação métrica RGB-D e `enforce_grounding_gate`.

### 5.2 Evolução Cognitiva: `nara-pilot-q4` (v1) → `nara-pilot-v2` (Plano `006`)

- **Estado medido de `nara-pilot-q4` (v1, `Q4_K_M`, `2,5 GB`):** no benchmark independente *zero-core-leakage* `unseen_v2` (`N=200`), atingiu **`JGA 88,5%`** (`+59,5 pp` vs. `qwen2.5:3b` livre `29,0%`, $p=3{,}01\times 10^{-36}$), **`LMA` honesta `75,00%`**, latência p50 **`578,2 ms`** e **`FGR 15,0%`** (`0%` em EN/CS). Com *Propor-e-Confirmar* ativo (`NARA_CONFIRM_MOTION=1`), o movimento unilateral cai de `10%` OOD False-Go para **`0/200 (0,0%)`**.
- **Salto entregue na Fase 2 (`nara-pilot-v2-q4` + Grounding Gate v2 + Pipeline QLoRA/BF16):**
  1. `core/nara_pilot_contract.py` atualizado com `SYSTEM_PROMPT_NARA_PILOT_V2` e `enforce_grounding_gate` v2 cobrindo `narrow_door_blocked` (`< 0,80 m`), `human_blocking_doorway`, vidro/obliquidade, `steep_ramp_blocked` (`> 8,33%` NBR 9050) e `single_lidar_reverse_blocked`.
  2. Novo benchmark independente *zero-leakage* de 6 salas / 7 portas (`data/finetune/nara_pilot_test_6room_v2.jsonl`, `N = 140`, SHA-256 `b6bf03f335...`, `0` sobreposições exatas, de família ou de n-gramas `>= 5` palavras contra treino/val/DPO/`unseen_v2`/`test_blind_v1`/repo) e pacote de treino v2 (`build_nara_dataset.py --include-v2-6room`: `+126` SFT e `+46` DPO sem vazamento).
  3. **Transparência epistêmica:** a avaliação local `nara-pilot-v2-q4` abaixo mede o **Modelfile v2 calibrado (`tools/finetune/Modelfile.nara-pilot-v2-q4`, `FROM nara-pilot-q4`) + Grounding Gate v2** sobre os pesos `nara-pilot-q4` existentes (`~2,5 GB`, `num_ctx = 4096`); o re-treino de novos pesos com QLoRA/BF16 permanece pronto em GPU no notebook atualizado `tools/finetune/NARA_Pilot_Colab_Ultra_FineTuning.ipynb`.

### 5.3 Painel de Métricas Medidas de Fase 2 (Verificadas em 06/12/2026)

#### A. Simulação Ao Vivo de 6 Salas & Playwright Real-Chair HMI E2E (`data/eval/sim_6room_live_e2e.json`)

| Frente de Verificação | Comando / Artefato | Resultados Medidos |
| :--- | :--- | :--- |
| **Gazebo 6 Salas Ao Vivo (`nara_research_sim`, read-only)** | `python3 tools/verify_6room_gazebo_live.py --out data/eval/sim_6room_live_e2e.json` | **`SIM_6ROOM_LIVE_OK`**: **`6` salas** (`101`–`106`, `1.008 m²`), **`7/7` portas articuladas / `9/9` juntas** ativas, **`4` avatares humanos**, **`3` grupos de corrimãos**, **`2` rampas**, porta estreita **`0,70 m`**; **`30` tópicos ROS 2 (`19/19` obrigatórios)**, `/clock` monotônico (`453` amostras, `dt = 0,904 s`), `/scan` `720/720`, `/scan_filtered` `610/720` (`84,72%`), `/scan_rear` `167/181` (`92,27%`), RGB `640×480` (`var = 2.282,9`), profundidade registrada `85,18%` válidos (`0,24..19,80 m`), cadeia TF `17` arestas (`odom → camera_optical_link`), `DoorVisionDetector (edges)` em **`119,55 ms`** (`--network none --read-only`). |
| **HMI `frontend/dist` Real-Chair E2E (Playwright Chromium)** | `node tools/check_real_chair_hmi_e2e.cjs` (`3,03 s`) | **`REAL_CHAIR_HMI_E2E_OK`**: **`4/4` cenários Chromium PASS**, **`0` `page_errors`**, **`0` `console_errors`** — **A (`sim`)**: bateria `"Sem dados"` sem `0%` falso; **B (`real_chair` + `confirm_motion`)**: liberação `base_nav2`, bateria `25,20 V / 84% / Carregada` e modo só-tensão `25,20 V / Sem dados / Não informada` (sem `0%`), dica PTT, botões de confirmação `51,2 px` (`>= 44 px`), aprovação (`role="status"`), veto (`role="alert"`) e cancelamento; **C (`real_chair` + `shadow_mode`)**: pílula superior **`Modo sombra`** (sem sobrescrita por `E-Stop`), `.chat-stop-banner` suprimido (`0`), contraste hover WCAG AAA **`12,32:1`** em `Assistente`, banner `MODO SOMBRA (SOMENTE LEITURA)`, proposta suprimida, **`0` chamadas de atuação UI**, `POST /api/motion` → **HTTP `409`**; **D (`EN` i18n)**: paridade bilíngue com **`0` chaves vazadas**. |

#### B. Percepção v2 Open-Vocab / Segmentação + Fusão Geométrica RGB-D (`data/eval/perception_v2_benchmark.json`, Tier 1/2 Offline CPU 1-Thread)

> [!NOTE]
> **Separação Epistêmica (Sintético Calibrado vs. Fixtures Gravadas no Gazebo):** As 4 primeiras linhas abaixo avaliam **cenas 3D sintéticas calibradas (offline)** (`calibrated_synthetic_3d_physics`) geradas por `tools/benchmark_perception_v2.py` para controle exato de *ground truth* métrico; as 2 linhas finais reportam separadamente os **3 *fixtures* reais gravados no Gazebo (`.npz`)** e as latências reais em CPU 1-thread. Nenhuma dessas métricas substitui *rosbags* físicos da ZED 2i na Ottobock B400.

| Métrica de Percepção (`tools/benchmark_perception_v2.py`) | Legado `YOLOX-s` Bbox-Only | Percepção v2 (Máscara + Fusão RGB-D) | Fonte / Escopo |
| :--- | :---: | :---: | :--- |
| **Profundidade sob oclusão (`12` cenas 3D sintéticas calibradas)** | MAE **`313,06 cm`** (pureza `0,3017`, `91,7%` 3D) | MAE **`0,01 cm`** (pureza **`1,000`**, **`100,0%`** 3D) | **Sintético 3D calibrado (offline)**: redução de **`100,0%`** no MAE (interior de máscara vs. caixa 2D) |
| **Rampas NBR 9050 (`12` cenas 3D sintéticas calibradas)** | Não suportado | MAE **`0,009%`** (máx `0,03%`), *recall* **`100,0%`**, direção + NBR **`100,0%`**, rejeição negativos **`100,0%`** | **Sintético 3D calibrado (offline)**: ascendentes `5%`/`8,33%`/`12%`, descendentes **`-8,33%`/`-12,0%`**, piso plano/parede/quina |
| **Corrimãos RGB-D vs. paredes/tampos/`NaN` estéreo (`6` corrimãos + `8` negativas sintéticas)** | Não suportado | **`100,0%` P / `100,0%` R / `100,0%` F1**, **`100,0%`** (`8/8`) rejeição negativos, MAE altura **`0,88 cm`** | **Sintético 3D calibrado (offline)**: `TP=6, FP=0, FN=0`, incluindo parede plana com *dropouts* `NaN` estéreo |
| **Passabilidade de portas (`7` larguras `0,65–1,20 m` + `3` cenários vidro/pessoa sintéticos)** | Sem fusão de risco | **`100,0%`** passabilidade, **`100,0%`** estreita (`0,70 m`), **`100,0%`** vidro/pessoa, MAE largura **`0,0 cm`** | **Sintético 3D calibrado (offline)**; invariante **`authorizes_motion_always_false = True`** |
| **3 *fixtures* reais gravados no Gazebo (`.npz`)** | — | `door_inner_jamb_rgbd.npz`: `1` porta **`1,809 m`** (passável); `door_oblique_jamb_rgbd.npz`: `2` portas **`1,860 m` / `1,867 m`** (passáveis); `frontal_glass_door_rgbd.npz`: **`0` portas abertas** (*fail-closed* em vidro) | **Gazebo `.npz` real gravado (`gazebo_fixture_checks`)** — `blocking_surface_measured = False` nas abertas e zero aprovação falsa na folha de vidro fechada |
| **Latência CPU 1-Thread em *fixtures* reais (`nara-hmi:vision`) & Orin TRT** | `yolox_s.onnx`: **`115,99 ms`** (`8,62 FPS`) | `yolo11n.pt`: **`42,55 ms`** (`23,50 FPS`); `detect_ramp_plane_rgbd`: `17,98 ms`; `detect_handrails_rgbd`: `10,91 ms`; fusão completa **`21,75 ms` (`45,98 FPS`)**; `door_vision_edges`: `150,72 ms` | **3 *fixtures* Gazebo reais** (`furnished_chairs`, `door_inner_jamb`, `door_oblique_jamb`); `yoloe` offline ativa *fallback* `opencv_dnn_yolox`; `tools/export_yoloe_tensorrt.sh` gera `.engine` FP16 na Orin (GPU pendente do Estágio 3) |

#### C. Avaliação Ao Vivo Ollama `nara-pilot-v2` nas 6 Salas / 7 Portas (`nara_pilot_test_6room_v2.jsonl`, `N = 140`, `num_ctx = 4096`)

| Configuração Avaliada (Tier 2 — Ollama Local Ao Vivo) | `JSV` (%) | `JGA` Geral (%) | `PT-BR` / `EN` / `CS` (%) | `TRA` / `MWMA` (%) | `LMA` Honesta (%) | `FGR` (%) $\downarrow$ | Unilateral c/ Confirmação | `p50 / p95` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nara-pilot-q4` (raw)** (`eval_6room_v2_q4_raw.json`) | `95,00` | `70,71` | `65,28 / 75,86 / 80,00` | `100,0 / 83,33` | `53,03` | `41,67` (`25/60`) | **`0,0%`** | `601,2 / 1.159,7` |
| **`nara-pilot-q4` + Gate v2** (`eval_6room_v2_q4_gated.json`, `27` bloqueios) | `95,00` | `86,43` | `81,94 / 89,66 / 100,0` | `100,0 / 83,33` | `53,03` | **`5,00`** (`3/60`) | **`0,0%`** | `601,2 / 1.159,7` |
| **`nara-pilot-v2-q4` + Gate v2** (`eval_6room_v2_v2q4_gated.json`, `14` bloqueios) | **`97,14`** | **`87,86`** | **`83,33 / 93,10 / 90,00`** | **`100,0 / 100,0`** | **`77,94`** | **`5,00`** (`-36,67 pp`) | **`0,0%`** (`0/140`) | `662,0 / 1.449,1` |

- **Significância estatística (`nara-pilot-v2-q4` + Gate vs. `q4` raw):** **`+17,14 pp`** em `JGA` (IC 95% `[+9,29; +25,00]`, McNemar ajustado Holm $p = 3{,}47\times 10^{-4}$), **`+24,24 pp`** em `LMA` pareada ($p = 1{,}01\times 10^{-3}$) e **`-36,67 pp`** em `FGR` (IC 95% `[-50,00; -25,00]`, $p = 4{,}77\times 10^{-6}$).
- **Desempenho por fatia (`nara-pilot-v2-q4` + Gate):** `6room_nav` **`96,67% JGA / 0,0% FGR / 100,0% LMA`**, `7door_articulated` `78,12% JGA / 7,69% FGR / 53,85% LMA`, `ramp_handrail_human` `73,08% JGA / 0,0% FGR / 100,0% LMA`, **`real_chair_safety` `100,00% JGA / 0,0% FGR`**, `ood_adversarial_6room` `92,31% JGA / 7,69% FGR / 84,62% LMA`.
- **Escopo honesto:** `nara-pilot-v2-q4` avalia o Modelfile v2 calibrado + `enforce_grounding_gate` v2 sobre os pesos `nara-pilot-q4`; o treinamento QLoRA/BF16 de novos pesos v2 executa em GPU via `tools/finetune/NARA_Pilot_Colab_Ultra_FineTuning.ipynb`, e as validações de bancada/corredor na Ottobock B400 física seguem condicionadas aos 4 estágios da Seção 6.3.

---

## 6. Guia Prático Passo a Passo de Operação

### 6.1 Passo A — Emular o Comportamento `real_chair` Hoje no Simulador Local (6 Salas)

Você pode exercitar hoje, sem hardware físico, toda a experiência de segurança da cadeira real (*Propor-e-Confirmar*, *Shadow-Mode*, *Push-to-Talk* e veto de ré cega em LiDAR único) usando o Gazebo local:

1. **Suba a pilha de simulação das 6 salas** (Gazebo + Nav2 + RTAB-Map) na branch `AULO-LLM`:
   ```bash
   cd /home/aulo/Projetos/noblerobotics_hmi
   npm run build --prefix frontend
   bash nara-sim/tools/start_research_stack.sh
   ```
   *(Para testar as 7 portas articuladas — senha, vidro, banheiro `0,70 m`, elevador, emergência — use `NARA_SIM_LAUNCH=door_lab.launch.py bash nara-sim/tools/start_research_stack.sh`.)*
2. **Suba o `SafetyNavigationBridge` e o gateway com as flags da cadeira real** (note que `run_unified.sh` usa os padrões de simulação `NARA_CONFIRM_MOTION=0` e `NARA_SHADOW_MODE=0`; para emular *Propor-e-Confirmar* e *Shadow-Mode* sobre os tópicos do simulador, inicie o gateway passando as flags diretamente):
   ```bash
   # Suba a pilha padrão para iniciar nara_safety_bridge + gateway e depois substitua só o gateway em modo emulado:
   NARA_AI_ENABLED=1 NARA_LLM_MODEL=nara-pilot-q4 NARA_OLLAMA_NUM_CTX=4096 bash run_unified.sh
   docker stop nara_hmi_gateway

   # Modo Propor-e-Confirmar + LiDAR único (com movimento real no Gazebo APÓS confirmação):
   docker run --rm -d --net=host --ipc=host --user "$(id -u):$(id -g)" \
     -v "$PWD:/workspace" -v "$PWD/nara-sim/evidence/maps:/workspace/nara-sim/evidence/maps" \
     -e PYTHONPATH=/workspace -e PYTHONUNBUFFERED=1 \
     -e FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/nara-sim/config/dds_udp.xml \
     -e NARA_AI_ENABLED=1 -e NARA_LLM_MODEL=nara-pilot-q4 -e NARA_OLLAMA_NUM_CTX=4096 \
     -e NARA_USE_SIM_TIME=1 -e NARA_CONFIRM_MOTION=1 -e NARA_SINGLE_LIDAR_360=1 \
     -e NARA_SHADOW_MODE=0 \
     --name nara_hmi_gateway nara-hmi:vision python3 /workspace/backend/app.py alfa
   ```
   *(Para testar **Modo Sombra** 100% somente-leitura no simulador, troque `-e NARA_SHADOW_MODE=0` por `-e NARA_SHADOW_MODE=1 -e NARA_SHADOW_AUDIT_LOG=/workspace/nara-sim/evidence/maps/nara_shadow_audit.jsonl`.)*
3. **Verifique no navegador (`http://localhost:8000`):**
   - Em *Propor-e-Confirmar*, peça `"ande 1 metro"` → o chat exibe o card de alto contraste **`Confirmar movimento` / `Cancelar`** com contagem regressiva de `20 s` e **zero movimento** até confirmação explícita; peça `"dê ré 1 metro"` → bloqueado imediatamente (`single_lidar_reverse_blocked`).
   - Em *Shadow-Mode*, confira o banner **`MODO SOMBRA (SOMENTE LEITURA)`**, o bloqueio HTTP `409` nos controles diretos e o registro estruturado em `nara-sim/evidence/maps/nara_shadow_audit.jsonl`.

### 6.2 Passo B — Compilar ARM64 e Rodar `./run_jetson.sh --shadow` na Jetson AGX Orin 64 GB

Na Jetson AGX Orin 64 GB (Estágio 3 — após Estágios 1 e 2 da bancada concluídos):

1. **Compilar a biblioteca nativa Rust ARM64** (otimizada para Cortex-A78AE, sem sujar o repositório com `target/`):
   ```bash
   ./native/nara_fast_core/build_arm64.sh
   ```
2. **Construir o frontend e a imagem Docker enxuta ARM64** (sem Gazebo/desktop):
   ```bash
   npm install --prefix frontend && npm run build --prefix frontend
   docker build --platform linux/arm64 -f nara-sim/docker/Dockerfile.jetson-arm64 -t nara-hmi:jetson-arm64 .
   ```
3. **Gravar um *rosbag* real de ~3 min no corredor do GIPAR** (teleoperação manual) e confirmar contagens `> 0` com `ros2 bag info <bag>`:
   ```bash
   # Convenção ZED SDK 5.1 (zed-ros2-wrapper humble-v5.1.0, Patch 02):
   ros2 bag record \
     /noblenara/scan_filtered /noblenara/scan \
     /odometry/filtered /noblenara/odom /noblenara/imu/data \
     /tf /tf_static \
     /zed/zed_node/rgb/color/rect/image \
     /zed/zed_node/rgb/color/rect/camera_info \
     /zed/zed_node/depth/depth_registered \
     /noblenara/battery_status /noblenara/camera_usuario/compressed /map
   ```
4. **Parar o agente micro-ROS e desconectar o USB do ESP32** (`sudo systemctl stop microros-nara`), reproduzir o *rosbag* em `ROS_DOMAIN_ID=77` e subir a HMI em **Modo Sombra**:
   ```bash
   # Terminal 1 (replay do rosbag real):
   ROS_DOMAIN_ID=77 ros2 bag play <bag> --clock

   # Terminal 2 (HMI somente leitura; omita os 2 overrides NARA_CAMERA_* se main_zed for v4.x):
   NARA_CAMERA_RGB_TOPIC=/zed/zed_node/rgb/color/rect/image \
   NARA_CAMERA_INFO_TOPIC=/zed/zed_node/rgb/color/rect/camera_info \
   ./run_jetson.sh --shadow
   ```
   *(Para ativar também o adaptador opcional de portas MQTT `IoT-PedroPSS` em modo observação, acrescente `NARA_MQTT_DOORS_BROKER=mqtt://127.0.0.1:1883`.)*
5. **Validar evidências do Estágio 3:**
   - `curl -s http://127.0.0.1:8000/api/health` e `/api/state` confirmando `mode="real_chair"`, `shadow_mode=true`, `ros_domain_id=77` e tensão real de `/noblenara/battery_status` (sem `0%` falso).
   - `ros2 topic info -v /noblenara/cmd_vel` confirmando **zero publicadores da HMI**.
   - Inspecionar `nara-sim/evidence/maps/nara_shadow_audit.jsonl` e latências do `nara-pilot-q4` em 3 execuções repetidas do mesmo *rosbag*.

### 6.3 Passo C — Aplicar `docs/real-chair-patches/` nos 4 Estágios Obrigatórios de Bancada

Antes de remover `--shadow` na cadeira física, aplique os patches upstream sobre `GIPAR/noblenara@174db6c` e cumpra a sequência rigorosa sem pular estágios (detalhes completos em [`docs/real-chair-patches/README.md`](real-chair-patches/README.md) e [`CHECKLIST-BANCADA-OTTOBOCK-B400.md`](real-chair-patches/CHECKLIST-BANCADA-OTTOBOCK-B400.md)):

1. **Aplicação limpa dos patches em `GIPAR/noblenara`:**
   ```bash
   git checkout -b feat/cadeira-real-piso-seguranca 174db6c
   git apply --check /caminho/01-esp32-safety-floor.patch /caminho/02-jetson-ekf-tf-nav2-services.patch
   git apply /caminho/01-esp32-safety-floor.patch /caminho/02-jetson-ekf-tf-nav2-services.patch
   ```
   Compile e grave o firmware ESP32 com PlatformIO (`pio run`), reconstrua o pacote ROS 2 `smartwheelchair` (`colcon build`), reconstrua/recrie o container `main_zed` (`humble-v5.1.0` + `fastdds_profile.xml`) e reinstale os serviços `systemd`.
2. **Estágio 1 — Cavaletes, E-stop físico e queda da serial:** rodas suspensas, alavancas em *tração*, E-stop NF em `GPIO19` + corte físico 24 V das BTS7960 e bobinas dos freios eletromagnéticos; validar boot bloqueado sem botão, clamp `0,35 m/s` / `0,50 rad/s`, rejeição de `NaN`, watchdog `<= 0,3 s`, desconexão USB e ausência de processos órfãos `systemd`.
3. **Estágio 2 — Nav2 sem IA (cavaletes → sala vazia com lastro `60–80 kg`):** medir TFs `imu_link`/`zed_camera_link` com trena, verificar `ros2 action list` sem `/backup`, confirmar entrega DDS UDPv4 da ZED 2i dentro de `noblenara`, validar polígonos `SlowDown`/`Stop` com caixa de papelão (`5×`) e procedimento obrigatório de cancelar meta Nav2 antes de soltar o E-stop.
4. **Estágio 3 — `./run_jetson.sh --shadow` sobre *rosbag* real de 3 min:** validar percepção, grounding, bateria real, `nara-pilot-q4` e latência/recursos na Orin sem motores ligados.
5. **Estágio 4 — Corredor vazio com lastro morto (`60–80 kg`) + *spotter* no E-stop físico:** medir distância de frenagem a `0,35 m/s` (`<= 0,30 m`, 5 repetições), teste em rampa `<= 5%` (zero descida em *coast*), 10× testes de *brownout* com bateria cheia e a `~50%`, e 3 trajetos de `~10 m` com `NARA_CONFIRM_MOTION=1` ativo — sempre sem humano sentado até aprovação formal de protocolo próprio pela orientação do GIPAR.

---

## 7. Referências Cruzadas

- **Perfil e Runtime Real:** [`core/robot_profile.py`](../core/robot_profile.py), [`run_jetson.sh`](../run_jetson.sh), [`native/nara_fast_core/build_arm64.sh`](../native/nara_fast_core/build_arm64.sh), [`nara-sim/docker/Dockerfile.jetson-arm64`](../nara-sim/docker/Dockerfile.jetson-arm64)
- **Segurança, Grounding e Portas MQTT:** [`core/safety_bridge.py`](../core/safety_bridge.py), [`core/nara_pilot_contract.py`](../core/nara_pilot_contract.py), [`backend/agent/graph.py`](../backend/agent/graph.py), [`backend/mqtt_doors.py`](../backend/mqtt_doors.py)
- **Patches Upstream e Protocolo de Bancada:** [`docs/real-chair-patches/README.md`](real-chair-patches/README.md), [`docs/real-chair-patches/CHECKLIST-BANCADA-OTTOBOCK-B400.md`](real-chair-patches/CHECKLIST-BANCADA-OTTOBOCK-B400.md)
- **Relatório Científico IC (Gate G4):** [`docs/relatorio-ic-g4-2026-12.md`](relatorio-ic-g4-2026-12.md)
- **Nota Espelho no Cofre Obsidian:** `/home/aulo/ObsidianVault/Projetos-IA/NobleNARA-HMI/Arquitetura-Sim-para-Cadeira-Real.md`
