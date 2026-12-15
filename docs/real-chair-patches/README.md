# Patches para a cadeira real (GIPAR/noblenara)

Patches para o repositório [`GIPAR/noblenara`](https://github.com/GIPAR/noblenara), gerados contra `origin/development` no commit **`174db6c`** ("Resolvido problema da ESP32 não publicar"). São o pedido de PR do lado da cadeira: firmware do ESP32 e configuração da Jetson. A HMI da NARA (este repositório) não depende deles para compilar, mas **a cadeira real não deve rodar com a HMI antes desses patches estarem aplicados e validados** pelo [checklist de bancada](CHECKLIST-BANCADA-OTTOBOCK-B400.md). Para a visão ponta a ponta de como cada módulo da simulação (Gazebo 6 salas) mapeia sobre a Ottobock B400 / Jetson AGX Orin 64 GB, consulte o [**Guia Sim-to-Real (`docs/guia-sim-para-cadeira-real.md`)**](../guia-sim-para-cadeira-real.md).

| Patch | Arquivos upstream | Função |
|---|---|---|
| [`01-esp32-safety-floor.patch`](01-esp32-safety-floor.patch) | `nara-main/Circuito/ESP32/include/noblenara_config.h`, `nara-main/Circuito/ESP32/src/main.cpp` | Piso de segurança no firmware: teto de velocidade, rejeição de NaN/Inf, E-stop físico NF, watchdog que corta `MOTOR_EN`, `BatteryState.percentage = NAN`, reconexão segura do micro-ROS |
| [`02-jetson-ekf-tf-nav2-services.patch`](02-jetson-ekf-tf-nav2-services.patch) | `ekf.yaml`, `narawheelchair.xacro`, `nav2_params.yaml`, `navigate_to_pose_no_backup.xml` (novo), `navigate_through_poses_no_backup.xml` (novo), `nav2.launch.py`, `laser_filter.yaml`, `microros-nara.service`, `nara-vision.sh`, `Zed 2i/Dockerfile`, `Zed 2i/fastdds_profile.xml` (novo), `zed2i-nara.service` | EKF sem yaw falso, TF da IMU e da ZED, Nav2 com teto/footprint alinhados e **sem ré cega (`backup` removido)**, limpeza de processos órfãos no `systemd` + `After=nara-time.service`, ZED pinada em `humble-v5.1.0` e DDS UDPv4 entre containers |

Os dois patches mexem em arquivos diferentes e podem ser aplicados juntos ou separados.

## Como aplicar

```bash
git clone https://github.com/GIPAR/noblenara.git && cd noblenara
git checkout -b feat/cadeira-real-piso-seguranca 174db6c   # ou origin/development, se não mudou
git apply --check /caminho/01-esp32-safety-floor.patch /caminho/02-jetson-ekf-tf-nav2-services.patch
git apply /caminho/01-esp32-safety-floor.patch /caminho/02-jetson-ekf-tf-nav2-services.patch
git add -A && git commit -m "Piso de segurança do ESP32 + EKF/TF/Nav2/DDS para a cadeira real"
```

> [!NOTE]
> São diffs puros do `git diff` (sem cabeçalho de e-mail), então use `git apply`, não `git am`. `ekf.yaml` e `narawheelchair.xacro` usam CRLF no upstream e o patch mantém isso. Não converta as quebras de linha antes de aplicar.

### O que já foi verificado aqui

- `git apply --check --whitespace=error-all` em `01` isolado, `02` isolado e `01+02` juntos numa cópia limpa do `174db6c`: **saída 0, zero bytes no stderr**. `patch -p1 --fuzz=0 --dry-run` com **zero *fuzz* e zero *offset***.
- Depois de aplicar, a árvore fica byte a byte igual à árvore de trabalho usada para gerar os patches.
- O teste do próprio upstream `nara-main/Circuito/ESP32/tests/check_motor_outputs.py` continua passando (`38025 combinacoes`). O `callback_motorcontrol()` não foi alterado.
- O `main.cpp` com o patch compila com `g++ -std=gnu++17 -Wall -Wextra -fsyntax-only` usando *stubs* das APIs Arduino/micro-ROS. Os únicos avisos são as variáveis `velLeft`/`velRight`, que já não eram usadas no upstream.
- Um *harness* de host (ASan/UBSan) roda `setup()`/`loop()`/`callback_watchdog()`/`callback_battery()` de verdade e confere estes cenários: `battery_msg.percentage` em `NaN` no boot e após publicar bateria; E-stop desconectado não deixa a cadeira andar; rearme com teleop ainda diferente de zero continua travado; teto de velocidade (`0,35 m/s` e `0,50 rad/s`); NaN/Inf sem renovar watchdog; watchdog derruba `MOTOR_EN` e pula `callback_motorcontrol()`; E-stop apertado em movimento; queda da serial; 3 falhas parciais consecutivas em `create_entities()` seguidas de `destroy_entities()` sem *double-free* em `init_options.impl`/`support.clock`; reconexão exigindo comando novo.
- YAMLs carregam com `yaml.safe_load`, o xacro e as duas Behavior Trees XML sem `<BackUp/>` são XML válidos, `bash -n nara-vision.sh` passa e o `nav2_behaviors` (`behavior_server`) do ROS 2 Jazzy transiciona para `active` com `['spin', 'drive_on_heading', 'wait']` e `max_rotational_vel = 0.50`.

> [!WARNING]
> Ainda **falta** compilar com o PlatformIO (`espressif32 @ 6.10.0`, micro-ROS Jazzy) e testar no hardware. Rode `pio run` antes de gravar e siga o checklist na ordem.

---

## Patch 01: piso de segurança do ESP32

O ESP32 é a última camada antes da ponte H. Tudo o que vem de cima (teleop, Nav2, HMI/LLM) pode errar. O firmware não pode.

### `include/noblenara_config.h`

| Linha upstream | Mudança | Motivo |
|---|---|---|
| 69 (seção micro-ROS) | `MICRO_ROS_RECONNECT_INTERVAL_MS 500`, `MICRO_ROS_PING_INTERVAL_MS 200` | Intervalos da máquina de estados do agente: ping a cada 500 ms enquanto a Jetson não responde e ping de vida a cada 200 ms já conectado |
| 88 | `CMD_TIMEOUT_MS` **500 → 300** | Nav2 e `teleop_keyboard.py` publicam a 20 Hz (50 ms). Com 300 ms cabem 6 mensagens perdidas antes do corte, e a cadeira anda no máximo ~10 cm "às cegas" a 0,35 m/s |
| nova seção | `MAX_LINEAR_VEL_MPS 0.35f`, `MAX_ANGULAR_VEL_RADPS 0.50f` | Teto físico. A roda mais rápida fica em 0,35 + 0,50 × 0,51/2 ≈ 0,48 m/s |
| nova seção | `#ifndef ESTOP_PIN` → **`19`** | Veja a escolha do pino abaixo |
| nova seção | `#ifndef ESTOP_RELEASE_HOLD_MS` → `500` | Tempo que o botão precisa ficar rearmado antes de destravar |

**Escolha do `ESTOP_PIN` (GPIO19).** Pinos ocupados no upstream e na PCB `placa_nara.kicad_pcb`: encoders 32/33/34/35, motores 14/23(EN)/25/26/27, bateria 12/13 (e trilha em 18 na PCB), I2C do MPU6050 21/22 (padrão do `Wire`) e serial 1/3. Ficaram de fora os pinos de *strapping* (0, 2, 5, 12, 15), os só-entrada 34–39 (não têm pull-up interno) e os do ADC2. O GPIO19 está livre no esquemático/PCB (`unconnected-(U1-GPIO19-Pad25)`) como digital puro com pull-up interno. Para trocar, use `build_flags = -DESTOP_PIN=<gpio>` no `platformio.ini`, sem editar o código.

**Ligação:** botão **normalmente fechado (NF)** entre `ESTOP_PIN` e GND.
- Botão fechado (operação) → pino em LOW.
- Botão apertado **ou fio rompido/solto** → o pull-up leva o pino a HIGH → **parada travada**.

> [!IMPORTANT]
> Isso é *fail-safe* de propósito: **sem o botão ligado, a cadeira não anda.** Para testar só em cavaletes sem o botão, faça um jumper GPIO19–GND e anote no diário de bancada. Com cabo longo, coloque um pull-up externo de 4,7 kΩ para 3V3 e 100 nF para GND no pino. Ruído só pode causar paradas falsas, nunca impedir uma parada.

### `src/main.cpp`

| Trecho upstream | Mudança |
|---|---|
| `callback_cmd_vel` (L121–131) | Se `linear.x` ou `angular.z` não for finito, zera todos os alvos e **retorna sem renovar o watchdog**. Assim um fluxo só de lixo vence o timeout e corta a ponte. Comandos válidos passam por clamp em `±MAX_LINEAR_VEL_MPS` / `±MAX_ANGULAR_VEL_RADPS` **antes** da cinemática diferencial. A telemetria `command_*` passa a mostrar o valor já limitado |
| `callback_battery` (L345) + `setup()` (L568) | Define **`battery_msg.percentage = NAN`** (convenção ROS 2 `sensor_msgs/BatteryState`: `NaN` = SOC não medido). No upstream, `sensor_msgs__msg__BatteryState__init` zerava `percentage = 0.0f`, fazendo uma bateria carregada de ~25,2 V parecer `0% · Depletada` |
| novo `motors_safe_stop()` | Zera os alvos, `pidLeft/Right.Reset()`, coloca as 4 saídas MCPWM em LOW, faz **`digitalWrite(MOTOR_EN, LOW)`** e zera `target_mps`/`applied_pwm_pct` da telemetria para ela não mostrar um PWM que não está mais aplicado |
| novo `poll_estop()` | Pino em HIGH: trava (`estop_latched`) e para na hora. Para destravar, o botão precisa ficar fechado por `ESTOP_RELEASE_HOLD_MS` (500 ms) **e** o último comando tem que ser zero (ou o fluxo de `cmd_vel` já ter vencido). Isso segura um teleop contínuo que continuou acelerando, **mas NÃO substitui cancelar uma meta ativa do Nav2 antes de soltar o botão** (veja o alerta abaixo!) |
| `callback_watchdog` (L393–416) | `safe_stop = watchdog_active \|\| estop_latched \|\| !command_received`. Com `safe_stop`, chama `motors_safe_stop()` e **não chama `callback_motorcontrol()`**. Isso corrige o bug da **L412**: no upstream, o controle rodava logo depois do corte do watchdog e voltava a escrever duty nas MCPWM. `MOTOR_EN` só volta a HIGH com `!watchdog_active && !estop_latched && command_received`. Encoder, IMU e telemetria continuam publicando durante a parada |
| `setup()` L482–483 | Antes, `MOTOR_EN` ia para **HIGH** no boot. Agora vai para **LOW na primeira linha do `setup()`**, antes até da serial, e o `ESTOP_PIN` é configurado com `INPUT_PULLUP` |
| `setup()` L510–627 | Só a parte de memória (`__init` das mensagens, buffers, `frame_id`) continua no `setup()`. Sessão, nó, tópicos, serviço, timers e executor passam para `create_entities()`, que zera `init_options`/`support`/`executor` na entrada e confere o retorno de cada chamada com `RCCHECK`. `destroy_entities()` faz o caminho inverso e **volta a zerar `init_options`, `support` e `executor` ao final** (em `rcl` Jazzy, `rcl_init_options_fini` não limpa `impl` e `rclc_support_fini` não reseta `support.clock`, o que daria *double-free* em reconexões com falha parcial) |
| `loop()` L630–632 | `rclc_executor_spin_some` de uma linha vira a máquina de estados padrão do micro-ROS: `WAITING_AGENT → AGENT_AVAILABLE → AGENT_CONNECTED → AGENT_DISCONNECTED`, com `rmw_uros_ping_agent(100, 1)`. **Fora de `AGENT_CONNECTED` o executor não roda, então o timer do watchdog também não.** Por isso o `loop()` força `motors_safe_stop()` nesses estados e lê o E-stop em toda volta. Se a serial cair, `MOTOR_EN` vai a LOW no ping seguinte (≤ ~300 ms), antes mesmo do timeout de comando. Quando o agente da Jetson reinicia, as entidades são recriadas e a ponte só volta depois de um `cmd_vel` **novo**. O `spin_some` caiu de 100 ms para 10 ms para reduzir a latência do E-stop por software |

> [!CAUTION]
> **1. Sempre cancele qualquer meta ativa do Nav2 ANTES de soltar/destravar o E-stop físico.** Se a meta do Nav2 continuar ativa, dois mecanismos do próprio Nav2 zeram ou pausam `cmd_vel` e satisfazem `last_cmd_is_zero || stream_expired` do `poll_estop()`: (a) quando o *spotter* entra no polígono `Stop` (`0,20 m` à frente / `0,10 m` ao lado) para girar o botão cogumelo, o `collision_monitor` publica `Twist(0, 0)`, destravando o `estop_latched` em 500 ms — no instante em que o *spotter* se afasta, o MPPI volta a mandar `0,35 m/s`; (b) após `7,0 s` sem deslocamento na odometria, o `SimpleProgressChecker` aborta o `FollowPath`, publica `Twist(0, 0)` e pausa `cmd_vel` por `> 300 ms`, destravando o `estop_latched` logo antes de o `bt_navigator` acionar recuperação (`spin`) e retentar o `FollowPath`.
>
> **2. O E-stop por GPIO é uma camada de software, não substitui o corte físico.** O mesmo botão (ou um segundo contato NF dele) **precisa abrir a alimentação de potência das BTS7960** (contator/relé em série com os 24 V do motor). O firmware pode travar, o ESP32 pode resetar com o pino em estado indefinido, e a BTS7960 pode ter um MOSFET em curto.

### Decisão para o GIPAR: *coast* × freio dinâmico

Com `MOTOR_EN LOW` as BTS7960 ficam em alta impedância e o motor **gira livre (*coast*)**. Com `EN HIGH` e os dois PWM em LOW, os dois MOSFETs de baixo conduzem e o motor fica em **curto (freio dinâmico)**. Os patches seguem o pedido e cortam `EN`. Numa rampa, porém, a cadeira em *coast* desce sozinha, **a menos que o freio eletromagnético da B400 esteja engatado** (próxima seção). Se isso não for garantido, considerem uma parada em duas fases: freio dinâmico por ~300–500 ms e depois `EN LOW`. Validem isso no estágio 4 do checklist.

### Freio eletromagnético de estacionamento da Ottobock B400

A B400 sai de fábrica com freios eletromagnéticos nos motores, do tipo *fail-safe*: a mola aplica o freio e a bobina energizada solta. Neste retrofit (BTS7960 no lugar da eletrônica original), **confiram na cadeira**:

1. **Alavancas de roda livre (desbloqueio manual)** em posição de *tração*. Em roda livre o freio fica mecanicamente desengatado e a cadeira **não tem freio nenhum** quando `MOTOR_EN` cai.
2. **Quem alimenta as bobinas dos freios?** Se os 24 V das bobinas vêm direto da bateria, o freio nunca engata com a cadeira ligada. O recomendado é alimentar as bobinas por um relé **em série com o laço NF do E-stop**, de preferência também comandado pelo ESP32 (soltar o freio só com `motors_enabled`). Assim, E-stop, falta de energia ou ESP32 resetado engatam o freio.
3. Engatar o freio a 0,35 m/s dá uma parada brusca. Meçam a distância de frenagem com lastro (estágio 4) antes de qualquer pessoa sentar na cadeira.
4. Os pinos/conectores do freio no chicote original da B400 têm que ser conferidos no manual de serviço da Ottobock. **Não liguem pela cor do fio.**

---

## Patch 02: Jetson (EKF, TF, Nav2, serviços)

| Arquivo (linha upstream) | Mudança | Motivo |
|---|---|---|
| `config/ekf.yaml` (L29) | `imu0_config[5]` (yaw absoluto) **`true → false`**. `vyaw` (L31) continua `true` | O MPU6050 não tem magnetômetro e o ESP32 não preenche `orientation` (`orientation_covariance[0] = -1`). Fundir esse campo vazio prende ou derruba o yaw do EKF. O `imu0_relative: true` fica, já que não tem efeito sem orientação fundida |
| `urdf/narawheelchair.xacro` (depois de L176 e L190) | Links `imu_link` e `zed_camera_link`, mais as juntas fixas `imu_joint`/`zed_camera_joint` em `base_link` | O ESP32 publica a IMU com `frame_id = "imu_link"`, mas esse frame não existia no URDF, e o `robot_localization` **descarta** mensagens sem TF até `robot_footprint`. `zed_camera_link` é a raiz que o `zed_wrapper` usa para pendurar `zed_camera_center`/`zed_left_camera_frame`/`zed_left_camera_frame_optical` (nome no `zed-ros2-wrapper` v5.x / ZED SDK 5.1; em v4.x chamava-se `zed_left_camera_optical_frame`). Esses filhos **não** são declarados aqui, para nenhum frame ter dois pais. **As posições são provisórias** (IMU `0 0 0.30`, ZED `0.45 0 0.80` em relação a `base_link`): é preciso medir com trena (checklist, estágio 2) |
| `config/nav2_params.yaml` (L35, L189–200, L244–248), `launch/nav2.launch.py` (L95, L118) e novos `config/navigate_to_pose_no_backup.xml` / `navigate_through_poses_no_backup.xml` | Remove `"backup"` de `behavior_plugins`, limita `spin` a **`max_rotational_vel: 0.50`** / `min_rotational_vel: 0.20`, aponta `bt_navigator` para BTs sem `<BackUp/>` e configura `behavior_server` antes do `bt_navigator` | O encosto da cadeira oclui o RPLiDAR 2D traseiro e a ZED 2i só enxerga para frente: qualquer recuperação `BackUp` daria ré às cegas no cone cego (mesmo com `vx_min: 0.0` no MPPI!). As duas BTs sem `<BackUp/>` e a ordem `behavior_server → bt_navigator` evitam que o `bt_navigator` falhe em `on_configure` procurando o action server `/backup` |
| `config/nav2_params.yaml` (L45, L86) | Footprint `[[-0.2,-0.3],[-0.2,0.3],[0.85,0.3],[0.85,-0.3]]` → **`[[-0.21,-0.33],[-0.21,0.42],[0.97,0.42],[0.97,-0.33]]`** nos dois costmaps | Mesmo `FOOTPRINT = (-.21, .97, -.33, .42)` do `nara_safety.py` da HMI (eixo de tração `robot_footprint`). O lado +y é maior por causa do joystick |
| `config/nav2_params.yaml` (L155, L157) | MPPI `vx_max 1.0 → 0.35`, `wz_max 0.8 → 0.50` | Iguais ao teto do firmware. Sem isso, o MPPI planeja trajetórias que o ESP32 vai cortar, e a cadeira não segue o caminho planejado |
| `config/nav2_params.yaml` (L221–236) | `collision_monitor`: círculos `SlowDown` 0,6 m / `Stop` 0,4 m → **polígonos** | Os círculos ficam centrados no eixo de tração e caem **dentro** da cadeira, cuja frente está a 0,97 m. Nunca viam nada à frente do apoio de pés. Os novos polígonos são: `Stop` = footprint + 0,20 m à frente e 0,10 m nos lados/trás; `SlowDown` = footprint + 0,50 m à frente e 0,20 m nos lados/trás |
| `config/laser_filter.yaml` (L7–11) | Caixa do `LaserScanBoxFilter` `-0.20..0.85 × ±0.35` → `-0.21..0.97 × -0.35..0.42` | Com o footprint maior que a caixa, o apoio de pés e o joystick apareceriam como obstáculo **dentro** do footprint e o Nav2 nunca planejaria. É consequência direta de harmonizar o footprint |
| `Services/microros-nara.service` (L4, L8) | `After=docker.service nara-time.service`, `ExecStartPre`/`ExecStop` com `pkill -f micro_ros_agent`, `-e ROS_DOMAIN_ID=77 -e FASTRTPS_DEFAULT_PROFILES_FILE=/microros_ws/fastdds_profile.xml` e `exec ros2 run` | `docker exec` não roda o `/ros_entrypoint.sh` nem mata o processo dentro do container quando o cliente do host recebe SIGTERM: sem `ExecStop`, `systemctl stop microros-nara` deixava o `micro_ros_agent` vivo segurando `/dev/esp_nara` e encaminhando `cmd_vel` aos motores! `After=nara-time.service` evita salto de relógio após o `rmw_uros_sync_session` |
| `Services/nara-vision.sh` (L57–60) | Caminho `src/smartwheelchair/scripts/tablet_cam_node.py` → **`/noblenara_ws/tablet_cam_node.py`** e `-e FASTRTPS_DEFAULT_PROFILES_FILE=…` | O `Dockerfile` do noblenara faz `COPY tablet_cam_node.py .` com `WORKDIR /noblenara_ws`, e o caminho antigo não existe na imagem |
| `Container/Zed 2i/Dockerfile` (L17 e antes de L32) + `fastdds_profile.xml` (novo, cópia do perfil do noblenara) | Fixa `git clone -b humble-v5.1.0`, `COPY fastdds_profile.xml`, `ENV FASTRTPS_DEFAULT_PROFILES_FILE=/home/Zed/fastdds_profile.xml`, `ENV ROS_DOMAIN_ID=77` | Fixa a versão compatível com o ZED SDK 5.1 da imagem base (`stereolabs/zed:5.1-devel-jetson-jp6.1.0`) e ROS 2 Humble, e força FastDDS UDPv4 para o `main_zed` (Humble) conversar com o `noblenara` (Jazzy) sem depender de `/dev/shm` |
| `Services/zed2i-nara.service` (L4, L8) | `After=docker.service nara-time.service`, `ExecStartPre`/`ExecStop` com `pkill -f "zed_wrapper\|zed_state_publisher"`, `-e ROS_DOMAIN_ID=77 -e FASTRTPS_DEFAULT_PROFILES_FILE=…`, `exec ros2 launch` e `publish_tf:=false publish_map_tf:=false` | Sem `ExecStartPre`/`ExecStop`, um `restart`/`stop` deixava o `zed_wrapper` antigo vivo segurando acesso exclusivo USB/Argus da ZED 2i. `publish_tf/publish_map_tf:=false` impede a ZED de publicar um segundo pai para `zed_camera_link` (quem publica `odom → robot_footprint` é o EKF) |

> [!IMPORTANT]
> **1. Caminho do perfil FastDDS:** aponta para **`/microros_ws/fastdds_profile.xml`**, e não para `/noblenara_ws/fastdds_profile.xml`. O `Dockerfile` do noblenara faz `COPY fastdds_profile.xml /microros_ws/` e o entrypoint/.bashrc já exportam esse caminho. Em `/noblenara_ws/` o arquivo **não existe**, e o FastDDS cairia de volta nos transportes padrão (com SHM) sem avisar.
>
> **2. Nomes de tópicos e frame óptico no ZED SDK 5.1 (`zed-ros2-wrapper` `humble-v5.1.0`):** na série v5.x a Stereolabs renomeou os tópicos RGB retificados e o frame óptico (em relação à v4.x):
> - RGB retificado: `/zed/zed_node/rgb/color/rect/image` (em v4.x era `/zed/zed_node/rgb/image_rect_color`)
> - `CameraInfo` RGB: `/zed/zed_node/rgb/color/rect/camera_info` (em v4.x era `/zed/zed_node/rgb/camera_info`)
> - Profundidade registrada: `/zed/zed_node/depth/depth_registered` (inalterado)
> - Frame óptico esquerdo: `zed_left_camera_frame_optical` (em v4.x era `zed_left_camera_optical_frame`; a raiz `zed_camera_link` no xacro é igual nas duas)
>
> Ao subir a HMI com `./run_jetson.sh` sobre um `main_zed` rodando `zed-ros2-wrapper` v5.x, passe os overrides de tópico:
> ```bash
> NARA_CAMERA_RGB_TOPIC=/zed/zed_node/rgb/color/rect/image \
> NARA_CAMERA_INFO_TOPIC=/zed/zed_node/rgb/color/rect/camera_info \
> ./run_jetson.sh --shadow
> ```
> Confira sempre com `ros2 topic list | grep zed_node` qual convenção a imagem instalada na Jetson está publicando.

**Depois de aplicar o patch 02 na Jetson:**
1. `colcon build` do `smartwheelchair` dentro do `noblenara` (ou rebuild da imagem), porque `config/` (incluindo `navigate_*_no_backup.xml`), `launch/` e `urdf/` são instalados em `/noblenara_ws/install/smartwheelchair/share/smartwheelchair/`.
2. **Rebuild da imagem do ZED e recriação do container `main_zed`** (`docker rm -f main_zed` e o mesmo `docker run` que vocês já usam, com `--runtime nvidia`, `--net=host`, `--privileged` etc.). `ENV` e `COPY` só valem para containers novos, e o comando `docker run` não está no repositório.
3. `sudo cp Services/*.service /etc/systemd/system/ && sudo cp Services/nara-vision.sh /usr/bin/ && sudo systemctl daemon-reload && sudo systemctl restart microros-nara zed2i-nara tablet-nara`.
4. Na HMI, `run_jetson.sh` usa `ROS_DOMAIN_ID=77` e o perfil UDPv4 `nara-sim/config/dds_udp.xml`, compatível com esses perfis.

### Riscos conhecidos que ficaram fora destes patches

- `WheelTelemetry.msg` não tem campo explícito de E-stop. Hoje o estado aparece de forma indireta (`target_mps = 0`, `applied_pwm_pct = 0`, `watchdog_active` falso). Um `bool estop_latched` exige recompilar `noblenara_interface` sincronizadamente nos dois lados (`extra_packages/` do ESP32 e `src/noblenara_interface` da Jetson), por isso ficou como próximo passo.
- O `camera_name` da ZED segue o padrão do `zed_camera.launch.py` para `camera_model:=zed2i` (confira com `ros2 topic list | grep zed`; se aparecer prefixo `/zed2i/zed_node/...` em vez de `/zed/zed_node/...`, passe `camera_name:=zed` no `zed2i-nara.service` ou ajuste `NARA_CAMERA_*_TOPIC`).

### Bateria do RTC (moeda) da Jetson

O `doc/Tutoriais/services.md` do upstream já registra que **o RTC da placa está sem bateria**. O `sync_nara_time.sh` contorna isso acertando a hora pelo cabeçalho HTTP do Google ou, sem internet, **fixando `Wed Apr 29 12:00:00 2026`** a cada boot. Consequências na cadeira real:

- O patch 02 já adiciona `After=docker.service nara-time.service` em `microros-nara.service` e `zed2i-nara.service` para que o `rmw_uros_sync_session` do ESP32 não ocorra antes do salto de `date -s` no boot. Ainda assim, se a rede cair no boot e voltar minutos depois com NTP/usuário ajustando a hora em voo, o EKF e o TF verão mensagens "do futuro/passado" (`extrapolation`, IMU descartada).
- Todo boot offline grava rosbags com a mesma data (`29/04/2026`), o que bagunça a rastreabilidade do estágio 3.

**Ação:** trocar/instalar a bateria do RTC (moeda de lítio com cabo de 2 pinos no conector RTC da *carrier board*; confiram modelo e polaridade no manual da carrier). Depois, `sudo hwclock -w` com a hora certa e `timedatectl` mostrando `RTC time` coerente após desligar da tomada.

---

## Validação física

Siga **[`CHECKLIST-BANCADA-OTTOBOCK-B400.md`](CHECKLIST-BANCADA-OTTOBOCK-B400.md)** na ordem: (1) cavaletes + E-stop + queda da serial → (2) Nav2 sem IA → (3) `run_jetson.sh --shadow` sobre rosbag real → (4) corredor vazio com lastro e *spotter*. **Não pule estágio.**

---

## Próxima evolução (Fase 2 — Percepção `YOLOE-11s-seg` & `nara-pilot-v2` na Orin 64 GB)

Estes dois patches (`01` e `02`) permanecem inalterados e suficientes como piso de segurança de base para a **Fase 2**, que atua exclusivamente no lado da HMI/Jetson (ver detalhamento completo em [`docs/guia-sim-para-cadeira-real.md`](../guia-sim-para-cadeira-real.md)):

- **Percepção v2 (`nara_open_vocab_perception.py` + `tools/export_yoloe_tensorrt.sh`, benchmark `data/eval/perception_v2_benchmark.json`):** `OpenVocabSegDetector` (22 classes acessíveis *open-vocab* com *fallback* offline para `YOLOX-s`) + fusão geométrica RGB-D (`21,75 ms` / `45,98 FPS` CPU; `yolo11n.pt` `42,55 ms`; `yolox_s.onnx` `115,99 ms`). Em **cenas 3D sintéticas calibradas (offline)**, o interior de máscara reduziu o MAE de profundidade sob oclusão de `313,06 cm` (bbox legado) para **`0,01 cm`** (`12` cenas), rampas NBR 9050 (`12` cenas, incl. descendentes `-8,33%` e `-12,0%`) obtiveram **`0,009%`** MAE e `100%` acurácia, corrimãos (`6` corrimãos + `8` negativas incl. parede com *dropouts* `NaN` estéreo) alcançaram `100%` P/R/F1 (`0,88 cm` MAE) e passabilidade de portas (`0,65–1,20 m`, vidro e bloqueio humano) obteve `100%` (`0,0 cm` MAE, **`authorizes_motion = False`**). Separadamente, nos **3 *fixtures* reais gravados no Gazebo (`.npz`)**, mediu `1,809 m` (`door_inner_jamb_rgbd.npz`), `1,860 m` / `1,867 m` (`door_oblique_jamb_rgbd.npz`) e **`0` portas abertas** (*fail-closed*) em `frontal_glass_door_rgbd.npz`. A compilação do engine TensorRT FP16 (`tools/export_yoloe_tensorrt.sh`) na Orin 64 GB ocorre no **Estágio 3** (`./run_jetson.sh --shadow` sobre *rosbag* real).
- **Orquestração Cognitiva v2 (`nara-pilot-v2-q4` + Grounding Gate v2, benchmark zero-leakage `N = 140` em `data/finetune/eval_6room_v2_*.json`):** no Ollama local ao vivo, `nara-pilot-v2-q4` (Modelfile v2 calibrado sobre pesos `nara-pilot-q4` + `enforce_grounding_gate` v2; re-treino QLoRA/BF16 pronto em `NARA_Pilot_Colab_Ultra_FineTuning.ipynb`) elevou `JGA` de `70,71%` (`q4` raw) para **`87,86%`** (`+17,14 pp`, $p = 3{,}47\times 10^{-4}$), `LMA` de `53,03%` para **`77,94%`**, `MWMA` para **`100,0%`**, reduziu `FGR` de `41,67%` para **`5,00%`** (`-36,67 pp`, $p = 4{,}77\times 10^{-6}$), obteve **`100,0% JGA / 0,0% FGR`** em `real_chair_safety` e **`0,0%`** de movimento unilateral sob `NARA_CONFIRM_MOTION=1`.
- **Simulação 6 salas ao vivo & HMI E2E (`data/eval/sim_6room_live_e2e.json`):** `verify_6room_gazebo_live.py` validou ao vivo as `6` salas, `7/7` portas articuladas (`9/9` juntas), streams RGB-D/LiDAR/TF e `DoorVisionDetector` (`119,55 ms`); `check_real_chair_hmi_e2e.cjs` passou `4/4` cenários Playwright Chromium (`sim`, `real_chair + confirm_motion`, `real_chair + shadow_mode`, `EN` i18n) em `3,03 s` com `0` erros de página/console, pílula superior `Modo sombra`, `.chat-stop-banner = 0` e contraste hover `12,32:1` WCAG AAA.
