# Checklist de bancada: Ottobock B400 + NARA (cadeira real)

Pré-requisito: patches [`01-esp32-safety-floor.patch`](01-esp32-safety-floor.patch) e [`02-jetson-ekf-tf-nav2-services.patch`](02-jetson-ekf-tf-nav2-services.patch) aplicados sobre `GIPAR/noblenara@174db6c`, firmware compilado com `pio run` e gravado, `smartwheelchair` reconstruído com `colcon build`, imagem do ZED reconstruída/container `main_zed` recriado e unidades `systemd` instaladas (veja o [README](README.md)).

**Regras para todos os estágios**
- Um estágio só começa quando **todos** os itens do anterior estiverem marcados. Se qualquer item falhar, a cadeira volta para os cavaletes e o estágio recomeça do zero.
- Sempre com duas pessoas: um operador (Jetson/teleop) e um *spotter* com a mão no **E-stop físico**.
- **Regra de ouro ao acionar o E-stop com Nav2/HMI ativos:** **CANCELE qualquer meta ativa do Nav2 (ou acione PARAR na HMI) ANTES de girar/soltar o botão cogumelo do E-stop físico.** Nunca solte o E-stop com uma meta do Nav2 pendente.
- Anote data, commit do firmware (`git rev-parse --short HEAD`), tensão da bateria e quem estava presente no diário de bancada.
- Ninguém senta na cadeira em nenhum destes estágios. O "usuário" é lastro morto.

---

## Estágio 1: cavaletes, E-stop físico e queda da serial

Rodas motrizes **suspensas** (cavaletes sob o chassi, rodas sem tocar o chão), alavancas de roda livre em *tração*.

**Fiação (cadeira desligada)**
- [ ] E-stop **NF** entre `GPIO19` (ou o `ESTOP_PIN` configurado) e GND do ESP32. Com o multímetro: contato fechado com o botão solto, aberto com ele apertado.
- [ ] Um segundo contato NF do mesmo botão (ou contator comandado por ele) **abre os 24 V de potência das BTS7960**. Botão apertado = zero volt na entrada de potência das pontes.
- [ ] Bobinas do **freio eletromagnético da B400** alimentadas através do laço do E-stop (botão apertado ⇒ bobina sem tensão ⇒ freio engata). Registre como estava antes.
- [ ] Bateria do RTC da Jetson instalada; `timedatectl` coerente depois de desligar da tomada (ou anote que ainda não foi trocada e confirme `After=nara-time.service` em `systemctl show microros-nara zed2i-nara -p After`).

**Boot e E-stop**
- [ ] Ligar **sem** o botão conectado (fio solto): a cadeira **não anda** com teleop. `MOTOR_EN` (GPIO23) medido em **0 V**.
- [ ] Botão ligado e solto, Jetson com `microros-nara` ativo: `ros2 topic hz /noblenara/odom` em ~50 Hz, `/noblenara/wheel_telemetry` publicando e `ros2 topic echo --once /noblenara/battery_status` mostrando `voltage` (~24–26 V) e **`percentage: .nan`** (nunca `0.0`).
- [ ] Teleop a 0,2 m/s: as rodas giram para frente e `MOTOR_EN` vai a 3,3 V.
- [ ] Teleop pedindo **1,0 m/s**: `command_linear_mps` na telemetria = **0,35**. Pedindo 2,0 rad/s: `command_angular_radps` = **0,50**.
- [ ] Publicar NaN: `ros2 topic pub --once /noblenara/cmd_vel geometry_msgs/msg/Twist "{linear: {x: .nan}}"`: as rodas param e nada trava/reinicia.
- [ ] **E-stop apertado com as rodas girando:** param na hora, `MOTOR_EN` = 0 V, potência cortada, freio engatado (tente girar a roda com a mão).
- [ ] Soltar o botão **com o teleop contínuo ainda acelerando**: a cadeira **continua parada**. Só volta depois de zerar o teleop e mandar comando de novo.
- [ ] Soltar o botão com o teleop zerado: volta a responder após ~0,5 s.

**Watchdog e serial**
- [ ] Matar o teleop (Ctrl+C) com as rodas girando: param em **≤ 0,3 s** (`watchdog_active = true`, `MOTOR_EN` = 0 V).
- [ ] **Puxar o cabo USB do ESP32** com as rodas girando: param em **≤ 0,3 s**. Recolocar: o agente reconecta sozinho e a cadeira **não** se move até chegar um comando novo.
- [ ] Se o ESP32 for alimentado **só** pelo USB, puxar o cabo também desliga a placa, e aí `MOTOR_EN` fica flutuando. Confirmar que as BTS7960 desabilitam sozinhas nesse caso: resistor de *pull-down* de 10 kΩ de `MOTOR_EN` para GND, medindo 0 V com o ESP32 sem energia.
- [ ] `sudo systemctl restart microros-nara` com as rodas girando: param; depois do restart o ESP32 reconecta sem precisar apertar o botão de reset da placa.
- [ ] `docker exec noblenara pgrep -fc micro_ros_agent` = **1** depois de 3 restarts seguidos, e **0** após `sudo systemctl stop microros-nara` (confirma que `ExecStop` encerra o agente dentro do container). Reative com `sudo systemctl start microros-nara`.
- [ ] `sudo systemctl restart zed2i-nara` 2× seguidas: `docker exec main_zed pgrep -fc zed_wrapper` = **1** (sem processo órfão prendendo a câmera).
- [ ] Desligar e ligar a Jetson inteira com o ESP32 alimentado: nenhum movimento durante o boot.

---

## Estágio 2: Nav2 sem IA (cavaletes → piso vazio)

HMI **desligada**. Só a pilha upstream: `chair.launch.py` + `nav2.launch.py`.

**TF, ações e sensores (ainda em cavaletes)**
- [ ] Medir com trena a posição da placa ESP32/MPU6050 e da ZED 2i em relação a `base_link` (0,25395 m à frente do eixo de tração) e corrigir `imu_joint`/`zed_camera_joint` no xacro (seguido de `colcon build`). Os valores do patch são **provisórios**.
- [ ] `ros2 run tf2_tools view_frames`: árvore única `map → odom → robot_footprint → base_link → {hokuyo_link, imu_link, zed_camera_link → zed_camera_center → … → zed_left_camera_frame_optical}` (`zed_left_camera_frame_optical` no `zed-ros2-wrapper` v5.x / ZED SDK 5.1; `zed_left_camera_optical_frame` apenas se a imagem antiga ainda for v4.x), nenhum frame com dois pais.
- [ ] `ros2 action list` (dentro do container `noblenara`): `/backup` **não** existe; aparecem `/spin`, `/drive_on_heading`, `/wait`, `/navigate_to_pose` e `/follow_path`. `ros2 param get /behavior_server max_rotational_vel` = **`0.5`**.
- [ ] `ros2 topic echo /diagnostics` do EKF sem aviso de TF da IMU. Girar a cadeira suspensa com a mão: `/odometry/filtered` acompanha o yaw e **não deriva** com a cadeira parada (5 min).
- [ ] RViz: footprint `[-0.21..0.97] × [-0.33..0.42]` cobre o apoio de pés e o joystick; nenhum ponto do `/noblenara/scan_filtered` dentro dele.
- [ ] Parede a 1,00 m (trena) aparece a 1,00 m ± 3 cm no scan e na nuvem da ZED (`zed_left_camera_frame_optical` em v5.x / `zed_left_camera_optical_frame` em v4.x).
- [ ] Conferir tópicos reais da ZED **dentro do container `noblenara`** com `ros2 topic list | grep zed_node` e validar taxa (`ros2 topic hz`): no ZED SDK 5.1 (`zed-ros2-wrapper` `humble-v5.1.0`), RGB retificado é **`/zed/zed_node/rgb/color/rect/image`**, `CameraInfo` é **`/zed/zed_node/rgb/color/rect/camera_info`** e profundidade é **`/zed/zed_node/depth/depth_registered`** (em v4.x eram `/zed/zed_node/rgb/image_rect_color` e `/zed/zed_node/rgb/camera_info`). Isso comprova que o DDS UDPv4 Humble↔Jazzy está entregando frames reais entre containers.

**No chão, sala vazia (≥ 5 × 5 m), lastro de 60–80 kg preso ao assento**
- [ ] Meta de 3 m em linha reta: a velocidade medida (`/odometry/filtered`) nunca passa de **0,35 m/s**, nem a angular de **0,50 rad/s** (nem de `0,0 m/s` para trás: zero ré autônoma).
- [ ] Caixa de papelão (≥ 40 cm de altura) entrando no polígono `SlowDown` desacelera, e no `Stop` (0,20 m à frente do apoio de pés) **para** antes de tocar. Repetir 5×.
- [ ] Meta "impossível" (dentro de um obstáculo): o Nav2 aborta sem oscilar contra a parede e **sem executar nenhuma recuperação de ré (`BackUp`)**.
- [ ] **Procedimento obrigatório de E-stop durante navegação Nav2:**
  1. Com a cadeira navegando até uma meta, aperte o E-stop físico: ela para na hora (`MOTOR_EN = 0 V`, freio engatado).
  2. **CANCELE a meta ativa do Nav2 no terminal/RViz ANTES de girar/soltar o botão do E-stop** (confirme no log do `bt_navigator` que a meta foi cancelada). *Por quê:* se a meta continuar ativa, o *spotter* dentro do polígono `Stop` faz o `collision_monitor` emitir `Twist(0, 0)` e, após 7 s parada, o `SimpleProgressChecker` aborta o `FollowPath` e pausa `cmd_vel` por `> 300 ms` — qualquer um dos dois satisfaz `last_cmd_is_zero || stream_expired` do `poll_estop()` e rearmaria a ponte em 500 ms, fazendo a cadeira arrancar assim que o *spotter* se afastasse ou o `bt_navigator` retentasse!
  3. Só com a meta cancelada, solte o E-stop físico e verifique que a cadeira permanece imóvel até uma nova meta ser enviada deliberadamente.

---

## Estágio 3: `run_jetson.sh --shadow` sobre rosbag real de 3 min

Objetivo: a HMI/LLM vê dados reais da cadeira e **não comanda nada**.

- [ ] Conferir os nomes exatos dos tópicos da ZED com `ros2 topic list | grep zed_node` e gravar ~3 min de uso real com teleop (corredor, uma porta, pessoas paradas). Para `zed-ros2-wrapper` v5.x (`humble-v5.1.0`):
  ```bash
  ros2 bag record \
    /noblenara/scan_filtered /noblenara/scan \
    /odometry/filtered /noblenara/odom /noblenara/imu/data \
    /tf /tf_static \
    /zed/zed_node/rgb/color/rect/image \
    /zed/zed_node/rgb/color/rect/camera_info \
    /zed/zed_node/depth/depth_registered \
    /noblenara/battery_status /noblenara/camera_usuario/compressed /map
  ```
  *(Se a imagem `main_zed` instalada ainda for v4.x, troque os dois tópicos RGB por `/zed/zed_node/rgb/image_rect_color` e `/zed/zed_node/rgb/camera_info`.)*
- [ ] Ao terminar a gravação, conferir com `ros2 bag info <bag>` que **todos** os tópicos gravados (incluindo RGB, `camera_info`, `depth_registered`, `scan_filtered` e `odometry/filtered`) têm contagem de mensagens **`> 0`**.
- [ ] **Agente micro-ROS parado** (`sudo systemctl stop microros-nara` → confirmar `docker exec noblenara pgrep -fc micro_ros_agent` = **0**) e cabo USB do ESP32 desconectado: fisicamente não há caminho até os motores.
- [ ] Rodar `ros2 bag play <bag> --clock` em `ROS_DOMAIN_ID=77`, e em paralelo subir a HMI em modo sombra com os overrides de tópico do ZED SDK 5.1 (v5.x):
  ```bash
  NARA_CAMERA_RGB_TOPIC=/zed/zed_node/rgb/color/rect/image \
  NARA_CAMERA_INFO_TOPIC=/zed/zed_node/rgb/color/rect/camera_info \
  ./run_jetson.sh --shadow
  ```
  O banner precisa mostrar **`SHADOW (somente observação, sem comandos de velocidade)`**.
- [ ] `ros2 topic info -v /noblenara/cmd_vel` e `/noblenara/cmd_vel/raw`: **nenhum publicador da HMI**.
- [ ] `curl -s http://127.0.0.1:8000/api/health` OK; perfil público com `mode=real_chair`, `shadow_mode=true`, `ros_domain_id=77`, e bateria exibindo a tensão real do bag (sem `0%` falso).
- [ ] Pedidos por voz/texto ("vá até a porta", "pare") geram plano/resposta coerente no log e no arquivo `nara_shadow_audit.jsonl`, **sem** executar movimento nem enviar metas ao Nav2. Anotar a latência de cada um.
- [ ] Rodar o mesmo bag 3 vezes: mesmas portas/objetos identificados (ou divergência explicada no diário).

---

## Estágio 4: corredor vazio com lastro morto + *spotter* no E-stop

Corredor interditado, sem pessoas no trajeto, **lastro morto** de 60–80 kg preso ao assento, *spotter* andando ao lado com a mão no E-stop. Bateria carregada no início, e o teste é repetido com a bateria em ~50 %.

- [ ] **Distância de frenagem por E-stop** a 0,35 m/s (fita no chão, 5 repetições): registrar média e máximo. **Critério: ≤ 0,30 m e sem a cadeira desviar de lado.** *(Sempre zerar o comando / cancelar qualquer meta antes de soltar o E-stop!)*
- [ ] Frenagem por **watchdog** (matar o teleop a 0,35 m/s) e por **queda da serial** (puxar o USB): registrar a distância de cada uma.
- [ ] Em rampa leve (se houver, ≤ 5 %): com E-stop apertado a cadeira **não desce** (freio engatado). Se descer em *coast*, **parar os testes** e resolver o freio (README, "*coast* × freio dinâmico").
- [ ] **Brownouts:** arrancada máxima + giro no lugar, 10×, com `ros2 topic echo /noblenara/battery_status` e o log do agente abertos. Nenhum reset do ESP32 (a `sequence` da `wheel_telemetry` não volta a 0), nenhuma reconexão do agente, Jetson sem `under-voltage`/`throttling` (`sudo tegrastats`).
- [ ] Repetir os brownouts com a bateria em ~50 %. Tensão mínima registrada em `battery_status.voltage`.
- [ ] Navegação Nav2 + HMI **com** `NARA_CONFIRM_MOTION=1` (fora do *shadow*, passando `NARA_CAMERA_RGB_TOPIC` e `NARA_CAMERA_INFO_TOPIC` se em ZED v5.x) por 3 trajetos de ~10 m: cada movimento só sai depois da confirmação explícita, e o E-stop interrompe qualquer um deles (lembrando de acionar PARAR na HMI / cancelar a meta antes de soltar o E-stop físico).
- [ ] Diário assinado pelo operador e pelo *spotter*, com as distâncias, as tensões e cada anomalia.

> [!CAUTION]
> Só depois dos quatro estágios completos, com o diário revisado pela orientação do GIPAR, pode-se pensar em teste com pessoa sentada. Esse teste vai ter protocolo próprio, que não está neste checklist.
