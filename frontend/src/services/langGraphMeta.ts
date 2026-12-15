export const LANGGRAPH_LABELS: Record<string, string[]> = {
  __start__: ['Entrada'],
  __end__: ['Pronto'],
  parse_intent: ['Entender', 'o pedido'],
  safety_guard: ['Conferir', 'segurança'],
  motion_executor: ['Mover', 'a cadeira'],
  vision_describer: ['Olhar', 'a câmera'],
  autonomous_explorer: ['Explorar', 'o ambiente'],
  map_3d_exporter: ['Exportar', 'o mapa'],
  generate_response: ['Responder', 'à pessoa'],
  query_map: ['Consultar', 'lugares'],
  observe_map: ['Registrar', 'uma imagem'],
  query_sensors: ['Consultar', 'sensores'],
  navigate_to_landmark: ['Ir até', 'um lugar'],
  navigate_to_place: ['Ir até', 'um cômodo'],
  resume_navigation: ['Retomar', 'navegação'],
  follow_corridor: ['Seguir corredor', 'Contar portas'],
  cross_door: ['Atravessar', 'uma porta'],
  approach_door: ['Aproximar', 'da porta'],
  assist_door: ['Auxiliar', 'na porta'],
  motion_gate: ['Confirmar', 'movimento'],
  CaptureContext: ['Capturar imagem', 'e posição'],
  ObjectDetector: ['Detectar', 'objetos / portas'],
  VLMExtract: ['Interpretar', 'a imagem'],
  GroundAndStore: ['Localizar', 'no mapa'],
  EvidenceGate: ['Conferir', 'evidências'],
  SynthesizePlace: ['Descrever', 'o lugar'],
  PersistObservation: ['Salvar', 'a observação'],
  PlacePolicy: ['Escolher', 'a tarefa'],
  SelectViewpoint: ['Escolher', 'onde observar'],
  InspectDoor: ['Verificar', 'a passagem'],
  DispatchGuard: ['Validar', 'o caminho'],
  DispatchNav2: ['Enviar meta', 'ao Nav2'],
};

export const LANGGRAPH_DESCRIPTIONS: Record<string, string> = {
  __start__: 'Ponto de entrada do grafo cognitivo após triagem determinística de parada de emergência.',
  __end__: 'Encerramento da rodada do supervisor com estado consolidado na memória da sessão.',
  parse_intent: 'O modelo local interpreta a conversa e propõe uma ferramenta com argumentos tipados, sem autoridade direta sobre os motores.',
  safety_guard: 'Código determinístico verifica autorização ativa, sensores LiDAR e limites métricos; os sensores podem vetar qualquer ação.',
  motion_executor: 'Executa o deslocamento curto validado e mede o avanço por odometria. A parada de emergência permanece independente do LLM.',
  vision_describer: 'Consulta o VLM local sobre a captura atual da câmera ZED para descrever o ambiente ao ocupante.',
  autonomous_explorer: 'Inicia ou encerra a exploração autônoma supervisionada pelo Nav2, sempre sujeita à ponte de segurança.',
  map_3d_exporter: 'Salva o mapa observado, nuvem/malha RGB-D e metadados da sessão para inspeção e pesquisa.',
  generate_response: 'Comunica o resultado real registrado em telemetria, incluindo recusas, bloqueios e interrupções.',
  query_map: 'Consulta a memória semântica de regiões, portas e objetos observados nesta sessão sem acionar motores.',
  observe_map: 'Solicita uma nova captura RGB-D sincronizada com TF para enriquecer a percepção do ambiente.',
  query_sensors: 'Lê distâncias do LiDAR, estado da ponte de segurança e sensores ativos diretamente da telemetria.',
  navigate_to_landmark: 'Planeja aproximação segura a um objeto ou marco localizado em múltiplas vistas, validando espaço livre (ex.: vão de joelhos sob mesa).',
  navigate_to_place: 'Resolve um cômodo visitado na memória topológica e envia meta validada ao Nav2 mantendo o veto dos sensores.',
  resume_navigation: 'Retoma uma rota pausada somente se a cena, o mapa e a autorização de controle continuarem consistentes.',
  follow_corridor: 'Segue o eixo livre do corredor contando portas observadas por profundidade, parando se houver bloqueio ou desvio.',
  cross_door: 'Verifica geometria do batente, espaço livre nas faixas de passagem e mecanismo aberto antes de enviar metas ao Nav2.',
  approach_door: 'Posiciona a cadeira em distância segura de observação diante da porta antes de decidir ou solicitar passagem.',
  assist_door: 'Gerencia pedido de ajuda ao operador ou aproximação segura ao puxador, exigindo 3 vistas consistentes dentro da janela de 120 s e consentimento em duas etapas.',
  motion_gate: 'Retém intenções de movimento para confirmação explícita do ocupante ou registra auditoria sem acionar motores no modo sombra.',
  CaptureContext: 'Sincroniza imagem RGB, mapa de profundidade, intrínsecos da câmera e pose TF no referencial do mapa.',
  ObjectDetector: 'Detecta candidatos a portas e objetos na imagem; a profundidade RGB-D e o TF confirmam sua geometria 3D.',
  VLMExtract: 'O modelo visual local analisa quadros-chave relevantes em segundo plano; a frenagem nunca depende dele.',
  GroundAndStore: 'Projeta observações 2D em coordenadas 3D ancoradas no SLAM e agrupa evidências independentes.',
  EvidenceGate: 'Aplica critérios geométricos e de consistência multi-vista antes de promover hipóteses a marcos suportados.',
  SynthesizePlace: 'Consolida a descrição do cômodo a partir das vistas internas confirmadas da visita atual.',
  PersistObservation: 'Grava de forma atômica os marcos e quadros observados na sessão ativa do mapa.',
  PlacePolicy: 'Seleciona o próximo objetivo exploratório com base nas lacunas de cobertura e fronteiras livres.',
  SelectViewpoint: 'Escolhe um ponto de vista seguro e alcançável para reduzir incerteza visual ou inspecionar um puxador.',
  InspectDoor: 'Avalia largura do vão, profundidade da folha e confirmação de abertura antes de considerar uma passagem.',
  DispatchGuard: 'Valida o alvo métrico contra parada travada, sensores e costmap antes de despachar ao Nav2.',
  DispatchNav2: 'Envia a meta métrica validada ao Nav2 e monitora conclusão, falha ou cancelamento.',
};

export const LANGGRAPH_LABELS_EN: Record<string, string[]> = {
  __start__: ['Input'],
  __end__: ['Done'],
  parse_intent: ['Parse', 'intent'],
  safety_guard: ['Check', 'safety'],
  motion_executor: ['Move', 'chair'],
  vision_describer: ['Inspect', 'camera'],
  autonomous_explorer: ['Explore', 'environment'],
  map_3d_exporter: ['Export', 'map'],
  generate_response: ['Reply', 'to user'],
  query_map: ['Query', 'places'],
  observe_map: ['Capture', 'observation'],
  query_sensors: ['Query', 'sensors'],
  navigate_to_landmark: ['Go to', 'landmark'],
  navigate_to_place: ['Go to', 'room'],
  resume_navigation: ['Resume', 'navigation'],
  follow_corridor: ['Follow corridor', 'Count doors'],
  cross_door: ['Cross', 'doorway'],
  approach_door: ['Approach', 'door'],
  assist_door: ['Assist', 'at door'],
  motion_gate: ['Confirm', 'motion'],
  CaptureContext: ['Capture image', 'and pose'],
  ObjectDetector: ['Detect', 'objects / doors'],
  VLMExtract: ['Interpret', 'image'],
  GroundAndStore: ['Localize', 'on map'],
  EvidenceGate: ['Verify', 'evidence'],
  SynthesizePlace: ['Describe', 'place'],
  PersistObservation: ['Save', 'observation'],
  PlacePolicy: ['Select', 'task'],
  SelectViewpoint: ['Select', 'viewpoint'],
  InspectDoor: ['Verify', 'doorway'],
  DispatchGuard: ['Validate', 'path'],
  DispatchNav2: ['Send goal', 'to Nav2'],
};

export function formatLangGraphNode(id?: string | null, lang: 'pt' | 'en' = 'pt'): string {
  if (!id) return lang === 'en' ? 'Ready' : 'Pronta';
  const parts = lang === 'en' ? LANGGRAPH_LABELS_EN[id] || LANGGRAPH_LABELS[id] : LANGGRAPH_LABELS[id];
  return parts ? parts.join(' ') : id;
}

export type SafetySeverity = 'ok' | 'warn' | 'danger';

export type SafetyStatusInfo = {
  label: string;
  severity: SafetySeverity;
  explanation: string;
  recovery: string;
};

const ARM_FEEDBACK_STALE_INFO: SafetyStatusInfo = {
  label: 'Retorno do braço sem leitura',
  severity: 'danger',
  explanation: 'O retorno das juntas/sensores do braço assistivo está vencido; o movimento foi bloqueado por segurança.',
  recovery: 'Aguarde o retorno da telemetria atualizada das juntas do braço antes de prosseguir.',
};

export const SAFETY_BRIDGE_CATALOG: Record<string, SafetyStatusInfo> = {
  idle: {
    label: 'Pronto',
    severity: 'ok',
    explanation:
      'Controle liberado, sensores saudáveis e ponte de segurança (30 Hz) em espera. A cadeira está parada aguardando comando.',
    recovery: 'Use WASD ou envie um comando no Assistente quando quiser mover a cadeira.',
  },
  ready: {
    label: 'Ponte pronta',
    severity: 'ok',
    explanation: 'Sensores LiDAR e ponte de segurança (30 Hz) operam normalmente; comandos validados podem executar.',
    recovery: 'Nenhuma ação corretiva necessária.',
  },
  external_base_nav2: {
    label: 'Controle pela base Nav2',
    severity: 'ok',
    explanation:
      'A base física da cadeira (Nav2, monitor de colisão LiDAR e freio de hardware ESP32) controla diretamente os motores.',
    recovery: 'Nenhuma ação corretiva necessária. Propostas de movimento exigem sua confirmação explícita.',
  },
  shadow_readonly: {
    label: 'Modo sombra (somente leitura)',
    severity: 'warn',
    explanation:
      'Modo sombra ativo: a NARA avalia sensores e decisões cognitivas sem enviar comandos motores, metas Nav2 ou acionamentos de porta.',
    recovery: 'Para operar a cadeira, encerre o modo sombra (NARA_SHADOW_MODE=0) após validar o ensaio.',
  },
  single_lidar_reverse_blocked: {
    label: 'Ré bloqueada (LiDAR único)',
    severity: 'danger',
    explanation:
      'Com apenas o LiDAR frontal 360° ativo, deslocamentos em ré são vetados por segurança na zona cega traseira.',
    recovery: 'Manobre apenas para frente ou gire no lugar com área livre.',
  },
  estop: {
    label: 'Parada travada (E-Stop)',
    severity: 'danger',
    explanation: 'A trava de parada de emergência está ativa na ponte independente da IA. Nenhum comando motor passa.',
    recovery: 'Confirme o caminho livre e clique em "Liberar controle" para autorizar um novo movimento.',
  },
  estop_handshake_required: {
    label: 'Nova liberação obrigatória',
    severity: 'danger',
    explanation: 'Após reinício da ponte de segurança, é obrigatória uma nova liberação explícita de controle; nenhum comando motor passa.',
    recovery: 'Confirme o caminho livre e clique em "Liberar controle" para restabelecer a autorização.',
  },
  collision: {
    label: 'Veto por obstáculo (LiDAR)',
    severity: 'danger',
    explanation: 'O LiDAR detectou um obstáculo dentro do envelope de segurança da cadeira e bloqueou o avanço.',
    recovery: 'Aguarde a desobstrução, escolha outro trajeto ou use "Recuar devagar" se a retaguarda estiver livre.',
  },
  sensor_watchdog: {
    label: 'Sensores desatualizados',
    severity: 'danger',
    explanation: 'Leitura do LiDAR frontal ou traseiro excedeu o limite de 0,50 s; a ponte falhou de forma segura (fail-closed).',
    recovery: 'Aguarde o restabelecimento das leituras do LiDAR antes de liberar o controle.',
  },
  odom_watchdog: {
    label: 'Odometria ausente ou vencida',
    severity: 'danger',
    explanation: 'A leitura de odometria (/odom) está ausente, inválida ou desatualizada; a ponte vetou o movimento por segurança.',
    recovery: 'Aguarde o restabelecimento da odometria antes de liberar um novo deslocamento.',
  },
  odom_tf_watchdog: {
    label: 'Transformação odom→base vencida',
    severity: 'danger',
    explanation: 'A transformação dinâmica odom→base está ausente ou desatualizada; a ponte bloqueou a tração (fail-closed).',
    recovery: 'Aguarde a normalização do TF de odometria antes de retomar o movimento.',
  },
  gateway_watchdog: {
    label: 'Watchdog do gateway',
    severity: 'danger',
    explanation: 'O lease de comunicação do gateway excedeu 0,30 s; a ponte pausou imediatamente a movimentação.',
    recovery: 'Verifique a conexão ROS/gateway; a ponte retoma somente após janela saudável de 0,50 s.',
  },
  gateway_watchdog_latched: {
    label: 'Falha prolongada do gateway (travado)',
    severity: 'danger',
    explanation: 'A falha prolongada no lease de comunicação do gateway travou a parada de emergência de forma segura (fail-closed).',
    recovery: 'Restabeleça a conexão ROS/gateway e clique em "Liberar controle" após o enlace estabilizar.',
  },
  command_watchdog: {
    label: 'Sem comando seguro recente',
    severity: 'warn',
    explanation: 'Nenhum comando seguro foi recebido dentro da janela de 0,25 s; velocidade mantida em zero.',
    recovery: 'Envie um novo comando ou mantenha a tecla/controle pressionado.',
  },
  raw_command_watchdog: {
    label: 'Sem comando bruto recente',
    severity: 'warn',
    explanation: 'O fluxo de comandos expirou (> 0,25 s) e foi zerado pela ponte de segurança.',
    recovery: 'Reenvie o comando desejado quando estiver pronto.',
  },
  velocity_limit: {
    label: 'Limite de velocidade excedido',
    severity: 'danger',
    explanation: 'Um comando excedeu os limites seguros (0,36 m/s linear ou 0,51 rad/s angular) e foi bloqueado.',
    recovery: 'Reduza a velocidade solicitada e tente novamente.',
  },
  arm_deployed: {
    label: 'Braço fora da posição recolhida',
    severity: 'danger',
    explanation: 'O intertravamento detectou o braço fora da posição recolhida; deslocamento livre está vetado.',
    recovery: 'Recolha e confirme o braço guardado antes de navegar livremente.',
  },
  arm_feedback_stale: ARM_FEEDBACK_STALE_INFO,
  arm_sensor_stale: ARM_FEEDBACK_STALE_INFO,
  rogue_cmd_vel_publisher: {
    label: 'Publicador não autorizado em /cmd_vel',
    severity: 'danger',
    explanation: 'A ponte detectou um publicador concorrente não autorizado no tópico /cmd_vel e bloqueou a tração.',
    recovery: 'Encerre processos externos publicando em /cmd_vel e valide a ponte antes de liberar o controle.',
  },
  recovering_link: {
    label: 'Recuperando enlace (0,5 s)',
    severity: 'warn',
    explanation: 'A comunicação retornou; a ponte aguarda 0,50 s contínuos com sensores válidos antes de liberar.',
    recovery: 'Aguarde um instante pela estabilização automática.',
  },
  assistance_waiting: {
    label: 'Aguardando confirmação assistida',
    severity: 'warn',
    explanation: 'Modo assistido em porta aguarda confirmação explícita do ocupante em duas etapas.',
    recovery: 'Confirme a pegada ou autorize a etapa seguinte no chat, ou pressione Parar.',
  },
  assistance_complete: {
    label: 'Etapa assistida concluída',
    severity: 'ok',
    explanation: 'A tração assistida concluiu o segmento e manteve a cadeira parada aguardando liberação.',
    recovery: 'Confirme a liberação do puxador antes de retomar a navegação.',
  },
  assistance_interrupted: {
    label: 'Assistência interrompida',
    severity: 'danger',
    explanation: 'A assistência de porta foi interrompida por veto de sensor, força ou parada do operador.',
    recovery: 'Verifique a porta e o braço; será necessária nova confirmação explícita para tentar novamente.',
  },
  assistance_feedback_invalid: {
    label: 'Telemetria de assistência inválida',
    severity: 'danger',
    explanation: 'A telemetria de força/pegada da assistência de porta está inválida ou vencida; a tração foi bloqueada.',
    recovery: 'Mantenha a cadeira parada, verifique os sensores do braço e reinicie a confirmação após normalizar.',
  },
};

const ARM_FEEDBACK_STALE_INFO_EN: SafetyStatusInfo = {
  label: 'Arm feedback stale',
  severity: 'danger',
  explanation: 'Assistive arm joint/sensor feedback is stale; motion has been blocked for safety.',
  recovery: 'Wait for fresh arm joint telemetry before proceeding.',
};

export const SAFETY_BRIDGE_CATALOG_EN: Record<string, SafetyStatusInfo> = {
  idle: {
    label: 'Ready',
    severity: 'ok',
    explanation:
      'Control released, sensors healthy, and safety bridge (30 Hz) standing by. The chair is stopped waiting for a command.',
    recovery: 'Use WASD or send a command in the Assistant whenever you want to move.',
  },
  ready: {
    label: 'Bridge ready',
    severity: 'ok',
    explanation: 'LiDAR sensors and the 30 Hz safety bridge are operating normally; validated commands can run.',
    recovery: 'No corrective action needed.',
  },
  external_base_nav2: {
    label: 'Base Nav2 control',
    severity: 'ok',
    explanation:
      'The physical wheelchair base (Nav2, LiDAR collision monitor, and ESP32 hardware brake) owns motor actuation directly.',
    recovery: 'No corrective action needed. Motion proposals require your explicit confirmation.',
  },
  shadow_readonly: {
    label: 'Shadow mode (read-only)',
    severity: 'warn',
    explanation:
      'Shadow mode active: NARA evaluates sensors and cognitive decisions without sending motor commands, Nav2 goals, or door actuations.',
    recovery: 'To drive the chair, exit shadow mode (NARA_SHADOW_MODE=0) after completing validation.',
  },
  single_lidar_reverse_blocked: {
    label: 'Reverse blocked (single LiDAR)',
    severity: 'danger',
    explanation:
      'With only the single 360° front LiDAR active, reverse motion into the rear blind zone is vetoed for safety.',
    recovery: 'Drive forward only or rotate in place when clear.',
  },
  estop: {
    label: 'Stop latched (E-Stop)',
    severity: 'danger',
    explanation: 'Emergency stop latch is active in the AI-independent safety bridge. No motor commands pass.',
    recovery: 'Confirm the path is clear and click "Release control" to authorize new motion.',
  },
  estop_handshake_required: {
    label: 'Re-release required',
    severity: 'danger',
    explanation: 'After a safety bridge restart, a fresh explicit control release is mandatory; no motor commands pass.',
    recovery: 'Confirm the path is clear and click "Release control" to restore authorization.',
  },
  collision: {
    label: 'Obstacle veto (LiDAR)',
    severity: 'danger',
    explanation: 'LiDAR detected an obstacle inside the wheelchair safety envelope and blocked forward motion.',
    recovery: 'Wait for the path to clear, pick another route, or use slow reverse if the rear is clear.',
  },
  sensor_watchdog: {
    label: 'Sensors stale',
    severity: 'danger',
    explanation: 'Front or rear LiDAR reading exceeded the 0.50 s limit; the bridge failed closed safely.',
    recovery: 'Wait for LiDAR readings to recover before releasing control.',
  },
  odom_watchdog: {
    label: 'Odometry missing or stale',
    severity: 'danger',
    explanation: 'Odometry (/odom) is missing, invalid, or stale; the safety bridge vetoed motion.',
    recovery: 'Wait for odometry to recover before releasing a new movement.',
  },
  odom_tf_watchdog: {
    label: 'odom→base transform stale',
    severity: 'danger',
    explanation: 'Dynamic odom→base transform is missing or stale; traction has been blocked (fail-closed).',
    recovery: 'Wait for odometry TF to normalize before resuming motion.',
  },
  gateway_watchdog: {
    label: 'Gateway watchdog',
    severity: 'danger',
    explanation: 'Gateway communication lease exceeded 0.30 s; the bridge immediately paused motion.',
    recovery: 'Check the ROS/gateway link; the bridge resumes only after a 0.50 s healthy window.',
  },
  gateway_watchdog_latched: {
    label: 'Prolonged gateway fault (latched)',
    severity: 'danger',
    explanation: 'Prolonged gateway lease failure latched the emergency stop safely (fail-closed).',
    recovery: 'Restore the ROS/gateway link and click "Release control" once stable.',
  },
  command_watchdog: {
    label: 'No recent safe command',
    severity: 'warn',
    explanation: 'No safe command was received within the 0.25 s window; velocity held at zero.',
    recovery: 'Send a new command or keep the key/control held.',
  },
  raw_command_watchdog: {
    label: 'No recent raw command',
    severity: 'warn',
    explanation: 'The command stream expired (> 0.25 s) and was zeroed by the safety bridge.',
    recovery: 'Resend the desired command when ready.',
  },
  velocity_limit: {
    label: 'Velocity limit exceeded',
    severity: 'danger',
    explanation: 'A command exceeded safe limits (0.36 m/s linear or 0.51 rad/s angular) and was blocked.',
    recovery: 'Reduce the requested speed and try again.',
  },
  arm_deployed: {
    label: 'Arm not stowed',
    severity: 'danger',
    explanation: 'The interlock detected the assistive arm outside its stowed position; free driving is vetoed.',
    recovery: 'Stow and confirm the arm is retracted before navigating freely.',
  },
  arm_feedback_stale: ARM_FEEDBACK_STALE_INFO_EN,
  arm_sensor_stale: ARM_FEEDBACK_STALE_INFO_EN,
  rogue_cmd_vel_publisher: {
    label: 'Unauthorized /cmd_vel publisher',
    severity: 'danger',
    explanation: 'The bridge detected a concurrent unauthorized publisher on /cmd_vel and blocked traction.',
    recovery: 'Stop external processes publishing to /cmd_vel and validate the bridge before releasing control.',
  },
  recovering_link: {
    label: 'Recovering link (0.5 s)',
    severity: 'warn',
    explanation: 'Communication returned; the bridge waits 0.50 s continuously with healthy sensors before enabling.',
    recovery: 'Wait a moment for automatic stabilization.',
  },
  assistance_waiting: {
    label: 'Awaiting assisted confirmation',
    severity: 'warn',
    explanation: 'Door assistance mode is awaiting explicit two-step confirmation from the occupant.',
    recovery: 'Confirm grip or authorize the next step in chat, or press Stop.',
  },
  assistance_complete: {
    label: 'Assisted segment complete',
    severity: 'ok',
    explanation: 'Assisted traction finished the segment and held the chair stopped awaiting release.',
    recovery: 'Confirm handle release before resuming navigation.',
  },
  assistance_interrupted: {
    label: 'Assistance interrupted',
    severity: 'danger',
    explanation: 'Door assistance was interrupted by a sensor veto, force limit, or operator stop.',
    recovery: 'Check the door and arm; fresh explicit confirmation is required to retry.',
  },
  assistance_feedback_invalid: {
    label: 'Invalid assistance telemetry',
    severity: 'danger',
    explanation: 'Door assistance force/grip telemetry is invalid or stale; traction was blocked.',
    recovery: 'Keep the chair stopped, inspect arm sensors, and restart confirmation once normal.',
  },
};

export function describeSafetyBridge(
  status?: string | null,
  lang: 'pt' | 'en' = 'pt',
): SafetyStatusInfo {
  const key = (status || '').trim();
  const catalog = lang === 'en' ? SAFETY_BRIDGE_CATALOG_EN : SAFETY_BRIDGE_CATALOG;
  if (key && catalog[key]) {
    return catalog[key];
  }
  if (lang === 'en') {
    return {
      label: key ? `Status: ${key}` : 'Awaiting safety bridge',
      severity: 'warn',
      explanation: 'The safety bridge monitors sensors at 30 Hz independently of the AI model.',
      recovery: 'Check the ROS connection and control release state.',
    };
  }
  return {
    label: key ? `Estado: ${key}` : 'Aguardando ponte de segurança',
    severity: 'warn',
    explanation: 'A ponte de segurança monitora os sensores a 30 Hz de forma independente do modelo de IA.',
    recovery: 'Verifique a conexão ROS e o estado de liberação do controle.',
  };
}

const CLEAR_SAFETY_BRIDGE_STATUSES = new Set([
  'idle',
  'ready',
  'assistance_complete',
  'external_base_nav2',
]);

export function isClearSafetyBridgeStatus(status?: string | null): boolean {
  const key = (status || '').trim();
  return key.length > 0 && CLEAR_SAFETY_BRIDGE_STATUSES.has(key);
}

export type CompactSafetyNavState = {
  label: string;
  dot: SafetySeverity | 'verifying';
};

export function compactSafetyNavLabel(
  status?: string | null,
  options?: {
    scanStale?: boolean;
    hasVetoes?: boolean;
    doorInspectionActive?: boolean;
    doorInspectionStage?: string | null;
    lang?: 'pt' | 'en';
  },
): CompactSafetyNavState {
  const key = (status || '').trim();
  const en = options?.lang === 'en';

  if (options?.scanStale) {
    return { label: en ? 'Sensors' : 'Sensores', dot: 'danger' };
  }

  switch (key) {
    case 'estop':
    case 'estop_handshake_required':
    case 'gateway_watchdog_latched':
      return { label: 'E-Stop', dot: 'danger' };
    case 'collision':
      return { label: en ? 'Obstacle' : 'Obstáculo', dot: 'danger' };
    case 'sensor_watchdog':
    case 'odom_watchdog':
    case 'odom_tf_watchdog':
      return { label: en ? 'Sensors' : 'Sensores', dot: 'danger' };
    case 'gateway_watchdog':
      return { label: en ? 'Link' : 'Enlace', dot: 'danger' };
    case 'velocity_limit':
      return { label: en ? 'Speed' : 'Velocidade', dot: 'danger' };
    case 'single_lidar_reverse_blocked':
      return { label: en ? 'No reverse' : 'Ré bloqueada', dot: 'danger' };
    case 'arm_deployed':
    case 'arm_feedback_stale':
    case 'arm_sensor_stale':
      return { label: en ? 'Arm active' : 'Braço ativo', dot: 'danger' };
    case 'rogue_cmd_vel_publisher':
      return { label: en ? '/cmd conflict' : 'Conflito /cmd', dot: 'danger' };
    case 'assistance_interrupted':
    case 'assistance_feedback_invalid':
      return { label: en ? 'Assistance' : 'Assistência', dot: 'danger' };
    case 'recovering_link':
      return { label: en ? 'Recovering' : 'Recuperando', dot: 'warn' };
    case 'command_watchdog':
    case 'raw_command_watchdog':
      return { label: en ? 'No command' : 'Sem comando', dot: 'warn' };
    case 'assistance_waiting':
      return { label: en ? 'Confirm' : 'Confirmar', dot: 'warn' };
    case 'shadow_readonly':
      return { label: en ? 'Shadow mode' : 'Modo sombra', dot: 'warn' };
    case 'idle':
    case 'ready':
    case 'assistance_complete':
    case 'external_base_nav2': {
      if (options?.hasVetoes) {
        return { label: en ? 'Warning' : 'Atenção', dot: 'warn' };
      }
      if (options?.doorInspectionActive) {
        const stage = (options.doorInspectionStage || '').trim();
        if (stage === 'crossing' || stage === 'door_inspection_confirmed_crossing') {
          return { label: en ? 'Crossing' : 'Atravessando', dot: 'ok' };
        }
        return { label: en ? 'Checking door' : 'Verificando porta', dot: 'verifying' };
      }
      if (key === 'external_base_nav2') {
        return { label: 'Base Nav2', dot: 'ok' };
      }
      return { label: en ? 'Ready' : 'Pronto', dot: 'ok' };
    }
    default: {
      const info = describeSafetyBridge(key, en ? 'en' : 'pt');
      return { label: key ? info.label : en ? 'Waiting' : 'Aguardando', dot: info.severity };
    }
  }
}
