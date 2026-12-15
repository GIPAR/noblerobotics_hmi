import { useStore } from 'zustand';
import { ChatStore } from '../contexts/Store';
import {
  classifyDoorStatus,
  formatDetectionSummary,
  formatDoorBadge,
  formatInspectionBannerText,
  formatObjectBadge,
  type DetectionOverlayState,
  type DoorInspectionTelemetry,
  type DoorVisualStatus,
  type OverlayDetection,
} from '../Components/Dashboard/detectionOverlayModel';
import type { LanguageMode } from '../services/LLMService';

export type UiLang = 'pt' | 'en';

export function resolveUiLang(mode?: LanguageMode | string | null): UiLang {
  return mode === 'en-US' ? 'en' : 'pt';
}

export function isEnglishMode(mode?: LanguageMode | string | null): boolean {
  return mode === 'en-US';
}

export function formatDecimal(value: number, decimals: number, lang: UiLang): string {
  const fixed = value.toFixed(decimals);
  return lang === 'en' ? fixed : fixed.replace('.', ',');
}

export function formatCount(value: number, lang: UiLang): string {
  return value.toLocaleString(lang === 'en' ? 'en-US' : 'pt-BR');
}

export const UI_MESSAGES = {
  pt: {
    // App.tsx — session, error boundaries & operation bar
    checkingSession: 'Verificando sessão…',
    loadingLangGraph: 'Carregando LangGraph…',
    loadingArchitecture: 'Carregando arquitetura do código…',
    loadingSurfaceMesh: 'Carregando malha 3D…',
    boundaryDoorNotice: 'Aviso de porta',
    boundaryLangGraph: 'LangGraph',
    boundaryArchitecture: 'Arquitetura do código',
    boundaryRobotSelection: 'Seleção de robô',
    boundaryCognitiveStatus: 'Status cognitivo',
    boundarySettings: 'Configurações',
    boundaryDashboard: 'Painel de operação',
    boundaryAssistant: 'Assistente NARA',
    boundarySurfaceMesh: 'Malha RGB-D',
    rosConnected: 'ROS conectado',
    rosDisconnected: 'ROS desconectado',
    operationControlsAria: 'Controles da operação',
    assistant: 'Assistente',
    langGraph: 'LangGraph',
    enableDarkTheme: 'Ativar tema escuro',
    enableLightTheme: 'Ativar tema claro',
    darkTheme: 'Tema escuro',
    lightTheme: 'Tema claro',
    switchRobot: 'Trocar robô',
    connect: 'Conectar',
    awaitingConfirmation: 'Aguardando confirmação…',
    lockControl: 'Bloquear controle',
    releaseControl: 'Liberar controle',
    disableWasd: 'Desativar WASD',
    enableWasd: 'Controle WASD',
    stopTitle: 'Parada de emergência imediata (tecla Esc)',
    stop: 'Parar',

    // Map.tsx
    mapTitle: 'Mapa SLAM',
    mapUpdating: 'Atualizando mapa…',
    mapNavigating: 'Navegando',
    mapOpenMesh: 'Malha RGB-D',
    mapViewportAria: 'Selecionar destino no mapa: use setas e Enter',
    mapViewportTitle: 'Clique no mapa ou use as setas e Enter para enviar um destino',
    mapClickableAlt: 'Mapa SLAM clicável',
    mapAwaitingSlam: 'Aguardando mapa SLAM',
    mapRosCanvasAria: 'Mapa de ocupação ROS 2 clicável',
    mapAwaitingPrefix: 'Aguardando',
    mapSelectedRobot: 'robô selecionado',
    mapDefaultFooter: 'Clique em uma área livre para navegar',
    mapNoConnection: 'Sem conexão com o robô.',
    mapAwaitingObserved: 'Aguardando mapa SLAM observado.',
    mapStopLatched: 'A parada está ativa. Use Liberar controle antes de navegar.',
    mapMissionActive: 'Aguarde a missão atual terminar antes de enviar outro destino.',
    mapGoalSent: 'Destino enviado ao Nav2.',
    mapGoalFailed: 'Não foi possível enviar o destino ao Nav2.',
    mapChooseFreeArea: 'Escolha uma área livre observada no mapa.',
    mapGoalPublished: 'Destino publicado no tópico configurado.',

    // SurfaceMeshView.tsx
    surfaceTitle: 'Superfícies observadas',
    surfaceFrame: 'Enquadrar',
    surfaceExportPly: 'Exportar .PLY',
    surfaceExportPlyTitle: 'Exporta a malha 3D atual em formato ASCII .PLY com o modo de cor ativo',
    surfaceStopChair: 'Parar cadeira',
    surfaceClose: 'Fechar',
    surfaceColorLabel: 'Cor:',
    surfaceColorModeAria: 'Modo de cor da malha 3D',
    surfaceColorRgb: 'RGB original',
    surfaceColorElevation: 'Elevação (Z)',
    surfaceColorConfidence: 'Confiança / Fonte',
    surfaceShadingToggle: 'Iluminação 3D',
    surfaceShadingTitle: 'Alterna entre sombreamento 3D suave e cores planas sem iluminação',
    surfaceMarkers3d: 'Marcos 3D',
    surfaceShowHypotheses: 'Mostrar hipóteses',
    surfaceLegendElevationAria: 'Legenda de elevação',
    surfaceLegendConfidenceAria: 'Legenda de confiança da malha',
    surfaceLegendRebased: 'SLAM ajustado',
    surfaceLegendAnchored: 'Ancorado no grafo',
    surfaceLegendOdom: 'Odometria RGB-D',
    surfaceCanvasAria: 'Malha RGB-D em três dimensões',
    surfaceAwaiting: 'Aguardando superfícies RGB-D observadas…',
    surfaceStopped: 'Cadeira parada. Libere o controle na operação para uma nova missão.',
    surfaceTimeout: 'Tempo esgotado ao atualizar a malha 3D',
    surfaceUnavailable: 'Malha indisponível',
    surfaceInvalidData: 'Dados de malha 3D inválidos recebidos do gateway',
    surfaceExportFailed: 'Falha ao exportar .PLY.',
    surfaceInspectHint:
      'Aponte para um marco ou use as setas esquerda e direita para ler sua descrição.',
    surfaceHelp:
      'Arraste com o botão esquerdo para deslocar; botão do meio para girar; roda para aproximar. Buracos indicam superfícies ainda não medidas.',
    surfaceWebglLost:
      'Contexto gráfico 3D perdido. Feche e reabra a janela para restaurar a visualização.',

    // DetectionCamera.tsx & SwitchCode.tsx
    cameraAltFront: 'ZED · frontal',
    cameraUser: 'Câmera de usuário',
    cameraPrimary: 'Câmera principal',
    cameraSecondary: 'Câmera secundária',
    cameraTopicUnconfigured: 'Tópico ainda não configurado.',
    cameraLoadError: 'Não foi possível carregar zed · frontal. Verifique a conexão.',
    cameraLoadErrorPrefix: 'Não foi possível carregar',
    cameraLoadErrorSuffix: '. Verifique a conexão.',
    detectionsHide: 'Ocultar detecções',
    detectionsShow: 'Mostrar detecções',
    detectionsLive: 'Câmera ao vivo',
    detectionsReconnecting: 'Câmera ao vivo · reconectando detecções…',

    // DoorAccessPanel.tsx
    doorTrigger: 'Autorizar porta',
    doorTriggerTitle: 'Para a cadeira e abre a autorização de acesso',
    doorDialogTitle: 'Acesso às portas',
    doorClose: 'Fechar',
    doorPrivacyNote:
      'A senha é enviada apenas ao controle de acesso. Ela não entra na conversa da NARA.',
    doorDeviceLabel: 'Dispositivo cadastrado',
    doorDeviceLocationLabel: 'Local do atuador',
    doorOutOfRangeNote:
      'Atuador fora de alcance ou de outro ambiente. Aproxime-se de frente para a porta correta antes de vincular ou autorizar.',
    doorObservedLabel: 'Porta observada pela câmera',
    doorSelectPlaceholder: 'Selecione a porta',
    doorNoneObserved: 'Nenhuma porta observada recentemente',
    doorAwaitingReadingOption: 'aguardando nova leitura…',
    doorAwaitingReadingNotice:
      'Aguardando nova leitura do batente selecionado antes de autorizar…',
    doorObserveBtn: 'Observar porta',
    doorObserveRequested: 'Análise solicitada. Aguarde uma captura recente da porta.',
    doorPortalRefPrefix: 'Referência geométrica do batente',
    doorDistanceLabel: 'Distância',
    doorDirectionLabel: 'Direção',
    doorAhead: 'à frente',
    doorLeft: 'à esquerda',
    doorRight: 'à direita',
    doorCaptureUnavailable: 'Captura indisponível. Use Observar porta para obter outra imagem.',
    doorCaptureAlt: 'Captura em que a porta foi observada',
    doorBindBtn: 'Vincular este dispositivo à porta',
    doorBindSuccess: 'Dispositivo vinculado à porta observada.',
    doorBindAdminNote:
      'Esta porta precisa ser vinculada pelo administrador ao dispositivo de acesso.',
    doorPasswordLabel: 'Senha de acesso',
    doorPasswordHint: 'Digite ao menos 4 caracteres para enviar.',
    doorAuthorizeOpen: 'Autorizar abertura',
    doorOpenRequested: 'Abertura solicitada. Aguarde a confirmação do mecanismo.',
    doorChangePasswordSummary: 'Alterar senha do dispositivo',
    doorSetPasswordSummary: 'Definir senha do dispositivo',
    doorNewPasswordLabel: 'Nova senha',
    doorSavePasswordBtn: 'Salvar senha',
    doorPasswordSaved: 'Senha configurada. Digite-a no campo de autorização para abrir.',
    doorProcessing: 'Processando solicitação…',
    doorProgressAria: 'Progresso de abertura da porta',
    doorCancelOpenBtn: 'Cancelar abertura',
    doorOpenCanceled: 'Abertura cancelada.',
    doorStopFailed: 'Não consegui parar a cadeira. Use Parar antes de tentar novamente.',
    doorStoppedReady: 'A cadeira está parada. Escolha a porta e autorize a abertura.',
    doorMechanismOpen:
      'Mecanismo aberto. Feche o painel e clique em Liberar controle antes de atravessar.',
    doorInterruptedPrefix: 'Abertura interrompida:',
    doorActionFailed: 'Não consegui concluir a solicitação.',
    doorOpOpening: 'Abrindo',
    doorOpOpen: 'Aberta',
    doorOpInterrupted: 'Interrompida',
    doorOpCanceled: 'Cancelada',
    doorOpInProgress: 'Em andamento',

    // HandleFreshnessMeter.tsx
    handleMeterAria: 'Medidor de atualidade do puxador',
    handleTitle: 'Puxador',
    handleConflictStage: 'Conflito geométrico (> 8 cm)',
    handleViewsUnit: 'vistas',
    handleProgressAria: 'Vistas independentes do puxador',
    handleExpired: 'Expirado · nova vista necessária',
    handleFreshnessLabel: 'Validade',
    handleBaselineLabel: 'Base',
    handleParallaxLabel: 'Paralaxe',
    handleConflictNote: 'Divergência entre vistas — reobservar',

    // CognitiveExplainBanner.tsx
    explainTriggerPrefix: 'Segurança:',
    explainTriggerSuffix: '— clique para ver diagnóstico',
    explainRegionAria: 'Explicação cognitiva e status da ponte de segurança',
    explainLidarTitle: 'Distâncias medidas pelo LiDAR',
    explainLidarF: 'F',
    explainLidarL: 'E',
    explainLidarR: 'D',
    explainMotionLabel: 'Movimento:',
    explainExplorationLabel: 'Exploração:',
    explainGoalsUnit: 'metas',
    explainLangGraphTitle: 'Abrir diagrama LangGraph em tempo real',
    explainClose: 'Fechar',
    explainCurrentStatus: 'Estado atual',
    explainNextStep: 'Próximo passo:',
    explainVetoesTitle: 'Vetos e sensores',
    explainNoVetoes: 'Nenhum veto de segurança ativo.',
    explainLidarStaleVeto: 'Leitura LiDAR acima de 0,50 s',
    explainScanFront: 'Frente',
    explainScanRear: 'Traseira',
    explainBridgeReason: 'Registro:',
    explainAuthorityFallback:
      'LiDAR/Nav2 (30 Hz) e parada de emergência operam fora do LLM/VLM.',
    explainAuthorityStrong: 'Segurança independente da IA',
    explainAuthorityRest: 'LiDAR/Nav2 (30 Hz) operam fora do LLM/VLM',
    explainExternalBaseNav2: 'Controle pela base Nav2',
    explainShadowReadonly: 'Modo sombra (somente leitura)',

    // SceneView.tsx & Research.tsx
    sceneAria: 'Cena 3D da NARA. Botão esquerdo desloca, botão do meio gira, roda aproxima.',
    sceneRefGazebo: 'Referência Gazebo (depuração)',
    sceneObservedRgbd: 'RGB-D observado',
    sceneFocusNara: 'Localizar NARA',
    sceneFit: 'Enquadrar',
    sceneResetting: 'Reset em andamento — sincronizando cadeira e mapa…',
    sceneLoadingModel: 'Carregando modelo CAD da NARA…',
    sceneObservedPlaces: 'Lugares observados',
    scenePhotosUnit: 'fotos',
    sceneClose: 'Fechar',
    sceneVisualHypothesis: 'Hipótese visual localizada por RGB-D.',
    sceneErrEnv: 'Cenário: ',
    sceneErrModel: 'Modelo NARA: ',
    sceneErrTelemetry: 'Telemetria: ',
    sceneErrMap: 'Mapa: ',
    missionExplore: 'Explorar',
    missionSaveMap: 'Salvar mapa',
    missionResetCorridor: 'Resetar no corredor',
    missionResetting: 'Resetando…',
    missionConnecting: 'Conectando ao gateway…',
    missionGatewayDisconnected: 'Gateway desconectado',

    // GatewayAPI.ts & LLMService.ts
    gatewayDefaultError: 'Não foi possível comunicar com o robô.',
    gatewayTimeoutError: 'Tempo esgotado na comunicação com o robô. Tente novamente em instantes.',
    gatewayNetworkError: 'Falha de conexão com o gateway do robô.',
    assistantQueryFailed: 'Não foi possível consultar a NARA.',

    // DoorHelpNotice.tsx
    doorHelpKindDefault: 'a porta',
    doorHelpKindGlassSliding: 'a porta de vidro de correr',
    doorHelpKindGlass: 'a porta de vidro',
    doorHelpKindManual: 'a porta manual',
    doorHelpAckFailed: 'Não foi possível registrar o recebimento.',
    doorHelpAria: 'Pedido de ajuda',
    doorHelpUrgentBadge: 'Pedido urgente',
    doorHelpAskedPrefix: 'pediu ajuda para abrir',
    doorHelpExpiresIn: 'Expira em',
    doorHelpAckSending: 'Registrando…',
    doorHelpAckBtn: 'Confirmar recebimento',

    // PanelErrorBoundary.tsx
    panelUnexpectedError: 'Erro inesperado',
    panelCompactErrorSuffix: 'erro',
    panelRetryBtn: 'Tentar novamente',
    panelErrorAriaPrefix: 'Erro no painel',
    panelFailureHeading: 'Falha no painel:',
    panelSafetyActiveNote:
      'Os controles de segurança e parada de emergência continuam ativos na barra superior.',
    panelDetailPrefix: 'Detalhe:',
    panelReloadBtn: 'Recarregar painel',

    // Configuration.tsx
    configToggleAria: 'Configurações',
    configTabsAria: 'Abas de configuração',
    configTabMain: 'Principal',
    configTabTools: 'Ferramentas',
    configTabAppearance: 'Aparência',
    configTabAdvanced: 'Avançado',
    configConnectionHeading: 'Opções de Conexão',
    configConnectRosAria: 'Conectar ao ROS 2',
    configRosConnected: 'Conectado ao ROS2!',
    configConnectRos: 'Conectar-se ao ROS2',
    configDisconnectRosAria: 'Desconectar do ROS 2',
    configDisconnect: 'Desconectar',
    configLogoutAria: 'Sair da sessão',
    configReturnedHomeLog: 'Retornado à tela Inicial',
    configLogout: 'Deslogar',
    configRobotHeading: 'Opções do Robô',
    configToggleWasdAria: 'Ativar ou desativar WASD',
    configDisableKeyboard: 'Desativar Teclado',
    configEnableKeyboard: 'Ativar Teclado',
    configSendStopAria: 'Enviar parada ao robô',
    configStopRobot: 'Parar Robô',
    configGeneralToolsHeading: 'Ferramentas Gerais',
    configToggleBatteryAria: 'Mostrar ou ocultar bateria',
    configHideBattery: 'Esconder Carga',
    configShowBattery: 'Mostrar Carga',
    configRosToolsHeading: 'Ferramentas do ROS2',
    configToggleSlamAria: 'Mostrar ou ocultar mapa SLAM',
    configConnectRosFirst: 'Primeiramente conecte ao ROS!',
    configDisableSlam: 'Desativar Mapa SLAM',
    configEnableSlam: 'Ativar Mapa SLAM',
    configToggleRosMenuAria: 'Mostrar ou ocultar menu ROS',
    configDisableRosMenu: 'Desativar Menu ROS',
    configEnableRosMenu: 'Ativar Menu ROS',
    configCustomizationHeading: 'Opções de Customização',
    configToggleThemeAria: 'Alternar tema',
    configEnableDarkTheme: 'Ativar Tema Escuro',
    configEnableLightTheme: 'Ativar Tema Claro',
    configSelectedProfileHeading: 'Perfil selecionado',
    configNotConfigured: 'Não configurado',
    configEditHint: 'Para editar conexões, modelos e tópicos, use “Trocar robô” e “Editar cadastro”.',
    configOpenArchitecture: 'Abrir arquitetura do código (/codigo)',

    // LangGraphView.tsx
    graphTitleCommands: 'Conversa e comandos',
    graphTitlePerception: 'Percepção do ambiente',
    graphTitleExploration: 'Exploração',
    graphBlurbCommands: 'Do pedido da pessoa à ação da NARA.',
    graphBlurbPerception: 'Da imagem observada à memória do lugar.',
    graphBlurbExploration: 'Da escolha de um destino à navegação.',
    graphStatusRunning: 'Em execução',
    graphStatusCompleted: 'Concluído',
    graphStatusFailed: 'Falhou',
    graphStatusWaiting: 'Aguardando',
    graphHighlightSource: 'origem',
    graphHighlightSafetyApproved: 'segurança: aprovada',
    graphHighlightSafetyVetoed: 'segurança: vetada',
    graphHighlightAction: 'ação',
    graphPollError: 'Sem atualização do robô. Tentando reconectar…',
    graphLastReceivedNote: 'Os estados exibidos são os últimos recebidos.',
    graphHeading: 'Como a NARA funciona',
    graphSubheading: 'LangGraph · acompanhe o caminho entre perceber, decidir e agir.',
    graphSafetyBridgePrefix: 'Ponte de segurança:',
    graphBackToOperation: 'Voltar à operação',
    graphSystemStepsAria: 'Etapas do sistema',
    graphReconnecting: 'Reconectando',
    graphReadyNextTask: 'Pronta para a próxima tarefa',
    graphConnecting: 'Conectando…',
    graphLegendHint: 'Clique em um círculo para entender a etapa.',
    graphCanvasAria: 'Diagrama das etapas; role horizontalmente em telas pequenas',
    graphSvgAria: 'Conexões reais do LangGraph',
    graphLastStateReceived: 'último estado recebido',
    graphLoadingSteps: 'Carregando as etapas do robô…',
    graphDefaultNodeDesc:
      'Esta etapa participa do fluxo mostrado pelas setas. Seu resultado é encaminhado às próximas etapas do grafo.',
    graphTechDetailsSummary: 'Dados técnicos desta etapa',
    graphCloseDetailsAria: 'Fechar detalhes',
    graphClose: 'Fechar',
    graphTimelinePrefix: 'Cronologia ao vivo',
    graphTimelineEventSingular: 'evento',
    graphTimelineEventsPlural: 'eventos recentes',
    graphTimelineEmpty:
      'Nenhuma decisão cognitiva registrada nesta sessão ainda. Envie um comando no Assistente para acompanhar ao vivo.',
    graphSafetyFooter:
      'Os círculos mostram as tarefas do supervisor. Os sensores e a parada de segurança continuam atuando em paralelo, mesmo quando o modelo está pensando.',

    // Intro.tsx
    introLoginValidPrefix: 'Login válido! Bem vindo(a),',
    introFaceStarting: 'Iniciando reconhecimento facial',
    introFaceUnavailable: 'Reconhecimento facial indisponível',
    introFaceInvalid: 'Reconhecimento facial inválido',
    introLoginHttpErrorPrefix: 'Erro no login',
    introInvalidCredentials: 'Credenciais inválidas',
    introServerConnectionError: 'Erro de conexão com o servidor',
    introLoginHeading: 'Faça seu Login',
    introUsernameLabel: 'Usuário:',
    introUsernamePlaceholder: 'Digite o seu nome de usuário',
    introPasswordLabel: 'Senha:',
    introPasswordPlaceholder: 'Digite sua senha',
    introSignInBtn: 'Entrar',
    introWelcomePrefix: 'Bem vindo/a,',
    introInitialConfigHeading:
      'Selecione as Configurações Iniciais, pressione o botão “Continuar” quando finalizado',
    introShowBatteryLabel: '➖ Mostrar Estado da Bateria:',
    introShowBatteryAria: 'Mostrar Estado da Bateria',
    introUserViewLabel: '➖ Visualização de Usuário:',
    introUserViewAria: 'Alternar visualização de usuário',
    introResearcherDisabledLog: 'Desativado temporariamente os privilégios de Pesquisador!',
    introContinueBtn: 'Continuar',
    introBackHomeAria: 'Voltar para a tela inicial',
    introReturnedHomeLog: 'Retornado para a tela inicial',
    introRobotConnectedHeading: 'Robô conectado! Pressione o botão "Continuar" para prosseguir',
    introConnectFirstHeading: 'Primeiramente, conecte-se ao robô antes de continuarmos',
    introRobotConnectionLabel: '➖ Conexão com o Robô: ',
    introOnline: 'Online',
    introOffline: 'Offline',
    introBatteryStatusLabel: '➖ Estado da Bateria: ',
    introConnectRobotPrompt: 'Conecte ao Robô!',
    introConnectRobotBtn: 'Conectar-se ao Robô',
    introBackModesAria: 'Voltar para a seleção de modos',
    introReturnedModesLog: 'Retornado para a seleção de modos',

    // Chat.tsx
    chatGreeting: 'Olá! Eu sou a NARA, sua assistente cognitiva. Como posso ajudar você agora?',
    chatChipDescribeLabel: 'Descrever ambiente',
    chatChipDescribePrompt: 'Descreva o ambiente ao meu redor.',
    chatChipCrossDoorLabel: 'Atravessar porta',
    chatChipCrossDoorPrompt: 'Atravessar a porta.',
    chatChipFreeTableLabel: 'Ir até a mesa livre',
    chatChipFreeTablePrompt: 'Ir até a mesa livre.',
    chatChipInspectHandleLabel: 'Observar puxador',
    chatChipInspectHandlePrompt: 'Observar o puxador da porta.',
    chatChipStopNowLabel: 'Parar agora!',
    chatChipStopNowPrompt: 'Parar agora!',
    chatLangAutoTitle: 'Modo automático (detecta PT-BR ou EN)',
    chatLangPtTitle: 'Português (Brasil)',
    chatLangEnTitle: 'Inglês (EUA)',
    chatRequestCancelled: 'Pedido cancelado.',
    chatLateResultPrefix: 'Resultado de',
    chatVoiceUnsupported: 'Reconhecimento de voz não suportado neste navegador.',
    chatVoiceActivePrompt: 'Conversa por voz ativa. Clique no microfone para encerrar.',
    chatVoiceErrNotAllowed: 'Permita o microfone no navegador e clique novamente para conversar.',
    chatVoiceErrNoMic:
      'Não encontrei um microfone disponível. Verifique a conexão e tente novamente.',
    chatVoiceErrInterrupted:
      'O reconhecimento de voz foi interrompido. Verifique a conexão e clique no microfone para tentar novamente.',
    chatUserPrefix: 'Você',
    chatProcessing: 'Processando seu pedido…',
    chatPanelAria: 'Painel da assistente NARA',
    chatTitle: 'Assistente NARA',
    chatLangSwitchAria: 'Modo de idioma da assistente',
    chatReadyBadge: 'Pronta',
    chatListeningPrefix: 'Ouvindo',
    chatVoiceActiveBanner: 'Conversa por voz ativa',
    chatHistoryAria: 'Histórico da conversa com NARA',
    chatResponsePlaceholder: 'Resposta',
    chatQuickCommandsAria: 'Comandos rápidos para a NARA',
    chatStopLatchedBanner: 'Parada travada — libere o controle antes de comandar movimento.',
    chatReleasing: 'Liberando…',
    chatRetry: 'Tentar novamente',
    chatCommandInputAria: 'Comando para NARA',
    chatCommandPlaceholder: 'Digite uma pergunta ou comando (Enter envia)',
    chatCancel: 'Cancelar',
    chatUnmuteAria: 'Ativar voz da NARA',
    chatMuteAria: 'Silenciar voz da NARA',
    chatUnmuteTitle: 'Voz silenciada — clique para ativar',
    chatMuteTitle: 'Silenciar fala da NARA',
    chatStopVoiceAria: 'Encerrar conversa por voz',
    chatStartVoiceAria: 'Iniciar conversa por voz',
    chatSendCommandAria: 'Enviar comando',

    // Chat.tsx — real-chair runtime (shadow mode, propose-and-confirm, push-to-talk)
    shadowModeBadge: 'MODO SOMBRA (SOMENTE LEITURA)',
    shadowModeHint:
      'Nenhum movimento, meta Nav2 ou comando de porta é enviado. A NARA apenas registra as decisões.',
    proposalTitle: 'Movimento aguardando confirmação',
    proposalRegionAria: 'Proposta de movimento da NARA aguardando sua confirmação',
    proposalExpiresIn: 'Expira em',
    proposalConfirmBtn: 'Confirmar movimento',
    proposalCancelBtn: 'Cancelar',
    proposalSending: 'Enviando…',
    proposalExpired: 'A proposta expirou. Peça o movimento novamente.',
    proposalConfirmed: 'Movimento confirmado. A navegação segura assume o controle.',
    proposalCanceled: 'Proposta cancelada. Nenhum movimento foi enviado.',
    proposalActionFailed: 'Não foi possível registrar sua resposta à proposta.',
    pushToTalkActive: 'Push-to-Talk ativo (cadeira física)',
    pushToTalkMicTitle:
      'Push-to-Talk: clique, fale um único pedido e a escuta encerra sozinha.',

    // Battery.tsx
    batteryRegionAria: 'Bateria do robô',
    batteryLabel: 'Bateria',
    batteryDisconnected: 'Sem conexão',
    batteryConnectHint: 'Conecte o robô para receber a leitura da bateria.',
    batteryWaiting: 'Aguardando a leitura da bateria.',
    batteryVoltage: 'Tensão',
    batteryCharge: 'Carga',
    batteryNotReported: 'Não informada',
    batteryNoData: 'Sem dados',
    batteryStatusCharging: 'Carregando',
    batteryStatusFull: 'Carregada',
    batteryStatusGood: 'Boa',
    batteryStatusLow: 'Fraca',
    batteryStatusCritical: 'Depletada',
    batteryLowAlert: 'Bateria fraca, carregamento necessário!',
    batteryCriticalAlert: 'Bateria em estado crítico, carregue imediatamente!',
  },
  en: {
    // App.tsx — session, error boundaries & operation bar
    checkingSession: 'Checking session…',
    loadingLangGraph: 'Loading LangGraph…',
    loadingArchitecture: 'Loading code architecture…',
    loadingSurfaceMesh: 'Loading 3D mesh…',
    boundaryDoorNotice: 'Door notice',
    boundaryLangGraph: 'LangGraph',
    boundaryArchitecture: 'Code architecture',
    boundaryRobotSelection: 'Robot selection',
    boundaryCognitiveStatus: 'Cognitive status',
    boundarySettings: 'Settings',
    boundaryDashboard: 'Operation dashboard',
    boundaryAssistant: 'NARA Assistant',
    boundarySurfaceMesh: 'RGB-D Mesh',
    rosConnected: 'ROS connected',
    rosDisconnected: 'ROS disconnected',
    operationControlsAria: 'Operation controls',
    assistant: 'Assistant',
    langGraph: 'LangGraph',
    enableDarkTheme: 'Enable dark theme',
    enableLightTheme: 'Enable light theme',
    darkTheme: 'Dark theme',
    lightTheme: 'Light theme',
    switchRobot: 'Switch robot',
    connect: 'Connect',
    awaitingConfirmation: 'Awaiting confirmation…',
    lockControl: 'Lock control',
    releaseControl: 'Release control',
    disableWasd: 'Disable WASD',
    enableWasd: 'WASD control',
    stopTitle: 'Immediate emergency stop (Esc key)',
    stop: 'Stop',

    // Map.tsx
    mapTitle: 'SLAM Map',
    mapUpdating: 'Updating map…',
    mapNavigating: 'Navigating',
    mapOpenMesh: 'RGB-D Mesh',
    mapViewportAria: 'Select map destination: use arrow keys and Enter',
    mapViewportTitle: 'Click the map or use arrow keys and Enter to send a destination',
    mapClickableAlt: 'Clickable SLAM map',
    mapAwaitingSlam: 'Awaiting SLAM map',
    mapRosCanvasAria: 'Clickable ROS 2 occupancy map',
    mapAwaitingPrefix: 'Awaiting',
    mapSelectedRobot: 'selected robot',
    mapDefaultFooter: 'Click a free area to navigate',
    mapNoConnection: 'Not connected to the robot.',
    mapAwaitingObserved: 'Awaiting observed SLAM map.',
    mapStopLatched: 'Stop is latched. Use Release control before navigating.',
    mapMissionActive: 'Wait for the current mission to finish before sending another goal.',
    mapGoalSent: 'Goal sent to Nav2.',
    mapGoalFailed: 'Could not send goal to Nav2.',
    mapChooseFreeArea: 'Choose an observed free area on the map.',
    mapGoalPublished: 'Goal published to the configured topic.',

    // SurfaceMeshView.tsx
    surfaceTitle: 'Observed surfaces',
    surfaceFrame: 'Fit view',
    surfaceExportPly: 'Export .PLY',
    surfaceExportPlyTitle: 'Exports the current 3D mesh in ASCII .PLY format with the active color mode',
    surfaceStopChair: 'Stop chair',
    surfaceClose: 'Close',
    surfaceColorLabel: 'Color:',
    surfaceColorModeAria: '3D mesh color mode',
    surfaceColorRgb: 'Original RGB',
    surfaceColorElevation: 'Elevation (Z)',
    surfaceColorConfidence: 'Confidence / Source',
    surfaceShadingToggle: '3D Lighting',
    surfaceShadingTitle: 'Toggle between soft 3D shaded lighting and flat unlit colors',
    surfaceMarkers3d: '3D Markers',
    surfaceShowHypotheses: 'Show hypotheses',
    surfaceLegendElevationAria: 'Elevation legend',
    surfaceLegendConfidenceAria: 'Mesh confidence legend',
    surfaceLegendRebased: 'SLAM adjusted',
    surfaceLegendAnchored: 'Graph anchored',
    surfaceLegendOdom: 'RGB-D odometry',
    surfaceCanvasAria: '3D RGB-D surface mesh',
    surfaceAwaiting: 'Awaiting observed RGB-D surfaces…',
    surfaceStopped: 'Wheelchair stopped. Release control in operation for a new mission.',
    surfaceTimeout: 'Timed out while updating 3D mesh',
    surfaceUnavailable: 'Mesh unavailable',
    surfaceInvalidData: 'Invalid 3D mesh data received from gateway',
    surfaceExportFailed: 'Failed to export .PLY.',
    surfaceInspectHint:
      'Hover over a marker or use the left and right arrow keys to read its description.',
    surfaceHelp:
      'Drag with left button to pan; middle button to orbit; scroll wheel to zoom. Holes indicate unmeasured surfaces.',
    surfaceWebglLost:
      '3D graphics context lost. Close and reopen this dialog to restore the view.',

    // DetectionCamera.tsx & SwitchCode.tsx
    cameraAltFront: 'ZED · front',
    cameraUser: 'User camera',
    cameraPrimary: 'Main camera',
    cameraSecondary: 'Secondary camera',
    cameraTopicUnconfigured: 'Topic not configured yet.',
    cameraLoadError: 'Could not load zed · front. Check your connection.',
    cameraLoadErrorPrefix: 'Could not load',
    cameraLoadErrorSuffix: '. Check your connection.',
    detectionsHide: 'Hide detections',
    detectionsShow: 'Show detections',
    detectionsLive: 'Live camera',
    detectionsReconnecting: 'Live camera · reconnecting detections…',

    // DoorAccessPanel.tsx
    doorTrigger: 'Authorize door',
    doorTriggerTitle: 'Stops the chair and opens door access authorization',
    doorDialogTitle: 'Door access',
    doorClose: 'Close',
    doorPrivacyNote:
      'The password is sent only to the access controller. It never enters NARA chat.',
    doorDeviceLabel: 'Registered device',
    doorDeviceLocationLabel: 'Actuator location',
    doorOutOfRangeNote:
      'Actuator is out of range or belongs to another room. Approach and face the correct door before binding or authorizing.',
    doorObservedLabel: 'Door observed by camera',
    doorSelectPlaceholder: 'Select door',
    doorNoneObserved: 'No door observed recently',
    doorAwaitingReadingOption: 'awaiting fresh reading…',
    doorAwaitingReadingNotice:
      'Awaiting a fresh reading of the selected doorway before authorizing…',
    doorObserveBtn: 'Observe door',
    doorObserveRequested: 'Observation requested. Wait for a fresh capture of the door.',
    doorPortalRefPrefix: 'Doorway geometric reference',
    doorDistanceLabel: 'Distance',
    doorDirectionLabel: 'Direction',
    doorAhead: 'ahead',
    doorLeft: 'to the left',
    doorRight: 'to the right',
    doorCaptureUnavailable: 'Capture unavailable. Use Observe door to grab another frame.',
    doorCaptureAlt: 'Capture where the door was observed',
    doorBindBtn: 'Bind this device to door',
    doorBindSuccess: 'Device bound to the observed door.',
    doorBindAdminNote:
      'This door must be bound to the access device by an administrator.',
    doorPasswordLabel: 'Access password',
    doorPasswordHint: 'Enter at least 4 characters to submit.',
    doorAuthorizeOpen: 'Authorize opening',
    doorOpenRequested: 'Opening requested. Wait for mechanism confirmation.',
    doorChangePasswordSummary: 'Change device password',
    doorSetPasswordSummary: 'Set device password',
    doorNewPasswordLabel: 'New password',
    doorSavePasswordBtn: 'Save password',
    doorPasswordSaved: 'Password configured. Enter it in the authorization field to open.',
    doorProcessing: 'Processing request…',
    doorProgressAria: 'Door opening progress',
    doorCancelOpenBtn: 'Cancel opening',
    doorOpenCanceled: 'Opening canceled.',
    doorStopFailed: 'Could not stop the wheelchair. Use Stop before trying again.',
    doorStoppedReady: 'Wheelchair stopped. Choose the door and authorize opening.',
    doorMechanismOpen:
      'Mechanism open. Close this panel and click Release control before crossing.',
    doorInterruptedPrefix: 'Opening interrupted:',
    doorActionFailed: 'Could not complete the request.',
    doorOpOpening: 'Opening',
    doorOpOpen: 'Open',
    doorOpInterrupted: 'Interrupted',
    doorOpCanceled: 'Canceled',
    doorOpInProgress: 'In progress',

    // HandleFreshnessMeter.tsx
    handleMeterAria: 'Handle freshness meter',
    handleTitle: 'Handle',
    handleConflictStage: 'Geometric conflict (> 8 cm)',
    handleViewsUnit: 'views',
    handleProgressAria: 'Independent handle views',
    handleExpired: 'Expired · new view required',
    handleFreshnessLabel: 'Freshness',
    handleBaselineLabel: 'Baseline',
    handleParallaxLabel: 'Parallax',
    handleConflictNote: 'View divergence — re-observe',

    // CognitiveExplainBanner.tsx
    explainTriggerPrefix: 'Safety:',
    explainTriggerSuffix: '— click to view diagnostics',
    explainRegionAria: 'Cognitive explanation and safety bridge status',
    explainLidarTitle: 'LiDAR measured distances',
    explainLidarF: 'F',
    explainLidarL: 'L',
    explainLidarR: 'R',
    explainMotionLabel: 'Motion:',
    explainExplorationLabel: 'Exploration:',
    explainGoalsUnit: 'goals',
    explainLangGraphTitle: 'Open real-time LangGraph diagram',
    explainClose: 'Close',
    explainCurrentStatus: 'Current status',
    explainNextStep: 'Next step:',
    explainVetoesTitle: 'Vetoes & sensors',
    explainNoVetoes: 'No active safety vetoes.',
    explainLidarStaleVeto: 'LiDAR reading older than 0.50 s',
    explainScanFront: 'Front',
    explainScanRear: 'Rear',
    explainBridgeReason: 'Log:',
    explainAuthorityFallback:
      'LiDAR/Nav2 (30 Hz) and emergency stop operate outside the LLM/VLM.',
    explainAuthorityStrong: 'AI-independent safety',
    explainAuthorityRest: 'LiDAR/Nav2 (30 Hz) operate outside the LLM/VLM',
    explainExternalBaseNav2: 'Base Nav2 control',
    explainShadowReadonly: 'Shadow mode (read-only)',

    // SceneView.tsx & Research.tsx
    sceneAria: 'NARA 3D scene. Left button pans, middle button orbits, wheel zooms.',
    sceneRefGazebo: 'Gazebo reference (debug)',
    sceneObservedRgbd: 'Observed RGB-D',
    sceneFocusNara: 'Locate NARA',
    sceneFit: 'Fit view',
    sceneResetting: 'Reset in progress — synchronizing chair and map…',
    sceneLoadingModel: 'Loading NARA CAD model…',
    sceneObservedPlaces: 'Observed places',
    scenePhotosUnit: 'photos',
    sceneClose: 'Close',
    sceneVisualHypothesis: 'Visual hypothesis localized by RGB-D.',
    sceneErrEnv: 'Environment: ',
    sceneErrModel: 'NARA Model: ',
    sceneErrTelemetry: 'Telemetry: ',
    sceneErrMap: 'Map: ',
    missionExplore: 'Explore',
    missionSaveMap: 'Save map',
    missionResetCorridor: 'Reset in corridor',
    missionResetting: 'Resetting…',
    missionConnecting: 'Connecting to gateway…',
    missionGatewayDisconnected: 'Gateway disconnected',

    // GatewayAPI.ts & LLMService.ts
    gatewayDefaultError: 'Could not communicate with the robot.',
    gatewayTimeoutError: 'Communication with the robot timed out. Please try again shortly.',
    gatewayNetworkError: 'Failed to connect to the robot gateway.',
    assistantQueryFailed: 'Could not reach NARA.',

    // DoorHelpNotice.tsx
    doorHelpKindDefault: 'the door',
    doorHelpKindGlassSliding: 'the sliding glass door',
    doorHelpKindGlass: 'the glass door',
    doorHelpKindManual: 'the manual door',
    doorHelpAckFailed: 'Could not acknowledge the request.',
    doorHelpAria: 'Assistance request',
    doorHelpUrgentBadge: 'Urgent request',
    doorHelpAskedPrefix: 'requested help opening',
    doorHelpExpiresIn: 'Expires in',
    doorHelpAckSending: 'Acknowledging…',
    doorHelpAckBtn: 'Acknowledge request',

    // PanelErrorBoundary.tsx
    panelUnexpectedError: 'Unexpected error',
    panelCompactErrorSuffix: 'error',
    panelRetryBtn: 'Try again',
    panelErrorAriaPrefix: 'Error in panel',
    panelFailureHeading: 'Panel failure:',
    panelSafetyActiveNote:
      'Safety and emergency stop controls remain active in the top bar.',
    panelDetailPrefix: 'Detail:',
    panelReloadBtn: 'Reload panel',

    // Configuration.tsx
    configToggleAria: 'Settings',
    configTabsAria: 'Settings tabs',
    configTabMain: 'Main',
    configTabTools: 'Tools',
    configTabAppearance: 'Appearance',
    configTabAdvanced: 'Advanced',
    configConnectionHeading: 'Connection Options',
    configConnectRosAria: 'Connect to ROS 2',
    configRosConnected: 'Connected to ROS 2!',
    configConnectRos: 'Connect to ROS 2',
    configDisconnectRosAria: 'Disconnect from ROS 2',
    configDisconnect: 'Disconnect',
    configLogoutAria: 'Sign out',
    configReturnedHomeLog: 'Returned to home screen',
    configLogout: 'Log out',
    configRobotHeading: 'Robot Options',
    configToggleWasdAria: 'Toggle WASD control',
    configDisableKeyboard: 'Disable Keyboard',
    configEnableKeyboard: 'Enable Keyboard',
    configSendStopAria: 'Send stop command to robot',
    configStopRobot: 'Stop Robot',
    configGeneralToolsHeading: 'General Tools',
    configToggleBatteryAria: 'Show or hide battery',
    configHideBattery: 'Hide Battery',
    configShowBattery: 'Show Battery',
    configRosToolsHeading: 'ROS 2 Tools',
    configToggleSlamAria: 'Show or hide SLAM map',
    configConnectRosFirst: 'Connect to ROS first!',
    configDisableSlam: 'Disable SLAM Map',
    configEnableSlam: 'Enable SLAM Map',
    configToggleRosMenuAria: 'Show or hide ROS menu',
    configDisableRosMenu: 'Disable ROS Menu',
    configEnableRosMenu: 'Enable ROS Menu',
    configCustomizationHeading: 'Customization Options',
    configToggleThemeAria: 'Toggle theme',
    configEnableDarkTheme: 'Enable Dark Theme',
    configEnableLightTheme: 'Enable Light Theme',
    configSelectedProfileHeading: 'Selected profile',
    configNotConfigured: 'Not configured',
    configEditHint: 'To edit connections, models, and topics, use “Switch robot” and “Edit profile”.',
    configOpenArchitecture: 'Open code architecture (/codigo)',

    // LangGraphView.tsx
    graphTitleCommands: 'Conversation & commands',
    graphTitlePerception: 'Environment perception',
    graphTitleExploration: 'Exploration',
    graphBlurbCommands: 'From user request to NARA action.',
    graphBlurbPerception: 'From observed image to place memory.',
    graphBlurbExploration: 'From destination selection to navigation.',
    graphStatusRunning: 'Running',
    graphStatusCompleted: 'Completed',
    graphStatusFailed: 'Failed',
    graphStatusWaiting: 'Waiting',
    graphHighlightSource: 'source',
    graphHighlightSafetyApproved: 'safety: approved',
    graphHighlightSafetyVetoed: 'safety: vetoed',
    graphHighlightAction: 'action',
    graphPollError: 'No update from the robot. Trying to reconnect…',
    graphLastReceivedNote: 'Displayed states are the last ones received.',
    graphHeading: 'How NARA works',
    graphSubheading: 'LangGraph · follow the path from perceiving to deciding and acting.',
    graphSafetyBridgePrefix: 'Safety bridge:',
    graphBackToOperation: 'Back to operation',
    graphSystemStepsAria: 'System stages',
    graphReconnecting: 'Reconnecting',
    graphReadyNextTask: 'Ready for the next task',
    graphConnecting: 'Connecting…',
    graphLegendHint: 'Click a circle to understand the stage.',
    graphCanvasAria: 'Stage diagram; scroll horizontally on small screens',
    graphSvgAria: 'Actual LangGraph connections',
    graphLastStateReceived: 'last state received',
    graphLoadingSteps: 'Loading robot stages…',
    graphDefaultNodeDesc:
      'This stage participates in the flow shown by the arrows. Its output is forwarded to the next stages in the graph.',
    graphTechDetailsSummary: 'Technical data for this stage',
    graphCloseDetailsAria: 'Close details',
    graphClose: 'Close',
    graphTimelinePrefix: 'Live timeline',
    graphTimelineEventSingular: 'event',
    graphTimelineEventsPlural: 'recent events',
    graphTimelineEmpty:
      'No cognitive decisions recorded in this session yet. Send a command in the Assistant to watch live.',
    graphSafetyFooter:
      'Circles show supervisor tasks. Sensors and emergency stop remain active in parallel, even while the model is thinking.',

    // Intro.tsx
    introLoginValidPrefix: 'Login successful! Welcome,',
    introFaceStarting: 'Starting facial recognition',
    introFaceUnavailable: 'Facial recognition unavailable',
    introFaceInvalid: 'Facial recognition invalid',
    introLoginHttpErrorPrefix: 'Login error',
    introInvalidCredentials: 'Invalid credentials',
    introServerConnectionError: 'Server connection error',
    introLoginHeading: 'Sign In',
    introUsernameLabel: 'Username:',
    introUsernamePlaceholder: 'Enter your username',
    introPasswordLabel: 'Password:',
    introPasswordPlaceholder: 'Enter your password',
    introSignInBtn: 'Sign in',
    introWelcomePrefix: 'Welcome,',
    introInitialConfigHeading:
      'Select your initial settings, then press “Continue” when finished',
    introShowBatteryLabel: '➖ Show Battery Status:',
    introShowBatteryAria: 'Show Battery Status',
    introUserViewLabel: '➖ User View:',
    introUserViewAria: 'Toggle user view',
    introResearcherDisabledLog: 'Researcher privileges temporarily disabled!',
    introContinueBtn: 'Continue',
    introBackHomeAria: 'Back to home screen',
    introReturnedHomeLog: 'Returned to home screen',
    introRobotConnectedHeading: 'Robot connected! Press "Continue" to proceed',
    introConnectFirstHeading: 'Please connect to the robot before continuing',
    introRobotConnectionLabel: '➖ Robot Connection: ',
    introOnline: 'Online',
    introOffline: 'Offline',
    introBatteryStatusLabel: '➖ Battery Status: ',
    introConnectRobotPrompt: 'Connect to the Robot!',
    introConnectRobotBtn: 'Connect to Robot',
    introBackModesAria: 'Back to mode selection',
    introReturnedModesLog: 'Returned to mode selection',

    // Chat.tsx
    chatGreeting: 'Hello! I am NARA, your smart wheelchair assistant. How can I help you right now?',
    chatChipDescribeLabel: 'Describe surroundings',
    chatChipDescribePrompt: 'Describe the surroundings around me.',
    chatChipCrossDoorLabel: 'Cross doorway',
    chatChipCrossDoorPrompt: 'Cross the doorway.',
    chatChipFreeTableLabel: 'Go to free table',
    chatChipFreeTablePrompt: 'Go to the free table.',
    chatChipInspectHandleLabel: 'Inspect handle',
    chatChipInspectHandlePrompt: 'Inspect the door handle.',
    chatChipStopNowLabel: 'Stop now!',
    chatChipStopNowPrompt: 'Stop now!',
    chatLangAutoTitle: 'Automatic mode (detects PT-BR or EN)',
    chatLangPtTitle: 'Portuguese (Brazil)',
    chatLangEnTitle: 'English (US)',
    chatRequestCancelled: 'Request cancelled.',
    chatLateResultPrefix: 'Result for',
    chatVoiceUnsupported: 'Voice recognition is not supported in this browser.',
    chatVoiceActivePrompt: 'Voice chat active. Click the microphone to stop.',
    chatVoiceErrNotAllowed: 'Allow microphone access in your browser and click again to talk.',
    chatVoiceErrNoMic: 'No available microphone found. Check your connection and try again.',
    chatVoiceErrInterrupted:
      'Voice recognition was interrupted. Check your connection and click the microphone to try again.',
    chatUserPrefix: 'You',
    chatProcessing: 'Processing your request…',
    chatPanelAria: 'NARA assistant panel',
    chatTitle: 'NARA Assistant',
    chatLangSwitchAria: 'Assistant language mode',
    chatReadyBadge: 'Ready',
    chatListeningPrefix: 'Listening',
    chatVoiceActiveBanner: 'Voice chat active',
    chatHistoryAria: 'Conversation history with NARA',
    chatResponsePlaceholder: 'Response',
    chatQuickCommandsAria: 'Quick commands for NARA',
    chatStopLatchedBanner: 'Stop latched — release control before commanding movement.',
    chatReleasing: 'Releasing…',
    chatRetry: 'Retry',
    chatCommandInputAria: 'Command for NARA',
    chatCommandPlaceholder: 'Type a question or command (Enter sends)',
    chatCancel: 'Cancel',
    chatUnmuteAria: 'Unmute NARA voice',
    chatMuteAria: 'Mute NARA voice',
    chatUnmuteTitle: 'Voice muted — click to unmute',
    chatMuteTitle: 'Mute NARA speech',
    chatStopVoiceAria: 'Stop voice chat',
    chatStartVoiceAria: 'Start voice chat',
    chatSendCommandAria: 'Send command',

    // Chat.tsx — real-chair runtime (shadow mode, propose-and-confirm, push-to-talk)
    shadowModeBadge: 'SHADOW MODE (READ-ONLY)',
    shadowModeHint:
      'No motion, Nav2 goal, or door command is sent. NARA only logs its decisions.',
    proposalTitle: 'Movement awaiting confirmation',
    proposalRegionAria: 'NARA movement proposal awaiting your confirmation',
    proposalExpiresIn: 'Expires in',
    proposalConfirmBtn: 'Confirm movement',
    proposalCancelBtn: 'Cancel',
    proposalSending: 'Sending…',
    proposalExpired: 'The proposal expired. Please request the movement again.',
    proposalConfirmed: 'Movement confirmed. Safe navigation is taking over.',
    proposalCanceled: 'Proposal canceled. No movement was sent.',
    proposalActionFailed: 'Could not record your answer to the proposal.',
    pushToTalkActive: 'Push-to-Talk active (physical chair)',
    pushToTalkMicTitle:
      'Push-to-Talk: click, say a single request, and listening stops on its own.',

    // Battery.tsx
    batteryRegionAria: 'Robot battery',
    batteryLabel: 'Battery',
    batteryDisconnected: 'Disconnected',
    batteryConnectHint: 'Connect the robot to receive the battery reading.',
    batteryWaiting: 'Waiting for the battery reading.',
    batteryVoltage: 'Voltage',
    batteryCharge: 'Charge',
    batteryNotReported: 'Not reported',
    batteryNoData: 'No data',
    batteryStatusCharging: 'Charging',
    batteryStatusFull: 'Charged',
    batteryStatusGood: 'Good',
    batteryStatusLow: 'Low',
    batteryStatusCritical: 'Depleted',
    batteryLowAlert: 'Low battery, charging required!',
    batteryCriticalAlert: 'Battery critical, charge immediately!',
  },
} as const satisfies Record<UiLang, Record<string, string>>;

export type UiMessageKey = keyof typeof UI_MESSAGES.pt;
export type UiMessageTable = (typeof UI_MESSAGES)[UiLang];

export function getUiMessages(lang: UiLang): UiMessageTable {
  return UI_MESSAGES[lang];
}

export function useUiLanguage() {
  const languageMode = useStore(ChatStore, (s) => s.languageMode);
  const lang = resolveUiLang(languageMode);
  return {
    languageMode,
    lang,
    isEn: lang === 'en',
    messages: UI_MESSAGES[lang],
  };
}

function isFinitePositive(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

function pluralEn(count: number, singular: string, plural: string): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

export function formatDoorBadgeLocalized(
  item: OverlayDetection,
  status: DoorVisualStatus,
  activeInspection: DoorInspectionTelemetry | null | undefined,
  lang: UiLang,
): string {
  if (lang === 'pt') {
    return formatDoorBadge(item, status, activeInspection);
  }
  if (status === 'open_confirmed') {
    const crossingTarget = Boolean(
      activeInspection?.active &&
        activeInspection.target_id &&
        item.id === activeInspection.target_id &&
        (activeInspection.stage === 'crossing' ||
          activeInspection.stage === 'door_inspection_confirmed_crossing'),
    );
    if (isFinitePositive(item.width_m)) {
      const widthText = `${item.width_m.toFixed(2)} m`;
      return crossingTarget ? `Crossing · ${widthText}` : `Open · ${widthText}`;
    }
    return crossingTarget ? 'Crossing' : 'Open';
  }
  if (status === 'verifying') {
    return 'Verifying…';
  }
  if (status === 'closed_or_glass') {
    return 'Closed / Glass';
  }
  return 'Door · approach';
}

export function formatObjectBadgeLocalized(item: OverlayDetection, lang: UiLang): string {
  if (lang === 'pt') {
    return formatObjectBadge(item);
  }
  const base = (item.label || 'Object').trim() || 'Object';
  const depthTag = isFinitePositive(item.depth_m) ? ` · ${item.depth_m.toFixed(1)} m` : '';
  if (item.source === 'rgbd_multiview') {
    return `${base}${depthTag}`;
  }
  if (item.source === 'rgbd_single_view') {
    return `${base}?${depthTag}`;
  }
  if (
    item.source === 'yolo_object' &&
    typeof item.confidence === 'number' &&
    Number.isFinite(item.confidence)
  ) {
    return `${base}? · ${Math.round(item.confidence * 100)}%`;
  }
  return `${base}?`;
}

export function formatDetectionSummaryLocalized(
  data: DetectionOverlayState | undefined,
  enabled: boolean,
  lang: UiLang,
): string {
  if (lang === 'pt') {
    return formatDetectionSummary(data, enabled);
  }
  if (!enabled) return 'Live camera';
  if (!data) return 'Live camera · awaiting analysis';
  if (!data.ready) return 'Live camera · awaiting recent analysis';
  if (!data.overlay_valid) return 'Live camera · updating overlays';

  const doors = [...(data.doors || []), ...(data.door_candidates || [])];
  const objects = data.objects || [];

  const counts: Record<DoorVisualStatus, number> = {
    open_confirmed: 0,
    verifying: 0,
    closed_or_glass: 0,
    needs_approach: 0,
  };
  for (const door of doors) {
    counts[classifyDoorStatus(door, data.door_inspection)]++;
  }

  const parts: string[] = [];
  if (doors.length > 0) {
    parts.push(pluralEn(doors.length, 'door', 'doors'));
    if (counts.open_confirmed > 0) {
      parts.push(`${counts.open_confirmed} open`);
    }
    if (counts.verifying > 0) {
      parts.push(`${counts.verifying} verifying`);
    }
    if (counts.closed_or_glass > 0) {
      parts.push(`${counts.closed_or_glass} closed`);
    }
    if (counts.needs_approach > 0) {
      parts.push(`${counts.needs_approach} to approach`);
    }
  }

  if (objects.length > 0) {
    parts.push(
      doors.length > 0
        ? pluralEn(objects.length, 'object', 'objects')
        : pluralEn(objects.length, 'object detected', 'objects detected'),
    );
  }

  if (parts.length === 0) {
    return 'Live camera · no doors in frame';
  }
  return parts.join(' · ');
}

export function formatInspectionBannerTextLocalized(
  inspection: DoorInspectionTelemetry | null | undefined,
  lang: UiLang,
): string | null {
  if (lang === 'pt') {
    return formatInspectionBannerText(inspection);
  }
  if (!inspection?.active) return null;
  const stage = (inspection.stage || '').trim();
  const detail = (inspection.detail || '').trim();
  if (
    stage === 'approaching_to_verify' ||
    stage === 'door_approaching_to_inspect' ||
    stage === 'approaching'
  ) {
    return 'Approaching to verify opening';
  }
  if (stage === 'measuring_aperture' || stage === 'inspecting' || stage === 'verifying') {
    return 'Verifying opening with RGB-D and LiDAR';
  }
  if (stage === 'crossing' || stage === 'door_inspection_confirmed_crossing') {
    return 'Opening confirmed · starting crossing';
  }
  if (detail) {
    return detail.length > 64 ? `${detail.slice(0, 61)}…` : detail;
  }
  return 'Verifying door…';
}

export type ChatQuickChip = {
  label: string;
  prompt: string;
  emergency?: boolean;
};

export function getChatQuickChips(lang: UiLang): readonly ChatQuickChip[] {
  const ui = UI_MESSAGES[lang];
  return [
    { label: ui.chatChipDescribeLabel, prompt: ui.chatChipDescribePrompt },
    { label: ui.chatChipCrossDoorLabel, prompt: ui.chatChipCrossDoorPrompt },
    { label: ui.chatChipFreeTableLabel, prompt: ui.chatChipFreeTablePrompt },
    { label: ui.chatChipInspectHandleLabel, prompt: ui.chatChipInspectHandlePrompt },
    { label: ui.chatChipStopNowLabel, prompt: ui.chatChipStopNowPrompt, emergency: true },
  ];
}

export function getChatVoiceErrorMessage(error: string, lang: UiLang): string {
  const ui = UI_MESSAGES[lang];
  if (error === 'not-allowed' || error === 'service-not-allowed') {
    return ui.chatVoiceErrNotAllowed;
  }
  if (error === 'audio-capture') {
    return ui.chatVoiceErrNoMic;
  }
  return ui.chatVoiceErrInterrupted;
}

export function formatDoorHelpKind(kind: string | null | undefined, lang: UiLang): string {
  const ui = UI_MESSAGES[lang];
  if (!kind) return ui.doorHelpKindDefault;
  if (kind === 'glass_sliding') return ui.doorHelpKindGlassSliding;
  if (kind === 'glass') return ui.doorHelpKindGlass;
  if (kind === 'manual') return ui.doorHelpKindManual;
  return `${ui.doorHelpKindDefault} (${kind})`;
}

export type BatteryStatusKey = 'charging' | 'full' | 'good' | 'low' | 'critical' | 'no_data';

/** Canonical stored battery status strings (kept in PT-BR for ROStore / assistant-context compatibility). */
export const BATTERY_STATUS_CANONICAL: Record<BatteryStatusKey, string> = {
  charging: 'Carregando',
  full: 'Carregada',
  good: 'Boa',
  low: 'Fraca',
  critical: 'Depletada',
  no_data: 'Sem dados',
};

export function batteryStatusFromPercentage(percentage: number | null | undefined): BatteryStatusKey {
  if (typeof percentage !== 'number' || !Number.isFinite(percentage)) return 'no_data';
  if (percentage >= 70) return 'full';
  if (percentage >= 30) return 'good';
  if (percentage >= 15) return 'low';
  return 'critical';
}

/**
 * Resolves any stored/backend battery status (PT-BR canonical, EN words, or ROS-style codes)
 * into a language-neutral key. Unknown/empty statuses fall back to the percentage bands,
 * and a missing percentage always resolves to `no_data` (never a fictitious `0%`).
 */
export function resolveBatteryStatusKey(
  status: string | null | undefined,
  percentage?: number | null,
): BatteryStatusKey {
  const raw = typeof status === 'string' ? foldStatus(status) : '';
  if (raw === 'carregando' || raw === 'charging' || raw === '1') return 'charging';
  if (raw === 'carregada' || raw === 'full' || raw === 'charged') return 'full';
  if (raw === 'boa' || raw === 'good' || raw === 'ok') return 'good';
  if (raw === 'fraca' || raw === 'low') return 'low';
  if (raw === 'depletada' || raw === 'critical' || raw === 'depleted' || raw === 'critica') {
    return 'critical';
  }
  if (raw === 'sem dados' || raw === 'no data' || raw === 'no_data') return 'no_data';
  return batteryStatusFromPercentage(percentage);
}

function foldStatus(status: string): string {
  return status
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .trim()
    .toLowerCase();
}

export function formatBatteryStatus(
  status: string | null | undefined,
  percentage: number | null | undefined,
  lang: UiLang,
): string {
  const ui = UI_MESSAGES[lang];
  switch (resolveBatteryStatusKey(status, percentage)) {
    case 'charging':
      return ui.batteryStatusCharging;
    case 'full':
      return ui.batteryStatusFull;
    case 'good':
      return ui.batteryStatusGood;
    case 'low':
      return ui.batteryStatusLow;
    case 'critical':
      return ui.batteryStatusCritical;
    default:
      return ui.batteryNoData;
  }
}

export const LANGGRAPH_DESCRIPTIONS_EN: Record<string, string> = {
  __start__: 'Cognitive graph entry point after deterministic emergency-stop triage.',
  __end__: 'Supervisor turn completion with state consolidated in session memory.',
  parse_intent:
    'The local model interprets the conversation and proposes a tool with typed arguments, with zero direct motor authority.',
  safety_guard:
    'Deterministic code checks active authorization, LiDAR sensors, and metric limits; sensors can veto any action.',
  motion_executor:
    'Executes the validated short displacement and measures progress via odometry. Emergency stop remains independent of the LLM.',
  vision_describer:
    'Queries the local VLM on the current ZED camera capture to describe the surroundings to the occupant.',
  autonomous_explorer:
    'Starts or stops Nav2-supervised autonomous exploration, always subject to the safety bridge.',
  map_3d_exporter:
    'Saves the observed map, RGB-D cloud/mesh, and session metadata for inspection and research.',
  generate_response:
    'Reports the actual outcome recorded in telemetry, including refusals, blocks, and interruptions.',
  query_map:
    'Queries semantic memory of regions, doors, and objects observed in this session without actuating motors.',
  observe_map:
    'Requests a fresh TF-synchronized RGB-D capture to enrich scene perception.',
  query_sensors:
    'Reads LiDAR distances, safety bridge status, and active sensors directly from telemetry.',
  navigate_to_landmark:
    'Plans safe approach to a multi-view localized object or landmark, validating free clearance (e.g., under-table knee space).',
  navigate_to_place:
    'Resolves a visited room in topological memory and sends a validated goal to Nav2 while keeping sensor vetoes active.',
  resume_navigation:
    'Resumes a paused route only if the scene, map, and control authorization remain consistent.',
  follow_corridor:
    'Follows the clear corridor axis counting depth-observed doorways, stopping on blockage or deviation.',
  cross_door:
    'Verifies doorway geometry, clear passage lanes, and open mechanism before dispatching goals to Nav2.',
  approach_door:
    'Positions the wheelchair at a safe observation standoff in front of the doorway before deciding or requesting passage.',
  assist_door:
    'Manages operator help requests or safe handle approach, requiring 3 consistent views within a 120 s window and two-step consent.',
  motion_gate:
    'Holds motion intents for explicit occupant confirmation or logs an audit entry without actuating motors in shadow mode.',
  CaptureContext:
    'Synchronizes RGB image, depth map, camera intrinsics, and TF pose in the map frame.',
  ObjectDetector:
    'Detects door and object candidates in the image; RGB-D depth and TF confirm their 3D geometry.',
  VLMExtract:
    'The local vision model analyzes relevant keyframes in the background; braking never depends on it.',
  GroundAndStore:
    'Projects 2D observations into SLAM-anchored 3D coordinates and clusters independent evidence.',
  EvidenceGate:
    'Applies geometric and multi-view consistency criteria before promoting hypotheses to supported landmarks.',
  SynthesizePlace:
    'Consolidates the room description from confirmed interior views of the current visit.',
  PersistObservation:
    'Atomically records observed landmarks and frames into the active map session.',
  PlacePolicy:
    'Selects the next exploratory objective based on coverage gaps and free frontiers.',
  SelectViewpoint:
    'Picks a safe, reachable viewpoint to reduce visual uncertainty or inspect a door handle.',
  InspectDoor:
    'Evaluates opening width, leaf depth, and open confirmation before considering a crossing.',
  DispatchGuard:
    'Validates the metric target against stop latch, sensors, and costmap before dispatching to Nav2.',
  DispatchNav2:
    'Sends the validated metric goal to Nav2 and monitors completion, failure, or cancellation.',
};
