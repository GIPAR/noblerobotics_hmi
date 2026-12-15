# Continuidade da tarefa e faixa de travessia — 14/11/2026

## Falhas do operador e evidência

A sequência “atravesse a porta” → escolha esquerda → recusa por abertura incerta → “então passe pela direita” perdia o estado de escolha. O grafo limpava a tarefa ao resolver o ID, antes de saber se o executor poderia prosseguir. Na mensagem seguinte o modelo voltava a receber ferramentas de giro e deslocamento relativo. O novo teste de integração reproduziu essa perda de contexto antes da correção.

O executor agora conserva opções atuais após recusa sem movimento, mantendo validade por pose, mapa, geração, época e prazo. A transferência para assistência manual ou a chegada ao outro lado limpa essa escolha. Isso não implementa memória espacial de portas fora da câmera; essa continuidade ainda está pendente. Replay do Qwen real passou em cinco mensagens, incluindo “Então passe pela direita” e “a da dirieta”, com ação cross_door e o ID correto, sem ROS ou movimento. Latências observadas: 0,24–1,04 s.

Na sessão principal, a telemetria confirmou outro caso: cross_door portal-3 em aproximadamente 1,4 s, aproximação Nav2 succeeded e recusa de saída por falta de espaço confirmado. A leitura da grade preservada encontrou quatro células ocupadas na faixa central. Não eram apenas células desconhecidas. Um deslocamento lateral de aproximadamente 20 cm produzia uma faixa livre com a margem antiga de 5 cm.

**Essa faixa não constitui passagem aceita:** o Nav2 e o publicador de segurança usam 12 cm de margem. Na mesma grade, nenhuma das faixas testadas, inclusive inclinações entre −0,35 e +0,35 rad, ficou livre com essa margem. A consulta ComputePathToPose retornou uma rota, mas isso não comprova execução física nem consistência entre todos os verificadores.

## Alterações

- Busca limitada de faixas laterais dentro da largura medida do vão; verifica a projeção da cadeira e a ligação desde a pose atual. Não altera células ocupadas/desconhecidas.
- Etapa de alinhamento antes de enviar a saída lateral; mudança da faixa durante alinhamento exige nova observação.
- Margem padrão de aproximação/travessia unificada com SAFETY_MARGIN=0,12 m do supervisor. A margem de 5 cm aparece somente em replays diagnósticos explícitos, para preservar a evidência da discrepância anterior.
- Testes de transformação do mapa, margem, vão estreito, ligação ocupada, alinhamento e contexto após recusa. A grade capturada é fixture de teste; suas coordenadas não entram em regras de produção.

## Ensaios físicos e limite atual

`physical-offcentre/run1`: aproximação concluída; controlador RPP abortou a travessia por colisão prevista. Essa execução ainda usava a margem antiga e não tinha etapa de alinhamento. `physical-alignment/run1`: aproximação concluída, mas a avaliação seguinte não encontrou faixa livre; nenhum alinhamento/travessia foi concluído. Ambos terminaram passed:false e foram encerrados. Não afirmar que a busca lateral ou o alinhamento resolveu a missão do operador.

As alterações mais recentes de margem foram verificadas em replay/unidade; ainda precisam de ensaio físico completo. O próximo passo é obter uma observação complementar útil quando o corredor medido não passa na projeção de 12 cm, atualizar a geometria e tentar a travessia com limite de tentativas. Não reduzir a margem para fazer o teste passar.

## Rastreabilidade

Evidências em `nara-sim/evidence/door-task-continuation-20261114`: grade e contexto do operador, footprint-diagnostics.json, lateral-probe.json, padding-probe.json, angled-padding-probe.json, planner-only.json, qwen-replay.json, testes e dois ensaios físicos. A primeira tentativa de teste focado falhou na importação nara_navigation; o PYTHONPATH foi corrigido. Não contar essa falha de coleta como reprodução do defeito geométrico.

Sessão principal observada apenas em leitura. Sem restart, comando motor, commit ou push. Gateway continua na versão anterior enquanto o controle do operador está liberado. Os arquivos novos ainda não foram carregados pelo processo principal.

## Continuidade após mudança de lado — 27/11/2026

Teste do grafo reproduziu uma inversão: após a aproximação, uma pose estimada do outro lado do plano fazia o executor recalcular o sinal e enviar uma segunda meta de travessia na direção oposta. O executor agora conserva o lado inicial e interrompe antes de outra meta se essa relação mudar. A causa pode ser movimento, correção SLAM ou alteração da estimativa da porta; o teste não distingue essas causas nem prova ausência de falsos bloqueios quando a normal muda de sinal.

Reprodução: test_cross_door_skill.py::CrossDoorTests::test_approach_must_not_reverse_crossing_if_pose_jumps_across_portal falhou antes (2 metas), passou depois (1 meta). Suíte completa registrada em nara-sim/evidence/crossing-side-20261127/tests.log; nenhuma execução física ou implantação realizada. Serviços de simulação não estavam ativos. Reobservação automática e travessia integrada continuam pendentes.

## Validação de normal e frescor de câmera — 27/11/2026

A normal de um plano tem dois sinais equivalentes. A primeira proteção de lado podia rejeitar a mesma geometria ao inverter a normal. Um teste reproduziu a recusa; agora os sinais são alinhados antes da comparação. Uma variação grande de orientação (|cosseno| < 0,7) interrompe e requer nova referência. Os testes cobrem inversão equivalente, mudança de orientação e salto real de lado; não comprovam comportamento universal.

Ensaio físico isolado physical-normal/run1 (antes da alteração da normal) concluiu aproximação e travessia e registrou transição; parâmetros do controlador foram restaurados. physical-normal2/run1, já com normal corrigida, falhou após aproximação porque a câmera tinha 5,65 s; no snapshot posterior voltou a 0,13 s. Acrescentada espera máxima de 4 s por uma captura com idade ≤2 s, interrupção imediata por parada/época, e sem reclassificar dados velhos. Regressões reproduziram a recusa antiga e garantem cancelamento durante a espera.

Após essa alteração, physical-fresh/run1 e run2 terminaram passed:false sem enviar aproximação: o mapa não confirmou uma pose livre; a espera por câmera não chegou a ser exercitada fisicamente. Não inferir que o SLAM ficou pronto nem que o fluxo completo está corrigido. Suíte 639 testes, dois avisos, em nara-sim/evidence/crossing-side-20261127/tests-freshness.log. Três sessões são isoladas; bancada encerrada. Prioridade: entender a variação de mapa inicial e validar o caminho de espera em simulação.

## Diagnóstico da aproximação inicial e ensaio de atraso — 27/11/2026

A comparação das quatro grades arquivadas mostrou que os dois casos physical-fresh descartavam os melhores footprints por 4–8 amostras desconhecidas e zero ocupadas. A busca em passos de 5 cm nos mesmos limites encontrou zero footprints completamente conhecidos. Isto descarta apenas a hipótese de lacuna de amostragem nesse conjunto; não autoriza transformar células desconhecidas em livres. Evidências: approach-diagnostics.json e fine-probe.json em cada execução.

physical-fault/run1 injetou uma única idade artificial de câmera de 5,65 s na primeira leitura do executor após a aproximação; os outros dados de câmera, SLAM e navegação vieram da simulação isolada. A espera posterior recebeu uma leitura real e a cadeira completou a travessia, registrando transição: passed:true, falha injetada count=1, lado +2,925 para −1,383 m. O ensaio exercita o tratamento da idade atrasada no fluxo, não prova que o próprio transporte da câmera falhou e recuperou nem resolve a ausência de mapa livre observada nos outros testes. Fonte e logs preservados em physical-fault; bancada encerrada.

## Espera de atualização do mapa — 27/11/2026

Quando a primeira grade não oferece uma aproximação, o executor aguarda até quatro segundos por nova versão do mapa e volta a testar footprints medidos com a mesma margem. Stop/época cancela; mudança de pose, mapa ou geração exige novo pedido. Nenhuma célula é alterada. Regressões mostram atualização que viabiliza a meta e parada durante a espera; suíte 641 testes e dois avisos.

physical-mapwait/run1 forçou a primeira chamada do seletor de aproximação a retornar None, sem modificar a grade; a execução esperou atualização real da versão da grade, recalculou e atravessou na simulação com evento registrado (passed:true, initial_map_fault.count=1). Isso comprova somente essa sequência controlada; não demonstra que as grades reais physical-fresh se tornarão completas dentro de quatro segundos, nem implementa movimento para nova observação. Dados e hashes em crossing-side-20261127/physical-mapwait.

## Revalidação durante espera de mapa — 27/11/2026

O teste de regressão mostrou que, se a porta sumisse durante a espera da grade, a implementação anterior ainda despachava uma aproximação baseada no portal antigo. Agora exige portal recente no frame de navegação, geometria coerente e largura suficiente antes de usar uma atualização da grade. Uma mudança relevante de geometria exige nova observação. Teste falhou antes, passou depois; suíte 642 testes, dois avisos.

physical-revalidation/run1 repetiu a falha inicial artificial da busca e preservou grade SLAM real; não encontrou aproximação livre no prazo e terminou passed:false, sem meta enviada. Este resultado não invalida o teste anterior bem-sucedido nem comprova a nova revalidação em travessia física. A reobservação móvel de sombras segue pendente.

## Limite da reobservação no mapa capturado — 27/11/2026

Na grade physical-fresh/run1, a posição de aproximação central tinha uma célula desconhecida no limite do footprint. Uma busca em passos de 5 cm não encontrou posição de aproximação integralmente conhecida. Um ensaio offline testou também 244 combinações de deslocamentos até 0,6 m e giros até 0,4 rad, exigindo que toda a projeção, inclusive a inicial, estivesse em espaço conhecido com margem de 12 cm: zero candidatas. A projeção inicial abrangia 224 células desconhecidas por contagem discreta, principalmente na sombra da própria cadeira. Arquivo inspection-probe.json preserva o resultado; não é ensaio de movimento.

O obstáculo está na representação do espaço já ocupado pelo próprio corpo e na cobertura dos sensores, não apenas na resolução do seletor. A rotina de exploração possui tratamento da sombra sob a projeção atual, mas não constitui validação de segurança para reproduzi-lo em travessia. Antes de integrar reobservação móvel é necessário distinguir as áreas ocupadas pelo próprio corpo, cobertura/sensor atual e varredura do volume novo, mantendo o supervisor de velocidade e o Nav2; células desconhecidas à frente não devem ser convertidas em livres.

## Experimento offline da sombra do próprio corpo — 27/11/2026

Em cópia privada da grade physical-fresh/run1, o probe substituiu UNKNOWN por livre apenas dentro do footprint físico inicial: 139 células alteradas na cópia, zero das 244 manobras candidatas passaram na verificação conservadora de todo o volume. Um segundo probe de diagnóstico incluiu a margem de 12 cm na projeção inicial (224 células) e também retornou zero candidatas. Nenhum probe apaga ocupados, publica ou altera o mapa de operação; o segundo é apenas contrafactual e não autoriza tratar margem desconhecida como livre. A resolução da sombra inicial por si só não demonstrou uma manobra viável nessa grade. Arquivos inspection_own_body_probe.py, inspection_padded_body_probe.py e resultados em crossing-side-20261127.

Ainda é necessário combinar dados atuais de sensores e planejamento de observação, validando os volumes novos e a disponibilidade dos sensores. Não houve movimento físico nem alteração de comportamento de produção nesta análise.

## Projeção RGB-D da célula desconhecida — 27/11/2026

No pacote RGB-D terminal de physical-fresh/run1, a célula (~1,92; 0,53) no piso projeta no pixel (262;384) com profundidade esperada de ~2,077 m. A profundidade registrada no pixel foi ~0,660 m, resultando em ponto (~0,503; 0,169; 0,915) m no mapa: próximo da cadeira e dentro do envelope usado pelo filtro de autoimagem. A imagem terminal mostra parte da cadeira na região inferior. Na pose inicial praticamente zero, o mesmo cálculo com mask_self_depth marcou esse pixel; o filtro, corretamente, remove a medição própria e não inventa dados atrás dela.

Essa medição mostra uma oclusão nesse raio da câmera, não prova a origem da célula UNKNOWN na grade SLAM: physical-fresh usou SLAM LiDAR, e a captura RGB-D terminal não é necessariamente a leitura que originou a grade. Não é evidência de que a célula esteja livre ou de que elevar a câmera resolva o mapa. Próximo passo: relacionar raios LiDAR reais, TF e grade no mesmo timestamp, comparando pontos de vista em simulação.

## Captura temporal LiDAR/TF/grade — 27/11/2026

Uma nova bancada isolada, sem comando de movimento, registrou scan filtrado, TF na data do scan e grade com diferença de 0,4 s; uma segunda captura ocorreu 31 s de tempo simulado depois. A posição (~1,92;0,53) m, selecionada apenas como diagnóstico da sessão anterior, estava livre nas duas grades novas; sensor em (~0,844;0,000), distância à posição ~1,199 m e retorno mais próximo nessa direção ~2,241/2,233 m. Logs e arrays em lidar-audit. Dados sugerem visibilidade geométrica nessa nova sessão, mas uma grade temporalmente próxima não prova que incorporou aquele raio, e o alvo anterior não é uma correspondência comprovada entre sessões. O scan exato de physical-fresh não foi arquivado: a origem daquela célula desconhecida permanece indeterminada. Não se deve usar a amostra para preencher células. Bancada encerrada sem movimento.

## Scan arquivado na própria tentativa — 27/11/2026

O verificador passou a preservar scan_filtered, TF no timestamp do scan, idade de recepção e versão/idade da grade antes e depois da missão. Em physical-scan-capture/run1 a tentativa terminou sem aproximação: a pose central a 1,6 m apresentou duas células UNKNOWN únicas, aproximadamente (1,779;0,529) e (1,929;0,529) m. O scan registrado (idade 0,019 s, grade versão 7 recebida havia 0,703 s) tinha raios próximos dessas direções com retornos de 2,360/2,234 m, além das células (1,074/1,207 m do sensor). A diferença temporal impede afirmar que essa grade já integrou esse scan; uma linha de raio também não certifica todo o volume 3D. Não se mudaram valores da grade nem se enviou movimento.

Os arquivos scan-before.json, scan-terminal.json, grid-before.json, scan-grid-comparison.json, trace e source-hashes estão em physical-scan-capture. Falta capturar mapas sucessivos junto aos scans e reproduzir a evolução das células para compreender por que aguardam espaço livre; objetivo de reobservação e travessia HMI continua aberto.

## Revalidação visual durante espera e após aproximação — 27/11/2026

O verificador preservava o portal métrico durante a espera pela grade, mas não verificava se o vão continuava visível e medido. Duas regressões reproduziram o problema: durante a espera e após a aproximação, o detector poderia fornecer opening_uncertain, closed_hypothesis ou nenhuma observação, e o executor ainda enviava a meta. Quando há prévia de detecção, ambas as etapas agora exigem open_measured da mesma identidade antes de despachar. A ausência de prévia mantém a compatibilidade dos adaptadores existentes. Um teste positivo também confirma que uma abertura atual pode prosseguir.

Suíte completa: 645 testes, dois avisos FastAPI, em tests-current-crossing.log. physical-currentview/run1 forçou uma primeira falha de busca e não obteve aproximação livre; physical-reconfirm/run1 também recusou a aproximação inicial. Nenhuma dessas rodadas exercitou fisicamente a nova verificação na chegada. A marcação pode desaparecer quando a cadeira se aproxima; os detectores finais de ensaios anteriores estavam vazios depois de atravessar. Portanto, é indispensável testar a verificação durante a aproximação e, se necessário, obter uma observação complementar antes de tratar a ausência como impedimento permanente. Não afirmar que essa mudança resolveu a travessia real.

Em grid-history, 12 amostras da grade/scan em outra sessão conservaram livres as duas posições investigadas, com diferença de até 0,75 s entre timestamps. Reavaliação offline com geometria de portal da sessão anterior encontrou pose em 12/12; isso é diagnóstico entre sessões, não prova de correspondência espacial ou solução das células desconhecidas anteriores. Bancadas isoladas encerradas.

## Prévia durante a aproximação — 27/11/2026

`physical-viewtrace/run1` executou o grafo real, SLAM, Nav2 e detecção na bancada isolada; o rastreamento incluiu identidade, estado e distância das observações a cada amostra. A porta frontal permaneceu `open_measured` durante a aproximação e a etapa de saída foi despachada; a cadeira atravessou e o evento foi registrado (`passed:true`, +2,925 para −1,382 m). As marcações desapareceram após a cadeira entrar na passagem; não se deve confundir ausência após travessia com ausência no instante da autorização. O teste escolheu ID tipado e não exerceu linguagem natural.

`physical-lateralview/run1` viu duas portas e selecionou a direita pelo sinal do bearing, mas não confirmou uma pose livre para aproximar após a espera e terminou `passed:false` sem movimento. Logo não comprova o comportamento da guarda na chegada lateral nem a travessia da direita.

Na captura real de `physical-normal2`, a visão mediu 2,122 m para abertura nominal de colisão do cenário de aproximadamente 1,82 m; comparar uma vista a esse oráculo de teste aponta possível sobre-estimativa, sem avaliação de erro ou calibração geral. O valor visual não certifica acessibilidade. Grade, Nav2 e sensores continuam independentes. Evidências `physical-viewtrace`, `physical-lateralview`; ambos encerrados. A aquisição de vista adicional para UNKNOWN persistente continua pendente.

## Geometria interna, memória após giro e folha incerta — 27/11/2026

O perfil padrão edges tratava bordas externas como vão. Em captura RGB-D frontal, mediu 2,122 m para folga nominal do cenário de aproximadamente 1,82 m; em fixture sintética 0,80 m virou 0,893 m. O teste real e o sintético falharam antes da alteração. Agora são procuradas transições de profundidade consistentes em pelo menos três alturas e os pontos medidos do lado do batente são projetados pelas intrínsecas/TF da captura. No replay frontal obteve-se 1,805–1,809 m; em vista oblíqua 1,850/1,853 m. O cenário é oráculo apenas nos testes; não há coordenada, cor ou inventário do Gazebo na regra. Uma transição isolada não confirma geometria. O plano medido pode corresponder à face do batente em vez do seu centro; isto afeta referência topológica e precisa validação adicional. Estes dados não certificam precisão geral nem acessibilidade.

A memória pendente da conversa agora conserva opções ao girar se mapa, frame, geração, época e prazo permanecerem válidos. Se uma identidade é observada novamente, explica onde estava antes e onde aparece agora; opções fora da imagem são descritas como não vistas. O primeiro turno não move e pede nova escolha. Qwen real produziu o esclarecimento em 2,92 s em um replay; uma sequência de três turnos com transporte simulado cobriu a confirmação subsequente. Isso não comprova associação perfeita de identidades nem navegação pela HMI.

Teste adversarial sintético mostrou que folha opaca fechada recuada 0,4 m atrás do batente era erroneamente marcada aberta: diferença de profundidade identifica batentes, não estado de folha. Detectores RGB-D agora publicam geometria de largura com state/leaf_state desconhecidos; o contexto não a promove a open_measured ou traversable, inclusive para dados antigos marcados open. Prévia ausente também não autoriza travessia por node_cross_door. Os testes de trajetória com abertura confirmada usam explicitamente stub de evidência independente, que ainda não existe em produção. O resultado prático é que o comando automático de atravessar porta por essa percepção fica bloqueado até existir fonte independente adequada; não alegar solução integral. Rótulos no vídeo e no mapa distinguem largura estimada de abertura confirmada.

A proteção restringe o fluxo cross_door. Metas pelo mapa, exploração e navegação semântica usam outras entradas Nav2; não há prova de veto específico para vidro ao longo de toda rota. A segurança atual não foi validada para vidro invisível ao LiDAR e não deve ser considerada suficiente para cadeira ocupada. É necessário um contrato e teste de sistema para folha/rota em todos os caminhos de comando e dados reais.

Suíte final: 657 testes, dois avisos FastAPI (`tests-leaf-final.log`); build frontend passou com aviso de chunk. physical-innerjamb-right e physical-innerjamb-front não iniciaram aproximação por grade insuficiente e terminaram passed:false; foram feitos antes da política de folha incerta e não provam travessia atual. Bancadas encerradas. Sem implantação dos processos da NARA, sem commit/push.

## Estados não reconhecidos e telemetria da sessão — 27/11/2026

Reprodução de integração em `test_cross_door_skill.py::CrossDoorTests::test_unrecognized_live_door_state_never_dispatches_approach`: a primeira seleção de porta aceitava estados desconhecidos além de `opening_uncertain` e despachava uma meta de aproximação. Antes da correção, `unknown` provocou exatamente um envio ao Nav2 simulado; depois, somente `open_measured` passa para planejamento, enquanto as hipóteses de fechamento são encaminhadas explicitamente à assistência. Os 25 testes de travessia passaram. O teste positivo de abertura continua usando stub: ainda não existe associação comprovada de estado de folha ao portal observado.

O novo `tools/observe_navigation.py` acompanha, sem movimentar, a sessão que o operador iniciar: consulta três endpoints GET locais e grava somente campos permitidos, sem conversa, imagens ou pessoas, em JSONL novo com permissão 0600. Foram testados servidor local simulado, tratamento de indisponibilidade e privacidade; os campos foram confrontados com capturas antigas. O gateway atual estava desligado, portanto **não houve acompanhamento ao vivo**. Instruções e limitações em `docs/observacao-sessao.md`. A suíte integrada passou com 664 testes e dois avisos; não equivale à validação de travessia no Gazebo ou em cadeira ocupada.

## Atualidade do retorno de mecanismo — 27/11/2026

O callback ROS renovava o estado com o instante de recebimento e aceitava `JointState` atrasado como atual. A reprodução pelo HTTP e callback com relógio controlado demonstrou leitura antiga confirmando abertura e permitindo um pedido. O adaptador agora exige timestamp ROS positivo, não futuro, com idade de até 500 ms, crescente por dispositivo, e o revalida ao consultar; também mantém o limite monotônico de recepção. Amostras sem relógio compatível não autorizam operação. Um reset de relógio pode exigir reiniciar a sessão para descartar sequência anterior; timestamp não autentica a fonte.

Em perda de retorno, uma posição antiga não é enviada como novo alvo. O comando Float64 atual não oferece parada física confirmável: o mecanismo pode continuar, mesmo que a operação seja marcada como interrompida. Falta interface apropriada de parada e confirmação do controlador. A posição aberta do mecanismo não comprova vão livre nem está associada de forma segura ao ID de portal para `cross_door`.

Em `nara-sim/evidence/door-feedback-20261127/gazebo-device.json`, teste isolado com HTTP, bridge ROS e junta Gazebo confirmou abertura a 1,75 m em 9,039 s; senha errada não moveu a junta. A observação visual foi sintética e não havia cadeira. O teste não demonstra percepção ou travessia; a bancada foi encerrada.

## Memória de vistas, mecanismo vinculado e aproximação à mesa — 27/11/2026

Reproduzida condição de corrida: uma síntese de região ainda em andamento era aceita após reanálise de uma vista que ela havia recebido, e uma síntese já salva permanecia com evidência obsoleta. A memória agora versiona a análise de cada captura e recusa uma síntese se qualquer vista enviada mudou ou saiu da região; ao reanalisar uma das vistas usadas como entrada, invalida a síntese para nova inferência. Uma captura nova não invalida as anteriores. Testes reproduzem ambos os defeitos, inclusive uma vista não citada explicitamente pelo modelo; não demonstram identidade correta da região na operação real.

Associação administrativa em memória entre dispositivo cadastrado e portal observado acrescentada em `backend/doors.py`. A consulta exige portal atual no mesmo mapa/frame/geração e feedback recente; recusa prévia ausente e vínculos conflitantes. Snapshot/projeção não retêm o lock da parada e epoch/observação são conferidos novamente antes de gravar; locks necessários ao vínculo são adquiridos sem espera quando o controle está travado. Esta associação manual não liga automaticamente folha ao batente nem despacha a cadeira. A detecção associa IDs por proximidade, podendo confundir batentes próximos; não é identidade validada para autorização de movimento. Não há autenticação da origem ROS pelo timestamp e não foi realizado teste ao vivo da associação; geometria/rota e monitoramento contínuo seguem necessários.

Planejamento de mesa usava margem de 5 cm, inferior aos 12 cm do supervisor. A meta e o trecho final passaram a usar 12 cm e são revalidados no envio após o cálculo de rota. Testes reproduziram obstáculo que aparece durante a consulta, tanto na meta quanto no trecho. A mudança não valida novos obstáculos ou replanejamentos depois do envio, nem espaço para joelhos, nem aproximação física completa nesta versão.

O coletor read-only aceita `--mapping-interval` opcional para registrar metadados de portais e transições; um snapshot pode passar em memória antes da filtragem, limitado a 1 MiB. Foram testados endpoint simulado e captura antiga, não o gateway ao vivo. Suíte de código: 679 testes, dois avisos; sem ensaio integrado da cadeira nesta rodada. Repositório em AULO-LLM, alterações locais não commitadas.

## Identidade do portal e travessia com retorno do mecanismo — 27/11/2026

Dois testes reproduziram troca de identidade entre batentes próximos e perpendiculares. A memória registrava a abertura correta, mas atribuía o timestamp à abertura mais próxima usando apenas distância. O overlay também escolhia pelo centro. Agora a mesma associação considera centro, orientação do plano e largura. Uma leitura compatível com mais de um portal não atualiza a confirmação. As visualizações conservam os dois contornos quando os planos divergem. Os limiares precisam de avaliação com calibrações e cenários distintos.

O comando de travessia de uma porta automática com dispositivo vinculado exige batente medido que corresponda de forma única ao portal e retorno atual da junta em posição aberta. As checagens de pose, largura e espaço observado do Nav2 continuam necessárias. Durante cada etapa, a expiração do feedback ou indicação de fechamento solicita cancelamento ao Nav2. A confirmação durante o movimento usa a mesma sessão e o mesmo dispositivo, pois os batentes saem da câmera ao entrar no vão. Testes de execução simulam a perda da leitura e observam o pedido de cancelamento. Nenhuma ordem de fechamento foi dada durante a passagem real do simulador.

Em `automatic-mechanism/run1`, a junta abriu e a associação passou, porém a grade não ofereceu aproximação. Em `run2`, após levantamento conduzido, o Nav2 chegou à aproximação e a travessia foi recusada. A grade ROS lida depois tinha nove células ocupadas da região central perto de x=3,317 m, junto ao plano da folha. Um replay da grade só encontrou saída na cópia privada em que as ocupações foram removidas. Permaneceram intactas as grades operacionais. A evidência é compatível com retenção de ocupação da folha pelo SLAM.

Em `automatic-fresh-grid/run1`, o lançamento de SLAM/Nav2 foi adiado na bancada para iniciar o mapeamento após a abertura. O verificador abriu a junta real do Gazebo via ROS e mediu seu retorno, depois conduziu um levantamento de 0,90 m. A NARA observou o batente, mediu 1,805 m, associou o portal ao dispositivo e passou de +2,227 m para −1,381 m do plano estimado da porta. Nav2 retornou sucesso e a memória registrou `EVENT_ROOM_TRANSITION` de region-1 para region-2. O pedido foi tipado e a abertura foi acionada na preparação da bancada. O ensaio de senha existe em uma bancada separada. A sequência senha pela HMI, atualização de um mapa com a folha fechada e travessia ainda precisa de aceite conjunto. Porta sem dispositivo independente, vidro e assistência manual seguem em aberto.

Arquivos em `nara-sim/evidence/crossing-side-20261127`. Suíte final com 687 testes e dois avisos. Bancadas isoladas encerradas.

## Abertura com a folha já mapeada — 27/11/2026

O verificador `tools/verify_open_door_crossing_gazebo.py` agora pode iniciar o SLAM com a folha fechada (`--map-closed-first`). Após a abertura da junta na bancada, `--reobserve` conduz um avanço de 0,90 m e cinco giros supervisionados, com registros de grade e scan. A seleção continua tipada, pelo portal observado pela câmera. O ensaio não passa pelo chat, pelo teclado de senha nem pela escolha autônoma de vistas.

Na faixa de medição da bancada (x entre 2,95 e 3,55 m, y entre −0,65 e 0,65 m), o SLAM Toolbox passou de 28 a 14 células ocupadas e manteve as 14 após a sequência. A NARA aproximou-se, sem entrar no vão. No RTAB-Map, a faixa passou de 32 células ocupadas e 108 desconhecidas para 312 livres após a reobservação. A cadeira passou de +2,22 a −1,03 m em relação ao plano estimado do batente e a memória registrou `EVENT_ROOM_TRANSITION` de `region-1` para `region-2`. O Nav2 cancelou com 0,441 m de distância restante quando a confirmação do mecanismo deixou de ser válida. A origem dessa perda de validade ainda precisa ser isolada. A missão terminou `passed: false`.

Após a aproximação de uma porta automática vinculada, o executor aguarda por até quatro segundos por uma nova publicação da grade quando a primeira avaliação não encontra saída livre. A transição mantém as verificações do dispositivo, da pose, da geometria e da sessão. Dois testes reproduzem chegada de uma grade útil e vencimento da confirmação durante a espera. A grade já estava livre antes da aproximação no ensaio RTAB-Map, portanto esse ensaio não exerceu a espera. Suíte integrada com 689 testes e dois avisos FastAPI.

Os resultados, eventos, séries de poses e grades estão em `nara-sim/evidence/crossing-side-20261127/dynamic-map-rgbd/run2` e `dynamic-map-reobserve/run1`.

## Senha e travessia usam o mesmo batente — 27/11/2026

Em `dynamic-feedback-automatic/run1`, a repetição instrumentada com o mesmo mundo e com SLAM iniciado antes de abrir concluiu a travessia. Foram 248 verificações válidas do mecanismo. A mais antiga tinha 0,100 s desde o recebimento e 0,018 s no relógio ROS. A falha intermitente anterior não se repetiu e sua causa exata continua aberta.

O painel de acesso só listava hipóteses de folha; o executor de navegação consultava um vínculo diferente, por ID de portal. A API e o painel agora listam também batentes atuais confirmados em RGB-D, com lado e distância. O administrador faz um vínculo explícito para o mapa em uso e o operador escolhe o batente antes de digitar a senha. A API verifica novamente o mesmo batente, a sessão, a geometria e a parada. Depois de autorizar, a operação depende da continuidade de sessão/pose e do retorno da junta, mesmo quando a folha entra em movimento e muda de aparência. O caminho anterior por observação de folha continua disponível.

Em `dynamic-password/run2`, com a folha inicialmente fechada, o batente `portal-1` foi observado a 3,13 m, vinculado pela API com sessão de administrador e escolhido para a senha com sessão de usuário comum. O erro de senha retornou 409 e a junta permaneceu fechada. A senha correta retornou 202 e a posição aberta foi confirmada. O verificador conduziu o levantamento de 0,90 m e cinco giros; em seguida a missão tipada usou o mesmo `portal-1`. A cadeira passou de +2,22 m para −1,38 m do plano, chegou à meta e gravou `EVENT_ROOM_TRANSITION` de `region-1` para `region-2`. O retorno foi válido em 240 verificações, com idade máxima de 0,444 s desde o recebimento, próxima do limite de 0,5 s, e 0,028 s no relógio ROS. Os limites não mudaram.

O teste Playwright usou a HMI compilada com respostas simuladas para verificar escolha explícita, vínculo, envio da senha e limpeza do campo. O ensaio no Gazebo usou os endpoints de produção com `TestClient`, sessões assinadas de teste, mecanismo real da simulação e despacho tipado. O navegador completo com comando de linguagem natural, a escolha autônoma de vistas e a robustez a lacunas de retorno continuam pendentes. O build passou com aviso de chunk. Suíte de código com 691 testes e dois avisos FastAPI. Bancadas isoladas encerradas e sem implantação no gateway principal.

## Navegador, Qwen e tolerância a atrasos de observação — 27/11/2026

`live-hmi-password/run1` exerceu a HMI compilada, login, autorização do mesmo batente, liberação de controle, Qwen local e a Action real do Nav2 da bancada. A senha incorreta retornou 409 e a correta abriu a junta. O Qwen escolheu `portal-1` em 1,388 s. O Nav2 cancelou a primeira meta a 0,433 m da aproximação por perda de confirmação válida do mecanismo. A causa exata dessa amostra não foi registrada nessa execução.

`live-hmi-probe/run1` mediu a junta e a seleção no gateway. As 86 verificações do mecanismo foram válidas, com idade de recebimento chegando a 0,408 s nas amostras finais. O Nav2 concluiu a aproximação. O executor recusou a segunda meta num instante em que a câmera estava recente mas a observação do batente ainda não estava confirmada. Uma leitura posterior voltou a projetar `portal-1`. Um teste com atraso apenas do rastreamento reproduziu a recusa, e o executor agora aguarda a observação do mesmo batente dentro da janela já existente de quatro segundos, com veto por parada ou mudança de mapa.

Um teste ROS 2 com um callback bloqueando o grupo padrão por 0,65 s reproduziu a perda de atualização da junta, embora o publicador continuasse enviando amostras. A assinatura ganhou um grupo próprio. O prazo de 0,5 s, a checagem de timestamp ROS e a recusa de amostras reordenadas permanecem. A reprodução mostra um mecanismo possível para a lacuna e não identifica a causa de todo cancelamento anterior.

Um pedido de travessia do batente localizado com retorno independente indicando folha fechada agora encaminha ao painel **Autorizar porta**, sem pedir outra inferência visual nem despachar meta. A tentativa `live-hmi-corrected/run1` confirmou essa instrução. Depois da abertura, o pedido repetido retornou vazio pelo protocolo de ferramentas nativo. Foi acrescentada uma recuperação limitada para respostas nativas vazias. O classificador precisa identificar um pedido de ação antes de uma nova tentativa sob schema; perguntas sem movimento continuam no caminho de conversa. Um replay com o histórico capturado e contexto reduzido também confirmou a seleção `front` após alinhar os exemplos ao schema da ferramenta. Suíte integrada de 696 testes e dois avisos FastAPI.

Em `live-hmi-history/run3` a interpretação foi válida, mas a instrução de digitar a senha havia deixado uma escolha de porta pendente. A parada do painel invalidou a época dessa escolha e a resposta ao pedido repetido voltou à lista de portas. A instrução de acesso agora encerra essa escolha pendente. O histórico de conversa continua disponível e a execução subsequente exige uma referência observada na cena atual.

Em `live-hmi-history/run5` a senha correta iniciou a abertura e a junta chegou a 1,75 m, mas a operação foi marcada como interrompida por retorno vencido. A política segurava o bloqueio de retorno da junta enquanto verificava continuidade do mapa. Um teste concorrente reproduziu o bloqueio tanto da chegada de uma leitura nova quanto do cancelamento. A verificação agora ocorre fora desse bloqueio e reavalia operação e atualidade da leitura ao voltar. Também passou a medir o prazo da leitura depois da verificação inicial, antes de comandar a junta. O veto de 0,5 s permanece. Sem um comando físico de parada distinto na interface da junta, a folha pode continuar a última operação após uma lacuna de telemetria; o estado reportado no teste reflete essa limitação.

Em `live-hmi-history/run6`, a senha incorreta foi recusada, a operação correta terminou `open` e o mesmo pedido novamente escolheu `portal-1` (Qwen 1,231 s). Nenhum deslocamento auxiliar foi conduzido. O Nav2 aproximou até a vizinhança do destino, mas cancelou antes de atravessar. O gateway tinha 1,070 s de idade de recebimento e 0,244 s no seu relógio ROS. Mapa e vínculo estavam preservados. O assinante ROS independente, no mesmo contêiner e domínio, continuou recebendo a 1,75 m durante a lacuna, com leituras amostradas a cada ~0,1 s e relógio avançando. Isso delimita a falha ao caminho do gateway. O teste não distingue bloqueio dos trabalhadores do executor, atraso de relógio, fila de entrega nem saturação do processo. Ensaio para a porta automática permanece incompleto pela HMI. A suíte final passou com 698 testes e dois avisos FastAPI.

## Travessia pela HMI com assinatura ROS independente — 27/11/2026

O teste ROS com todos os trabalhadores do gateway ocupados reproduziu a expiração mesmo com um grupo de callback próprio. O assinante de estado da porta agora usa um executor independente, recebe o mesmo `/clock` do gateway em simulação e mantém somente a amostra mais recente na fila. O timestamp ROS continua sendo validado na chegada e no uso. A idade monotônica passa a partir da entrada no callback, antes do bloqueio de acesso. A política continua rejeitando amostra vencida, futura ou reordenada. O teste também interrompe a fonte para verificar o retorno ao estado inválido.

Em `door-feedback-executor/run1`, no navegador com HMI compilada, o Qwen local interpretou a contagem, o pedido inicial e sua repetição após a abertura. A NARA indicou **Autorizar porta** antes de iniciar movimento. A senha errada retornou HTTP 409 e a correta retornou 202, com junta em `open`. Após liberar o controle, o mesmo `portal-1` foi selecionado em 1,956 s. O Nav2 confirmou as duas metas e a memória registrou `EVENT_ROOM_TRANSITION` de `region-1` para `region-2`. O pedido levou 34,16 s até a resposta final, incluindo deslocamento e verificações, sem manobras auxiliares de levantamento. As 253 verificações da junta foram válidas. A maior idade de recebimento foi 0,178 s e a maior idade no relógio ROS, 0,030 s.

Em `door-feedback-loss/run2`, a execução retomou a sessão após uma tentativa anterior de instrumentação cujo seletor de PID falhou. Com o mesmo batente aberto e a cadeira novamente navegando, o ensaio suspendeu somente a ponte ROS da junta. O gateway rejeitou a amostra com 0,540 s de idade. O Nav2 terminou `canceled`, e a HMI respondeu em 679 ms após iniciar a interrupção. A posição x passou de 1,488 m para 1,531 m e permaneceu em 1,531 m nas duas amostras tomadas separadamente após desaceleração. Nenhum evento novo de transição foi registrado.

Os dois testes usaram o navegador e o chat reais. Para estabilizar a automação, o vídeo no navegador foi substituído por uma captura anotada do próprio gateway. Os sensores da navegação, o Nav2 e a junta do Gazebo permaneceram ao vivo. O roteador binário estava desativado na bancada. A suíte final passou com 698 testes e dois avisos FastAPI. Os resultados demonstram a porta automática nesse arranjo de simulação. A porta assistida e a cobertura de ambientes e objetos continuam em aberto.
