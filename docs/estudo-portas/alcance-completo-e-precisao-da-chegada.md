# Alcance completo do braço e precisão da chegada

Registro de 14/11/2026, `AULO-LLM`, sem commit/push. Evidências em `nara-sim/evidence/handle-grip-navigation-20261114`. Complementa a [aproximação visual](puxador-observado-e-aproximacao-nav2.md) e o [aviso na conversa](aviso-de-chegada-na-conversa.md).

## Problemas reproduzidos

A rodada anteriormente aceita chegou a 3,79 cm da meta. Transformando o puxador observado para o referencial da cadeira, o ponto final era alcançável, mas a trajetória com 25 cm de folga por cima ultrapassava o limite de inclinação do ombro. A mensagem de chegada nunca autorizava pegada; o teste mostrou por que essa separação é necessária.

O perfil de estudo agora verifica a trajetória inteira, incluindo limites do punho, para uma amostragem da margem de chegada: posição nominal e oito direções de erro, três desvios angulares e três alturas. São verificações discretas, **não uma prova contínua nem certificado de colisão livre**. A posição exata, TF atual, obstáculos e sensores precisam ser reavaliados antes de atuar. O perfil genérico sem modelo de braço continua disponível; não passa a representar alcance humano validado.

O novo perfil simulado usa 0,57 m de afastamento lateral e 0,22 m longitudinal em `robot_footprint`; a transformação calibrada para `base_link` é conservada. Folga vertical permanece 0,25 m. A margem testada de chegada é 0,02 m / 0,02 rad e a de altura é 0,015 m. Não se aumentaram limites de juntas, força ou tempo de validade dos sensores para aprovar ensaios.

## Sucesso Nav2 não basta

A tentativa 2, com o novo perfil e verificador de chegada de 2 cm, ainda retornou sucesso a **4,07 cm** da meta. A rota final registrada continha somente a posição atual. No [fonte Jazzy do Smac Hybrid](https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_smac_planner/src/smac_planner_hybrid.cpp), o caso início/meta na mesma célula devolve o início, com a orientação da meta. Isso é compatível com a rota observada e explica por que recalcular continuamente na aproximação centimétrica pode remover o destino preciso.

O BT específico calcula uma rota inicial e permite recálculo fora dos últimos 0,35 m, conservando o destino preciso no trecho final. O controlador e o último publicador continuam checando obstáculos em tempo real. `GoalReached` nesse BT somente desliga o recálculo; não conclui a missão: `FollowPath` continua exigindo o verificador de 2 cm/0,02 rad. Uma interrupção exige nova operação/observação. A camada de diálogo também rejeita sucesso fora da margem calibrada, independentemente do status ROS.

Na tentativa 6, a cadeia real RGB-D → Antigravity instalado → Qwen → LangGraph → Nav2 chegou a **1,84 cm e 0,00206 rad** da meta. Três vistas sustentavam o puxador. Houve duas mensagens do operador de teste e contexto preservado. Isto comprova essa aproximação na bancada isolada; não comprova a missão completa pela HMI.

A tentativa 7 falhou por falta de progresso: erro final de posição 3,39 cm após correção SLAM. O verificador interno do RotationShim conserva por padrão a primeira chegada XY. O [fonte da versão instalada 1.3.13](https://github.com/ros-navigation/navigation2/blob/1.3.13/nav2_rotation_shim_controller/src/nav2_rotation_shim_controller.cpp) inicializa esse componente antes de atribuir o nome do plugin; o parâmetro real listado na execução é `.position_checker.stateful`. Foi configurado `false`, mantendo rechecagem XY também durante alinhamento. Parâmetro e velocidade angular fina de 0,10 rad/s foram confirmados em `attempt-8/precision-parameters-ready.txt`; não são prova de convergência por si só.

A tentativa 8 também falhou por falta de progresso, antes de chegar perto do destino, numa rota com inversão de marcha. Não prova que o ajuste do verificador seja suficiente nem que tenha causado essa outra falha. A tentativa seguinte conserva recálculos durante a aproximação distante e registra comandos raw/safe/final, estado da ponte, odometria e retorno Nav2 para distinguir bloqueio de segurança de falha do controlador. A [condição GoalReached do Nav2 1.3.13](https://github.com/ros-navigation/navigation2/blob/1.3.13/nav2_behavior_tree/plugins/condition/goal_reached_condition.cpp) foi verificada para esse uso exclusivo como limiar geométrico de recálculo.

O registro da tentativa 9 confirmou `velocity_limit`: o RPP solicitava aproximadamente -0,57 rad/s e o último publicador recusava comandos acima de 0,51 rad/s. Assim, os sensores estavam recentes, o caminho continuava ativo, mas a saída física era zero. Foi incluído o [VelocitySmoother oficial, versão 1.3.13](https://github.com/ros-navigation/navigation2/blob/1.3.13/nav2_velocity_smoother/src/velocity_smoother.cpp), antes do CollisionMonitor: raw → bounded → safe → último publicador. Tetos de 0,35 m/s à frente, 0,25 m/s à ré e 0,50 rad/s; limites finais e veto de colisão preservados. Aceleração/desaceleração também são limitadas. É limitação do comando determinístico do controlador, não uma autorização pelo LLM.

Acrescentar um suavizador exige preservar a validade da origem: seu timer pode continuar publicando enquanto desacelera após perder a entrada. O último publicador agora observa também `/cmd_vel/raw`; entrada antiga por mais de 250 ms zera e descarta a referência normal, mesmo que `/safe` continue recente. Entrada não finita, parada ativa ou tração assistida não renovam essa autoridade. A assistência conserva seu caminho separado de sensores/consentimento; não precisa produzir um comando raw fictício. Duas regressões vermelho/verde cobrem o timer do suavizador e entrada inválida. Essa alteração da ponte é posterior à instanciação do cenário da tentativa 10; não tratar essa rodada como validação física do novo watchdog.

Uma ordem raw zero também interrompe e impede que a cauda de desaceleração do suavizador reintroduza movimento. Para voltar a conduzir são necessários raw atual não nulo e comando pós-segurança atual. Regressões confirmam isso e a necessidade de nova origem após liberar a pegada.

A tentativa 10 eliminou o motivo `velocity_limit`, mas terminou no veto geométrico `collision` nos últimos centímetros. A velocidade mínima de aproximação foi reduzida de 0,025 para 0,01 m/s; a previsão de giro não deve ultrapassar o destino por impor um mínimo alto. A margem de colisão não foi reduzida.

Na tentativa 11 a cadeira girava a 0,10 rad/s, com saída final não nula e `ready`, porém o `SimpleProgressChecker` exigia translação e encerrou após 20 s sem ela. O verificador da aproximação passou a ser [PoseProgressChecker 1.3.13](https://github.com/ros-navigation/navigation2/blob/1.3.13/nav2_controller/plugins/pose_progress_checker.cpp), reconhecendo deslocamento de 0,05 m **ou** rotação de 0,15 rad, mantendo 20 s. O verificador linear padrão continua selecionado explicitamente no BT normal. Não se trata de simplesmente aumentar o timeout.

## Escolha pendente e roteamento rápido

A tentativa 12 mediu o puxador, mas falhou antes de navegar: o bit binário classificou a resposta elíptica “A primeira porta que você acabou de listar” como conversa. A resposta textual prometeu movimento sem uma chamada de ferramenta. O histórico e as opções estavam presentes; a falha era a seleção do caminho de interpretação, não ausência das mensagens anteriores.

Escolhas já pendentes — porta, objeto, desvio ou rota — agora vão direto ao schema das ferramentas permitidas para essa etapa. Não há catálogo de frases nem seleção de coordenadas pelo modelo. `clarify`, cancelamento e consultas permanecem possíveis. O schema é solicitado na primeira chamada, evitando classificador extra e tentativa prévia de prosa. A escolha de assistência manual já usava contrato próprio e continua separada.

Replay da requisição real, com Qwen local: **cross_door**, ID exato da porta observada, cerca de **0,97 s**. Artefato `ordinal-replay.json`; é replay de contexto com modelo real, sem movimento. Duas regressões cobrem a seleção e o cancelamento sem bit binário. A tentativa 13 usa o novo caminho na integração; seu resultado precisa ser conferido separadamente.

## Reduzir a velocidade sem reduzir a margem

A tentativa 13 chegou perto, mas terminou no veto de colisão ao pedir 0,01 m/s e -0,1196 rad/s. Capturados 730 pontos atuais dos dois LiDARs, sem publicador de movimento, em `attempt-13/safety-at-stop.npz`. O comando original intersectava a previsão; ambos os componentes reduzidos pela metade passavam, com **o mesmo footprint, horizonte e margem**. Essa diferença orientou uma correção geral, sem usar a posição da porta do cenário.

`limit_velocity` agora tenta fatores 1/2, 1/4 e 1/8, preservando sinal e curvatura, e retorna uma redução somente quando a trajetória completa passa pela função geométrica. Uma violação existente em t=0 continua bloqueando giros. A exceção anterior de afastamento reto lento permanece separada. O último publicador usa os valores reduzidos, rechecando seus próprios sensores; não basta rotular o comando como lento e transmitir o original.

Regressões incluem o pacote LiDAR real congelado, passagem pelo último publicador, obstáculos já dentro do corpo/margem e 80 disposições/comandos determinísticos, verificando que não se aumenta velocidade nem muda curva. A função ainda é uma verificação discreta com o modelo cinemático existente; não prova frenagem física, lidar sem falhas ou tempo real estrito.

Benchmark de 200 replays sob carga, 730 pontos: mediana **0,578 ms**, P95 **0,803 ms**, máximo **1,020 ms**. Arquivo `scaled-safety-benchmark.json`. É uma medição dessa amostra, não limite temporal garantido. A tentativa 14 carrega a redução e os watchdogs novos na execução isolada; o resultado físico ainda deve ser inspecionado.

A tentativa 14 terminou com status ROS de sucesso, porém a checagem independente recusou: erro 1,89 cm / 0,02379 rad. O ângulo ultrapassou a margem de 0,02 rad; isso não foi arredondado para sucesso. O verificador interno fino foi apertado para 1 cm / 0,01 rad, com velocidades de parada 0,003 m/s / 0,005 rad/s, reservando margem até a tolerância externa. O ensaio passa a aguardar meio segundo de base estável após o resultado; TF e movimento não chegam necessariamente no mesmo callback. A tentativa 15 usa essa configuração.

**Tentativa 15: aproximação aprovada.** Erros finais independentes de **0,01230 m / 0,01235 rad** (1,23 cm / 0,71°), após estabilidade. Estado `at_handle`, identidade da meta conferida e três vistas reais do puxador. O watchdog raw/zero, suavizador, redução com geometria e verificador de progresso por pose estão carregados nessa execução. O passo seguinte transformou o ponto observado para `base_link` pela TF atual, obtendo `[-0,05324, -0,57139, 1,003]` m; o teste de pegada iniciou. Aproximação aprovada não significa contato aprovado.

A preparação elevada da tentativa15 registrou pico **6,157 N**, inferior à falha anterior23,38N. Entretanto, o ensaio interrompeu por retorno de juntas antigo em154ms (punho88,8ms), antes de concluir a elevação. O limite150ms permaneceu. A referência de junta pendente é cancelada/segurada na posição medida quando o trabalhador falha; não se deixa o alvo distante continuar atuando.

Foi conferida uma diferença de versão: o [JointStatePublisher do Gazebo8.11.0](https://github.com/gazebosim/gz-sim/blob/gz-sim8_8.11.0/src/systems/joint_state_publisher/JointStatePublisher.cc) não lê `update_rate`, embora o ramo atual8 já o leia. O XML do projeto contém20Hz, mas isso não reduz a publicação nessa versão. Não foi declarado que esse parâmetro resolvesse a carga. O verificador tinha juntas/força/contatos no mesmo grupo de callbacks exclusivo; foram separados, com filas de uma amostra para juntas/contatos, cem para força e quatro threads. A força continua retendo todo callback recebido e qualquer cruzamento de limite, sem aumentar TTL. Timestamp de captura é conferido contra o relógio ROS; uma amostra atrasada não renova autoridade, mesmo que tenha acabado de chegar por DDS. A tentativa16 verifica essa mudança; não foi instalada outra versão global do Gazebo.

A tentativa16 terminou antes de testar a pegada: a previsão de colisão impediu o último trecho de navegação. Portanto, não há resultado físico do novo processamento de sensores nessa rodada. Constatada diferença de margem: costmap/planejador usavam4cm de padding, a ponte exigia12cm. Agora o costmap e os candidatos de aproximação reservam12cm, preservando a margem já existente da ponte. O objetivo é não planejar curvas que serão necessariamente recusadas; passagens estreitas continuam podendo ser inviáveis. A tentativa17 carrega essa configuração e deve ser conferida antes de qualquer afirmação de sucesso.

O retransmissor de testes passou a executar numa unidade local systemd com prazo máximo450s (`nara-handle-relay-17-20261114.service`), e o trabalhador ROS fica no contêiner isolado. Isso evita perder o retransmissor quando termina um turno do agente. Unidade/processo vivo e resultado terminal devem ser conferidos, não inferidos de arquivos antigos. O procedimento não publica comandos na sessão principal.

![Força em duas preparações interrompidas](../../nara-sim/evidence/handle-grip-navigation-20261114/preparacao-forca-e-interrupcoes.png)

[Figura em PDF](../../nara-sim/evidence/handle-grip-navigation-20261114/preparacao-forca-e-interrupcoes.pdf). São duas execuções distintas, com poses finais diferentes e interrupções diferentes; não constituem comparação controlada nem prova causal de segurança. Ambas terminaram sem pegada aceita.

## Caixa visual e centro métrico

Um detalhe visual marcava somente a parte superior da barra. A interseção dessa caixa com a componente de profundidade mudava o centro usado para a pegada. Agora, havendo concordância visual de pelo menos 40% com a componente medida, a caixa métrica conserva a componente inteira. A caixa original do VLM fica na evidência; não se inventa geometria fora dos dados.

Uma resposta explícita `other` agora remove a hipótese anterior de puxador. Antes, a caixa original podia sobreviver e produzir suporte métrico mesmo após a rejeição. `uncertain` permanece uma abstenção, com rastreamento condicionado a nova profundidade consistente. Os testes vermelho/verde desses casos estão preservados.

## Limitação visual e falha física preservadas

Na tentativa 3, um ângulo levou o Antigravity a descrever as barras como postes atrás do vidro. A rejeição impediu atingir três vistas. Foram comparados recortes de contexto e uma imagem com três vistas: não resolveram confiavelmente a ambiguidade. As respostas estão em `attempt-3/crop-context-comparison`. Não foi adotado um prompt que forçasse o resultado esperado.

A tentativa 4, de aproximação manual para observar melhor, parou a 0,80 m pelo sensor frontal, após 0,34 dos 0,35 m solicitados. O ensaio foi registrado como falha, sem remover o veto. A tentativa 5 mediu o puxador, mas pediu esclarecimento do diálogo; o roteiro de teste passou a responder à pergunta real com o ordinal observado, sem selecionar um nome do mundo.

Na tentativa 6, a fase inicial de elevar o braço lateralmente atingiu **23,38 N**; o contato do dedo com o puxador aparece no trace. O ensaio foi recusado pelo limite de 8 N da bancada. Não se declarou pegada nem autorização de tração. A preparação seguinte eleva o braço dobrado para a frente antes de girar acima do puxador, usando referências pequenas e contínuas; requer novo ensaio físico.

![Chegada e falha física medidas na tentativa 6](../../nara-sim/evidence/handle-grip-navigation-20261114/chegada-e-veto-de-forca.png)

[Figura em PDF](../../nara-sim/evidence/handle-grip-navigation-20261114/chegada-e-veto-de-forca.pdf). Fonte do gráfico e dados preservados junto à figura. O limite da bancada não representa um limite humano clínico.

## Escopo e generalização

Coordenadas do cenário entram apenas na construção explícita da bancada. Percepção, associação, posição de aproximação e teste de chegada usam observações/SLAM/TF. Uma regressão gira e desloca o ambiente em três combinações e exige que o resultado acompanhe a mesma transformação. Isso não comprova generalização de detecção, biomecânica ou colisões para todo ambiente.

O braço é um mecanismo simulado calibrado; dimensões, folga e limites não são valores clínicos. A preparação ainda não é um planejador de braço com varredura completa da malha observada. O teste de pegada lê TF, encoders, contato e força, exige base parada pelo último publicador e não possui publicador de velocidade. Contato dos dois dedos deve pertencer ao mesmo componente externo; contato consigo própria não é pegada. Não usa nomes de objetos do cenário para escolher ações.

A sessão principal mantém braço desativado, mapa original e parada. Estas mudanças de precisão estão carregadas apenas no cenário isolado, não no Nav2 já aberto pelo operador.

## Validação

`tools/verify_cognitive_tests.sh`: **487 testes aprovados**, dois avisos FastAPI conhecidos. Execução em contêiner limpo sem rede e sem variáveis do gateway. Chamadas anteriores dentro do gateway herdaram configuração de produção (incluindo provedor de conversa Antigravity); suas falhas de ambiente estão preservadas sem serem tratadas como validação final.

Regressões: alcance completo antes de despacho, perfil inválido, chegada fora da margem, transformação do ambiente, preparação elevada, rejeição visual explícita e estabilidade do centro métrico. Fontes da rodada arquivadas com hashes em `source/manifest.json`. Testes unitários não substituem o ensaio físico em andamento.

## Próximo aceite

Confirmar pegada e soltura na pose derivada de imagens, sem exceder força/torque ou usar transformação antiga. Depois unir ao consentimento separado, tração no último publicador, medição visual da abertura, recolhimento e travessia. A missão completa pela HMI e a cobertura de todos os objetos continuam pendentes.

## Conferência de generalização e desfecho das tentativas17–18

A regra canônica de generalização permanece em `AGENTS.md`, seção4. Reexecutadas três regressões de posição/orientação de cômodos, aproximação de mesa e puxador: **3 aprovadas, 18 não selecionadas, dois avisos conhecidos**. Elas verificam que metas acompanham transformações da geometria observada, não reconhecimento visual universal. Calibração de sensores, corpo e alcance continua específica da plataforma/pessoa.

A tentativa17 terminou sem três vistas concordantes, após rejeição visual explícita. O operador do ensaio passou a poder solicitar até seis ângulos medidos, com veto de colisão; isso não implementa uma política autônoma de inspeção na HMI. A tentativa18 obteve três vistas e despachou Nav2, mas terminou com `STATUS_ABORTED`/erro105 e veto de colisão antes da chegada. Nenhuma pegada foi iniciada.

Captura independente após a parada:571 pontos frontais e181 traseiros. O comando(0,01m/s,−0,08951rad/s) e um giro de−0,02rad/s foram vetados pelos pontos frontais; movimentos retos de+0,01 e−0,03m/s passaram no replay da mesma geometria. Não foram enviados aos atuadores. Isso distingue obstáculo na varredura de giro de bloqueio indiscriminado; não identifica sozinho a causa do planejamento inadequado. Dados `attempt-18/safety-at-stop.{npz,json}` e trace preservados.

`attempt-18/evaluation-only-gazebo-poses.json` é uma leitura separada de ground truth para avaliação. Não foi lida pelo controlador, percepção, diálogo ou seletor de metas; não deve ser usada como entrada autônoma. Ainda é necessário medir divergência de registro/SLAM e validar trajetória local. Fonte principal não foi recarregado e a missão completa segue incompleta.
