# Portas, observações visuais e superfícies — estudo em andamento

Atualização: [continuidade da tarefa e faixa de travessia](continuidade-e-faixa-de-travessia.md), com regressão contextual, discrepância de margens 5/12 cm e limites dos ensaios físicos. Correções recentes ainda não implantadas na sessão do operador.

- [Diversidade angular da inspeção](diversidade-angular-da-inspecao.md)

Atualização mais recente: [inspeção ativa e prazo Nav2](inspecao-ativa-e-prazo-de-acao-nav2.md). 623 testes; três deslocamentos de inspeção concluídos, mas puxador perdido nas vistas laterais. Missão integral não concluída.

Atualização14/11: [inspeção focada do batente](inspecao-do-batente-selecionado.md), 622 testes. Alvo preservado na fila; classificação real do vidro ainda falhou.

## Atualização: travessia observada — 14/11/2026

[Travessia observada e precisão temporária](travessia-observada-e-precisao-temporaria.md): 618 testes; ensaios físicos isolados com mapa novo concluíram aproximação/travessia/transição e restauração dos parâmetros. Gateway atualizado com mesma pose/mapa e parada ativa. Caso lateral principal e abertura de vidro permanecem sem comprovação.

Atualização de 14/11: [contorno em perspectiva e referência visual do puxador](contorno-perspectiva-e-visibilidade-do-puxador.md). Corrigidas propagação do polígono e disponibilidade da porta para diálogo com profundidade atual. 601 testes passaram; consulta visual real sobre quadro arquivado confirmou uma vista métrica. Ensaio39 reuniu três vistas/paralaxe e duas inspeções, mas não concluiu a missão. Ensaio40 e abertura integrada continuam em validação.

Atualização de 14/11: [alcance completo e precisão da chegada](alcance-completo-e-precisao-da-chegada.md). Corrigidos centro métrico variável e chegada fora da margem; Nav2 real chegou em 1,84 cm no ensaio isolado. A pegada seguinte foi recusada por contato/força na elevação inicial, preservada para correção. Registros seguintes identificaram excesso de velocidade, giro previsto com colisão e falso timeout durante rotação; integração em validação. 487 testes aprovados; escolha pendente com schema direto corrigida; missão integral ainda pendente.

Atualização de 14/11: [aproximação ao puxador observado](puxador-observado-e-aproximacao-nav2.md) confirmou chegada Nav2 em 3,79 cm/1,23° no cenário isolado. [Aviso na conversa](aviso-de-chegada-na-conversa.md) informa chegada sem nova pergunta. 472 testes; navegador com transporte interceptado aprovado. Missão completa de pegada/abertura/travessia continua pendente.

Atualização de 14/11: [tração no publicador de segurança](tracao-no-publicador-de-seguranca.md), com dois scanners reais e confirmação separada, concluiu trecho e recolhimento no Gazebo isolado. 445 testes aprovados. Integração da aproximação/pegada pela HMI e missão completa continuam pendentes; sessão principal preservada.

Atualização de 14/11: [soltura e recolhimento supervisionados](soltura-e-recolhimento-supervisionados.md) passaram em duas execuções mecânicas isoladas, sem ultrapassar os limites da bancada. Corrigida descontinuidade dos alvos; 391 testes aprovados. A missão manual completa na HMI continua pendente, com braço principal desativado.

Atualização de 14/11: [objetos RGB-D e marcos na malha](objetos-rgbd-e-marcos-na-malha.md). Replay das imagens reais passou de uma cadeira sem suporte para quatro cadeiras distintas e uma mesa sustentadas por três vistas; superfícies verificadas também aparecem na câmera, com teste de profundidade atual, e na malha existente. 361 testes, build e navegador desktop/celular aprovados. Cobertura integral e missão manual da porta continuam pendentes.

Nova validação: [mesa observada e chegada pelo Nav2](mesa-sensores-e-chegada-nav2.md). Três imagens RGB-D e respostas reais do Antigravity sustentaram uma mesa, e a NARA chegou ao lado sem cadeira no Gazebo isolado com SLAM/segurança/Nav2 reais. Corrigida identidade fragmentada por rótulos mesa / mesa retangular e fusão de tampos vizinhos sem sobreposição. 351 testes aprovados. A missão manual da porta continua pendente.

Resultado físico mais recente: [pegada da ocupante e tração com rodas](ocupante-pegada-e-rodas.md). O avatar completo abriu 25 cm por contato em guia e com rodas; depois abriu 1,5974 m com rodas em sete trechos autorizados pelo operador de teste. O diálogo acompanha a meta específica até a chegada. Suíte atual: 348 testes; Qwen contextual 12/12. Integração completa percepção → HMI → pegada → tração → travessia continua pendente.

Atualização do supervisor: [pegada, consentimento e mundo carregado](supervisor-de-pegada-e-mundo-carregado.md). Há prova de tração supervisionada e correção da identidade SLAM ao editar fontes. A integração final com a HMI continua em validação; os registros abaixo mantêm a cronologia das etapas anteriores.

Requisito central: percepção e comportamento para ambientes desconhecidos, com o mesmo código na cadeira real e no simulador. As configurações de sensores e adaptadores podem variar; a geometria e os nomes do mundo Gazebo não alimentam decisões. Regra registrada em `AGENTS.md`. Branch `AULO-LLM`, sem commit/push nesta rodada.

Atualização mais recente: [assistência manual e ensaio de pegada](assistencia-manual-e-pegada.md), 326 testes aprovados. Escolha contextual de auxílio/puxador integrada; bancada isolada abriu a folha passiva por contato. Braço articulado optativo validado em Xacro/SDF, ainda sem missão física integrada. [Cenário ativo e acesso por senha](acesso-por-senha-e-cenario-ativo.md) permanece como referência da troca autorizada. A nova física manual ainda precisa ser recarregada no Gazebo principal. Missão completa da mesa e abertura com ocupante continuam pendentes.

## Implementado e verificado

### Imagem no Antigravity

A CLI `agy` instalada, versão ACP 1.5.8, rejeita imagens no modo print/stream-json. Seu servidor ACP anuncia `promptCapabilities.image=true`. O adaptador `tools/advisor_vision.py` usa `initialize`, `session/new`, seleção explícita de `gemini-3.8-flash-low`, modo plan e `session/prompt` com JPEG inline. Requisições de ferramentas, arquivos ou permissões são recusadas; ferramentas de robô não são expostas. Consulte o [contrato ACP de imagens](https://agentclientprotocol.com/protocol/v1/content).

O endpoint loopback autenticado `/vision` aceita JPEG limitado e impõe `VisualObservation` fixo. O cliente não injeta prompt/schema. Resposta: hipótese de cômodo, descrição, objetos com caixas normalizadas e portas observadas. A inferência roda fora do controle de movimento, usando captura/pose/visita congeladas. `NARA_VLM_PROVIDER=antigravity` escolhe o provedor; `ollama` continua disponível. Estado final da captura real: VLM ready, descrição de mesas e cadeiras, `antigravity-installed-acp:gemini-3.8-flash-low`. Inferência isolada: 4,9–6,7 s; pipeline integrado ~9,2 s na amostra. Uma imagem não comprova identidade da sala nem todos os objetos. Na captura original, uma mesa não localizada pelo detector foi proposta visualmente pelo Antigravity; isso não mede recall geral.

Conversas criadas são registradas por ID para exclusão específica. Há exclusões pendentes: não afirmar que todas foram apagadas nem que a exclusão comprova retenção zero no provedor. Não foram configuradas APIs pagas adicionais.

### Malha observada

`nara_surface_mesh.py`: triangulação de profundidade organizada, calibração e TF. Rejeita pixels inválidos e descontinuidades; conserva 18 vistas recentes em RAM e arquiva todas as novas vistas distintas por sessão em chunks gzip, com índice atômico, sem retirar as antigas conforme a exploração avança. Há quota explícita de 1 GiB por sessão; ao atingi-la, as superfícies anteriores permanecem e a HMI informa que novas superfícies não serão salvas. A malha aplica correções planares dos nós SLAM a cada patch, inclusive arquivado. Reset cria outro acumulador. API `/api/mapping/surface.json`; botão “Malha RGB-D” na HMI abre visualizador Three.js sob demanda, com pan no botão esquerdo, rotação no meio, zoom e parada da cadeira acessível. Renderiza em eventos, sem laço de animação contínuo. A prévia amostra triângulos medidos de cada vista para limitar a carga do navegador (~120 mil faces), conserva os dados originais no arquivo e sinaliza quando está simplificada. Respostas são reutilizadas enquanto a malha e suas âncoras não mudam. Mudança de âncora SLAM invalida também a versão visual, mesmo sem captura nova.

Limites: superfícies observadas, com buracos; não é malha fechada, reconstrução TSDF, cobertura integral ou segmentação de todos os objetos. A quota de armazenamento não representa um mapa infinito. Vistas descartadas antes da implantação do arquivo não são recuperadas por ele. Superfícies sobrepostas não passam por fusão volumétrica; objetos móveis podem deixar vestígios de observações anteriores. Arquivos ausentes/corrompidos são sinalizados sem inventar superfícies. Não preencher oclusões nem descrever a parte de trás de móveis como medida. Novas vistas são necessárias. [Open3D documenta TSDF multivista](https://www.open3d.org/docs/latest/tutorial/t_reconstruction_system/integration.html), alternativa a avaliar para retenção e fusão mais completas.

### Portas independentes da cor

O padrão de `DoorVisionDetector` agora é `NARA_DOOR_PROFILE=edges`: propostas por bordas e validação RGB-D. Pode receber também pesos YOLO específicos de portas. O perfil HSV antigo fica disponível explicitamente como `calibrated_sim`; `disabled` desativa essa heurística. A telemetria identifica o perfil ativo. Testes mudam os batentes para cinza, marrom, verde e claro. A captura real anterior produziu dois vãos com o perfil edges (1,774 e 1,653 m; 16,6 ms na amostra). O perfil calibrado produzia 1,679 e 1,675 m na mesma imagem. Diferenças de contorno influenciam as medidas; não alegar precisão universal ou equivalência a medição de referência. O footprint/costmap continuam sendo verificados antes da travessia.

O perfil edges também é heurístico, sensível a iluminação/oclusão. Não constitui detector universal de portas abertas/fechadas, maçanetas ou vidro. Treinamento e avaliação com diversidade continuam necessários. COCO genérico não inclui todas as classes necessárias.

### Confirmação de passagem no Gazebo

O cenário `nara_door_lab` habilita a confirmação RGB-D de uma faixa contínua atrás do batente e usa a câmera de 1,60 m com inclinação padrão de 0,10 rad. O planejador verifica a largura dentro da faixa medida, a projeção da cadeira sobre a grade SLAM e o trajeto pelo Nav2. O retorno do mecanismo tem prioridade quando há um dispositivo vinculado. A confirmação por profundidade tem configuração exclusiva para o modelo simulado, em que a folha retorna profundidade.

No ensaio isolado com o Qwen local e a HMI, o pedido “Pode atravessar a porta à minha frente?” concluiu a passagem e registrou uma transição em 26,5 s. A rodada com a câmera horizontal ainda recusou a abertura. O controle com a folha simulada fechada recebeu zero metas do Nav2. Os resultados estão em `nara-sim/evidence/ordinary-door-runtime-20261203/`.

### Novo cenário de avaliação

`nara_door_lab.world` é uma variante separada; `nara_research.world` e o mapa atual foram preservados. Gerador: `nara-sim/tools/generate_door_lab.py`. Há batentes nas quatro passagens entre salas, entrada automática do laboratório com painel físico de teclas, porta de vidro de correr com puxador, folha com dobradiça e mesa com cadeiras em três lados/lado sul livre. Todas as folhas possuem colisões, juntas limitadas e feedback. No fonte atual, somente a automática usa servo; as folhas manuais são passivas para os ensaios de contato. A sessão principal ainda executa o snapshot anterior da variante, com a física antiga. [Controladores de juntas do Gazebo Harmonic](https://gazebosim.org/api/sim/8/jointcontrollers.html).

Validação: SDF válido; Gazebo real isolado em outra partição, sem robô, mostrou a junta de vidro sair de 0 para ~0,812 m após quatro segundos a 0,2 m/s. Isso não comprova abertura total nem todos os controladores. O vidro tem aparência translúcida e colisão opaca; não é modelo óptico calibrado de vidro real. Portas de vidro também podem ter dobradiças: o estudo usa a variante de correr solicitada por interpretação do caso.

O acesso por senha foi conectado ao formulário próprio e ao dispositivo via ROS/Gazebo; o mundo completo isolado confirmou abertura após senha válida, com observação de autorização sintética de teste. Falta o ensaio junto à porta usando percepção/vínculo verdadeiros na HMI. O LLM não recebe senha nem comandos do atuador. Assistência física e chamada a alguém continuam pendentes; nenhum contato externo foi realizado. Ver a atualização mais recente para configuração, limites e evidências.

### Ocupante e aproximação à mesa

O perfil opcional `NARA_ASSISTANCE_ARM=1` no cenário de portas liga o braço de estudo, a câmera auxiliar e a verificação de alcance após chegar ao puxador. O chat pode avaliar o trajeto dos dedos ao responder a uma consulta de status. A verificação exige chegada associada à conversa, odometria parada, RGB-D calibrado e encoders sincronizados. Os resultados são geométricos. A execução da pegada pela HMI ainda depende da integração com o retorno de contato e o supervisor de tração.

Avatar procedural estilizado de mulher adulta pequena, pele clara, sentada: `seated_occupant.xacro`, ativável com `occupant:=true`. URDF expandido/convertido e imagem da ocupante inspecionada na câmera de usuário. O cenário de estudo está ativo e usa suporte de câmera configurável de 1,60 m para evitar a cabeça na vista frontal; padrão original 1,34 m preservado. A variante optativa assistance_arm/assistance_gripper ganhou articulações, punho com sensor de força e dedos por contato e passou na abertura mecânica com rodas descrita acima. Não está habilitada na sessão principal nem integrada à missão completa da HMI. Não usar o avatar ou os picos medidos como validação ergonômica, antropométrica ou biomecânica.

`nara_table_approach.py` calcula candidatos a partir de uma superfície de mesa medida em 3D e da grade observada, verificando a projeção completa da cadeira e o segmento final. A ferramenta conversacional já chama esse planejador. O teste com três lados ocupados só oferece o lado livre, inclusive com rotação/translação da cena; áreas desconhecidas e dados insuficientes são rejeitados. Uma consulta `ComputePathToPose` ao Nav2 precisa confirmar uma rota antes de `NavigateToPose`; a consulta não movimenta a cadeira e é cancelada se houver parada. Ainda falta validar a aproximação completa no Gazebo com observações multivista. Não certifica vão para joelhos nem usa coordenadas da mesa do cenário como destino.

`nara_object_surfaces.py` extrai pontos de um plano horizontal das caixas visuais com profundidade registrada e TF da captura. Altura/normal/extensão são filtros geométricos da interação com uma mesa, não informação do mundo Gazebo. Detector ou VLM podem propor a classe, mas uma proposta VLM só ganha superfície de mesa se a geometria a sustentar. O histórico continua exigindo vistas independentes antes de promover o objeto a destino. Superfícies guardam âncora SLAM própria e acompanham correções do mapa.

Em uma captura real da simulação, Antigravity propôs quatro mesas; duas tinham suporte geométrico (116 e 195 pontos, alturas ~0,858 e ~0,874 m). O planejador encontrou sete e seis poses livres na grade SLAM exportada. São resultados de uma vista, sem atuação, sem avaliação de precisão/recall geral e sem promoção artificial para objeto confirmado.

### Referências de objetos e contexto de conversa

O contrato `navigate_to_landmark` recebe classe observada e relação espacial, não coordenadas nem ID escolhido pelo modelo. `landmark_reference.py` resolve o ID entre observações localizadas e pergunta quando houver ambiguidade ou empate de distância. A escolha fica pendente por conversa e aceita a resposta seguinte, como “a da direita”; alteração de pose, época, mapa ou geração invalida a seleção anterior. Cancelamento explícito limpa a escolha. Dez mensagens continuam disponíveis como contexto textual; o estado pendente é separado e tem validade de 90 segundos.

O prompt português reduz a confusão entre objetos e portas. A verificação de negação distingue “não vá à mesa” de “mesa onde não tem cadeira”. Essa verificação é um veto de segurança, não uma tabela que transforma frases em comandos. O classificador binário continua sujeito a erro: no corpus, uma frase negada recebeu bit 1, mas a interpretação/veto impediu ação. O bit não autoriza atuação nem representa probabilidade calibrada.

Validação final desta integração e do arquivo de malha: 290 testes passaram no ambiente ROS isolado, incluindo transporte real de consulta de rota contra servidor de teste (não planejador físico). Qwen real: 12/12 expectativas de ação/ID para mesas e respostas curtas, 13/13 comandos contextuais anteriores e 7/7 casos de corredor. Na amostra final, as ações de mesa tiveram mediana de 0,84 s e intervalo de 0,55–1,62 s; amostras anteriores mais leves ficaram em ~0,4–0,7 s. Carga do simulador, início a frio e respostas discursivas influenciam o tempo. Essas métricas não avaliam a qualidade de todas as respostas livres. A proibição “não ande para frente” aceita confirmação sem deslocamento ou parada ativa; a última rodada escolheu parada. A pergunta vaga de porta exige efetivamente duas opções, além de não enviar movimento. Arquivos em `nara-sim/evidence/table-approach-20261113` preservam também os resultados iniciais com falhas, não apenas o corpus aprovado.

## Pendências para o objetivo completo

- Mapear objetos em vistas complementares, estimar cobertura/oclusão e avaliar fusão da geometria arquivada, principalmente em ambientes dinâmicos.
- Classificar cômodos com múltiplas evidências e distinguir revisitas; medir erros em ambientes diferentes.
- Completar auxílio, aproximação ao puxador e ensaio integrado de observação/vínculo/senha/travessia. Hipótese de porta fechada e senha fora do chat já estão implementadas.
- Aproximação ao puxador por alcance configurado do usuário, confirmação e ensaio de contato/força; a cadeira não deve pressupor mão presa ou força segura.
- Porta de vidro real: validar perdas/atravessamento do LiDAR e profundidade, sem tratar ausência de retorno como espaço livre.
- Validar a mesa observada até a chegada real pelo Nav2; ensaios com cadeiras movidas, espaços estreitos e resultados de rota adversos.
- Inspeção visual do avatar e novos cenários, testes com cores/texturas/disposição/iluminação variadas.

## Artefatos

Histórico da correção dos contornos e de sua oscilação: [refinamento de 13/11](refinamento-contornos-2026-11-13.md), cuja rodada passou em 302 testes. O estado posterior é descrito em [cenário ativo e acesso por senha](acesso-por-senha-e-cenario-ativo.md): integração HTTP/ROS e formulário concluídos, mundo novo ativo, 312 testes.

`nara-sim/evidence/door-lab-20261113`: resposta Antigravity, captura do visualizador, tópicos e estados medidos da junta, log Gazebo, comparação do detector por bordas e desempenho. Testes são executados com `bash tools/verify_cognitive_tests.sh`; build com `npm run build --prefix frontend`. A documentação distingue implementação, teste sintético, simulação física e validação real. ProjectZero permaneceu suspenso conforme pedido anterior do usuário; pesquisa desta rodada usou documentação primária e capacidade instalada diretamente.

Validação da malha ao vivo após implantação: 2 vistas, 5.239 faces, arquivo ~59 KiB na leitura inicial; sem erros de arquivo, sem simplificação necessária nessa amostra. Navegador desktop/mobile, enquadramento, fechamento e parada interceptada passaram sem movimentar a cadeira. Evidências de imagens em door-lab-20261113 e logs da integração em table-approach-20261113.

## Cenário carregado em 14/11/2026

A troca autorizada recarregou o fonte atual em uma sessão de mapa separada, com backup físico e contêineres anteriores preservados. [Ver estado carregado, verificações e limites](cenario-carregado-2026-11-14.md). As referências anteriores ao snapshot antigo descrevem o estado histórico.

## Progresso da exploração em 14/11/2026

[Feedback inicial Nav2, giro viável e ensaio RGB-D de três minutos](exploracao-e-progresso-2026-11-14.md): quatro chegadas reais e doze análises; identidade dos objetos e missão manual seguem incompletas.

## Objetos e continuidade de memória

[Identidade, pacotes RGB-D e chegada à mesa pela memória](identidade-objetos-e-mesa-memorizada.md), com limites do replay e fragmentação. [Retomada de visita sem criar cômodo falso](continuidade-visita-apos-reinicio.md), validada com memória real e restart sem movimento.

- [Inspeção focada sem inventário repetido (623 testes e replay real)](inspecao-focada-sem-inventario-repetido.md).
