# Observação assíncrona durante aproximação ao puxador — 14/11/2026

## Problema reproduzido

No ensaio36, o Nav2 confirmou a chegada, mas pelo menos duas das quatro vistas tinham vencido o prazo de120s. A duração da aproximação final foi58,94s; ao último trace, as imagens tinham159,89/138,26/118,97/84,40s. Não era suficiente reutilizar o histórico: era necessário adquirir evidências novas enquanto a cadeira se aproximava.

A correção adiciona acompanhamento visual vinculado à **mesma missão de aproximação**. A aquisição e a análise acontecem na fila e no trabalhador de percepção existentes; não há outro controlador, publicador de velocidade ou decisão do modelo sobre folgas/força. Limites de validade e consistência do puxador foram preservados.

## Integração com o diálogo e o executor

Depois que `backend/agent/manual_door.py` despacha uma aproximação aceita pelo Nav2 e registra o token real no diálogo, chama `MappingService.start_handle_observation(door_id, navigation_token, motion_epoch)` quando esse recurso existe. A observação não transforma a chegada em pegada e não muda a escolha da pessoa. A porta precisa já existir como observação localizada no frame do mapa atual.

A sessão de observação guarda identificador próprio, porta, tokenNav, época de movimento, geração, mapa e frame. Ela aceita estados `sending`, `navigating` e uma janela curta após `succeeded`; cancelamento, falha, parada, reset, outro token/época/mapa/frame ou desativação da IA invalidam a sessão. Não é persistida nem retomada depois do reinício.

## Capturas limitadas e assíncronas

O timer existente de percepção chama `_schedule_handle_observation`. Não espera resposta do modelo. Só agenda quando:

- não há inferência em andamento nem outra captura na fila;
- a sessão ainda corresponde à missão e tem menos de180s;
- passaram pelo menos12s desde a última solicitação, com no máximo8 por missão;
- há um pacote RGB-D/TF recente, com timestamp novo;
- a pose mudou pelo menos12cm ou0,16rad desde a última captura aceita;
- o ponto observado da porta/puxador ainda se projeta dentro da câmera calibrada, com margem3%;
- o orçamento global/regional de imagens aceita a reserva.

A captura congela RGB, profundidade, intrínsecos, TF, timestamp, região e vínculo da missão. O tipo `requested_door_handle` reutiliza a interpretação de cena+detalhe e a corroboração RGB-D existentes. Um timer repetido sobre a mesma imagem não gera uma nova vista. Uma reserva recusada pela fila é devolvida ao orçamento; trabalhos aceitos mantêm seu custo mesmo se depois forem cancelados.

As medidas acima são limites operacionais configurados na implementação, não garantia estatística de precisão/latência. A margem de projeção antecipa campo de visão, sem provar visibilidade real, ausência de oclusão ou estado da porta. Depois de o Nav2 terminar, uma janela de25s permite aproveitar uma análise já em andamento; ela não prolonga os120s de validade de cada evidência. Não se criam movimentos extras para forçar novas vistas nesta integração.

## Respostas atrasadas e identidade

Antes do despacho ao trabalhador e em cada estágio do grafo de percepção, `_check_generation` verifica também o vínculo da missão quando presente. Se ela terminou ou foi substituída, o resultado não pode renovar o puxador. Uma chamada externa pode continuar até retornar; isso não concede validade ao resultado. Capturas já arquivadas podem permanecer como registro, marcadas canceladas se ainda estavam pendentes.

No armazenamento de portas, `expected_door_id` limita o enriquecimento à observação escolhida. Uma proposta sem correspondência métrica com esse ID não cria outra porta em seu lugar nem atualiza uma vizinha. Eventos comuns sem vínculo continuam usando o comportamento existente.

Essa verificação não autoriza atuadores: a chegada ainda precisa de Nav2, pose atual e referência do puxador com vistas independentes válidas no mesmo grafo. Alcance, espaço dos dedos, contato, confirmação de pegada e autorização de tração continuam etapas separadas.

## Testes

A interface foi testada antes da implementação e os testes falharam pela ausência do acompanhamento. Após implementar:

- captura e região permanecem congeladas durante análise em segundo plano;
- parada, época/token/geração/mapa diferentes, falha e cancelamento invalidam tanto fila quanto resposta tardia;
- uma gravação tardia é recusada antes de atualizar a geometria do puxador;
- trabalhador ocupado não acumula fila nem consome reservas adicionais;
- orçamento esgotado, IA desativada, destino não observado e ponto fora da imagem não chamam o modelo;
- timer repetido não renova imagem, mas novo pacote depois de movimento pode ser admitido;
- quantidade e tempo da sessão são limitados; resultado depois da janela de chegada é recusado;
- o diálogo vincula exatamente o token retornado pela navegação aceita;
- uma captura de missão não pode atualizar outra porta próxima.

Suíte: `bash tools/verify_cognitive_tests.sh`, contêiner sem rede e fonte somente de leitura. Resultado:575 testes aprovados, dois avisos FastAPI conhecidos. Esses testes não comprovam abertura/pegada física ou cobertura universal.

## Validação física e evidência

A rodada37 usa a bancada de navegação isolada, rede desativada, ROS_DOMAIN_ID216/partiçãoGazebo própria, câmera1,60m/pitch0,60rad e registro visual+ICP experimental. A sessão do operador não é movimentada. Modelo real no consultor instalado, intenção real noQwen local e ActionsNav2 reais. O relay de teste só transporta chamadas através do isolamento de rede; não substitui respostas por rótulos pré-fabricados.

`--follow-handle` liga a IA após as vistas iniciais e mantém a função visual do consultor real disponível para o trabalhador em segundo plano. As solicitações automáticas gerais da sala são desativadas **só nessa bancada** para isolar o acompanhamento do puxador; não se desativa o timer/fila de missão em teste. Os pacotes e snapshots de cada inferência em movimento são guardados em `perception/background/`, junto de captura e metadados. O trace de navegação registra o estado de acompanhamento sem gerar outro comando de velocidade.

O verificador mantém as checagens de chegada e só permite que o pipeline de teste invoque a mão caso todas passem. Aguarda de forma limitada uma inferência em andamento após a Action; falta de evidência recente continua sendo falha. O observadorGazebo é apenas oráculo gravado para análise posterior, não entra nas decisões.

Evidência: `nara-sim/evidence/approach-observation-20261114`, incluindo testes vermelhos/verdes, fonte e SHA-256, pacote principal antes da bancada e resultados de cada tentativa. Resultados da execução devem ser lidos dos terminais, não presumidos a partir de uma captura parcial.

## Pendências do objetivo completo

Esta integração resolve o agendamento durante uma aproximação já aceita; não implementa por si só a inspeção autônoma completa para obter as primeiras vistas. Ainda é necessário validar a sequência integralHMI: observação, aproximação, referência atual, espaço dos dedos, pegada, confirmação humana e permissão de tração separadas, abertura, soltura/recolhimento, nova medição e travessia. Cobertura integral, revisitas de objetos e entendimento de toda a sala continuam no objetivo. Sem treinamentoYOLO novo, sem garantia universal de detecção. AULO-LLM, sem commit/push; ProjectZero segue suspenso.


## Resultados terminais desta rodada

**Rodada37:** a primeira imagem não criou uma observação de porta. Giros/duas metas de inspeção posteriores reuniram três vistas consistentes, e as duas Actions de inspeção terminaram succeeded. O diálogo reconheceu os comandos de travessia e escolha da aproximação, mas a checagem geométrica/planejamento não confirmou uma posição alcançável junto ao puxador. A aproximação final não foi despachada; nav_exit=1/grip_exit=125. Portanto, esse ensaio não chegou a exercer a renovação durante a aproximação e não é apresentado como aprovação dela.

**Teste curto controlado na mesma bancada:** um novo processo reutilizou somente o mapa observado da mesma sessãoSLAM ainda ativa. Um operador de teste solicitou um deslocamento relativo de−0,8m; o footprint foi verificado no mapa e o planejador retornou trajeto livre antes do despacho. A Action concluiu succeeded, com4,44s registrados e23 amostras. A pose de odometria variou aproximadamente[1,2654;−1,2164;0,4762]→[0,7871;−1,4652;0,4986]. O alvo da solicitação era relativo; não foram usados valores do mundo para decidir a ação. O checker padrão de navegação usa tolerância própria, portanto não se afirma que o percurso realizado foi exatamente0,8m.

O timer solicitou uma captura real255,0s vinculada à porta observada e ao token1/época/geração/mapa corretos. O pacote chegou cerca de164ms após o primeiro registro do trace; houve registro da solicitação durante a Action ativa. A inferência visual terminou depois da navegação, dentro da janela de pós-chegada:8,64s de consulta, job=done, VLM=ready. Não houve espera do Nav2 pelo modelo. O verificador controlado terminou passed=true.

**Limite importante:** a resposta descreveu uma porta/divisória envidraçada com puxadores, mas retornou `doors=[]`. Não houve recorte de detalhe útil nem renovação das três vistas do puxador nessa imagem. O teste demonstra transporte/agendamento/execução assíncronos reais; não comprova correção semântica, referência final válida ou a missão integral de porta. A observação restaurada continuou sem suporte multivista atual. A próxima investigação é obter uma proposta visual contextual da porta selecionada com corroboração de profundidade, sem fabricar existência, ignorar negativas ou ampliar prazo.

Houve avisos de teardownROS `Destroyable` após a execução controlada. Eles foram preservados; o resultado de navegação/inferência e o terminal existem, mas isso não é uma alegação de encerramento sem avisos. O contêiner foi encerrado depois dos terminais. O observador de teste37 gerou2804 amostras e encerrou após a missão37; não se reutilizaram suas poses como se cobrissem o teste curto posterior.

A versão exercida por37/teste curto está em `source/`. Depois foram acrescentados o teste com ThreadPoolExecutor real bloqueado/cancelado e a telemetria de análise concluída/recusada; versão final em `source-final/`. O teste de executor prova retorno do despachante enquanto a inferência está bloqueada e recusa após parada. Resultado final575 testes, dois avisosFastAPI.

O gateway principal foi recarregado com backupSLAM=done, depois de verificar parada/idle. Mesma pose/mapa/parada e Gazebo/Nav2/ponte sem reinício foram conferidos. A integração está carregada e só inicia quando uma aproximação for aceita. Nenhuma atuação de teste ocorreu na principal; braço principal permanece desativado. A identidade visual não foi alterada. AULO-LLM sem commit/push; objetivo completo permanece aberto.
