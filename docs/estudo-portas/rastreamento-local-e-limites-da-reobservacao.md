# Rastreamento local de detalhe e limites da reobservação — 14/11/2026

## Resultado operacional

Na HMI principal, a verificação real do navegador encontrou dois contornos de batente, uma hipótese de caixa de papelão e uma hipótese de bancada/plataforma. As três imagens carregaram e não houve erro JavaScript. A caixa é uma **hipótese visual com suporte RGB-D**, não resultado de treinamento YOLO novo. O teste de navegador bloqueou endpoints de atuação e não movimentou a cadeira.

O trabalho novo deste documento é experimental: foi adicionada uma referência de odometria para propor recortes novos do puxador, mantendo coordenadas globais para navegação. A rodada isolada 33 alcançou cinco metas de observação, porém não reuniu três vistas consistentes. Nenhum recorte previsto foi corroborado nessa sequência. **Não foi demonstrada melhora desse rastreamento em movimento; a missão não foi aprovada e não houve aproximação final, pegada ou tração.**

A suíte terminou com **550 testes aprovados**, dois avisos conhecidos FastAPI. A sessão principal manteve a mesma pose, mapa, parada e horários de inicialização dos quatro serviços. O rastreamento novo não foi carregado no gateway principal nesta rodada.

## Problema e hipóteses

A investigação anterior separou três possibilidades para um detalhe desaparecer entre imagens:

1. a referência global muda quando o SLAM otimiza e a projeção deixa de coincidir com o detalhe;
2. o detalhe realmente sai do campo de visão ou fica ocluído;
3. a profundidade nova ou o reconhecimento semântico não corroboram a hipótese antiga.

Uma referência local contínua pode ajudar apenas no primeiro caso; continuidade não implica ausência de deriva. Na [REP-105, fonte primária ROS](https://github.com/ros-infrastructure/rep/blob/master/rep-0105.rst), `odom` é descrito como contínuo, sujeito a deriva e apropriado para referência de curto prazo; `map` pode mudar em saltos. Isso fundamenta experimentar a referência local, mas não valida sua precisão nessa cadeira. A cópia consultada e seu SHA-256 estão em `references/` na evidência.

Não se passou a usar odometria como mapa global nem se reduziram as exigências de geometria/segurança.

## Contrato implementado

### Captura com referência local real

`MappingService` conserva o pacote RGB-D de seis itens existente. Ao armazenar o pacote, conserva também o frame de origem da câmera associado àquela instância do pacote. `_prepare_capture` consulta `odom ← câmera` no **timestamp exato da imagem** e aplica a mesma conversão óptica usada pelo adaptador RGB-D quando o sensor declara um frame de corpo.

É uma consulta direta à câmera. Não se tenta reconstruir a referência local cancelando `map ← corpo` com `map ← câmera`: essas duas matrizes podem já refletir versões diferentes da otimização global, mesmo que se peça o mesmo instante.

A captura recebe `odometry_camera` com frame, identificador aleatório da sessão do adaptador, geração do reset, timestamp e matriz rígida. Sem TF correspondente, ou com frame pertencente a outro pacote, registra indisponibilidade local e preserva o caminho global existente. Não são criados tópicos, frames ou publicadores de movimento.

### Geometria local limitada

`nara_local_observation.py` transforma apenas os pontos já observados da superfície e do puxador para odometria. Valida matrizes finitas e rígidas, pontos finitos, timestamp coincidente e identificação de sessão/geração. O escopo armazenado é `short_term_crop_proposal_only`.

A referência só é reutilizada com timestamp crescente, mesma sessão/frame/geração e diferença de até 60 s entre capturas. Esse limite é uma escolha conservadora do experimento, não uma calibração estatística de deriva. Uma observação restaurada do disco perde a referência local e permanece sem atualidade semântica até nova percepção. Pontos observados não representam faces ocultas, volume completo de pegada, consentimento ou passagem livre.

### Projeção e alternativa global

`ClosedDoorObservations.reprojection_candidates` tenta a referência local; se ela não receber suporte geométrico novo, tenta a referência global anterior. Isso evita que a deriva de odometria esconda um recorte que o mapa ainda projeta corretamente. Cada porta produz no máximo uma proposta nessa etapa.

Para aceitar um recorte candidato, continuam obrigatórios:

- mesma referência global, hipótese semântica ainda válida e puxador previamente observado;
- projeção dentro da imagem e tamanho mínimo em pixels;
- superfície e protrusão medidas na profundidade da captura nova;
- distância do puxador ≤8 cm, diferença perpendicular do plano ≤8 cm e concordância absoluta das normais ≥0,9.

O resultado indica `reprojection_basis=odometry|map`, mas **continua sendo uma proposta**. Não renova timestamp semântico, não adiciona vista, não muda posição global nem concede aproximação/pegada. O modelo de detalhe ainda precisa interpretar a imagem nova. Uma negativa não é convertida em confirmação para completar a contagem.

## Testes reproduzíveis e resultados vermelhos

O primeiro teste geométrico de integração colocou uma correção rígida de rotação/translação no mapa, mantendo o mesmo objeto e a mesma geometria óptica. Antes da implementação, a chamada real de `reprojection_candidates` retornou zero recortes, falhando exatamente na asserção de continuidade. Depois passou usando odometria.

Uma segunda regressão representou odometria com deriva e mapa ainda coerente. A primeira implementação, que preferia odometria sem tentar a alternativa global após recusa geométrica, retornou zero. O teste ficou vermelho; a alternativa global foi preservada e o teste passou. Ambos os logs vermelhos estão arquivados; o erro inicial de importação do módulo inexistente não é tratado como reprodução do sintoma.

Outros testes verificam expiração, sessão/reset/frame diferentes, transformações não rígidas/não finitas, timestamp incompatível, profundidade uniforme sem puxador, fonte pertencente a outro pacote, ausência de TF local e preservação de contagem/posição/tempo semântico. A captura é testada no adaptador real com transporte TF substituído por matrizes conhecidas; isso verifica o contrato, não precisão física.

Comando da suíte: `bash tools/verify_cognitive_tests.sh`. Executa em contêiner sem rede, filesystem somente leitura e domínio ROS separado. Resultado final: 550 aprovados, dois avisos FastAPI.

## Rodada 33 com sensores e modelo reais

Configuração da bancada: ROS_DOMAIN_ID=216, rede isolada, partição Gazebo própria, câmera montada a 1,60 m com inclinação de 0,60 rad, registro visual+ICP experimental, braço apenas na bancada. Câmera e registro da sessão principal não foram alterados. O percurso continua sendo Action Nav2 sob a ponte de segurança; nenhuma pose do mundo ou inventário do cenário entra nas decisões.

Todas as seis capturas arquivaram seu TF local próprio. Foram feitas cinco mudanças de ponto de observação e todas terminaram `succeeded`. As descrições e detalhes vieram do consultor instalado; as respostas foram novas, não congeladas para favorecer o teste.

| Captura | Vistas consistentes após processamento | Recortes reprojetados aceitos |
|---|---:|---:|
|0|1|0|
|1|2|0|
|2|1|0|
|3|Sem puxador atual|0|
|4|Sem puxador atual|0|
|5|1|0|

Entre os primeiros centróides de superfície visível do puxador, as distâncias expressas em odometria foram aproximadamente 13,5 cm e 8,3 cm. Não são erros contra ground truth: podem combinar deriva, alteração da parte visível segmentada, oclusão e efeitos de registro. São suficientes para explicar por que não se pode simplesmente relaxar a concordância de 8 cm e afirmar pegada precisa. Também houve negativa semântica (`other`) na captura 3 e nenhuma proposta de porta na 4.

O novo fallback global foi acrescentado depois de a rodada iniciar. O processo em execução permaneceu com a versão inicial congelada em `source/`. Um replay geométrico com as seis capturas reais e os TFs realmente arquivados comparou essa versão com a final: ambas propuseram zero recortes. O replay usa relógio relativo de captura para comparação geométrica, não comprova TTL ou latência de inferência ao vivo. A versão final está congelada separadamente em `source-final/`. Não se alega que o fallback foi ensaiado numa segunda atuação física.

O verificador retornou exit1 pela ausência das três vistas. O runner do relay reportou143/SIGTERM; suas11 respostas ficaram arquivadas sem erro individual, e não restou processo de relay. Esse status não é apresentado como término limpo do transporte.

A rodada terminou recusada antes da aproximação final. Não se acionaram mão, tração, abertura ou travessia. O contêiner foi parado depois do resultado terminal. O ledger do consultor terminou com zero sessões próprias pendentes de exclusão; isso não garante apagamento de retenção remota do fornecedor.

## Evidência e limites

Diretório: `nara-sim/evidence/local-door-tracking-20261114`:

- `integration-red.log`, `fallback-red.log`, `fallback-green.log`, `tests-final.log`;
- `attempt-33/perception`: seis pacotes RGB-D, capturas/TFs, imagens, respostas, grafos SLAM, propostas e resultados de navegação;
- logs de execução e Nav2/SLAM/ponte, `replay_crops.py`, `replay-results.json`;
- `source/manifest.json` e `source-final/manifest.json`, com SHA-256;
- captura real da HMI, resultado de navegador, `main-before.json`, `main-after.json`, `review.json`.

A detecção visual principal de dois batentes e caixa está verificada na pose atual. Não se conclui cobertura de todas as portas, objetos, ângulos ou ambientes. Não houve treinamento YOLO. O rastreamento local novo continua experimental e não foi implantado na sessão do operador.

Próxima investigação: distinguir alterações de segmento visível, negativa do modelo e inconsistência de registro nas vistas arquivadas; selecionar vistas que mantenham detalhe e superfícies da mão no campo de visão, sem usar origem do simulador como atalho. Depois repetir chegada e observabilidade dos dedos. Permanecem pendentes missão manual integral pela HMI, consentimentos separados, pegada, tração, soltura/recolhimento, reobservação, travessia e cobertura/revisitas de objetos. Branch AULO-LLM; sem commit/push nesta rodada; ProjectZero permanece suspenso.
