# Travessia observada e precisão temporária — 14/11/2026

## Problema reproduzido

No relato do operador, o diálogo selecionava a porta correta, mas a esquerda era recusada por abertura incerta e a direita por falta de espaço no mapa. São falhas distintas. A direita tinha aproximação e vão livres; a verificação exigia também uma saída fixa 1,4 m dentro de uma sala ainda não observada. No mapa ROS capturado, essa pose tinha 99 amostras desconhecidas e nenhuma ocupada; uma saída 0,4 m depois do plano tinha a projeção inteira livre. Não se deve converter desconhecido em livre.

A esquerda permanece sem confirmação geométrica. Uma consulta real ao Antigravity respondeu “aberta / vidro deslizante”, mas a profundidade não sustentou a superfície. Essa resposta não autoriza atravessar nem comprova que a porta esteja aberta. O fluxo de aproximação ao puxador/ajuda continua pendente nessa observação.

## Alteração

- `backend/agent/door_crossing.py`: resolve aproximação observada, com afastamento de 1,4–2,4 m quando uma faixa não observada impede a pose inicial. Após aproximar, escolhe a saída mais distante no intervalo até 1,4 m que tenha continuidade de projeções livres e deixe a cadeira inteira depois do plano. Sem coordenadas do cenário como entrada.
- `node_cross_door`: verifica sessão, mapa, localização, idade dos sensores e largura novamente entre etapas. Parada ativa é informada antes de tentar navegar. O resultado só afirma transição quando existe evento novo da porta selecionada.
- `door_crossing.xml`: preserva o controlador e suas verificações de colisão; deixa de recalcular a rota no trecho final quando `GoalReached` encerra a parte de replanejamento. A chegada continua dependendo do goal checker do `FollowPath`.
- `NavigationService`: tolerâncias de 2 cm/0,03 rad e verificadores sem memória de sucesso durante a travessia; leitura confirma parâmetros aplicados. Configuração anterior é restaurada ao terminar. A restauração nunca relaxa uma meta ainda ativa; outra navegação não herda silenciosamente uma configuração pendente.
- Tolerâncias gerais de lançamento permanecem 25 cm/0,20 rad. O ajuste mais preciso não é um novo padrão global.

## Evidências e limites

Pasta: `nara-sim/evidence/live-crossing-regression-20261114/`.

1. `grid.json`, `footprint-diagnostics.json`: captura real do mapa da sessão principal, read-only.
2. `planner-only.json`: Nav2 real encontrou aproximação e travessia com 43 e 14 poses, respectivamente. Nenhum comando de movimento foi enviado nesse teste.
3. `precision-rpc.json`: controlador principal aceitou temporariamente parâmetros mais precisos, leitura confirmou e configuração original foi restaurada com parada ativa. Sem movimento.
4. `physical-1/run` e `run2`: ensaios recusados pela faixa desconhecida da grade na aproximação; `run3`: aproximação chegou perto mas cancelou por falta de progresso com replanejamento contínuo. Falhas preservadas.
5. `physical-1/run4`: travessia física passou com a cadeira já aproximada pelo ensaio anterior. Não é uma execução do zero.
6. `physical-2/run`: mapa novo, aproximação e travessia `STATUS_SUCCEEDED`, transição de ambiente registrada.
7. `physical-3/run`: repetição final com mapa novo, ambas as metas concluídas, transição registrada e parâmetros restaurados exatamente: `[0.25, 0.2, true, false]` antes/depois. Distância assinada ao plano observado passou de +2,925 m para −1,382 m. Esse ensaio usa seleção tipada de um ID observado; não testa interpretação de linguagem.
8. `tests-final.log`: 618 testes passaram, dois avisos FastAPI. Regressões cobrem faixa desconhecida, saída observada, precisão inválida, confirmação sem efeito, rejeição/parada e restauração.

Os ensaios físicos usam outra rede, domínio ROS e mundo Gazebo, com câmera, SLAM, segurança e Nav2 reais da simulação. O cenário é um vão frontal aberto; isso não comprova travessia lateral na sessão principal, vidro fechado, portas estreitas, assistência manual integral ou funcionamento universal. O detector também superestimou a largura desse vão em algumas vistas (aprox. 2,1 m para fixture de 1,8 m); o mapa e a projeção completa continuam necessários, e essa medição visual precisa de avaliação própria.

## Pendências

Validar o caso lateral com duas portas, reobservação da porta de vidro, diálogo para ajuda/abertura e missão manual completa. O ensaio40 do puxador terminou `passed:false`, com vistas insuficientes na seleção final; não houve pegada ou tração. Inventário integral de objetos, reconhecimento consistente de cômodos e cobertura exploratória permanecem sem comprovação completa.

## Implantação

Gateway atualizado; mesma pose `[9.907, 0.457, -0.238]`, mapa `3b11cc8de1704aa686acf4bfc4c621e3`, `slam_match_observed`, parada ativa e navegação idle. Os três outros serviços não reiniciaram. A primeira tentativa falhou porque o Docker ainda reservava o nome após AutoRemove; houve indisponibilidade temporária. Recuperação usou as opções do launcher e os volumes/mapa existentes, sem prova de preservar toda variável do ambiente antigo. Ver `main-recovery.json`, `main-backup.json` e `main-before/after-reload.json`. Nenhum movimento de teste na sessão principal.

## Duas portas laterais

O fixture lateral usa duas portas a ±2 m do corredor, mantendo o mesmo pipeline de sensores. As poses do fixture apenas montam o teste: a seleção da direita usa o sinal do ângulo da observação, e as metas são calculadas de seus pontos medidos. Não houve consulta às poses do mundo para dirigir.

`lateral-1/run` e `run2` reproduziram ausência de uma aproximação central inteiramente conhecida. A grade real mostrou uma alternativa lateral livre. `choose_observed_approach` agora busca também deslocamentos tangenciais limitados a 1 m, mantendo a preferência por centro/afastamento menor e a validação completa do footprint. O replay `lateral_door_scan_shadow.npz` impede regressão e verifica que a grade não é alterada para liberar espaço.

`lateral-1/run3` concluiu aproximação, curva e travessia pela direita, com dois resultados Nav2 succeeded, EVENT_ROOM_TRANSITION e restauração de parâmetros. Distância assinada ao plano: +2,001 m → −1,382 m; trace aproximadamente 60,7 s. Início sem deslocamento de rodadas anteriores, mas mesmo mapa métrico do fixture estacionário. Comando tipado por ID, não teste do LLM. `tests-lateral.log`: 619 testes, dois avisos.

A porta fechada de vidro continua pendente. Este resultado não comprova sucesso em qualquer ambiente, tampouco precisão da largura visual. Não altera o estado incompleto da missão manual com pegada/tração.
