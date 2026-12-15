# Pegada da ocupante, tração com rodas e continuidade da aproximação

Registro de 13/11/2026, AULO-LLM, sem commit/push. Complementa [o supervisor de pegada](supervisor-de-pegada-e-mundo-carregado.md). Os testes desta nota usam Gazebo isolado; não movimentam a cadeira da sessão do operador.

## Evidência física nova

O modelo exportado da NARA, com a ocupante, ombro/cotovelo/punho articulados e dois dedos por contato, conseguiu puxar a folha de vidro **sem motor na porta**. A geometria e as massas vieram do Xacro/SDF do projeto. O supervisor `ManualPull` exigiu contato recente/estável, confirmação de pegada e autorização separada do operador de teste.

| Ensaio | Abertura | Deslocamento | Pico no punho durante tração | Duração da tração |
|---|---:|---:|---:|---:|
| Cadeira/avatar numa guia prismática, gravidade ativa | 0,2502 m | 0,2502 m | 1,50 N | ~19,86 s |
| Cadeira com DiffDrive e rodas sobre piso, gravidade ativa | 0,2475 m | 0,2514 m | 3,97 N | ~6,38 s |
| Abertura completa com rodas, sete trechos autorizados no teste | 1,5974 m | 1,6011 m | 4,33 N | ~43,41 s |

Os três terminaram com estado `complete` e sensores dos dois dedos confirmando o puxador. A saída foi zero antes do consentimento e ao final. O ensaio com rodas tem piso e a folha; **não contém aproximação baseada na câmera, SLAM, Nav2 ou o último publicador da HMI**. A cadeira já começa na montagem mecânica escolhida pelo teste. Não representa uma missão completa em ambiente desconhecido nem uma força segura para uma pessoa. Os dedos e a anatomia são proxies rígidos, sem biomecânica humana validada.

Evidências: `occupant-grip-physical.json`, `occupant-wheel-physical.json`, `occupant-wheel-full-opening.json`, seus mundos `.world` e logs `nara_occupant_grip_test.log`/`occupant-wheel-physical.log`, em `nara-sim/evidence/door-access-20261113`.

O teste de perda de pegada na bancada simples também passou: a abertura parou em ~0,1124 m após abrir os dedos, supervisor `interrupted`, pedido final zero, contato recente falso. Não confundir um último contato antigo com pegada atual. Evidência `manual-grip-release-fault.json`.

## Causa do bloqueio do braço

Instrumentação de contato no antebraço mostrou que ele atingia o topo do puxador antes da mão. A força no punho podia continuar baixa porque o contato estava acima do sensor. Ajustar apenas ganhos não resolvia essa geometria. As falhas anteriores foram preservadas.

A mão do estudo ganhou deslocamento tangencial de 8 cm entre o punho e o centro dos dedos. `nara_arm_geometry.grip_position` e `wrist_for_grip` incorporam esse deslocamento; colocar a mão sobre o puxador deixa o antebraço ao lado, em vez de atravessando o objeto. Não usa posições ou inventário do cenário.

Outro bloqueio vinha da trajetória inicial: pedir diretamente a primeira pose acima do puxador fazia o braço estendido cruzar a folha durante a subida. O ensaio agora eleva primeiro o braço flexionado, depois gera pontos cartesianos a partir da pose de pegada **medida**, estende por cima e desce. Cada ponto passa por IK/limites, com controle de posição reconhecido pelo feedback. A reserva de alcance permite a aproximação; não basta o ponto final ser alcançável.

A porta do estudo tem puxadores nas duas faces, com 47,5 mm de folga atrás deles. O verificador confirma que cadeira e puxador estão do mesmo lado do vidro. Isso corrige erro da montagem inicial, que tentava alcançar o puxador do lado oposto. Não se desativou colisão da folha para obter sucesso.

O fechamento dos dedos não espera alcançar o alvo de espaço livre. O contato com o puxador deve impedir isso. A pegada é confirmada por ambos os sensores de contato e por força/torque recentes. O erro de esperar os alvos articulares completos também foi arquivado.

## Contexto durante a aproximação

O diálogo agora conserva a porta escolhida depois de enviar a meta. `ManualDoorDialogues` registra o token exato do Nav2, a pose de destino e a identidade do mapa/missão.

- Durante `approaching`, a mudança de pose esperada não invalida a escolha. Reset, época, frame, mapa ou outra meta invalidam.
- Só `STATUS_SUCCEEDED` da **mesma meta** e pose atual próxima do destino mudam para `at_handle`. Um sucesso antigo ou estar perto de outra porta não comprova chegada.
- Depois da chegada, uma nova meta ou saída daquela posição invalida o contexto.
- “Já chegou?” consulta o estado. “Pode ir em frente segurando a porta” ainda não autoriza tração: falta integrar o adaptador de assistência à HMI e verificar a pegada na sessão real.
- Cancelar a aproximação cancela somente seu token; a verificação ocorre sob os locks para não cancelar uma missão nova por corrida.

O Qwen local passou **12/12** expectativas no corpus final, incluindo oito escolhas anteriores e quatro perguntas de andamento/chegada/cancelamento. A primeira versão confundiu uma consulta de chegada com cancelamento; o corpus inicial foi preservado. O schema de progresso agora só permite estado/cancelamento/consultas; não contém uma nova aproximação nem comandos de velocidade. Corpus de refinamento não é teste cego nem garantia universal.

## Como reproduzir a mecânica com rodas

```bash
docker run --rm --network none --tmpfs /tmp \
  -e ROS_LOG_DIR=/tmp/roslogs -e ROS_DOMAIN_ID=216 \
  -e GZ_PARTITION=nara_occupant_wheel_validation \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace \
  -e OPENBLAS_NUM_THREADS=1 -v "$PWD:/workspace" nara-hmi:vision \
  python3 /workspace/tools/verify_occupant_grip_gazebo.py \
  /workspace/nara-sim/evidence/door-access-20261113/occupant-wheel-physical.json --wheeled
```

O modo `--full-opening`, exclusivo com rodas, ensaia trechos curtos sucessivos até abrir 1,60 m. Cada trecho tem nova confirmação do operador **de teste**, não um consentimento real capturado da HMI nem autorização única irrestrita. O ensaio de abertura completa foi conferido: saída do contêiner 0, JSON `ok=true`, sete trechos e abertura de 1,5974 m. O ensaio posterior de soltar/recolher deve ser avaliado separadamente.

## Soltura e recolhimento: falhas que o aceite precisa detectar

A primeira tentativa esperava contato zero antes de levantar a mão. Os dedos chegaram ao neutro, mas um pad ainda apoiava na borda do puxador; o teste expirou. A tentativa de simplesmente elevar a mão gerou força excessiva. O modelo ganhou curso adicional de abertura para fora. Abrir demais o dedo do lado do vidro também produz colisão; a bancada usa curso assimétrico explicitamente calibrado, que não deve virar regra para qualquer porta.

Depois da separação, baixar o braço ainda voltado à porta cria uma varredura para fora no meio do movimento. A sequência do teste passou a girar para dentro enquanto elevado e só então baixar. Isso não comprova um planejador de colisão para braços em ambientes desconhecidos.

Uma rodada chegou ao braço recolhido e escreveu `ok=true`, mas a revisão encontrou pico de **12,17 N**, acima do limite **8 N** configurado para a bancada. **Esse resultado não foi aceito como recolhimento supervisionado.** O arquivo original foi preservado e a rejeição consta em `retraction-review.json`. O problema era ler só a amostra mais recente de força no laço de movimento: um pico entre iterações podia desaparecer antes da leitura.

O callback de cada `WrenchStamped` agora retém qualquer violação até interromper o teste, mesmo que o valor seguinte normalize. Novas rodadas pararam ao observar picos de 8,17 / 9,64 / 8,98 N. Não foram elevados os limites para aceitar essas rodadas. Passos articulares menores e redução do esforço máximo do punho do proxy de 3 para 0,5 Nm permitiram avançar mais, mas a rodada posterior também interrompeu em 8,225 N. Fonte com esse ajuste: 348 testes aprovados, dois avisos FastAPI; prova física de recolhimento ainda recusada. O verificador agora também exige que o maior pico após concluir a tração não exceda 8 N antes de escrever ok=true. **Soltura/recolhimento ainda pendentes de aceite sob esse critério**, mesmo que uma rodada anterior tenha mostrado movimento visual completo. Isso reforça a diferença entre executar a animação e verificar o retorno físico.

## O que permanece pendente

- Ligar o adaptador de braço/pegada à aproximação visual real e às escolhas da HMI, com autorização separada e interface de sensores configurável.
- Validar o envelope do braço estendido e o último publicador de movimento para permitir somente o trecho supervisionado; o veto normal continua ativo.
- Abrir, soltar, recolher, medir o vão e atravessar numa missão completa. Não usar posições da montagem de teste como conhecimento da NARA.
- Validar a chegada à mesa observada, cobertura dos objetos e cômodos/revisitas. O mapeamento e a malha anteriores não são substituídos por este ensaio.

Os modelos novos de braço/dedos ainda não foram carregados no Gazebo principal. A sessão do operador continua com o snapshot do mundo antigo carregado, mapa persistente e parada ativa. Fonte nova e entidade em execução são estados diferentes.

Suite posterior à integração do acompanhamento de chegada: **348 testes aprovados**, dois avisos FastAPI já conhecidos. Schema de progresso e escolha real Qwen: 12/12 casos aprovados. Gateway e último publicador foram reiniciados com parada e backup confirmados, sem reiniciar Gazebo/Nav2.

## Resultado posterior de 14/11/2026

A falha de recolhimento acima foi diagnosticada e o mecanismo passou em duas rodadas isoladas com limites preservados. Ver [referências contínuas, força e revisão dos ensaios](soltura-e-recolhimento-supervisionados.md). As rejeições deste documento permanecem como histórico; não representam o resultado posterior. A integração da missão completa à HMI segue pendente.
