# Validação da unificação

Ensaios: 27–28/09/2026. Branch: `AULO-LLM`.

## Exploração e YOLOX — revisão posterior em 28/09

111 testes Python passaram após as correções de captura, detector, cobertura e
consistência de síntese. Ensaio de 360 s: 47,542 m, 9 de 13 metas alcançadas,
51 novas capturas/análises, passando de 30 a 81. Detecção real de banco e síntese
automática de corredor observadas. Resultados, infraestrutura, fontes e limites
estão em [EXPLORACAO-YOLO.md](EXPLORACAO-YOLO.md). Não foi validada cobertura
completa nem detector personalizado para o museu.

## Correção de distância, continuidade e controles — 28/09

- 104 testes Python passaram. A suíte exercita o executor real com odometria simulada, atraso transitório de sensores, cancelamento concorrente, interrupção por obstáculo e recuperação do watchdog de comunicação.
- Ensaio no Gazebo com a frase exata `ande 10 metrios para frente`: o comando estruturado continha `distance_m=10.0`; o executor concluiu **10,01 m**, medidos por odometria, em aproximadamente 44 s. O campo legado `duration=1.5` não limita a execução por distância. Evidência: `evidence/ten-metres-live.json`.
- O cálculo de colisão passou a ocorrer fora do lock de estado. Scans e odometria têm grupo de callbacks próprio, filas de uma amostra e uma publicação independente da autorização dos motores. A quantidade de threads das bibliotecas numéricas foi limitada.
- Falha transitória de comunicação produz velocidade zero. A ponte independente só retoma após autorização ainda válida, novos comandos, scans recentes e 0,5 s de comunicação estável. **Parar/emergência revoga a época e continua exigindo liberação explícita**. Uma pausa transitória não é apresentada como conclusão do percurso; uma interrupção informa a distância efetivamente percorrida.
- A exploração não termina após um número fixo de passos ou quatro metas frustradas. Reavalia metas e manobras em espaço medido, mantendo a missão ativa durante esperas transitórias. Parada explícita, revogação da autorização e erros não recuperáveis continuam encerrando a execução.
- Ensaio de exploração de **360 s**: missão ativa até a parada do teste, **26,349 m** acumulados, **14 metas enviadas / 4 alcançadas**, **28 keyframes** solicitados. Foram observados espera por sensores, estabilização da comunicação e reavaliação após quatro falhas. Nos trechos finais, o avanço ficou lento junto a um obstáculo; a recuperação retornou `no_measured_safe_motion` e não autorizou manobra. Portanto, o ensaio valida continuidade e retomadas, **não cobertura completa nem resolução de todo bloqueio**. A última amostra foi aos 358,7 s; a parada explícita ocorreu ao terminar o intervalo de 360 s. Evidências: `evidence/exploration-persistent.json` e `evidence/after-exploration.json` (missão parada, `stop_latched=true`).
- Playwright validou o botão **Controle WASD**, avanço com W, comando zero ao soltar, ausência de movimento ao digitar no chat, parada ao perder foco durante controle manual e ausência de cancelamento quando a aba perde foco sem uso manual. As requisições de atuação desse ensaio de navegador foram interceptadas; a validação física simulada de distância é o ensaio separado acima. Evidência: `evidence/controls-graph.json`.
- LangGraph: o destaque consulta o estado `running` dos nós instrumentados, e desaparece após sua conclusão. A API real registrou execução de comandos, percepção e exploração, incluindo `VLMExtract` e `SelectViewpoint` ativos. Evidência: `evidence/orchestration-live.json`.
- Revisão posterior de foco: Playwright confirmou W/A/S/D e espaço com o mapa focado, soltura das teclas, campos de texto protegidos e ausência de movimento quando o modo manual está desligado. O estado inicial usa RGB-D observado e referência Gazebo desmarcada. Ensaio de atuação interceptada, sem movimento físico; build TypeScript/Vite passou. A inspeção de desktop e celular retornou sete malhas CAD HTTP 200, zero erros JavaScript e nenhum overflow horizontal.

### Como usar

Recarregue a HMI para carregar o frontend atualizado. **Explorar** mantém a missão ativa; **Parar** encerra e trava os motores. **Controle WASD** aguarda a conexão de telemetria, encerra a missão anterior e habilita o controle manual. Com esse modo ativo, W/S avançam/recuam e A/D giram a cadeira, inclusive com foco no mapa; espaço para. Campos de texto não acionam motores. Mouse/setas continuam disponíveis para a câmera. Com controle manual desativado, WASD volta a controlar a câmera do mapa. O botão esquerdo desloca o mapa, o botão do meio gira e a roda aproxima.

A reconstrução RGB-D observada é a visualização inicial. A referência geométrica do Gazebo fica desmarcada e identificada como depuração; o enquadramento usa os pontos observados e a pose do robô. A auditoria do histórico de locais, das coordenadas e das lacunas de navegação relacional está em [ALINHAMENTO-SEMANTICO.md](ALINHAMENTO-SEMANTICO.md).

A distância é medida pela odometria, não por um cronômetro nem pela resposta do LLM. Um pedido de 10 m não autoriza atravessar obstáculos: se houver bloqueio, a resposta informa a interrupção e a distância parcial. Missão permanente também pode permanecer parada enquanto aguarda uma passagem segura.

## Ensaios anteriores — 27/09

- 99 testes Python passaram na imagem `nara-hmi:jazzy`, cobrindo memória de visitas, travessias confirmadas, associação temporal de capturas, reinício do relógio, detector RGB-D, parsing de distâncias e contratos de segurança.
- Build TypeScript/Vite concluído.
- HMI Playwright em desktop e 390×844: zero erros JavaScript, sem overflow horizontal, sem chamadas à porta 9090 e sem chamadas ao Gemini.
- Gazebo Sim 8 com NARA `alfa`, ROS 2 Jazzy, `ros_gz_bridge`, LiDAR, RGB-D, RTAB-Map e Nav2 ativos.
- Ensaio contínuo de 180 s: Nav2 aceitou metas, a NARA percorreu 21,06 m, alcançou 4 metas, solicitou 17 keyframes e executou 2 recuperações geométricas; o VLM foi processado em paralelo e a parada final produziu velocidade zero.
- Comando linear validado por odometria: `ande para frente 1 metro` concluiu com 1,01 m medido; `ande para frente 40 metros` foi rejeitado pelo limite de 10 m sem publicar movimento.
- Único publicador final de `/noblenara/alfa/cmd_vel`: `nara_safety_bridge`.
- Um frame RGB-D real da porta do Gazebo foi capturado. Depois do ajuste de perspectiva, o detector produziu uma proposta estrutural e mediu vão de 1,741 m. Isso valida o caminho para esta cena; não prova generalização para portas reais.
- Reset executado pelo botão da HMI: Gazebo confirmou origem física, odometria e `map→odom` ficaram em `(0,0,0)`, a sessão anterior foi arquivada e o `map_id` mudou (`005a7eae…` → `435ee0b1…`).
- Enquadramento 3D validado em desktop e viewport móvel: sete malhas CAD da NARA retornaram HTTP 200, sem erros JavaScript e sem overflow horizontal. O botão esquerdo desloca, o botão do meio gira e a roda aproxima.

Os artefatos brutos ficam em `docs/unified/evidence/`: `exploration-fix.json`, `reset-button.json`, `scene-browser.json`, `tests.txt`, `browser.json`, `door-detection.json` e imagens de inspeção.

## Interpretação

O LLM/VLM não escreve em `/cmd_vel`. O LLM produz uma intenção/habilidade validada; o grafo de exploração escolhe uma meta Nav2; Nav2 publica em `cmd_vel/safe`; o processo independente aplica lease, época, watchdog, scans e limite de velocidade antes do único `/cmd_vel` final. A análise visual é assíncrona e não participa do reflexo anticolisão.

A detecção de porta usa OpenCV e profundidade registrada. O VLM fornece objetos e descrição de cena, mas não possui autoridade para mudar a identidade do lugar. Uma visita só muda quando duas observações estruturais de porta e uma travessia geométrica confirmada atravessam o vão. Capturas atrasadas conservam pose, timestamp e `visit_id` originais.

## Limitações abertas

O detector é calibrado para a paleta azul-cinza deste mundo Gazebo. Portas sem moldura, obstruídas, muito oblíquas ou em iluminação diferente exigem novos dados. O mapa persistido requer relocalização SLAM após reinício; isso é exibido na HMI. Reconhecimento de pessoas é opcional e não é usado para autorização. Não há alegação de tempo real rígido para Python/Linux nem de acessibilidade inferida apenas por descrição visual.
