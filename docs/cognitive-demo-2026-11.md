# Demonstração cognitiva NARA — novembro de 2026

Branch: `AULO-LLM`; base `ffd33e7`. Alterações posteriores ainda sem commit. Este documento descreve implementação e ensaios, não uma certificação de cadeira para transporte de pessoas.

## O que está implementado

```mermaid
flowchart TD
    UI[HMI: texto / parada / WASD] --> API[FastAPI]
    API --> STOP[Parada prioritária: revoga autorização]
    API --> GRAPH[LangGraph: intenção e regras]
    GRAPH --> QWEN[Qwen local: conversa ou ferramenta tipada]
    QWEN --> GUARD[Pydantic: medidas e IDs observados]
    GUARD --> CONTROL[Executor medido por odometria]
    GUARD --> NAV[Nav2 Action: sucesso, cancelamento, bloqueio]
    CONTROL --> SAFE[Ponte independente + LiDAR]
    NAV --> SAFE
    SAFE --> GZ[Gazebo NARA]
    GZ --> RGBD[ZED: RGB, profundidade e TF]
    RGBD --> DOORS[YOLO ou detector OpenCV calibrado]
    DOORS --> TRACK[Geometria do vão e travessia temporal]
    TRACK --> EVENT[EVENT_ROOM_TRANSITION]
    EVENT --> QUEUE[Fila VLM limitada e captura congelada]
    NAV --> QUEUE
    QUEUE --> VLM[Qwen visual assíncrono]
    VLM --> MEMORY[Observações e hipótese de ambiente persistentes]
    MEMORY --> GRAPH
```

O LLM escolhe uma habilidade; não fornece velocidades ou coordenadas arbitrárias. Comandos lineares preservam a medida escrita pelo usuário. O executor mede a projeção do deslocamento na direção inicial e informa a distância efetivamente percorrida. O Nav2 recebe poses derivadas de marcos observados, com validação geométrica e de época da missão.

`pare`, `frear`, `socorro` e equivalentes acionam a parada antes do lock de comandos e antes do broadcast WebSocket. O botão **Liberar controle** espera uma confirmação da ponte com a mesma época; timeout ou parada concorrente não autoriza movimento. Essa confirmação corrige um bug reproduzido: a API dizia “liberado”, mas o executor ainda lia `estop` antigo e encerrava em 0 m.

O grafo de comandos, o grafo de percepção e o de exploração continuam separados, com rastreamento dos nós. A HMI oferece o assistente quando `NARA_AI_ENABLED=1`, apenas para o perfil conectado ao gateway. O link LangGraph abre outra aba e mantém a operação atual.

## Correções de interação e percepção — 06/11/2026

**Liberação:** `/api/state` agora fornece `safety_bridge.enabled` e `epoch`. A interface espera esse reconhecimento da mesma autorização; antes havia uma incompatibilidade de contrato e ela voltava a bloquear imediatamente. Parar invalida confirmações atrasadas.

**Recuo:** obstáculo frontal interrompe o comando, sem ativar sozinho a parada de emergência global. Gateway e ponte final usam `limit_velocity`: se a ré solicitada é bloqueada pela margem frontal, testam novamente uma ré reta limitada a 0,08 m/s. Só é aceita quando a geometria existente confirma afastamento crescente e distância mínima do corpo; obstáculo traseiro, giro inseguro, sensor vencido ou parada explícita continuam bloqueando. Em **Controle WASD**, o botão **Recuar devagar — segure** mantém essa solicitação apenas enquanto pressionado. Soltar limpa também teclas concorrentes. Não foi executado um recuo físico na pose exata da captura enviada pelo usuário.

**Portas na imagem:** caixas verdes representam vãos medidos por RGB-D; caixas amarelas representam propostas 2D cujo vão ainda não foi medido. Uma proposta rejeitada por profundidade/TF não desaparece silenciosamente, mas também não vira coordenada navegável. A inspeção de uma captura de corredor após reiniciar os serviços encontrou uma borda além do limite de profundidade válido; isso explica a rejeição dessa captura, não prova a causa de todas as capturas anteriores. Uma captura ao vivo posterior mostrou dois vãos medidos, um proposto pelo YOLO e outro pelo detector visual calibrado. A evidência está em `detections-live.jpg/json`.

**Histórico:** observações do detector são salvas com foto, pose, visita e rótulos. Vistas quase idênticas não contam como novas evidências. Três vistas independentes podem apoiar um objeto; não provam sua existência com certeza nem sua acessibilidade. A consulta atual mostrou 122 capturas persistidas, inclusive regiões antigas ainda sem classificação. A contagem não demonstra que a NARA reconheceu todos os cômodos.

**Conversa e grafo:** perguntas de leitura podem ser processadas durante uma missão; uma segunda ação motora é recusada. O LangGraph usa círculos e ligações, com destaque dos nós realmente executados e retorno à operação sem login/animação inicial. Ainda não há memória conversacional multi-turno persistente completa nem avaliação de fala de vários participantes.

**Amostra de intenções:** 16/16 expectativas atendidas pelo conjunto modelo + validações, sem mover o robô; mediana 367,53 ms e máximo 6914,53 ms. As primeiras execuções deram 14/16 e 15/16 e foram preservadas. O corpus foi usado na melhoria do interpretador, portanto não é teste cego nem prova de compreensão universal. `frear` foi classificado em 0,02 ms nessa amostra; isso não mede frenagem física. Relatórios: `natural-intents-native-tools.json`, `natural-intents-native-tools-v2.json` e `natural-intents-native-final.json`.

O relatório de controles do navegador (`hmi-controls.json`) intercepta comandos para não movimentar a cadeira. Os testes de travessia distinguem chegada Nav2 de transição visual nova, além de recusar mapa desconhecido, porta antiga ou estreita e cancelar metas quando há parada. O teste integrado de uma única transição física continua pendente.

## Quando o VLM é chamado

- Entrada em ambiente confirmada por travessia de porta RGB-D.
- Até três vistas distintas de interior por visita: deslocamento de 0,6 m ou rotação de aproximadamente 29 graus; intervalo mínimo de 12 s por tipo de evento e região. Capturas no limiar da porta não gastam esse orçamento de interior.
- Obstáculo que impede movimento métrico ou tentativa de recuperação da exploração.
- Meta Nav2 sem melhora de distância por 30 s: cancelamento assíncrono e evento para interpretação visual.
- Solicitação explícita do operador para analisar a cena.

A fila tem capacidade quatro, deduplicação por evento, histórico limitado e TTL de 45 s. Um único trabalhador executa inferência; falha do VLM tem intervalo de nova tentativa. Imagem, profundidade, pose, timestamp e visita são capturados juntos. Um resultado atrasado não é associado simplesmente ao ambiente corrente. Reset invalida o trabalho da geração anterior.

O detector rápido pode operar a cada 0,5 s sem fazer chamadas de linguagem. Ele propõe aberturas; profundidade registrada e TF medem as bordas. Duas observações temporalmente distintas e uma travessia do plano dentro do vão são necessárias. Portas de 0,8–1 m são etiquetadas, mas outras larguras do museu são preservadas. Detecção não significa autorização para atravessar. A segurança por LiDAR permanece independente.

## Modelos e limites das alegações

- Texto: `qwen2.5:3b`, local via Ollama com `tools` nativas e argumentos validados por Pydantic, convertidos em `RobotAction`. A ADR-006 substitui a triagem métrica determinística da Fase 1; parada urgente continua independente do modelo.
- Visão: `qwen3.5:2b`, local; imagens reduzidas para 480×360, saída limitada a 512 tokens.
- Portas: piloto YOLO11n, PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu, Ultralytics 8.3.70, OpenCV 4.10.0.84.
- Objetos gerais: YOLO11n COCO opcional no trabalhador de percepção, com pesos declarados e hash em `nara-sim/models/yolo11n.source.json`. Não foi treinado para todos os objetos do museu. O VLM fornece contexto; uma descrição isolada não confirma um objeto.

**Isso não reproduz a arquitetura Jev/TypeSafe.** Qwen ainda gera tokens, mesmo quando a resposta é JSON curta. A via determinística evita inferência para parada urgente. Comandos métricos agora passam pelo modelo; o código valida limites e preserva unidades explicitamente fornecidas pelo usuário. `confidence=null` informa que não há probabilidade calibrada de intenção; não usamos a autoavaliação do LLM para autorizar movimento. A confiança do detector YOLO também não é probabilidade de uma travessia segura.

## Treinamento piloto de portas

`tools/train_doors.py` usa 26 capturas arquivadas da ZED; rótulos fracos vêm das bordas OpenCV e são deduplicados por sobreposição. Há divisão por captura entre treino e validação, não por cópia aumentada. Ainda pode haver correlação entre vistas do mesmo cenário; o resultado de validação interna não estima generalização.

Configuração final: 100 épocas, CPU, batch 8, resolução 512, seed 42, AdamW, taxa inicial 0,001, backbone parcialmente congelado. Base YOLO11n oficial. Pesos locais em `nara-sim/models/doors_nara.pt`, ignorados no Git. Manifesto inclui hashes das imagens, rótulos e partição. A licença e dependências de Ultralytics devem acompanhar eventual redistribuição dos pesos.

Auditoria separada: três capturas RGB-D, com quatro aberturas anotadas manualmente, incluindo portas pequenas e parcialmente fora do enquadramento. IoU mínimo 0,5 e confiança mínima 0,4. **TP=1, FP=1, FN=3: precisão 50%, recall 25%.** Um primeiro piloto com 35 épocas não detectou nenhuma dessas quatro aberturas. A auditoria é pequena e do mesmo mundo; não houve teste em câmera real. O uso desses resultados para escolher a segunda configuração também impede tratar esse conjunto como teste final intocado.

O limiar operacional do adaptador é 0,65 e a geometria RGB-D ainda pode rejeitar uma proposta; as métricas acima medem o detector de imagem a 0,4, não o pipeline completo. O piloto detectou propostas na câmera em operação, mas não deve ser apresentado como detecção robusta de todas as portas. Próximo experimento: mais vistas anotadas por pessoas, negativos, oclusões, mudanças de iluminação e teste separado por sequência e ambiente.

## Ensaios reproduzíveis

Arquivos de evidência permanecem locais em `nara-sim/evidence/` e não são enviados ao Git automaticamente.

| Ensaio | Evidência / comando | O que prova |
|---|---|---|
| Intenções com Ollama real | `tools/check_phase1.py`, `phase1-live-new.json` | 10/10 da amostra tipadas e semanticamente corretas |
| Regressão isolada | `bash tools/verify_cognitive_tests.sh` | Contratos, cancelamento, parada, fila, transições sintéticas e estado |
| Movimento + parada + exploração | `tools/check_cognitive_demo.py --allow-simulated-motion`, `cognitive-demo.json` | Execução física simulada e eventos Nav2, não apenas aceitação HTTP |
| HMI autenticada | `node tools/check_hmi_cognitive.cjs`, `cognitive-ui.json`, `cognitive-hmi.png` | Seleção, chat, duas imagens de câmera carregadas, link do grafo e ausência de erro JS |
| Portas | `door-training/evaluation.json`, `manifest.json`, `pilot/results.csv` | Resultado limitado do treinamento, com falsos positivos e omissões |
| Travessia integrada | `tools/check_room_crossing.py --allow-simulated-motion`, `room-crossing-live.json` | Ensaio adicional de porta observada; conferir `passed`, sem confundir com teste unitário |

Resultado do ensaio integrado aprovado: pedido de **0,8 m**, deslocamento odométrico entre snapshots de **0,817 m**; resposta de parada via HTTP em aproximadamente **1,5 ms**, interrompendo um comando que já havia avançado cerca de **0,35 m**. Essa latência é da resposta HTTP de um ensaio local; não mede tempo mecânico de frenagem nem representa p95. Exploração ficou ativa por 30 s de observação e deslocou a cadeira aproximadamente **5,79 m** entre início e fim. Nav2 retornou sucesso real de Action. VLM forneceu uma descrição real da câmera; uma inferência registrada levou **2,975 s**, e outra inicial levou cerca de **11,7 s**. Não há garantia de resposta inferior a 5 s.

O controlador foi posteriormente alterado de DWB para Regulated Pure Pursuit, mantendo o planejador Hybrid A* Reeds-Shepp e verificações de colisão. `controller_mode:=dwb` preserva a alternativa para comparação. O controlador novo permite reversão e desativa `use_rotate_to_heading`, combinação indicada pela documentação Jazzy; não se habilitam as duas opções juntas. O teste métrico/exploração da tabela foi realizado com DWB; a aproximação e chegada após atravessar a porta foram realizadas com RPP.

**Falha de identidade encontrada no ensaio adicional:** RPP atingiu a pose do outro lado da porta, mas dois portais persistidos dispararam duas transições para uma passagem física. O teste de aceite de travessia agora exige exatamente um evento e conserva esse ensaio como falho em semântica. A correção invalida confirmação de portas após recarregar o mapa e exige observação recente (até 12 s) para registrar travessia; identidade e histórico são preservados. Teste de regressão reproduziu o falso evento com uma porta antiga e passou após a correção. O aceite integrado de transição única não foi repetido: os movimentos foram suspensos para o usuário inspecionar a HMI. Essa restrição também implica que retorno de ré sem nova observação frontal pode não produzir transição, algo a avaliar com mais sensores/observações.

A primeira tentativa do ensaio falhou por confirmação prematura da liberação; a segunda também mostrou que consultar o resultado visual antes de concluir a inferência gera falso negativo no teste. O verificador agora espera a conclusão com prazo limitado. O primeiro ensaio de travessia da porta ficou navegando sem concluí-la no prazo, e foi cancelado pelo teste. Isso motivou monitorar também metas diretas sem progresso, além da exploração. Registrar resultados negativos é parte do protocolo.

## Como apresentar no laboratório

```bash
cd ~/Projetos/noblerobotics_hmi
bash run_cognitive_demo.sh
```

O script constrói a HMI, inicia Gazebo/Nav2, ativa a IA e usa os pesos de portas se existirem. Não envia movimento automaticamente. Abra `http://localhost:8000`, selecione NARA, abra **Assistente**, pressione **Liberar controle** e use uma área livre para `ande 0,8 metros`. Demonstre `frear`, `Quais sensores você tem?`, `descreva a cena` e `explore`. **Parar** encerra a missão e mantém a trava. Um destino por nome só é possível se o marco tiver sido observado e tiver geometria válida.

Para repetir o treinamento, dentro da imagem `nara-hmi:vision`, com o repositório montado em `/workspace`, execute `python3 /workspace/tools/train_doors.py`. A primeira execução baixa o backbone oficial. O treino usa capturas locais que precisam acompanhar um pacote de reprodutibilidade; o repositório sozinho não contém o dataset nem os pesos.

## Base do artigo

Pergunta proposta: **uma supervisão conversacional local com percepção visual acionada por eventos pode reduzir o custo de inferência, mantendo execução verificável e compreensão útil do ambiente em uma HMI robótica?**

Comparar: teleoperação; Nav2 geométrico; Nav2 + linguagem tipada; sistema completo com VLM por eventos. Para isolar o agendamento visual, repetir trajetórias equivalentes com keyframes contínuos e por eventos. Medir sucesso, distância/tempo, intervenções, colisões, latência p50/p95, chamadas VLM/minuto, CPU/RAM, precisão/recall de portas, erro de posição e transições falsas. Repetir com seeds e poses iniciais predefinidas, incluindo falha de rede, modelo indisponível e atraso de TF. NASA-TLX/SUS pertencem a uma etapa futura com participantes; não há resultados de usabilidade humana nesta entrega.

Ainda não comprovado: generalização para portas reais, rotulagem consistente de todos os cômodos, resgate de qualquer bloqueio em menos de 5 s, navegação até qualquer objeto pedido, reconhecimento de fala no navegador real e integração com drone. O protocolo de comunicação do drone não foi informado. O ProjectZero foi posteriormente solicitado pelo usuário e executado parcialmente; resultados, interrupção do estágio cognitivo e pesquisa complementar estão em `docs/research/nara-cognitive-integration-plan.md`. Não houve instalação de skills externas.

Fontes primárias consultadas: [saídas estruturadas do Ollama](https://docs.ollama.com/capabilities/structured-outputs), [treinamento Ultralytics](https://docs.ultralytics.com/modes/train) e [TypeSafe](https://typesafe.ai/). As medições deste documento vêm dos artefatos locais citados, não dessas páginas.

Documentação Nav2 usada na escolha do controlador: [Regulated Pure Pursuit para Jazzy](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/controller_plugins/configuring_regulated_pp/).
