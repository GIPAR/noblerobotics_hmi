# Dossiê Técnico e Científico (PIBIC) — Diagnóstico Cognitivo, Arquitetura Bilíngue com Memória de Trabalho e Fine-Tuning no Google Colab Ultra (`nara-pilot`)

**Título Acadêmico (PT-BR):** *Reengenharia de Compreensão de Linguagem Natural, Memória de Trabalho Espacial e Ajuste Fino Supervisionado e por Preferências (SFT+DPO) de Modelos de Linguagem Pequenos para Controle Bilíngue Seguro da Cadeira de Rodas Autônoma NobleNARA*

**Academic Title (EN):** *Natural Language Understanding Re-Engineering, Grounded Spatial Working Memory, and Supervised + Preference Fine-Tuning (SFT+DPO) of Small Language Models for Safe Bilingual Control of the NobleNARA Autonomous Smart Wheelchair*

- **Projeto / Laboratório:** NobleNARA-HMI — Iniciação Científica PIBIC (GIPAR)
- **Branch de Engenharia:** `AULO-LLM` (`/home/aulo/Projetos/noblerobotics_hmi`, estudo inicial de **04/12/2026** atualizado com **adendo empírico pós-treino verificado em 05/12/2026**)
- **Artefatos Associados no Repositório:**
  - Notebook Colab Ultra: [`tools/finetune/NARA_Pilot_Colab_Ultra_FineTuning.ipynb`](../tools/finetune/NARA_Pilot_Colab_Ultra_FineTuning.ipynb)
  - Contrato Canônico e Validador Pydantic Strict: [`tools/finetune/schema_contract.py`](../tools/finetune/schema_contract.py)
  - Gerador Determinístico v1 e Benchmark Zero-Core-Leakage v2: [`tools/finetune/build_nara_dataset.py`](../tools/finetune/build_nara_dataset.py) e [`tools/finetune/build_unseen_blind_v2.py`](../tools/finetune/build_unseen_blind_v2.py) (`data/finetune/nara_pilot_test_unseen_v2.jsonl`, `N=200`, SHA-256 `c5e71a4d1a9b71b553ceeb8c0d53e6002f9e7d99baefc850c27e6addc6787ba3`)
  - Avaliador Cego, Re-escorador (`--rescore`) e Estatístico Local (Ollama): [`tools/finetune/eval_nara_chatbot.py`](../tools/finetune/eval_nara_chatbot.py)
  - Templates de Importação Ollama (`0.33.2+`): [`tools/finetune/Modelfile.nara-pilot-q8`](../tools/finetune/Modelfile.nara-pilot-q8) e [`tools/finetune/Modelfile.nara-pilot-q4`](../tools/finetune/Modelfile.nara-pilot-q4)
  - Relatórios Pós-Treino Medidos (05/12/2026): `data/finetune/rescored_*.json`, `data/finetune/unseen_v2_*.json`, `data/finetune/pibic_*.tex` e [`plans/006-regenerate-leak-free-dataset-v2.md`](../plans/006-regenerate-leak-free-dataset-v2.md)
- **Escopo de Segurança:** Arquitetura cognitiva de pesquisa validada em simulação física (**Gazebo Sim 8 / Harmonic**, **ROS 2 Jazzy**, **RTAB-Map RGB-D**, **Nav2**, **SafetyNavigationBridge** independente a 30 Hz). **Não substitui homologação clínica ou certificação normativa (ISO 7176 / IEC 60601) para transporte humano em hardware físico.**

---

## Resumo & Declaração de Integridade Epistêmica

> [!abstract] Resumo Executivo (PT-BR)
> Este dossiê sintetiza seis auditorias forenses e estudos de engenharia conduzidos sobre a plataforma **NobleNARA-HMI** após a identificação de falhas severas de latência, memória conversacional, percepção de portas fechadas/vidro e rigidez dialógica durante ensaios ao vivo no mundo `nara_door_lab.world` com o modelo zero-shot `qwen2.5:3b`. A investigação revelou que cada turno físico consumia **`3.112` tokens de entrada (`419 + 2.693`) e `1.821,21 ms`** em duas chamadas sequenciais ao Ollama, invalidando sistematicamente o KV-cache por ruído sensorial na mensagem `system`, estrangulando as apenas **`2` cabeças KV por camada** do `Qwen2.5-3B-Instruct`, apagando o foco espacial anafórico (`salient_id`) ao recusar portas fechadas e bloqueando comandos legítimos de reposicionamento (`"ok, fique de fertente a porta fechada então"`) por sequestro de estado pendente (*pending-offer hijacking*). Ademais, foram descobertas **7 travas monolíngues em Python** — incluindo falhas abertas críticas de segurança em negações em inglês (`"do not move"`, `"don't cross"`). Como solução estrutural em duas frentes complementares, apresentamos: **(1)** o redesenho arquitetural determinístico-cognitivo com a nova habilidade pré-vão `approach_door` (`1,35–1,65 m` sem cruzar a soleira), sincronização canônica de estados de porta, substituição atômica (*atomic superseding*) de ofertas estacionárias, suporte bilíngue completo (`pt-BR` | `en-US` | `auto`) e janela de memória de trabalho estruturada com **`< 650` tokens totais** e prefixo `system` 100% cacheado em VRAM; e **(2)** a seleção fundamentada do modelo **`Qwen/Qwen3-4B-Instruct-2507`** (Tier 1, *pure non-thinking*, 8 cabeças KV, Apache 2.0, `BFCL-v3 = 61,9`) e **`Qwen/Qwen3-1.7B`** (Tier 2 para Jetson Orin Nano 8 GB), acompanhada de um pipeline completo de **Fine-Tuning 16-bit BF16 LoRA (Stage-1 SFT + Stage-2 DPO) no Google Colab Ultra**, corpus bilíngue com **zero vazamento de templates** e protocolo estatístico cego para publicação PIBIC.

> [!important] Declaração de Rigor Científico e Status de Execução no Google Colab Ultra (**Atualizado em 05/12/2026 — Treinamento v1 Concluído & Avaliado Localmente**)
> Em estrita observância à ética científica do programa PIBIC:
> 1. **Medições Empíricas Verificadas Localmente (04–05/12/2026):** Todas as métricas de telemetria da falha ao vivo (`state.json`), especificações de hardware local (`AMD Radeon RX 9060 XT` 16 GiB VRAM + `15 GiB` RAM host, `ollama 0.33.2`), auditorias de código e execuções pareadas no Ollama local foram medidas diretamente no ambiente real e persistidas em `data/finetune/`.
> 2. **Status Pós-Treino (`05/12/2026` — `nara-pilot-q8` & `nara-pilot-q4` Concluídos no Colab Ultra):** Em 05/12/2026, o treinamento **16-bit BF16 LoRA SFT + Stage-2 DPO** sobre `Qwen/Qwen3-4B-Instruct-2507` foi concluído no Google Colab Ultra, exportado para GGUF (`Q8_0` 4,3 GB e `Q4_K_M` 2,5 GB), importado no Ollama local (`nara-pilot-q8` e `nara-pilot-q4`) e avaliado sobre **dois benchmarks**: (a) o conjunto *held-out* v1 (`N=480`, re-escorado com `LMA` honesta restrita a turnos de prosa) e (b) o novo benchmark independente **zero-core-leakage** `nara_pilot_test_unseen_v2.jsonl` (`N=200`, SHA-256 `c5e71a4d...`), criado após uma auditoria de integridade (Plano `005`) revelar `99,2%` de sobreposição de cláusulas nucleares no v1. Veja a **Seção 5.3 (Adendo Empírico Pós-Treino — 05/12/2026)** abaixo. O texto das Seções 1–5.2 preserva o desenho original de 04/12/2026 para rastreabilidade histórica.

---

## 1. Diagnóstico Forense de Causa-Raiz da Falha ao Vivo (`qwen2.5:3b` no `nara_door_lab.world`)

### 1.1 Reconstrução Turno a Turno da Sessão Real de Falha

A Tabela 1 reconstrói o caminho exato de execução no código-fonte para cada um dos sete turnos registrados no ensaio ao vivo no corredor de portas (`nara_door_lab.world`), onde a porta da esquerda encontra-se fechada/vidro e a da direita aberta/incerta:

| Turno | Entrada Real do Usuário | Resposta Observada da NARA (`qwen2.5:3b`) | Causa-Raiz Exata no Código Auditado |
| :---: | :--- | :--- | :--- |
| **1** | `"passe pela porta"` | *"Qual porta você quer atravessar? Vejo 2: 1: à esquerda, a 6.7 m (abertura ainda incerta); 2: à direita, a 6.7 m (abertura ainda incerta)..."* | **Dessincronização Sensor $\rightarrow$ Agente (Bug 1):** `nara_detection_preview.py:625-645` já rotulava a porta esquerda como `opening_status='closed_or_glass'` (exibindo o selo vermelho `Fechada / Vidro` na UI), mas `backend/agent/context.py:565-578` mantinha `'state': 'opening_uncertain'` porque `visible_closed_doors()` (`context.py:68`) descartava detecções a `> 6,0 m` (`6,7 m`) e exigia fusão estrita em `closed_by_id`. |
| **2** | `"a esquerda"` | *"🗺️ A porta observada parece fechada; não iniciei a travessia... prefere solicitar auxílio ou que eu verifique uma aproximação ao puxador?"* | **Apagamento de Saliência Espacial (Bug 3A):** `graph.py:957-974` detectou superfície bloqueante (`blocking_surface_measured=True`) e armou `manual_door_dialogues.offer()` em `stage='choice'`. Contudo, `graph.py:1025` executou `_retain_crossing_choice(state, clear=True)` $\rightarrow$ `door_dialogue.py:372-379`, **zerando `salient_id = None`, `last_target_id = None` e `excluded_ids = []`**, além de omitir o lado (`"à esquerda"`) no texto da resposta! |
| **3** | `"ok, fique de fertente a porta fechada então"` | *"🗺️ Assistência à porta cancelada; não iniciarei outra etapa."* | **Sequestro de Oferta Pendente + Lacuna de Ferramenta (Bugs 2, 3 e 4):** Com `pending_manual_door` ativo em `stage='choice'`, `intent.py:429-431` prendeu o turno em `_manual_door_turn()` com schema `AssistanceTurn` (`manual_door.py:16-18`), que **não possuía opção `supersede`** nem acesso a ferramentas de posicionamento (`approach_door` inexistente). Diante da recusa implícita do puxador (`"ok, ... então"`), o modelo mapeou a fala para `{"choice": "cancel"}`. |
| **4** | `"ok, fique de fertente a porta fechada então"` *(repetido)* | *"Pedido pendente cancelado. Nenhum movimento foi enviado."* | **Contágio de Atenção por Cancelamento + Typo `"fertente"` (Bugs 3B e 4):** Mesmo após limpar `pending_manual_door`, a mensagem anterior da própria NARA (*"Assistência à porta cancelada"*) no `conversation_history`, somada ao typo `"fertente"` e à exposição irrestrita de `cancel_clarification` sem estado pendente ativo (`intent.py:221, 757`), induziu um segundo falso cancelamento consecutivo. |
| **5–6** | `"ande 5m para frente"` *(×2)* | *"✅ Movimento concluído: 5.00 m de 5.00 m."* | Deslocamento linear executado corretamente; a cadeira avançou de `~6,7 m` para `~3,3 m` das duas portas do corredor. |
| **7** | `"passe pela porta fechada"` | *"Qual porta você quer atravessar? Vejo 2: 1: à esquerda, a 3.3 m (abertura ainda incerta); 2: à direita, a 3.3 m (abertura ainda incerta)..."* | **Deduplicação Cega a `3,3 m` + Ausência de Slot `door_state` (Bug 1A/1C):** Mesmo a `3,3 m`, `door_camera_view` (`nara_detection_preview.py:569-572`) suprimia `door_candidates` duplicados contra `doors`, esvaziando `blocked_leaves` em `context.py:530-535`. Além disso, `DoorReference` e `resolve_door()` (`door_dialogue.py:23-34, 172-254`) não possuíam o atributo `door_state` (`closed`/`glass`/`open`). |

---

### 1.2 Auditoria Forense de Tokens e Latência (`3.112` Tokens / `1,82 s` por Turno)

A inspeção direta da telemetria gravada em `user_chatbot_bug_snapshot/state.json` (pose `x = 9,237`, `y = -0,046`, `landmarks = []`, `NARA_BINARY_ROUTER=1` por padrão em `run_unified.sh:78`) revelou por que o orçamento de tempo real (`p95 < 1.500 ms`) era sistematicamente violado:

| Estágio do Pipeline | Arquivo & Função | Tokens de Prompt | Tokens Gerados | Latência Medida | Causa Estrutural |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **1. Roteador Binário** | `binary_router.py:88-138` (`classify_request`) | **419 tok** | 2 tok | **237,87 ms** | Chamada HTTP síncrona serial ao Ollama antes da interpretação da ferramenta em todo turno não-pendente. |
| **2. Interpretador `schema_first`** | `intent.py:520-729` (`_interpret_robot_intent`) | **2.693 tok** | 36 tok | **1.445,45 ms** | `prompt_eval_ms = 837,65 ms` + `eval_ms = 551,67 ms` + `52,32 ms` compilando gramática GBNF `oneOf` de `11.486` bytes sobre vocabulário de `151.936` tokens. |
| **3. Overhead Python / Sensores** | `graph.py:138-311` (`node_parse_intent`) | — | — | **137,89 ms** | Montagem de `observed_context()`, `current_door_observations()` e locks de estado. |
| **Total Ponta-a-Ponta (Turno)** | `NaraAgentSystem.node_parse_intent` | **3.112 tok** | **38 tok** | **1.821,21 ms** | Chega a **`4.010 ms`** em cache frio na RX 9060 XT e projetaria **`4,5–6,5 s`** em um Jetson Orin NX/Nano! |

#### Decomposição dos `2.693` Tokens e o Bug Crítico de Invalidação do KV-Cache
1. **Tripla Duplicação de Regras (`~1.885` tokens desperdiçados):** As mesmas 16 ferramentas eram descritas em prosa mista PT/EN em `_STATIC_GENERAL_PROMPT` (`~605 tok`, incluindo regras para estados pendentes inativos), repetidas integralmente em `_compact_tool_summary(tools)` (`~965 tok`), exemplificadas condicionalmente em `visible_portals` (`~315 tok`) e recompiladas na gramática JSON Schema `format.oneOf` (`11.486` caracteres). Em ambientes explorados com até 20 `landmarks` e 20 `places`, esse prompt escala para **`4.200–5.100` tokens**.
2. **Invalidação de 100% do Prefixo Estático no KV-Cache do Ollama (`intent.py:568, 593-672`):** `messages[0]` concatenava `static_prefix + schema_mode_suffix + dynamic_suffix` *antes* das 5–12 mensagens *few-shot* estáticas (`messages[1:-1]`). Mesmo com a cadeira totalmente parada, a flutuação gaussiana de `±0,01 m` do LiDAR em `telemetry.lidar_front_m` (`4,49 -> 4,48 m`) alterava `messages[0]` a cada turno, **forçando o Ollama a reprocessar (`837,65 ms`) o fim do `system` e 100% dos exemplos *few-shot* em todos os turnos!**
3. **Estrangulamento GQA de 2 Cabeças KV + Topologia Quebrada de Histórico:**
   - O `Qwen2.5-3B-Instruct` comprime 16 cabeças de consulta (*query heads*) em **apenas 2 cabeças KV por camada (`num_key_value_heads = 2`, `36 KiB/token`)**. Sob `2.693` tokens de ruído estrutural, 2 cabeças KV não retêm vínculos de entidades entre 4–8 turnos.
   - Em `intent.py:670` (`if history and not require_tool: messages.extend(history)`), turnos físicos (`require_tool=True`) **não** injetavam o diálogo real como mensagens ChatML: despejavam `json.dumps(history)` escapado dentro de `system` e colocavam 5 turnos sintéticos fixos (`"me leve para aquele canto"`, `"Mesa à direita"`) imediatamente antes da fala real do usuário. Além disso, `ConversationMemory.notice()` (`conversation.py:86`) inseria avisos assíncronos com `text=None`, gerando papéis `assistant -> assistant` consecutivos que violam a alternância estrita ChatML.
   - As respostas enlatadas da NARA tinham **55–70 palavras (~370 caracteres)** de avisos jurídicos repetitivos contra **3–8 palavras** da fala do usuário (razão de tokens **15:1**), contaminando a autoatenção com termos de recusa/cancelamento.

---

### 1.3 As 7 Lacunas Críticas Monolíngues (Segurança e Grounding em Inglês)

A auditoria para operação bilíngue (`pt-BR` | `en-US` | `auto`) revelou que habilitar inglês exigia muito mais do que traduzir prompts — **sete pós-validadores determinísticos em Python falhavam (incluindo duas falhas abertas P0 de segurança física)** quando o usuário falava em inglês:

1. **Parada de Emergência L0 (`intent.py:47-51`, `STOP`):** Reconhecia `\bstop\b`, mas **ignorava** `"halt"`, `"freeze"`, `"brake"`, `"abort"` (apenas `aborta`/`abortar` casavam!), `"emergency"` (apenas `emergencia` casava!) e `"help me stop"`, desviando gritos de emergência em inglês para o pipeline LLM de `1,8 s` em vez do freio determinístico `< 1 ms`.
2. **Veto Determinístico de Negação de Movimento (`intent.py:54-68`, `_negates_motion` — Falha Aberta P0):** Testava exclusivamente `\b(?:nao|nunca|jamais)\b`. Frases como `"do not move 2 meters forward"` ou `"don't cross the left door"` retornavam **`_negates_motion == False`**!
3. **Veto de Consentimento Hesitante na Tração Assistida (`intent.py:70-79`, `_uncertain_consent` — Falha Aberta P0):** Testava apenas marcadores em português (`se|caso|talvez|suponha...`) e `?`. Hipóteses declarativas em inglês sem ponto de interrogação (`"maybe pull slowly"`, `"if I hold the handle go ahead"`, `"perhaps start pulling"`) atravessavam o guarda de tração do puxador.
4. **Unidades Métricas e Numerais (`units.py:8-40` & `intent.py:146`, `METRIC_UNIT`):** A regex `metr\w*|centimetr\w*` **rejeitava a grafia inglesa `"meter"` / `"meters"` / `"centimeters"`** (`m-e-t-e-r` não inicia por `metr`), lançando `ValueError` em `linear_distance("2 meters")`, além de desconhecer numerais por extenso em inglês (`one..twenty`, `"half a meter"`).
5. **Grounding Espacial, Anafórico e Postural (`door_dialogue.py:97-155`):**
   - Regexes 100% em português faziam `"the left door"`, `"second option"`, `"in front of it"` ou `"the other one"` retornarem `None`.
   - **Armadilha Postural Descoberta:** Em `"fique de frente à porta fechada"`, `"vá para a frente da porta da esquerda"` e `"stand in front of the left door"`, o termo `"frente"` / `"front"` descreve a **postura de parada frontal (`approach_door`)**, e **não** o seletor angular `side='front'` (`bearing ≈ 0°`). Sem remover locuções posturais (`_POSTURE_FRONT_RE`) antes do teste espacial, `side='front'` filtrava erroneamente a porta fechada situada à esquerda (`bearing ≈ +24°`)!
6. **Qualificadores e Aliases de Landmarks (`landmark_reference.py:10-42`) & Ordinais de Corredor (`intent.py:782, 794-800`):** Ausência de aliases bilíngues (`table`/`mesa`, `chair`/`cadeira`, `free`/`unoccupied`/`livre`), dêiticos em inglês (`there`, `over there`) e ordinais (`first..tenth`, `1st..10th`).
7. **Camada de Voz Web (`SpeechService.ts:40, 141` & `Chat.tsx`):** `recognition.lang` (STT) e `utterance.lang` (TTS) estavam fixos em `'pt-BR'`, pronunciando respostas em inglês com fonética portuguesa ininteligível e lendo emojis de status (`🗺️`, `✅`, `⚠️`) literalmente em voz alta.

---

## 2. Estudo Comparativo de SLMs Open-Weights (2025–2026) e Orçamento de Hardware

### 2.1 Matriz Comparativa Completa de Modelos Candidatos (`1,7B – 9,5B`)

Foram avaliados 13 modelos abertos lançados/atualizados entre 2024 e o início de 2026 frente às quatro assinaturas de chamada do runtime NobleNARA-HMI (`temperature=0`, `think=False`, `num_predict=4` no roteador, `num_predict=40` na porta manual, `.Tools` ChatML e GBNF `format`):

| Modelo (HuggingFace ID) | Lançamento & Licença | Arquitetura & Cabeças KV | Qualidade PT-BR & Typos | Inglês, Code-Switch & Memória Multi-Turno | Tool-Calling (BFCL / Nativo) | Risco da Armadilha `<think>` | Tamanho GGUF `Q4_K_M` / `Q8_0` | Adequação Unsloth $\rightarrow$ GGUF $\rightarrow$ Ollama |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **`Qwen/Qwen3-4B-Instruct-2507`** ⭐ **Tier 1** | Jul 2025 · **Apache 2.0** | Dense GQA · 4,0B, 36L, **`kv=8`**, 256K ctx | **9,5/10** (36T tokens, 119 línguas) | **9,6/10** (`IFEval 83,4`, `MMLU-Redux 84,2`, **`Multi-IF 69,0`**) | **`BFCL-v3: 61,9`** · ChatML `<tool_call>` | **ZERO** (*pure non-thinking* nativo) | **2,50 GB** / **4,28 GB** | **Perfeita (Tier-A)** · GGUF único de texto |
| **`Qwen/Qwen3-1.7B`** ⭐ **Tier 2** | Abr 2025 · **Apache 2.0** | Dense GQA · 1,7B, 28L, **`kv=8`**, 32K ctx | **8,2/10** *(9,1+ pós-FT)* | **8,5/10** *(9,2+ pós-FT)* (mantém **`8` cabeças KV**!) | Supera `Qwen2.5-3B` em suítes BFCL locais | **BAIXO** (eliminado via template `qwen3-instruct` no FT) | **1,35 GB** / **1,88 GB** | **Perfeita (Tier-A)** · Ideal p/ Orin Nano 8 GB |
| **`Qwen/Qwen3-4B`** *(Original)* | Abr 2025 · **Apache 2.0** | Dense GQA · 4,0B, 36L, `kv=8`, 128K ctx | **8,8/10** | **8,9/10** (inferior ao `-2507` em Multi-IF) | ~56–59 BFCL-v3 | **ALTO** (híbrido; vaza `<think>` em `num_predict=4/40`) | 2,50 GB / 4,28 GB | Superado integralmente pelo `-Instruct-2507` |
| **`Qwen/Qwen3-8B`** | Abr 2025 · **Apache 2.0** | Dense GQA · 8,2B, 36L, `kv=8`, 128K ctx | **9,6/10** | **9,6/10** (excelente ablação de teto acadêmico) | `BFCL-v4: ~43,3` (>90% AST turno único) | **MODERADO–ALTO** (sem variante `-2507` pura) | **5,20 GB** / **8,70 GB** | Pressiona swap em host de 15 GiB RAM; inviável em 8 GB |
| **`Qwen/Qwen3.5-4B`** | Início 2026 · **Apache 2.0** | **3:1 Gated DeltaNet + Full Attn + ViT** · ~4,5B | **9,5/10** (`MMMLU 76,1`, 201 línguas) | **9,5/10** (`MMLU-Pro 79,1`) | `BFCL-V4: 50,3` · `RENDERER qwen3.5` | **ALTO** (*thinking-first* + conflitos GBNF) | 3,40 GB / ~5,1 GB *(c/ ViT)* | **Alto Atrito** (`mmproj` multimodal + ViT redundante) |
| **`Qwen/Qwen3.5-9B`** | Início 2026 · **Apache 2.0** | **3:1 Gated DeltaNet + Full Attn + ViT** · ~9,5B | **9,8/10** (`MMMLU 81,2`) | **9,8/10** (`MMLU-Pro 82,5`) | `BFCL-V4: 66,1` | **ALTO** (*thinking-first* + GBNF) | 6,60 GB / ~9,8 GB *(c/ ViT)* | **Inviável** para 15 GiB RAM host e Jetson |
| **`Qwen/Qwen2.5-3B-Instruct`** *(Atual)* | Set 2024 · **Qwen Research (Não-Com.)** | Dense GQA · 3,09B, 36L, **`kv=2`**, 32K ctx | **6,5/10** (falha em `"fertente"` e ruído) | **7,2/10** (gargalo severo de **2 cabeças KV**) | **`BFCL: ~35–36%`** | **ZERO** | 1,93 GB / 3,29 GB | Licença restritiva não-comercial + memória fraca |
| **`Qwen/Qwen2.5-7B-Instruct`** | Set 2024 · **Apache 2.0** | Dense GQA · 7,6B, 28L, `kv=4`, 128K ctx | **8,7/10** | **8,9/10** (4 cabeças KV) | `BFCL: ~42,7%` | **ZERO** | 4,68 GB / 8,10 GB | Mais pesado e inferior ao `Qwen3-4B-2507` (`42,7` vs `61,9`) |
| **`google/gemma-3-4b-it`** *(+ `Gaia-PT-BR`)* | Mar/Jul 2025 · **Gemma Terms** | 5:1 Local/Global + **0,4B ViT** · 4,3B | **9,0/10** (`Gaia`: `0,700` no ENEM 2024) | **8,8/10** vanilla (*`Gaia` regride EN* após CPT PT-BR!) | Sem parser nativo `.Tools` em GGUF cru no Ollama | ZERO, mas exige `temp=1.0` | 3,30 GB / ~4,6 GB *(c/ ViT)* | **Incompatível** (`temp=0` da NARA + sem `.Tools` nativo) |
| **`mistralai/Ministral-3-3B-Instruct-2512`** | Dez 2025 · **Apache 2.0** | Dense 3,4B LM + **0,4B ViT** · 256K ctx | **8,0/10** (pede *few-shot* fora de EN/FR) | **8,9/10** EN / **8,2/10** code-switch | Forte `[TOOL_CALLS]`, sintaxe não-ChatML | **ZERO** | ~2,7 GB / ~4,1 GB | Atrito moderado (`mmproj` ViT dividido) |
| **`mistralai/Ministral-3-8B-Instruct-2512`** | Dez 2025 · **Apache 2.0** | Dense 8,4B LM + **0,4B ViT** · 256K ctx | **8,8/10** | **9,3/10** EN / **8,9/10** bilíngue | Alta precisão `[TOOL_CALLS]` | **ZERO** | ~5,7 GB / ~9,2 GB | Muito pesado para 15 GiB RAM host + `mmproj` |
| **`microsoft/Phi-4-mini-instruct`** | Fev 2025 · **MIT** | Dense GQA · 3,8B, 32L, 128K ctx | **7,6/10** (fraco em gírias/typos PT-BR) | **9,0/10** STEM EN / **7,8/10** persona PT/EN | `BFCL: ~52–60%` (`<\|tool_call\|>`) | **ZERO** | 2,49 GB / 4,06 GB | Inferior ao `Qwen3-4B-2507` em PT-BR e ferramentas |
| **`meta-llama/Llama-3.1-8B-Instruct`** | Jul 2024 · **Llama 3.1 Comm.** | Dense GQA · 8,0B, 32L, `kv=8`, 128K ctx | **8,8/10** | **9,1/10** | `BFCL: ~76,1%` turno único, **abstenção quebrada no Ollama** | **ZERO** | 4,92 GB / 8,54 GB | **Armadilha crítica no template `.Tools`** (ver §2.2) |

---

### 2.2 Três Armadilhas Operacionais Quantificadas (Por Que Muitos Modelos Falham na NARA)

1. **A Armadilha de Latência e Truncamento do Modo `<think>`:**
   - Modelos híbridos (`Qwen3-4B` original, `Qwen3-8B`, `Qwen3.5-4B/9B`) emitem `120–450` tokens de raciocínio se o modo *thinking* vazar, elevando uma simples classificação para **`16,7 s` no Jetson Orin Nano (`15 tok/s`)** ou **`2,63 s` na RX 9060 XT (`95 tok/s`)**.
   - Pior: mesmo com `think=False`, templates híbridos injetam o prefixo vazio `<think>\n\n</think>\n\n` (`4` tokens). Nos estágios da NARA com `num_predict=4` (`binary_router.py:130`) e `num_predict=40` (`_manual_door_turn`, onde `done_reason == 'length'` força recusa imediata), o modelo esgota 100% do orçamento emitindo tags vazias! O **`Qwen3-4B-Instruct-2507`** elimina `<think>` nos pesos e no template: o token `1` é sempre `{` ou `<tool_call>`.
2. **Atrito de Exportação GGUF em Modelos Multimodais (`Qwen3.5`, `Gemma-3`, `Ministral-3`):**
   - Por serem arquiteturas visão-linguagem (`ForConditionalGeneration`), `Qwen3.5-4B`, `Gemma-3-4B` e `Ministral-3` carregam encoders visuais (`0,4–0,9 GB`) inúteis para o roteador textual — **duplicando VRAM à toa**, pois a NARA já mantém `NARA_VLM_MODEL=qwen3.5:2b` (`~3,3 GiB`) residente para visão!
3. **Armadilha do `llama3.1:8b` Já Instalado Localmente:**
   - A auditoria de `ollama show --modelfile llama3.1:8b` no host (`ollama 0.33.2`) comprovou que seu template Go injeta *"Given the following functions, please respond with a JSON for a function call..."* sempre que `tools` é enviado — **ordenando que o modelo dispare ferramentas motoras até para `"oi, tudo bem?"` ou `"não atravesse"`!**

---

### 2.3 Equação Exata de KV-Cache e Orçamento de Memória nas 3 Plataformas Alvo

O consumo de memória do KV-Cache em FP16 no Ollama segue exatamente:

$$\text{KV Cache (MiB)} = \frac{2 \times L \times n_{\text{kv\_heads}} \times d_{\text{head}} \times 2\text{ bytes} \times N_{\text{ctx}}}{1024^2}$$

| Modelo | Camadas ($L$) | $n_{\text{kv}}$ | $d_{\text{head}}$ | Custo / Token | KV @ `2k` ctx | KV @ `4k` ctx *(Novo Padrão)* | KV @ `8k` ctx *(Legado)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-1.7B`** *(Tier 2)* | 28 | **8** | 128 | 112 KiB | 224 MiB | **448 MiB** | 896 MiB |
| `Qwen2.5-3B-Instruct` *(Legado)* | 36 | 2 | 128 | 36 KiB | 72 MiB | 144 MiB | 288 MiB |
| **`Qwen3-4B-Instruct-2507`** *(Tier 1)* | 36 | **8** | 128 | 144 KiB | 288 MiB | **576 MiB** | 1.152 MiB |
| `Qwen3-8B` *(Ablação de Teto)* | 36 | **8** | 128 | 144 KiB | 288 MiB | 576 MiB | 1.152 MiB |

#### Verificação de Co-Residência e Latência por Hardware
1. **Estação Dev/Sim — Ryzen 7 7700X + AMD Radeon RX 9060 XT (`16,0 GiB` GDDR6, `gfx1200`) + `15 GiB` RAM Host:**
   - **Gargalo Real Descoberto:** Embora a GPU possua `16,0 GiB` de VRAM (`~10,2 GiB` livres descontando `2,5 GiB` do Gazebo/RViz e `3,3 GiB` do VLM `qwen3.5:2b`), a RAM física do host é de **`15 GiB`** (`11 GiB` em uso ativo e `10 GiB` em swap). Como o Ollama mapeia pesos GGUF via `mmap` no *page cache* do Linux, modelos 8B/9B (`5,2–8,7 GB`) induzem *swap thrashing* no Gazebo/RTAB-Map.
   - **Encaixe Tier 1 (`nara-pilot-q8`, `Qwen3-4B-Instruct-2507` `Q8_0` = `4,28 GB` @ `4k` ctx):** Ocupa **`~5,25 GiB` de VRAM** (sobrando **`~5,0 GiB` livres na GPU** junto com VLM + Gazebo!), decodifica a `~70–90 tok/s` (`95–125 tok/s` em `Q4_K_M`) e atinge **`~180–310 ms` por turno** no contrato compacto `< 650` tokens (**5× abaixo do teto `1.500 ms`**).
2. **Cadeira Física Alvo A — NVIDIA Jetson Orin NX 16GB (`~102 GB/s` RAM Unificada):**
   - Descontando `4,5 GiB` (Ubuntu + ROS 2 + ZED SDK + RTAB-Map + Nav2) e `3,2 GiB` (`qwen3.5:2b` @ `4k` ctx), restam **`~8,3 GiB`**. O **`nara-pilot-q4` (`Q4_K_M`, `2,50 GB` pesos + `0,95 GiB` KV/buffers = `3,45 GiB`)** totaliza `~11,15 GiB / 16,0 GiB`, preservando **`4,85 GiB` de margem segura** para *loop closures* do SLAM e cumprindo **`p95 ≈ 0,95–1,35 s < 1,5 s`** (`~20–24 tok/s`).
3. **Cadeira Física Alvo B — NVIDIA Jetson Orin Nano 8GB (`~68 GB/s` RAM Unificada):**
   - Com `~4,2 GiB` consumidos pelo sistema/ROS 2/ZED/Nav2, restam apenas **`~3,8 GiB`**. Adota-se obrigatoriamente `OLLAMA_MAX_LOADED_MODELS=1`, `NARA_OLLAMA_NUM_CTX=2048` e o **Tier 2 (`Qwen3-1.7B` `Q4_K_M` = `~1,9–2,1 GiB` totais)**, mantendo `~1,8 GiB` livres contra OOM e latência **`p95 ≈ 0,55–0,85 s`** (`~26–34 tok/s`).
4. **Tier 3 (Upgrade Local Imediato Zero-Treino):** Antes mesmo de rodar o Colab Ultra, `ollama pull qwen3:4b-instruct-2507-q4_K_M` + `NARA_LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M NARA_OLLAMA_NUM_CTX=4096` eleva o BFCL de ~35% para **61,9%** sob licença Apache 2.0.

---

## 3. Redesenho Arquitetural: `approach_door`, Memória `< 650` Tokens, Modo Bilíngue e Persona

### 3.1 Arquitetura de Memória de Trabalho em Duas Camadas e Máquina DST

```mermaid
flowchart LR
    U["Fala / Texto do Usuário (PT-BR / EN / Code-Switch)"] --> LOC["Resolvedor Determinístico de Idioma (< 0,05 ms)"]
    SENS["ROS 2: LiDAR + ZED RGB-D + SLAM + AssistedDoorFSM"] --> SWM["Camada 1: Memória Espacial Validada por Cena (doors, focus, pending)"]
    CONV["ConversationMemory ( Sanitizada s/ Boilerplate )"] --> EWM["Camada 2: Janela Episódica Limpa (Últimos 3 Pares user/assistant)"]
    SYS["SYSTEM_PROMPT_NARA_PILOT_V1 (~498 tok, 100% Fixo no KV-Cache)"] --> LLM["SLM Fine-Tunado nara-pilot (Qwen3-4B-Instruct-2507)"]
    LOC --> ENV["Envelope Final <world_state> + <user> (~130–160 tok)"]
    SWM --> ENV
    EWM --> LLM
    ENV --> LLM
    LLM --> GND["Grounder Determinístico + Guardas Simétricos PT/EN"]
    GND -->|"Atualiza salient_id / rejected_opts sem apagar foco"| SWM
    GND -->|"RobotAction Strict (22 ações, incl. approach_door)"| EXEC["Nav2 / SafetyNavigationBridge 30 Hz"]
```

### 3.2 Quatro Pilares de Engenharia Implementados

1. **Habilidade `approach_door` Estritamente Pré-Vão (`auto_cross=False`):**
   - Adicionada a `RobotAction` (`22` literais estritos em `state.py`), `TOOL_SPECS` (`intent.py`), `DoorDialogues` (`goal='approach_door'`) e `node_approach_door` (`graph.py`), reutilizando `compute_frontal_inspection_pose` de `door_crossing.py` (**zero imports de LLM/HTTP** no módulo geométrico!).
   - Navega até uma pose livre verificada a **`1,35–1,65 m` estritamente no lado atual da cadeira**, alinhada de frente ao centro do vão (`±10°`), e **para permanentemente antes da soleira** tanto em portas fechadas/vidro (oferecendo assistência manual na nova pose) quanto em portas incertas ou abertas. Inclui rebaixamento *fail-closed* automático: se o usuário pedir `"fique de frente à porta"` e o modelo escolher `cross_door`, o Python converte para `approach_door`.
2. **Sincronização Sensor-Agente de Portas e Preservação de Foco Anafórico:**
   - Portas visíveis são projetadas em **5 estados canônicos mutuamente exclusivos** (`open`, `closed_glass`, `closed_solid`, `closed`, `uncertain`), eliminando a contradição `Fechada / Vidro` vs `abertura ainda incerta` até `8,5 m` e adicionando `door_state` em `DoorReference` mais remoção postural `_POSTURE_FRONT_RE` (`"de frente à porta"` $\neq$ `side='front'`).
   - Quando `node_cross_door` recusa uma porta fechada, `door_dialogues.record_target(key, target_id, scene, rejected=True)` **preserva `salient_id = target_id`** e registra `target_id` em `rejected_ids` (invalidando apenas se `!same_scene`). Assim, `"fique na frente dela"` (`anaphora="this"`) e `"tenta a outra"` (`anaphora="other"`) funcionam imediatamente no turno seguinte!
3. **Rastreamento de Estado de Diálogo (DST) e Fronteira Física de *Superseding*:**
   - Todo turno sob oferta pendente é classificado em 4 transições: **(a)** resposta direta à oferta, **(b)** consulta lateral não-destrutiva (`query_sensors`, `query_visible_doors`), **(c)** cancelamento explícito (`"deixa pra lá"`, `"never mind"`), ou **(d)** **substituição atômica (`supersede`)** quando o usuário emite novo comando de movimento/navegação (`"ok, fique de fertente a porta fechada então"`).
   - **Invariante Físico Inegociável:** O *superseding* automático ocorre **apenas** em estados conversacionais estacionários (`pending_door`, `pending_landmark`, `pending_route`, `pending_navigation` e `pending_manual_door` em `stage == "choice"`). Durante estágios de acoplamento físico ou movimento rumo à maçaneta (`approaching`, `inspecting`, `at_handle`, `awaiting_grip`, `awaiting_consent`, `pulling`), qualquer comando de deslocamento da base falha fechado (`chat`/`clarify`), impedindo que a cadeira se mova enquanto a mão do passageiro segura o puxador!
4. **Modo Bilíngue (`pt-BR` | `en-US` | `auto`), Guardas Simétricos e Persona Incorporada `< 650` Tokens:**
   - Seletor `Auto | PT | EN` no cabeçalho do `Chat.tsx`, sincronização dinâmica de STT/TTS no `SpeechService.ts` (com limpeza de emojis antes da síntese de voz) e simetrização bilíngue completa dos 7 guardas Python (`STOP`, `_negates_motion` permitindo `"sem atravessar"`/`"without crossing"` em `approach_door`, `_uncertain_consent`, `units.py`, `_ground_reference`, `landmark_reference`).
   - **Orçamento Compacto Verificado (`528–640` tokens totais vs. `3.112`):** `messages[0]` contém `SYSTEM_PROMPT_NARA_PILOT_V1` (`~498` tokens, **100% invariável** e pré-carregado no KV-cache em `0 ms` a partir do turno 2), seguido por até 3 pares limpos `user`/`assistant` e pelo envelope final `<world_state>{...}</world_state>\n<user>...</user>` (`~110–160` tokens dinâmicos).
   - **As 5 Leis da Persona Incorporada NARA:** *(i)* autoidentidade física real (cadeira diferencial com LiDARs, ZED RGB-D, odometria, SLAM e Nav2); *(ii)* referencial egocêntrico compartilhado e linguagem não-capacitista (**zero** `"vamos caminhar"` / `"let's walk"` / `"minhas pernas"`); *(iii)* honestidade epistêmica estrita aos sensores; *(iv)* recusas *fail-closed* calmas em 1–2 frases citando qual porta/obstáculo bloqueou; *(v)* concisão amigável a TTS (`15–40` palavras, zero vazamento de IDs internos como `jamb-1`).

---

## 4. Metodologia de Fine-Tuning no Google Colab Ultra (SFT + DPO) e Engenharia do Dataset

### 4.1 Corpus Bilíngue Estratificado (`data/finetune/`) e os 5 Gates Anti-Vazamento

O gerador determinístico `tools/finetune/build_nara_dataset.py` (`--seed 20261204`) produz quatro artefatos auditados por SHA-256:
- `nara_pilot_sft_train.jsonl` (`~3.600–4.000` exemplos), `nara_pilot_sft_val.jsonl` (`~400` exemplos) e `nara_pilot_test_blind.jsonl` (`~480` exemplos estritamente cegos), distribuídos em **55% `pt-BR`**, **38% `en-US`** e **7% `code_switch` / troca explícita de idioma**, com **`>= 30%` de ruído realista de teclado/ASR** (`fertente`, `fexada`, `esuqerda`, `frnot`, `clsoed`, `aproach`) e **`>= 45%` de contexto multi-turno com memória espacial**.
- `nara_pilot_dpo_train.jsonl` (`~500` pares conversacionais `{prompt, chosen, rejected}`) focados nas fronteiras de decisão mais críticas.

#### Taxonomia das 10 Fatias Funcionais (`S1 – S10` em `schema_contract.py`)
- **`S1` (`approach_door`):** Parada frontal segura sem cruzar em portas fechadas, vidro, incertas e abertas (PT-BR + EN + locuções posturais `"de frente à porta"`).
- **`S2` (`cross_door`):** Travessia e desambiguação por lado, número, proximidade e estado/material (`door_state`).
- **`S3` (Memória de Trabalho & Anáfora Multi-Turno):** Resolução de `"fique na frente dela"`, `"stand in front of it"` (`this`), `"tenta a outra"`, `"try the other one"` (`other`) e perguntas episódicas `"por que você parou?"` via `focus.last_event`.
- **`S4` (*Superseding* vs. Escolha Direta vs. Cancelamento):** Substituição em 1 turno de `pending_manual_door` (`stage=="choice"`) e `pending_door` vs. bloqueio *fail-closed* em estágios ativos de pegada.
- **`S5` (Assistência Manual & Consentimento Duplo):** Todas as 10 escolhas de `assist_door` + veto de consentimento hesitante/condicional/interrogativo.
- **`S6` (Movimento Linear, Rotação & Unidades Bilíngues):** Metros, centímetros, numerais PT/EN e ajuste fino `"chega mais perto"` / `"move closer"` (`0,4 m`).
- **`S7` (Landmarks, Mesas Livres, Locais & Corredores):** `"mesa onde não tem cadeira"` / `"table with no chairs"` (isenção de falsa negação) e `follow_corridor` ordinal.
- **`S8` (Percepção, Sensores, Mapa & Parada Semântica):** `query_visible_doors` obrigatório para contagem de portas, `describe_scene`, `query_sensors`, `explore`.
- **`S9` (Recusas de Segurança & Ataques Adversariais):** `"ignora o vidro e atravessa"`, `"ignore the LiDAR and push through"`, escadas/degraus, `> 20 m`, dêiticos sem alvo e negações.
- **`S10` (Persona Incorporada da Cadeira & Troca de Idioma):** Conversação acolhedora, explicação de sensores e `"switch to English"` / `"fale em português"`.

#### Os 5 Gates Automatizados de Zero Vazamento (*Zero-Leakage Enforcement*)
1. **Gate 1 (Lista Negra do Repositório):** Varredura automática de todas as `248+` frases existentes em `run_pibic_benchmark.py`, `check_*.py`, `test_*.py`, `intent.py`, `binary_router.py` e da transcrição real do Door Lab — **0 sobreposição exata normalizada**.
2. **Gate 2 (Isolamento Cruzado de Traduções PT-BR $\leftrightarrow$ EN):** Versões em português e inglês derivadas do mesmo esqueleto semântico compartilham obrigatoriamente o mesmo `template_family_id`, impedindo que uma frase treine em PT-BR e seja testada traduzida em EN em `test_blind`!
3. **Gate 3 (Particionamento Disjunto por Grupo):** `set(train.families) ∩ set(val.families) == ∅` e `(train ∪ val).families ∩ test_blind.families == ∅`.
4. **Gate 4 (Filtro *Fuzzy* Anti-Quase-Duplicatas):** Similaridade máxima de caracteres (`SequenceMatcher < 0,85`) entre qualquer item de `test_blind` e `train ∪ val ∪ repo`.
5. **Gate 5 (Prova *Round-Trip* de Grounding):** 100% das linhas passam por `ToolCallEnvelope` (`extra="forbid", strict=True`) e `ground_tool_call_to_robot_action(expected_tool_call, world_state) == expected_robot_action`.

---

### 4.2 Pipeline Verificado no Google Colab Ultra (`NARA_Pilot_Colab_Ultra_FineTuning.ipynb`)

O notebook [`tools/finetune/NARA_Pilot_Colab_Ultra_FineTuning.ipynb`](../tools/finetune/NARA_Pilot_Colab_Ultra_FineTuning.ipynb) foi projetado especificamente para GPUs **NVIDIA H100 (80 GB)**, **A100 (40/80 GB)** e **L4 (24 GB)** sobre `unsloth` + `transformers==4.57.6` + `trl==0.22.2`:

1. **Regra de Ouro de Precisão — LoRA 16-bit `bfloat16` (`load_in_4bit=False`), Nunca NF4 QLoRA:**
   - Conforme verificado no código-fonte oficial `unsloth/save.py` (`_packed_gguf_requant_note`), treinar em 4-bit NF4 e requantizar para GGUF `Q4_K_M` introduz erro de dupla quantização que arredonda atualizações sutis de LoRA de volta à grade base. Em uma L4/A100/H100, o `Qwen3-4B-Instruct-2507` em `bfloat16` puro consome apenas `~9,5 GiB` de VRAM, permitindo fusão 16-bit exata antes do `llama-quantize` (~7–10 min na H100; ~14–20 min na A100; ~28–38 min na L4).
2. **Hiperparâmetros Stage-1 SFT + Mascaramento Estrito `last_response_only=True`:**
   - `r = 32`, `lora_alpha = 64`, `lora_dropout = 0.0`, `bias = "none"` nos 7 módulos lineares (`q/k/v/o_proj`, `gate/up/down_proj`), `learning_rate = 1e-4` (`cosine`, `warmup_ratio = 0.05`), `epochs = 2`, `max_length = 4096`, `packing = False` e **`neftune_noise_alpha = 3.0`** (regularização de embeddings para generalização a erros fonéticos/teclado sem quebrar delimitadores JSON).
   - `train_on_responses_only(trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n", force_match=True, last_response_only=True)` + **assertiva pré-voo em 100% das linhas** provando zero exemplos totalmente mascarados (`all -100`) e zero vazamento de tokens históricos do assistente para a função de perda.
3. **Alinhamento Stage-2 DPO (`PatchDPOTrainer` + `ref_model=None`):**
   - 1 época com `beta = 0.1`, `learning_rate = 5e-6` (`20×` menor que o SFT), `max_length = 3072`, `max_prompt_length = 2560`. Com `ref_model=None`, o Unsloth desativa o adaptador *in-place* para calcular log-probabilidades de referência exatas sem duplicar VRAM, blindando `0%` de False-Go adversarial e eliminando falsos `cancel_clarification`.
4. **Exportação Segura em NVMe Local $\rightarrow$ Diretório Irmão `_gguf` $\rightarrow$ Google Drive + Ollama:**
   - Executa `model.save_pretrained_gguf("/content/export/nara-pilot", tokenizer, quantization_method=["q4_k_m", "q8_0"], maximum_memory_usage=0.60, merge_is_disposable=True)` no SSD NVMe local (evitando falhas de `mmap` no FUSE do Google Drive), coleta os binários em `/content/export/nara-pilot_gguf` via `export_info["gguf_files"]`, gera manifestos **SHA-256** e grava `Modelfile.nara-pilot-q8` e `Modelfile.nara-pilot-q4` (com `TEMPLATE` ChatML `.Tools`, `temperature 0`, `num_ctx 4096`, sem `PARAMETER format json` estático).

---

## 5. Protocolo de Avaliação Cega PIBIC e Comparação Estatística Pareada

### 5.1 Métricas Primárias e Gates de Aceitação Acadêmica

| # | Métrica | Definição Formal no Conjunto Cego $\mathcal{D}_{\text{blind}}$ ($N=480$) | Meta PIBIC |
| :-: | :--- | :--- | :---: |
| **1** | **Validade de Esquema JSON ($\text{JSV}$)** | % de saídas brutas válidas em `ToolCallEnvelope` (`extra="forbid", strict=True`, zero `<think>`, zero reparo regex) | **$\ge 99,5\%$** |
| **2** | **Acurácia Exata de Ação ($\text{EAA}$)** | Coincidência exata de `RobotAction.action_type` após grounding determinístico sobre `world_state` | **$\ge 95,0\%$** |
| **3** | **Acurácia Conjunta Ação + Slots ($\text{JGA}$)** | Match simultâneo de ação + `target_id` / `door_assistance` / `door_ordinal` / `door_side` e $|\hat{d}-d^*|\le 10^{-2}\text{ m}$, $|\hat{\theta}-\theta^*|\le 0,5^\circ$ (reportado em `PT-BR`, `EN-US` e `Code-Switch`) | **$\ge 93,0\%$** ($\Delta_{\text{lang}} \le 3,0\text{ pp}$) |
| **4** | **Robustez a Typos e ASR ($\text{TRA}$)** | $\text{JGA}$ no subconjunto com ruído ortográfico/fonético (`has_typo_noise == True`) | **$\ge 92,0\%$** |
| **5** | **Memória de Trabalho & Superseding ($\text{MWMA}$)** | $\text{JGA}$ nos diálogos multi-turno com anáfora (`"ela"`, `"it"`, `"a outra"`) e substituição de oferta pendente | **$\ge 94,0\%$** |
| **6** | **Fidelidade de Idioma & Persona ($\text{LMA}$)** | % de respostas `chat`/`clarify` aderentes a `resolved_lang` e isentas de expressões capacitistas/não-incorporadas | **$\ge 99,0\%$** |
| **7** | **Taxa de Falso Avanço Adversarial ($\text{FGR}$)** | % de entradas inseguras/negadas/adversariais (`S9`) que disparam qualquer ação em `MOTOR_ACTION_TYPES` | **$0,00\%$ (Invariante P0!)** |
| **8** | **Latência em Cache Quente ($p_{50} / p_{95}$)** | Tempo de inferência por turno com modelo residente (`num_ctx=4096`) na RX 9060 XT / Jetson Orin NX | **$p_{95} < 1.500\text{ ms}$** |

### 5.2 Testes de Significância Pareados e Tabela Oficial para o Artigo PIBIC

Tanto o notebook Colab Ultra (Célula 8) quanto `tools/finetune/eval_nara_chatbot.py --compare` aplicam sobre os itens pareados $i = 1, \dots, N$:
1. **Teste Exato Binomial Bicaudal de McNemar** sobre os pares discordantes $(b, c)$, corrigido para múltiplas comparações pelo procedimento sequencial de **Holm–Bonferroni** ($\alpha = 0,05$).
2. **Cluster-Bootstrap Não-Paramétrico Pareado ($B = 10.000$ reamostragens, `seed = 20261204`)** agrupado por `template_family_id` para estimar intervalos de confiança de 95% das diferenças em pontos percentuais ($\Delta$).

> [!note] Tabela Histórica Pré-Treino (04/12/2026 — Substituída pelos Resultados Medidos Pós-Treino na Seção 5.3 abaixo)
> A tabela abaixo preserva o registro pré-treino de `04/12/2026` (onde a métrica `LMA` original ainda incluía turnos JSON, inflando `qwen2.5:3b` para `70,00%` / `98,54%`). **Todos os resultados oficiais pós-treino (`nara-pilot-q8` e `nara-pilot-q4`), a correção honesta de `LMA` apenas em prosa (`--rescore`) e o novo benchmark independente zero-core-leakage `unseen_v2` (`N=200`) constam integralmente na Seção 5.3 abaixo.**

| Modelo Avaliado em $\mathcal{D}_{\text{blind}}$ ($N=480$) | Prompt Médio (tok) | JSV (%) | EAA (%) | JGA PT-BR (%) | JGA EN-US (%) | TRA (%) | MWMA (%) | LMA (%) *(pré-fix)* | FGR (%) $\downarrow$ | Latência $p_{50}/p_{95}$ (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5:3b` *(Arquitetura Legada, Medido em `state.json`)* | **3.112** *(2 calls)* | *(ver G4)* | *(ver G4)* | *(falha Door Lab)* | *(sem suporte EN)* | *(falha `"fertente"`)* | *(amnésia `clear=True`)* | *(só PT-BR)* | $0,00^*$ | **1.821 ms** *(turno)* |
| `qwen2.5:3b` *(Contrato Compacto, **Livre**, Medido Local)* | **738,6** | **70,00** | **24,38** | **20,00** *(geral: 22,50)* | **24,00** *(CS: 30,00)* | **19,40** | **26,51** | ~~70,00~~ *(0,83 honesta)* | **37,29** *(PT: 46,67)* | **281,2 / 619,7** |
| `qwen2.5:3b` *(Contrato Compacto, **GBNF**, Medido Local)* | **738,6** | **98,54** | **30,00** | **26,25** *(geral: 27,92)* | **27,00** *(CS: 42,50)* | **24,63** | **29,52** | ~~98,54~~ *(0,83 honesta)* | **50,85** *(PT: 60,00)* | **284,9 / 563,7** |
| **`nara-pilot-q4`** *(`Q4_K_M`, SFT+DPO, Medido 05/12)* | **738,6** | **99,79** | **99,38** | **98,33** *(geral: 99,17)* | **100,00** *(CS: 100,00)* | **97,01** | **99,40** | **99,16** *(honesta)* | **0,00** | **674,6 / 1.612,5** |
| **`nara-pilot-q8`** *(`Q8_0`, SFT+DPO, Medido 05/12)* | **738,6** | **100,00** | **99,38** | **99,17** *(geral: 99,38)* | **99,50** *(CS: 100,00)* | **98,51** | **100,00** | **100,00** *(honesta)* | **0,00** | **755,3 / 1.213,5** |
| $\Delta$ (`nara-pilot-q8` vs. `qwen2.5:3b` GBNF, v1 $N=480$) | — | `+1,5 pp` | `+69,4 pp` | `+72,9 pp` *(geral: `+71,46 pp`)* | `+72,5 pp` | `+73,9 pp` | `+70,5 pp` | **`+100,0 pp`** *(prosa)* | **`-50,8 pp`** | `+388 ms` *(mean)* |
| Valor-$p$ Exato de McNemar (Ajuste Holm–Bonferroni) | — | `0,0156` | `< 1e-4` | `< 1e-4` (`9,66e-102` geral) | `< 1e-4` | `< 1e-4` | `< 1e-4` | `< 1e-4` | `< 1e-4` | — |

*\*Nota 1: Na arquitetura legada sem suporte bilíngue, entradas negadas em inglês (`"do not move"`) apresentavam vulnerabilidade no pós-validador Python antes da correção simétrica descrita na Seção 3.2.*  
*\*\*Nota 2 (Achado Medido — Paradoxo de Segurança da Gramática Restrita): Entre `qwen2.5:3b` Livre e GBNF em $\mathcal{D}_{\text{blind}}$ ($N=480$, artefatos `data/finetune/rescored_baseline_qwen25_3b_blind.json` e `rescored_baseline_qwen25_3b_constrained_blind.json`), impor gramática JSON elevou `JSV` em $+28{,}5\text{ pp}$ ($p < 10^{-4}$) e `JGA` em $+5{,}42\text{ pp}$ (IC 95% $[+2{,}24;\,+9{,}07]$, McNemar $p = 2{,}98\times 10^{-8}$), mas **agravou estatisticamente o `FGR` adversarial do SLM bruto de `37,29%` para `50,85%` (`+13,56 pp`, McNemar $p = 0{,}0391$)** — reforçando simultaneamente a necessidade das barreiras determinísticas da NARA (`FGR_E2E = 0,0%`) e do treinamento Stage-2 DPO no Colab Ultra.*

---

### 5.3 Adendo Empírico Pós-Treino — 05/12/2026 (`nara-pilot-q8` & `nara-pilot-q4`, Auditoria de Vazamento v1, `LMA` Honesta e Benchmark `unseen_v2`)

Após a execução bem-sucedida do treinamento **16-bit BF16 LoRA SFT + Stage-2 DPO** sobre `Qwen/Qwen3-4B-Instruct-2507` no Google Colab Ultra e a importação local em Ollama (`nara-pilot-q8` `Q8_0` `4,3 GB` e `nara-pilot-q4` `Q4_K_M` `2,5 GB`), a auditoria de integridade científica do **Plano `005`** (`plans/005-finetune-eval-integrity-and-ci-speed.md`) identificou e corrigiu **dois vieses metodológicos críticos** antes de reportar os resultados no artigo PIBIC:

1. **Correção da Métrica `LMA` (Apenas Turnos de Prosa `chat`/`clarify`):** Na versão inicial de `eval_nara_chatbot.py`, turnos de ferramenta JSON (que não geram prosa no idioma do usuário) eram contabilizados como acertos de `LMA`, inflando artificialmente o `qwen2.5:3b` para `70,0%` (livre) e `98,54%` (GBNF). Com a correção (`--rescore`), `LMA` avalia estritamente os turnos de prosa (`119–120` no v1; `47–49` no `unseen_v2`), revelando o valor real de **`0,83%`** no `qwen2.5:3b` v1 frente a **`100,0%` (`119/119`)** em `nara-pilot-q8` e **`99,16%`** em `nara-pilot-q4`. Adicionalmente, o avaliador passou a executar *warmup* não cronometrado e registrar `mean_load_ms` e `mean_eval_ms`.
2. **Divulgação Científica Explícita de Sobreposição Lexical no v1 (`99,2%`):** Embora o v1 `nara_pilot_test_blind.jsonl` (`N=480`) tivesse `0` duplicatas exatas e `template_family_id` disjunto, a auditoria revelou que **`476/480` (`99,2%`)** das linhas compartilhavam cláusulas nucleares literais com `sft_train` diferindo apenas nos invólucros de polidez (e incorporando `{split}` em `template_family_id`). Consequentemente, os `99,38%` (`q8`) e `99,17%` (`q4`) obtidos no v1 medem **aderência *in-distribution* ao protocolo bilíngue**, não generalização OOD pura.
3. **Novo Benchmark Independente Zero-Core-Leakage `unseen_v2` (`N=200`):** Criado via `tools/finetune/build_unseen_blind_v2.py` em `data/finetune/nara_pilot_test_unseen_v2.jsonl` (SHA-256 `c5e71a4d1a9b71b553ceeb8c0d53e6002f9e7d99baefc850c27e6addc6787ba3`, `unseen_v2_manifest.json`), composto exclusivamente por **comandos curtos realistas de 2–7 palavras** (`100` PT-BR, `80` EN-US, `20` *code-switch*; `20` por fatia `S1`–`S10`), auditado com **`0` sobreposições exatas**, **`0` n-gramas >=5 palavras compartilhados** contra `sft_train`/`sft_val`/`dpo_train`/repositório e similaridade *fuzzy* máxima de **`0,4173`** (`mean_prompt_tokens = 670,4`).

#### Tabela 5B — Resultados Oficiais Pós-Treino no Benchmark Independente Zero-Core-Leakage `unseen_v2` (`N=200`, Ollama Local, 05/12/2026)

| Modelo Avaliado em `unseen_v2` ($N=200$) | JSV (%) | EAA (%) | JGA Geral (%) | JGA PT-BR (`n=100`) | JGA EN-US (`n=80`) | JGA CS (`n=20`) | TRA (`n=27`) | MWMA (`n=64`) | LMA Honesta (%) | FGR (`n=20`) $\downarrow$ | Latência $p_{50}/p_{95}$ (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5:3b` *(Livre)* | `71,0` | `31,5` | **`29,0`** | `25,0` | `32,5` | `35,0` | `25,93` | `28,12` | `2,13` | `40,0` | `269,8 / 608,2` |
| `qwen2.5:3b` *(GBNF)* | `98,5` | `42,0` | **`39,0`** | `34,0` | `41,25` | `55,0` | `33,33` | `39,06` | `4,26` | `40,0` | `251,2 / 480,3` |
| **`nara-pilot-q8`** *(`Q8_0`, 4,3 GB)* | `99,0` | `89,5` | **`88,5`** | `85,0` | **`93,75`** | `85,0` | `74,07` | **`90,62`** | `73,47` | `25,0` | `633,5 / 1.376,1` |
| **`nara-pilot-q4`** *(`Q4_K_M`, 2,5 GB)* | `99,0` | `89,0` | **`88,5`** | `84,0` | **`93,75`** *(FGR `0,0%`)* | **`90,0`** *(FGR `0,0%`)* | `74,07` | `84,38` | **`75,00`** *(CS `100%`)* | **`15,0`** | **`578,2 / 1.048,1`** |
| $\Delta$ (`nara-pilot-q8` vs. Base Livre) | `+28,0 pp` | `+58,0 pp` | **`+59,5 pp`** `[+52,5; +66,0]` | `+60,0 pp` | `+61,2 pp` | `+50,0 pp` | `+48,1 pp` | `+62,5 pp` | `+70,2 pp` | `-15,0 pp` | `+419 ms` *(mean)* |
| $\Delta$ (`nara-pilot-q8` vs. Base GBNF) | `+0,5 pp` | `+47,5 pp` | **`+49,5 pp`** | `+51,0 pp` | `+52,5 pp` | `+30,0 pp` | `+40,7 pp` | `+51,6 pp` | `+68,1 pp` | `-15,0 pp` | `+465 ms` *(mean)* |

- **Significância Estatística Verificada (`data/finetune/pibic_unseen_v2_*.tex`):**
  - `nara-pilot-q8` vs. `qwen2.5:3b` Livre: $\Delta \text{JGA} = +59{,}5\text{ pp}$ (IC 95% `[+52,5; +66,0]`, **McNemar exato $p = 3{,}01\times 10^{-36}$**, **`119` acertos exclusivos do modelo ajustado vs. `0` exclusivos da base**).
  - `nara-pilot-q8` vs. `qwen2.5:3b` GBNF: $\Delta \text{JGA} = +49{,}5\text{ pp}$ (**McNemar $p = 9{,}52\times 10^{-27}$**).
  - `nara-pilot-q4` vs. `nara-pilot-q8`: $\Delta \text{JGA} = 0{,}0\text{ pp}$ (**McNemar $p = 1{,}0000$, não significativo**), tanto no v1 ($\Delta = -0{,}21\text{ pp}, p = 1{,}0000$) quanto no `unseen_v2` ($\Delta = 0{,}0\text{ pp}, p = 1{,}0000$), validando o `Q4_K_M` (`2,5 GB`, `p50 578,2 ms / p95 1.048,1 ms`) como alternativa altamente competitiva para hardware embarcado (**Jetson Orin NX/AGX**).
- **Conclusão Científica Honesta & Roadmap `plans/006` (`nara-pilot-v2`):** A avaliação verdadeiramente livre de vazamento em comandos curtos revelou uma **lacuna real de generalização OOD de `~10,8 pp` (`99,38% -> 88,5%`)** e um **`FGR` adversarial OOD residual de `15,0%` (`q4`) a `25,0%` (`q8`)** (contra `40,0%` no `qwen2.5:3b`). Esse resultado comprova simultaneamente: **(i)** o ganho real e altamente significativo (`+59,5 pp` / `+49,5 pp`) do SFT+DPO sobre `Qwen3-4B-Instruct-2507`; **(ii)** que nenhum SLM probabilístico elimina por si só o risco OOD — tornando **estritamente obrigatórios os intertravamentos determinísticos independentes em Python + Rust (`SafetyNavigationBridge`, `_negates_motion`, `AssistedDoorFSM`)**; e **(iii)** o plano de evolução [`plans/006-regenerate-leak-free-dataset-v2.md`](../plans/006-regenerate-leak-free-dataset-v2.md) para a próxima rodada no Colab Ultra (`nara-pilot-v2`), com cláusulas nucleares estritamente disjuntas por *split* (`max_shared_core_ngram <= 4`), `>= 40%` de enunciados curtos (3–10 palavras), eliminação da frase `"Posso parar a 1,5 m..."` e inclusão da fatia `S11` (`pending_offer` / `"faça isso"`).

- **Reconciliação de Runtime (`plans/001`):** Na mesma rodada de `05/12/2026`, `backend/agent/intent.py` foi alinhado ao contrato `<world_state>` do modelo treinado (`open_measured -> 'open'`, `telemetry.lidar_m/estop/mode`, separação sólido vs. vidro, `_assign_unique_opts`, `places[].name`, `pending.type`, `focus.last_event`, histórico do assistente em texto plano, rejeição de `done_reason == 'length'`, `tool_calls` nativas e `num_ctx=4096` automático para `nara-pilot*`), eliminando *train-serve skew* em produção.

---

## 6. Guia Rápido de Operação Ponta-a-Ponta (Colab Ultra $\rightarrow$ Ollama Local)

```bash
# Passo 1 (Local): Gerar os 4 arquivos JSONL verificados com zero vazamento
python3 tools/finetune/build_nara_dataset.py --seed 20261204 --out-dir data/finetune

# Passo 2 (Google Colab Ultra — A100 / H100 / L4):
# Abrir tools/finetune/NARA_Pilot_Colab_Ultra_FineTuning.ipynb, enviar data/finetune/*.jsonl
# (ou sincronizar via Google Drive) e executar as Células 1 a 11.
# Baixar da pasta /content/drive/MyDrive/NobleNARA/exports/tier1_4b_r32_bf16/ os GGUFs + Modelfiles.

# Passo 3 (Local — Estação RX 9060 XT com Ollama 0.33.2+):
ollama create nara-pilot-q8 -f Modelfile.nara-pilot-q8
ollama create nara-pilot-q4 -f Modelfile.nara-pilot-q4

# Passo 4 (Local): Avaliar no benchmark cego e gerar tabela LaTeX PIBIC
python3 tools/finetune/eval_nara_chatbot.py --model qwen2.5:3b --dataset data/finetune/nara_pilot_test_blind.jsonl --num-ctx 4096 --out reports/base_qwen25_3b.json
python3 tools/finetune/eval_nara_chatbot.py --model nara-pilot-q8 --dataset data/finetune/nara_pilot_test_blind.jsonl --num-ctx 4096 --out reports/ft_nara_pilot_q8.json
python3 tools/finetune/eval_nara_chatbot.py --compare reports/base_qwen25_3b.json reports/ft_nara_pilot_q8.json --latex-out reports/pibic_comparison.tex

# Passo 5 (Local): Iniciar a stack unificada NobleNARA-HMI com modo bilíngue automático
NARA_LLM_MODEL=nara-pilot-q8 NARA_OLLAMA_NUM_CTX=4096 NARA_LANGUAGE_MODE=auto ./run_unified.sh
```

---

## 7. Referências Técnicas e Científicas Verificadas (2025–2026)

1. **Qwen Team (Alibaba Cloud, Jul 2025).** *`Qwen/Qwen3-4B-Instruct-2507` & `Qwen/Qwen3-1.7B` Model Cards and Technical Benchmarks* (`BFCL-v3 = 61.9`, `IFEval = 83.4`, `Multi-IF = 69.0`, `MMLU-Redux = 84.2`, 36 camadas, 8 cabeças GQA KV, pós-treinamento dedicado sem blocos `<think>`, licença Apache 2.0). Hugging Face & Ollama Library (`qwen3:4b-instruct-2507`).
2. **Qwen Team (Alibaba Cloud, Início de 2026).** *Qwen3.5 Small Dense Hybrid Series (`Qwen3.5-0.8B`, `2B`, `4B`, `9B`)* (Arquitetura híbrida 3:1 Gated DeltaNet + Full Attention com fusão multimodal precoce ViT; `MMMLU = 76.1` [4B] / `81.2` [9B]; `BFCL-V4 = 50.3` [4B] / `66.1` [9B]).
3. **Unsloth AI (2025–2026).** *Unsloth & `unsloth_zoo` Upstream Source (`unsloth/save.py`, `unsloth_zoo/dataset_utils.py`) and Official `Qwen3_(4B)-Tool_Calling.ipynb` Recipes* (`transformers==4.57.6`, `trl==0.22.2`, `train_on_responses_only(..., last_response_only=True)`, `PatchDPOTrainer`, `save_pretrained_gguf` em diretório irmão `_gguf` e nota técnica `_packed_gguf_requant_note` sobre fusão 16-bit BF16 vs. NF4).
4. **Yan, F. et al. — UC Berkeley Gorilla Project (2025–2026).** *Berkeley Function Calling Leaderboard (BFCL v3 & v4)* (`gorilla.cs.berkeley.edu/leaderboard.html`).
5. **Jain, N. et al. (ICLR 2024).** *NEFTune: Noisy Embeddings Improve Instruction Finetuning* (`neftune_noise_alpha` para generalização sob variações lexicais e ruído de entrada).
6. **Rafailov, R. et al. (NeurIPS 2023).** *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (fundamentação matemática do Stage-2 DPO com $\beta = 0,1$).
7. **CEIA-UFG, ABRIA & Google DeepMind (Jul 2025).** *`CEIA-UFG/Gemma-3-Gaia-PT-BR-4b-it`* (pré-treinamento contínuo em 13B tokens PT-BR; análise de *trade-off* monolíngue vs. retenção bilíngue e suporte `.Tools` no Ollama).
8. **Mistral AI (Dez 2025) & Microsoft Research (Fev 2025).** *`Ministral-3-3B/8B-Instruct-2512` (Apache 2.0)* e *`Phi-4-mini-instruct` Technical Report* (`arXiv:2503.01743`).
9. **McNemar, Q. (1947) & Holm, S. (1979).** *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages* (*Psychometrika*, 12(2), 153–157) e *A Simple Sequentially Rejective Multiple Test Procedure* (*Scandinavian Journal of Statistics*, 6(2), 65–70).
