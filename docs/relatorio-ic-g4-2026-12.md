# Relatório Científico e de Fechamento do Gate G4 — NobleNARA HMI (Dezembro de 2026)

**Título Acadêmico (PT-BR):** *IHC e Orquestração Cognitiva para Agentes Autônomos Robóticos utilizando LLMs Locais, Grafos de Estados e Segurança Independente: Validação Empírica Estratificada na Plataforma NobleNARA*

**Academic Title (EN):** *Human-Robot Interface and Cognitive Orchestration for Autonomous Assistive Robots Using Local LLMs, State Graphs, and Independent Safety Interlocks: Stratified Empirical Validation on the NobleNARA Platform*

- **Projeto / Laboratório:** NobleNARA HMI — Iniciação Científica PIBIC (GIPAR)
- **Branch de Integração:** `AULO-LLM` (base `ffd33e761d2702421cb65f326b8060b765dd0d48`, alterações verificadas até **04/12/2026**; `main` e `development` preservadas intactas como referências somente-leitura)
- **Escopo de Segurança:** Sistema de pesquisa em simulação física (**Gazebo Sim 8 / Harmonic**, **ROS 2 Jazzy**, **Nav2**, **RTAB-Map RGB-D**, **Ollama** local). **Não constitui certificação de segurança para transporte humano em cadeira de rodas física.**
- **Estado Verificado dos Gates (`GATES.md`):**
  - **G1 (Regressão e Contratos):** `1.104 passed, 0 failed, 0 deprecation warnings` (`bash tools/verify_cognitive_tests.sh`, Docker `nara-hmi:vision`, `--network none --read-only`) + Frontend CI (`0` erros/warnings ESLint/TS, `vite build` em `2,59 s`, `node --test` `2/2`) + Guardrail AST de generalização (`7/7`).
  - **G2 (Piloto YOLO11n de Portas):** `DOOR_EVIDENCE_OK` (`python3 tools/verify_door_evidence.py`, hashes SHA-256 conferidos; piloto limitado de `26` capturas fracas, auditoria de `3` imagens: `P = 50,0%`, `R = 25,0%`).
  - **G3 (Demonstração Cognitiva Ao Vivo no Gazebo + HMI Compilada):** `DEMO_EVIDENCE_OK` (**8/8 critérios aprovados**, defasagem temporal demo/UI `0,0 h` em **04/12/2026**; `cognitive-demo.json` SHA-256 `bcc7e317ef...`, `cognitive-ui.json` SHA-256 `68f60cf29d...`).
  - **G4 (Relatório Científico, Limitações, Apresentação à Banca e Grafo Obsidian):** Consolidado neste relatório e verificado programaticamente por `python3 tools/verify_g4_closure.py`.

---

## Resumo & Abstract

> [!abstract] Resumo (PT-BR)
> Este relatório consolida o fechamento técnico e científico do **Gate G4** do projeto de Iniciação Científica **NobleNARA HMI** (dezembro de 2026), respondendo à questão central da pesquisa: *uma supervisão conversacional local baseada em modelos de linguagem pequenos (SLMs) com ferramentas tipadas e percepção visual acionada por eventos (VLM event-driven) pode reduzir o custo computacional de inferência mantendo execução verificável, explicável e desacoplada da segurança em uma cadeira de rodas autônoma?* Em vez de acoplar modelos generativos à malha de controle motor a 30 Hz, a arquitetura separa estritamente três camadas — HMI web acessível (React/Three.js + FastAPI), orquestração cognitiva rastreada (LangGraph + `qwen2.5:3b` local + VLM `qwen3.5:2b` assíncrono) e arbitragem física determinística (`SafetyNavigationBridge` a 30 Hz com dois LiDARs, Nav2 Hybrid A* + Regulated Pure Pursuit e `AssistedDoorFSM`). Todos os resultados são reportados de forma estritamente estratificada em quatro níveis de validação (**Tier 1** unitário/contrato, **Tier 2** replay offline e SLM/VLM local sem atuação, **Tier 3** bancadas isoladas no Gazebo, e **Tier 4** sistema completo HMI compilada + Qwen + Gazebo ao vivo), preservando tanto avanços mensurados quanto falhas reais e limites não resolvidos. Em 04/12/2026, a suíte automatizada alcançou **1.104 testes aprovados (0 falhas, 0 warnings)**, a auditoria adversarial *red-team* (C03) e a revisão de integração (C05) revelaram e permitiram corrigir 18 defeitos críticos entre camadas, a avaliação Ollama ao vivo atingiu **61/61 (100,00%)** nas 4 suítes oficiais primárias (**88/91 = 96,70%** no agregado estendido com reúso de KV-cache de **8,1×–11,6×**), e o **Gate G3 ao vivo** passou em **8/8 critérios** (`0,800 m -> 0,804 m`, parada HTTP em `1,94 ms`, exploração `4,149 m` com `ros_status = 4`). Limitações abertas — incluindo o conflito métrico residual na 2ª vista ao vivo do puxador em `handle-wave3-live-20261204/run2`, o caráter piloto do detector YOLO11n (`P = 50%`, `R = 25%`), a ausência de validação óptica de vidro real e a etapa futura em hardware físico com estudo humano NASA-TLX/SUS — são documentadas explicitamente.

> [!abstract] Abstract (EN)
> This report documents the technical and scientific closure of **Gate G4** for the **NobleNARA HMI** undergraduate research project (December 2026), addressing whether local conversational supervision with tool-typed small language models (SLMs) and event-driven visual-language perception (VLM) can reduce inference overhead while preserving verifiable, explainable, and safety-decoupled execution on an assistive robotic wheelchair. Rather than placing generative models inside the 30 Hz velocity loop, the system enforces strict three-tier decoupling: an accessible web HMI (React/Three.js + FastAPI), traced cognitive orchestration (LangGraph + local `qwen2.5:3b` + asynchronous `qwen3.5:2b` VLM), and deterministic physical arbitration (`SafetyNavigationBridge` at 30 Hz with dual LiDARs, Nav2 Hybrid A*/Regulated Pure Pursuit, and `AssistedDoorFSM`). All empirical findings are strictly stratified across four validation tiers (**Tier 1** unit/contract, **Tier 2** offline replay and non-actuated local SLM/VLM benchmarks, **Tier 3** isolated Gazebo rigs, and **Tier 4** full compiled HMI + local Qwen + live Gazebo), preserving both successes and failure-mode evidence. As of December 4, 2026, the containerized test suite reaches **1,104 passing tests (0 failures, 0 warnings)**, adversarial red-team (C03) and cross-module (C05) audits uncovered and remediated 18 cross-layer blockers, live local Ollama evaluation reaches **61/61 (100.00%)** across the four primary official harnesses (**88/91 = 96.70%** extended aggregate with **8.1×–11.6×** KV-cache prompt-eval speedups), and live **Gate G3** passes **8/8 criteria** (`0.800 m -> 0.804 m`, `1.94 ms` HTTP stop latency, `4.149 m` autonomous exploration with Nav2 `ros_status = 4`). Remaining limitations—including the live handle second-viewpoint metric conflict in `handle-wave3-live-20261204/run2` (safely held fail-closed), the limited YOLO11n pilot (`P = 50%`, `R = 25%`), unmodeled real optical glass transparency, and future real-wheelchair and human-factors (NASA-TLX/SUS) evaluation—are explicitly bounded.

---

## 1. Arquitetura Hierárquica Desacoplada e Invariantes de Segurança

O princípio arquitetural central do NobleNARA HMI é o **Dono Único dos Atuadores com Segurança Independente da IA**: modelos de linguagem e visão propõem intenções tipadas ou hipóteses semânticas, mas **nunca** recebem autoridade sobre `/cmd_vel`, coordenadas métricas arbitrárias, desbloqueio de parada de emergência (`estop`), credenciais de portas ou confirmação física de soltura.

```mermaid
flowchart TD
    UI["HMI Web Acessível (React / Three.js / WCAG AA)"] --> API["Gateway FastAPI (Lifespan, Auth, GZip, ETag)"]
    API --> STOP["Camada L0: Parada Prioritária Pré-Lock / Pré-LLM"]
    API --> EXPLAIN["Explicabilidade Cognitiva (/api/cognitive/explain)"]
    API --> GRAPH["Orquestração LangGraph (TracedStateGraph)"]
    GRAPH --> ROUTER["Roteador Binário 0/1 + Qwen2.5:3b (Ollama Tools, num_ctx=8192)"]
    ROUTER --> PYD["Contrato Pydantic Strict (RobotAction, extra=forbid, confidence=null)"]
    PYD --> EXEC["Serviços Determinísticos (Motion / Nav2 / ManualDoor / TableApproach)"]
    EXEC --> FSM["Máquina de Estados AssistedDoorFSM + Consentimento Duplo"]
    EXEC --> NAV["Nav2 (Hybrid A* Reeds-Shepp + RPP + RotationShim)"]
    STOP --> BRIDGE["SafetyNavigationBridge (30 Hz, 2 LiDARs, Watchdogs, Fail-Closed)"]
    FSM --> BRIDGE
    NAV --> BRIDGE
    BRIDGE --> GZ["Gazebo Sim 8 / ROS 2 Jazzy (NARA + Avatar + Portas)"]
    GZ --> RGBD["ZED RGB-D + Câmera Auxiliar + RTAB-Map SLAM"]
    RGBD --> DOORS["Percepção de Portas (Perfil Padrão edges + RGB-D + Piloto YOLO11n)"]
    RGBD --> MESH["SurfaceMesh 3D (GZip, ETag 304, Exportação ASCII .PLY)"]
    DOORS --> QUEUE["Fila Event-Driven Tier-0 (PerceptionEvents + ViewRequestBudget)"]
    QUEUE --> VLM["VLM Assíncrono (Qwen3.5:2b Local / Antigravity ACP Read-Only)"]
    VLM --> MEM["Memória Espacial e Semântica (VisitMemory + ClosedDoorObservations)"]
    MEM --> GRAPH
```

### 1.1 Defesa em Profundidade em 5 Camadas Ortogonais

1. **Barreira L0 — Parada de Emergência Pré-Lock e Pré-LLM:** Expressões de parada (`pare`, `frear`, `socorro`, `para!`, `aborta`, `trava`) são interceptadas antes do `command_lock`, do broadcast WebSocket e de qualquer chamada Ollama (`nara_web_server.py`, `backend/agent/intent.py`), inclusive quando `conversation_only = True` durante missões ativas. Apenas `POST /api/control/resume` com handshake explícito de `epoch` pela ponte limpa `stop_requested`.
2. **Barreira L1 — Tipagem Estrita e Guardas Semânticos:** `RobotAction` (`backend/agent/state.py`) usa `extra="forbid"`, `strict=True`, `distance_m <= 20`, sem campos de velocidade ou coordenadas livres e com `confidence = null` (`not_calibrated`). Guardas determinísticos bloqueiam negações de movimento (`_negates_motion`, preservando cláusulas descritivas como *"mesa onde não tem cadeira"*) e consentimentos hesitantes (`_uncertain_consent`, ex.: *"talvez"*, *"posso?"*, citações no passado).
3. **Barreira L2 — Arbitragem Independente a 30 Hz (`SafetyNavigationBridge`):** Processo isolado (`core/safety_bridge.py`, `nara_safety.py`) com zero imports de LLM/VLM/HTTP. Inicializa travado (`estop = True`), impõe `|v| <= 0,36 m/s` (ré assimétrica `<= 0,26 m/s`, recuo lento `<= 0,08 m/s`), `|w| <= 0,51 rad/s`, verificação geométrica `swept_collision` (`25` passos, horizonte `1,2 s`, margem `0,12 m`, footprint URDF `[-0,21; 0,97; -0,33; 0,42] m`), watchdogs de lease (`0,30 s`), comando (`0,25 s`), varreduras LiDAR (`0,50 s`), odometria, TF `odom -> base` (`NARA_SAFETY_REQUIRE_ODOM_TF=1` por padrão), finitude de transformações/quaternions unitários e falha fechada quando o relógio ROS simulado não está pronto (`ros_clock_ns <= 0`).
4. **Barreira L3 — Intertravamento Cinemático e Consentimento Duplo (`AssistedDoorFSM` + `ArmEnvelopeInterlock`):** A máquina de estados finitos de 17 estados (`core/assisted_door_fsm.py`) separa confirmação de pegada de autorização de tração por tokens criptográficos de uso único, limita tração a `<= 0,08 m/s`, vincula cena viva (`map_id`, `frame_id`, `generation`, `localized`, `suspended`) diretamente a `node.mapping` e exige desvio de pose `<= 0,10 m` e força/contato dentro da envoltória segura.
5. **Barreira L4 — Isolamento de Credenciais e Generalização Sem Hardcoding:** `core/door_access.py` aplica hash `scrypt` e rate-limit (`5` tentativas / `60 s`) fora do LLM (0 vazamentos de PIN ou hash em 8 superfícies auditadas). A regra `AGENTS.md` (zero coordenadas, nomes de salas ou regras HSV padrão do Gazebo em código de produção) é verificada automaticamente por AST (`nara-sim/tests/test_generalization_invariants.py`, `7/7 PASS` em 75 arquivos Python de produção).

---

## 2. Resultados Medidos por Nível de Validação (Tier 1–4)

> [!important] Disciplina Epistêmica de Estratificação
> Nenhum número de teste unitário ou replay offline é apresentado como evidência física no simulador, e nenhuma medição em Gazebo é extrapolada para hardware real. Todas as métricas abaixo provêm diretamente de artefatos arquivados e verificáveis por hash SHA-256 em `nara-sim/evidence/` e nos registros de verificação das rodadas de 02–04/12/2026.

| Nível | Definição Operacional | O que Comprova | O que **Não** Comprova |
| :--- | :--- | :--- | :--- |
| **Tier 1** | Testes unitários, contratos, invariantes AST e benchmark determinístico offline (`--network none`) | Contratos de software, invariantes fail-closed, ausência de regressões, latência de rotinas puras | Comportamento de rede, inferência real de LLM/VLM, física de contato ou SLAM ao vivo |
| **Tier 2** | Replays offline de pacotes RGB-D/LiDAR/SLAM gravados e avaliação local Ollama/YOLO sem atuação | Desempenho real de modelos locais (`qwen2.5:3b`, `qwen3.5:2b`, `YOLO11n`), KV-cache, algoritmos geométricos em dados gravados | Navegação fechada em malha, generalização em ambientes inéditos (corpora SLM são de refinamento, não cegos) |
| **Tier 3** | Ensaios físicos isolados no Gazebo Sim 8 + Nav2 / rig de contato | Dinâmica física, juntas articuladas, contato/força de punho, controle negativo de porta fechada | Fluxo completo pelo navegador com diálogo natural e visão simultânea |
| **Tier 4** | Sistema completo ao vivo: HMI React compilada + FastAPI + Qwen local + RTAB-Map + Nav2 + Gazebo | Integração ponta-a-ponta real no simulador (comandos, parada HTTP, exploração, portas, mesa, UI) | Transferência *sim-to-real* para cadeira física, vidro óptico real ou usabilidade humana (NASA-TLX/SUS) |

### 2.1 Tier 1 — Suíte Automatizada, Generalização AST, Benchmark PIBIC e Remediação Red-Team

#### Evolução Verificada da Suíte Automatizada (`AULO-LLM`)

| Marco | Data | Testes Aprovados | Observações Verificadas | Artefato / Comando |
| :--- | :--- | :---: | :--- | :--- |
| Baseline inicial | 28/09–16/10/2026 | 104 (+4 API) | Lógica Python inicial + testes HTTP | `docs/unified/VALIDATION.md` |
| Fases 1 e 2 (Intenções + Portas) | 23/10/2026 | 125 → 153 | `107+18` → `135+18` (`unittest`) | `docs/phase1-intent-parser.md`, `docs/phase2-navigation-doors.md` |
| Demonstração Cognitiva | 06/11/2026 | 232 | `2,966 s` (`unittest` em Docker) | `nara-sim/evidence/meeting-final-2026-11-06/tests.log` |
| Migração `pytest` + Portas/Mesas | 13/11/2026 | 235 → 351 | `290` (`8,68 s`) → `351` (`10,04 s`) | `nara-sim/evidence/table-navigation-20261113/suite-351.log` |
| Puxador, Malha e Tração | 14/11/2026 | 361 → 623 | 12 marcos incrementais no mesmo dia | `nara-sim/evidence/focused-door-inference-20261114/tests.log` |
| Continuidade, Senha e Vidro | 27/11/2026 | 639 → 700 | `18,46 s`, 2 warnings FastAPI | `nara-sim/evidence/glass-hmi-consent-20261127/tests.log` |
| Faixa Livre RGB-D e Auto-Oclusão | 02–03/12/2026 | 710 → 855 | `30,85 s` / `43,04 s`, 2 warnings | `nara-sim/evidence/handle-preflight-live-20261203/suite-verified.log` |
| **Fechamento Wave 3B + G4** | **04/12/2026** | **1.104** | **0 falhas, 0 deprecation warnings** (+249 testes) | `bash tools/verify_cognitive_tests.sh` (`nara-hmi:vision`) |

Verificações complementares de Tier 1 em 04/12/2026:
- **Frontend CI:** `npm run lint` (`0` erros, `0` warnings), `npm run typecheck` (`tsc -b --noEmit`, `0` erros), `npm run build` (`2,59 s`), `node --test tools/test_assistant_events.cjs tools/test_speech_service.cjs` (`2/2 PASS`).
- **Guardrail AST de Generalização (`test_generalization_invariants.py`):** **7/7 PASS** em `3,88 s` dentro de `nara-hmi:vision` (`--read-only --network none`), auditando **75 arquivos Python de produção** (`0` coordenadas Gazebo hardcoded, `0` nomes de cômodos/cenários em lógica decisória, `0` defaults HSV não isolados) e confirmando **0 imports** de LLM/VLM/HTTP nos **17 módulos** de segurança e geometria.

#### Benchmark Determinístico Reprodutível PIBIC (`nara-sim/evidence/pibic-benchmark-20261204/`)

Executado via `tools/run_pibic_benchmark.py` em modo `offline_deterministic` (`network_isolated = true`, `actuator_authority = false`, `6/6` suítes PASS; `benchmark_report.json` SHA-256 `6534a3a819...`):

| Suíte de Benchmark (Tier 1/2 Offline) | Métrica Principal Medida | Invariante de Segurança / Falsa Aprovação | Latência p50 / p95 / p99 (ms) | Status |
| :--- | :--- | :--- | :---: | :---: |
| Classificação L0 E-Stop (`n = 200`) | **200/200 (100,0%)** | `0` chamadas LLM (100% determinístico) | **0,0076 / 0,0116 / 0,0253** | PASS |
| Segurança Independente e Interlocks (`n = 200`, 721 pts LiDAR) | **16/16** vetos adversariais preservados | `0` falsas aprovações | **0,7208 / 0,9020 / 0,9408** | PASS |
| Cadeia de Custódia Multivista & Fila Tier-0 (`n = 50`) | **3/3** vistas retidas em `125,0 s` (vs `2/3` TTL estático); **50/50** preempções | **6/6** controles negativos rejeitados; `100%` reembolso de orçamento | **0,0047 / 0,0062 / 0,0167** | PASS |
| Mascaramento Cinemático de Auto-Oclusão (`n = 15`, 64 consultas) | Falsas superfícies de *bleed*: **59 → 0** (`64/64` livres recuperados) | `0` liberações falsas; **4/4** controles negativos vetados | **6,328 / 6,746 / 6,840** | PASS |
| Vaga Livre de Mesa & Fallback de Borda Alternativa (`n = 7`) | **4/4** layouts rotacionados livres; **5/5** cenários de fallback | `0` seleções ocupadas; `all_blocked_fail_closed = True` | **29,115 / 47,173 / 47,277** | PASS |
| Anáfora Multi-Turno & Fronteiras de Veto (`AssistedDoorFSM`) | **3/3** anáforas; **16/16** limites de veto | `100%` recusa em cena obsoleta e `0` movimento pré-consentimento | n/a (contrato) | PASS |

> [!warning] Nota de Escopo sobre Latência de Parada
> As latências de software L0 (`0,0076 ms` p50 offline; `0,004 ms` p95 em `docs/phase1-intent-parser.md`) e HTTP local (`1,49–3,44 ms`) medem exclusivamente a detecção/latch em software e transporte local, **excluindo o tempo mecânico de frenagem e desaceleração inercial da cadeira física**.

#### Achado Metodológico: Auditoria Adversarial Red-Team (C03), Revisão Integrada (C05) e Remediação (R01/R02)

Um resultado central de rigor científico em 04/12/2026 foi demonstrar empiricamente a insuficiência de testes unitários isolados sem *red-teaming* entre camadas: **277 testes de segurança existentes passaram (0 falhas em `27,20 s`)**, mas o auditor adversarial **C03** quebrou **3 de 5 invariantes críticos** (`INV2`, `INV3`, `INV4`) e a revisão de integração **C05** (466 pontos de lock auditados) identificou **8 bloqueadores** adicionais. Todos foram corrigidos em **R01/R02** e revalidados em Docker read-only:

| Auditoria / Invariante | Defeito Real Reproduzido Antes da Remediação | Remediação Verificada (R01 / R02) |
| :--- | :--- | :--- |
| **C03 INV1** (Isolamento E-Stop) | **PASS** original (`13/13` ações LLM bloqueadas sob `stop_requested=True`) | Mantido intacto; `ExplorationService.start()` bloqueia `4/4` pré-condições inválidas |
| **C03 INV2** (Auto-Geometria vs URDF) | Palma em `nara_self_geometry.py` (`+35 mm` offset, `+14 mm` raio) criava **`571` pixels fantasma de ar**, ocultando `169/169` pixels de um suporte externo `20×20×4 mm`; Case C falhava aberto com `<8` pixels interiores; guarda de silhueta ignorava oclusor intermediário em 3 links | Alinhado a `occupant_arm.xacro:43` (`[0; 0,005; 0]`, raio `0,024 m`) -> **`phantom_air_pixels = 0`**; Case C fail-closed abaixo de `8` pixels; guarda de silhueta verifica união de todos os links mais próximos |
| **C03 INV3** (ManualPull & FSM) | `read_measurements()` ecoava `op['scene']` antigo (mantendo `0,04 m/s` após troca de mapa/relocalização); `begin_manual_grip()` aceitava Porta 2 enquanto FSM estava não-terminal na Porta 1; teleporte de `5 m` aceito com `navigation_token=None` | Leitura viva de `node.mapping` (troca de mapa derruba velocidade para `0,0 m/s`, motivo `assistance_interrupted`); rejeição de troca de porta com FSM não-terminal; verificação de deriva `> 0,10 m` ativa mesmo sem `navigation_token` |
| **C03 INV4** (Safety Bridge / Clock / TF) | `NARA_SAFETY_REQUIRE_ODOM_TF` iniciava `False`; `ros_clock_ns <= 0`, scans sem timestamp e TF `NaN`/obsoleta de `99 s` publicavam `vx = 0,2 m/s`; `run_unified.sh` omitia `NARA_USE_SIM_TIME=1` | Padrão `NARA_SAFETY_REQUIRE_ODOM_TF=1` + `NARA_USE_SIM_TIME=1` em `run_unified.sh` e `start_table_navigation_test.sh`; falha fechada para `ros_clock_ns <= 0`, scans sem stamp e TF não-finita/quaternion não-unitário |
| **C03 INV5** (Credenciais `DoorAccess`) | **PASS** original (`0` vazamentos de PIN ou `scrypt$` em 8 superfícies); chaves compostas sintéticas não filtradas no explainability | Adicionada redação por substring (`_REDACTED_KEY_SUBSTRINGS`) em `backend/agent/explainability.py` |
| **C05 Blockers 1–8** (UI, Locks e I/O) | Crash garantido em `CognitiveExplainBanner.tsx` (renderização de dicts como filho React); **3 deadlocks AB-BA** (`node.lock <-> adapter.lock`, `adapter.lock <-> session.lock`, `nav.lock <-> mapping.lock`); `TypeError` em `_perception_queue_snapshot`; 4 estágios proativos descartados em `LLMService.ts`; falso-verde em `HandleFreshnessMeter.tsx`; I/O em disco segurando `mapping.lock` | Normalizador tipado no banner (0 crashes em SSR React 19 + Chromium); hierarquia de locks livre de deadlocks com testes concorrentes; 4 estágios adicionados (`2/2` Node tests); medidor usa `remaining_freshness_s` autoritativo + conversão rad→graus; snapshot antes de disco em `nara_rgbd_mapping.py:save()` |

---

### 2.2 Tier 2 — Replays Offline, SLM/VLM Local, KV-Cache, Piloto YOLO11n e Malha 3D

#### Avaliação de Intenções PT-BR em Ollama Local Ao Vivo (`qwen2.5:3b`, `NARA_OLLAMA_NUM_CTX=8192`)

Hardware verificado: **AMD Ryzen 7 7700X + Radeon RX 9060 XT**, Ollama `v0.33.2`, `qwen2.5:3b` (`3.1B Q4_K_M`, `2,24 GiB` 100% residente em VRAM durante todas as chamadas, `0` recarregamentos de runner).

| Suíte de Avaliação (Sem Atuação Robótica) | Modelo | Baseline Histórico / C06 (04/12) | Pós-Remediação R01 (04/12) | Latência Medida (C06 Telemetria) | Escopo / Nota |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `tools/check_natural_intents.py` | `qwen2.5:3b` | `16/16` (`100,0%`) | **`16/16` (`100,0%`)** | p50 `651,64 ms` / p95 `1.726,10 ms` (aquec.); parada `0,12 ms` | Corpus PT-BR de refinamento (não cego) |
| `tools/check_manual_door_intents.py` | `qwen2.5:3b` | `14/16` (`87,50%`) | **`16/16` (`100,0%`)** | p50 `184,63 ms` / p95 `363,62 ms` / max `549,35 ms` | Micro-turnos restritos por schema |
| `tools/check_pull_consent_intents.py` | `qwen2.5:3b` | `16/17` (`94,12%`) | **`17/17` (`100,0%`)** | p50 `181,30 ms` / p95 `337,08 ms` / max `340,08 ms` | **`0` autorizações indevidas de tração** |
| `tools/check_table_intents.py` | `qwen2.5:3b` | `12/12` (`100,0%`) | **`12/12` (`100,0%`)** | p50 `1.086,80 ms` / p95 `1.787,67 ms`; router p50 `116,41 ms` | Duas etapas (router + tools) |
| **Agregado 4 Suítes Oficiais Primárias** | **`qwen2.5:3b`** | **`58/61` (`95,08%`)** | **`61/61` (`100,00%`)** | **`load_ms` p50 `1,30–1,45 ms` (0 recargas)** | **100% nas 4 suítes oficiais** |
| `tools/check_contextual_commands.py` | `qwen2.5:3b` | `12/13` (`92,31%`) | `12/13` seq. (`13/13` isolado) | p50 `904,47 ms` / p95 `1.594,06 ms` | 1 falha sequencial em corredor ordinal |
| `eval_multiturn_live.py` (anáfora viva) | `qwen2.5:3b` | `14/17` (`82,35%`) | **`15/17` (`88,24%`)** | p50 `963,70 ms` / p95 `1.491,06 ms`; router p50 `142,99 ms` | 2 casos residuais documentados em §3 |
| **Agregado Estendido (6 Suítes C06)** | **`qwen2.5:3b`** | **`84/91` (`92,31%`)** | **`88/91` (`96,70%`)** | **KV-cache `prompt_eval`: `8,1×` e `11,6×` mais rápido** | `208,33 -> 25,82 ms` (~2.400 tok); `289,01 -> 25,00 ms` (~1.630 tok) |

Comparativo arquivado entre modelos no mesmo corpus de 16 intenções naturais (`nara-sim/evidence/natural-intents-*.json`):
- `qwen2.5:3b` (tools nativas): **16/16** (`100,0%`), mediana `367,53 ms`, máximo `6.914,53 ms` (e router binário: `16/16` em `binary-dialogue-model.json`, router p50 `50,93 ms`, total p50 `474,89 ms`; `15/16` em `v4`, router p50 `52,61 ms`).
- `llama3.1:8b`: **12/16** (`75,0%`), mediana `641,18 ms`, máximo `4.990,81 ms`.
- `qwen3.5:2b`: **5/16** (`31,25%`), mediana `1.000,35 ms`, máximo `4.686,19 ms` (router binário: `13/16`, router p50 `105,42 ms`, total p50 `766,19 ms`).

#### Comparação Empírica de VLM e Consultor Externo (`n = 754` Inferências Registradas)

Agregação auditada de todos os logs de visão e consulta em `nara-sim/evidence/`:

| Provedor / Modelo | Modalidade | Amostras (`n`) | Mín (ms) | Mediana (ms) | p95 (ms) | Máx (ms) | Papel e Achados Verificados |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Ollama local `qwen3.5:2b` (`480×360`, `<=512` tok) | Visão (VLM) | `142` | `822,0` | **`3.168,5`** | `6.647,0` | `12.739,0` | Autonomia offline; assumiu fallback após esgotamento de cota ACP (`13,902 s` a frio / `3,114 s` aquecido) |
| Ollama local `qwen3.5:2b` | Chat / Outro | `20` | `1.380,0` | `1.713,0` | `2.586,0` | `2.801,0` | Modo residente compartilhado |
| Antigravity ACP `gemini-3.8-flash-low` (Nov) | Visão (read-only) | `443` | `4.535,0` | **`6.103,0`** | `9.100,0` | `29.773,0` | Consultor somente-leitura sem ferramentas motoras |
| Antigravity ACP `gemini-4-hydrogen-low` (Dez) | Visão (read-only) | `85` | `5.916,0` | **`7.512,0`** | `9.273,0` | `12.622,0` | Deriva silenciosa de modelo no provedor; `6.132 ms` / `8.270 ms` em recortes de porta |
| Antigravity ACP `gemini-4-hydrogen-low` (Dez) | Chat / Consultoria | `43` | `5.227,0` | `7.411,0` | `8.270,0` | `8.743,0` | Esgotamento real de cota registrado em `entry-room-advisor-20261203/diagnostic.json` |

Essa pirâmide de latência — abrangendo **mais de três ordens de grandeza** entre L0 (`0,0076 ms`), segurança LiDAR (`0,578–0,721 ms`), detecção geométrica de portas (`11,8–65,8 ms`), SLM local (`181–652 ms`) e VLM assíncrono (`3.169–7.512 ms`) — comprova quantitativamente por que VLM contínuo a 10–30 FPS é inviável e por que o controle motor deve permanecer desacoplado.

#### Piloto YOLO11n, Percepção RGB-D de Portas, Replays Geométricos e Malha 3D

- **Piloto YOLO11n de Portas (`Gate G2`, `DOOR_EVIDENCE_OK`):** Treinado em CPU (`PyTorch 2.5.1+cpu`, `Ultralytics 8.3.70`, `512 px`, `100` épocas, `248,43 s`, seed `42`) sobre `26` capturas ZED com rótulos fracos OpenCV. Embora a validação interna tenha atingido `mAP50 = 0,995`, a auditoria manual separada em `3` imagens do mesmo mundo (`4` portas anotadas, `IoU >= 0,5`, `conf >= 0,4`) obteve **`TP = 1, FP = 1, FN = 3` (`Precisão = 50,0%`, `Recall = 25,0%`, latência CPU `13,76–61,84 ms`)**. Esse resultado fundamenta a decisão arquitetural de que **caixas 2D isoladas nunca autorizam travessia**.
- **Calibração Geométrica de Portas (`edges` padrão independente de cor):** A transição de bordas externas para amostragem interna em `>= 3` alturas reduziu a sobre-estimativa do vão nominal de `~1,82 m` de `2,122 m` para **`1,805–1,809 m`** frontal (`1,850–1,853 m` oblíquo). Na reprojeção de bordas internas (`door-jamb-reprojection-20261203`), duas capturas RGB-D ao vivo atingiram **`20/20` acertos inner-rim** (erro mediano **`0,4 cm` e `0,8 cm`**; `0,7–1,1 cm` na segunda captura) contra apenas `7–9/20` outer-rim (erro `8,9–9,7 cm`), medindo **`1,756 m`** de faixa livre contínua. Na folha de vidro recuada (`focused-glass-surface-20261203`), o plano RANSAC ajustou `9.220` pontos centrais (`3.329` na fatia 3D), largura `1,532–1,537 m`, altura `1,799 m`, **`83,1%–99,2%` inliers**, vetando travessia mesmo quando `qwen3.5:2b` classificou tanto o vidro fechado quanto o vão aberto como "porta fechada".
- **Replays de Desempenho e Geometria Congelados:**
  - `limit_velocity` sobre replay dual-LiDAR de `730` pontos (`n = 200`): mediana **`0,578 ms`**, p95 **`0,803 ms`**, máx `1,020 ms`.
  - Seletor de fronteiras (`85` clusters, `initial-map.npz`): reduzido de `2.002,6 ms` (1 amostra prévia) para **`627,19–692,60 ms`** (~3× mais rápido no seletor).
  - RANSAC vertical + saliência do puxador (`n = 50`, `128` pts): mediana **`40,43 ms`**, p95 **`58,49 ms`**.
  - Estimador de orientação de tampo de mesa (`table-heading-comparison.json`): erro angular reduzido de **`15,88°` para `1,44°`** (e desvio lateral na borda da mesa em `approach-inputs.npz` reduzido de `+10,6 cm` para `0,3 cm` em B06).
  - Ablação óptica de auto-oclusão em 16 vistas (`209.920` amostras, `arm-projection-ablation.jsonl`): avatar completo = `7.272` superfície / `173` desconhecidas; ocultando antebraço+mão+dedos = **`0 / 0`** (`209.920/209.920` livres); inserindo caixa externa = **`6.195 / 2.902`** (veto preservado); projeção `stationary_arm_depth` (`4 mm`) explicou `5.578/7.272` retornos mantendo veto conservador (`2.664` desconhecidas).
  - Eliminação de falsos positivos de batentes como objetos (`B07`, `12/12` replays Gazebo `view-1..8.npz`, 6 seeds): **`0` falsos batentes** preservando integralmente `[object-1 mesa, object-2 cadeira, object-3 cadeira]`.
- **Malha 3D RGB-D & Gateway (`C02` + `R02` em arquivo real de 73 patches — `52.748` vértices, `86.346` triângulos na prévia, `302.302` triângulos arquivados):**
  - `GET /api/mapping/surface.json?annotations=true`: **`3.957.728 B` brutos → `836.529 B` gzip** (**razão `4,73×`**, redução de `78,9%` de banda); `10` consultas consecutivas com `If-None-Match` retornaram `HTTP 304 Not Modified` com **`0 B` de corpo em `0,575 ms` p50** (`1,68 ms` máx).
  - `GET /api/mapping/surface.ply` (ASCII `.PLY` triangulado re-ancorado pelo SLAM): **`3.390.495 B` brutos → `865.103 B` gzip** (**razão `3,92×`**) em **`190,85 ms`**.

---

### 2.3 Tier 3 — Ensaios Isolados no Gazebo Sim 8 + Nav2 / Bancada Física

| Ensaio Isolado (Tier 3) | Resultado Medido | Invariante Verificado | Artefato (SHA-256 prefixo) |
| :--- | :--- | :--- | :--- |
| Tração assistida sobre rodas em 7 trechos (folha passiva) | Abertura **`1,5859 m`** (`1,6478 m` pós-recolhimento), curso da cadeira `1,601 m`, **`6.702`** comandos do escritor final, `50,53 s` tração / `178,07 s` total | `0,0 m/s` antes de cada consentimento (`14/14`); pico **`3,03 N`** tração / **`7,855 N`** recolhimento; deslocamento no recolhimento **`< 0,001 mm`** (`3,54×10^-13 m`) | `glass-pull-first-fault-20261203/full-opening.json` (`4eabae4240`) |
| Porta motorizada com senha (`DoorRuntime` + junta Gazebo) | Senha incorreta **`0,0 m`**; senha válida **`1,75 m`** em **`9,039 s`** | `password_in_public_response = False` | `door-feedback-20261127/gazebo-device.json` (`e34ffa452a`) |
| Aproximação em 2 estágios ao puxador (TF medido) | `mission_status = succeeded`, `error_code = 0`, **`20` rotas distintas** (~`2,03 s` intervalo); erro final **`1,66 cm` / `0,0055 rad`** | Replanejamento contínuo com interpolação TF RTAB-Map | `handle-staging-scan-20261203/arrival-summary.json` (`b0faeb6b6c`) |
| Controle negativo de porta fechada | `passed = True`, `expected_opening_veto = True`, `nav_status = idle` | **`0` metas Nav2 despachadas**; `room_transition = None` | `ordinary-door-runtime-20261203/closed/run/result.json` (`631e5f3889`) |
| Validação de mundos SDF e XACRO (`nara-hmi:vision`) | **`6/6 PASS`**: `nara_door_lab.world` (`98` modelos), rigs de mesa (`7` modelos cada), URDF `default` (`15` links), `assistance` (`17` links), `knee_depth` (`19` links) | Clip `0,15–12,0 m` validado via `xacro` + `gz sdf -k/-p` | `g3-wave3-live-20261204/world-xacro-validation.json` |

---

### 2.4 Tier 4 — Sistema Completo Ao Vivo (HMI Compilada + Qwen + Nav2 + RTAB-Map + Gazebo)

#### Gate G3 Re-verificado e Aprovado em 04/12/2026 (`DEMO_EVIDENCE_OK`, 8/8 Critérios)

Na primeira execução de 04/12 (C08 `run1`), o sistema aprovou `7/8` critérios, mas reprovou `exploration_and_nav2` (`nav2_ros_status_4 = False`, 3 metas canceladas com `ros_status = 5`): o diagnóstico provou que `nara_exploration.py:_pose()` rejeitava qualquer TF acima de `1,00 s` sem janela de tolerância, enquanto o RTAB-Map a `1,0 Hz` (`Rtabmap/DetectionRate=1.0`) produzia intervalos reais de `1,09–1,31 s`. Com a correção de tolerância TF (`-0,25 s..+1,80 s`) e janela de *debounce* de `2 s`, a rodada sincronizada `run2-fixed` foi promovida para `nara-sim/evidence/cognitive-demo.json` (SHA-256 `bcc7e317ef`) e `nara-sim/evidence/cognitive-ui.json` (SHA-256 `68f60cf29d`), aprovando **8/8 critérios com `0,0 h` de defasagem temporal**:

| Critério Gate G3 (`tools/verify_demo_evidence.py`) | Resultado Medido em 04/12/2026 (Tier 4 Ao Vivo) | Status |
| :--- | :--- | :---: |
| `checks_all_true` | `metric_move=True`, `stop=True`, `vlm=True`, `exploration=True` | **PASS** |
| `metric_move_accuracy` | Solicitado `0,800 m` → odometria **`0,804 m`** (erro **`+4 mm`**), `motion_status='completed'`, Qwen `1.091,0 ms` (`router 76,96 ms`, `load_ms 0,96 ms`) | **PASS** |
| `stop_interruption` | Interrompeu comando de `2,00 m` em **`0,072 m`**, `latched=True`, latência HTTP **`1,94 ms`** (`0,00194 s`) | **PASS** |
| `sensors_reply_valid` | Resposta local Qwen fundamentada: *"Eu tenho sensores de Lidar, RGB-D do ZED e odometria das rodas."* | **PASS** |
| `exploration_and_nav2` | Deslocamento **`4,149 m`**, **`nav2_ros_status_4 = True`** (`NAV_STATUSES = [4]`, "Destino alcançado") | **PASS** |
| `vlm_ready` | `qwen3.5:2b` `state='ready'`, `visual_observation=True` (`latency_s = 3,336 s`) | **PASS** |
| `final_stop_stopped` | `final_stop.status = 'stopped'` | **PASS** |
| `ui_evidence_passed` | Playwright Chromium: `passed=True`, `login=True`, `graph_link=True`, **`0 page_errors`** | **PASS** |

#### Demais Marcos Tier 4 Verificados (Nov–Dez/2026)

| Ensaio Tier 4 Ao Vivo (HMI + Qwen + Gazebo) | Métricas Verificadas | Veredito | Artefato |
| :--- | :--- | :---: | :--- |
| Travessia de porta comum (`hmi-pitched`, 03/12) | Movimento `0,90 -> 0,938 m`; travessia em **`26,486 s`**, largura `1,805 m` / faixa livre `1,756 m`, **`1 EVENT_ROOM_TRANSITION`** (`region-1 -> region-2`) | **PASS** | `ordinary-door-runtime-20261203/hmi-pitched/run/result.json` |
| Porta com senha + Qwen + Nav2 (27/11) | Senha incorreta HTTP `409`; senha correta HTTP `202`; travessia `34,163 s`, `253/253` checagens válidas de junta (idade máx `0,178 s`) | **PASS** | `crossing-side-20261127/door-feedback-executor/run1/result.json` |
| Perda de feedback de porta em travessia (27/11) | Cancelamento Nav2 + resposta HMI em **`679 ms`**; frenagem de `1,488 m` para `1,531 m` (**`4,3 cm`**), `0` transições falsas | **PASS** | `crossing-side-20261127/door-feedback-loss/run2/result.json` |
| Senha + travessia + estacionamento em mesa (`stage4`, 03/12) | 3 turnos; alinhamento `0,5955 m` + FollowPath; erro final **`5,51 cm` / `0,99°`**; malha `71.265` triângulos; `knee_clearance` reportado inconclusivo | **PASS** | `furnished-room-table-hmi-20261203/stage4/run/result.json` |
| Aproximação ao puxador via HMI (`shared-live` / `settled`, 03/12) | `shared-live`: **`1,69 cm` / `0,0077 rad`** (`15` rotas); `settled-geometry`: **`1,682 cm` / `0,00438 rad`** (`at_handle` retido `11,72 s` em 50 amostras) | **PASS** | `handle-staging-scan-20261203/hmi-arrival-summary.json` |
| **3 vistas do puxador pós-Wave 3B (`run2`, 04/12)** | Vista #1 confirmada (`92` pts, `1/3`, `remaining=116,77 s`); Vista #2 Fisher-ótima alcançada via Nav2 (`fisher_info_gain=3,089`, `6,88°`, `ros_status=4`, **0 watchdog stall**); `/api/cognitive/explain` HTTP 200 íntegro; porém VLM local retornou `metric_conflict` na Vista #2 → guarda fail-closed reteve aproximação (`three_views=false`) | **PARCIAL (fail-closed)** | `handle-wave3-live-20261204/run2/result.json` |
| Throughput dual-MJPEG + API detecções (13/11) | Frontal `9,08–10,35 fps` (gap máx `332,1–384,7 ms`), secundária `22,18–22,82 fps`, CPU gateway `93,0–94,3%` de 1 núcleo, `/api/perception/detections` p50 `2,04–2,27 ms` | **PASS** | `demo-20261113/performance.json`, `door-lab-20261113/performance.json` |

### 2.5 Auditoria "Hipótese Inicial (Out/2026) vs Realidade Medida (Dez/2026)"

Para eliminar contradições documentais perante a banca avaliadora, a tabela abaixo registra explicitamente a **errata** entre hipóteses iniciais de projeto (outubro de 2026) e a **realidade medida** (dezembro de 2026):

| Alegação Antiga / Hipótese Inicial (Out/2026 — Superada) | Realidade Medida e Verificada (Dez/2026) | Referência de Evidência |
| :--- | :--- | :--- |
| *Errata (hipótese inicial superada):* segurança determinística que "garante matematicamente que a cadeira nunca colida, com latência < 20 ms" | **Nunca afirmar prova matemática de zero colisões:** `nara_safety.py` não é tempo real rígido (RTOS) e latências em software (`0,0076 ms` L0, `0,721 ms` LiDAR, `1,94 ms` HTTP) excluem frenagem mecânica física. Há 5 barreiras determinísticas fail-closed testadas empiricamente. | `nara_safety.py`, `pibic-benchmark-20261204` |
| *Errata (não implementado):* pilha "Qwen + Outlines instalado" / arquitetura Jev com inferência LLM em `~20–50 ms` na GPU | **`Outlines` não está instalado** e o sistema **não reproduz Jev/TypeSafe**. Usamos `qwen2.5:3b` via Ollama `tools` nativas + Pydantic strict (`confidence = null`), com mediana de `181–652 ms` (aquecido) e `load_ms` `1,44 ms` via KV-cache. | `ADR-006`, `docs/cognitive-demo-2026-11.md`, `C06.json` |
| *Errata (hipótese inicial superada):* resposta VLM garantida em `< 5 s` para desbloqueio de navegação | Sem garantia `< 5 s`: `qwen3.5:2b` local tem mediana `3,17 s` (p95 `6,65 s`, frio `11,7–13,9 s`) e Antigravity ACP tem mediana `6,10–7,51 s` (máx `29,77 s`). Por isso o VLM é estritamente assíncrono e acionado por eventos. | `metrics_catalog.json`, `A16.json` |
| *Errata (hipótese inicial superada):* detector YOLO universal para portas abertas/fechadas | Piloto YOLO11n sobre `26` capturas fracas obteve `P = 50%`, `R = 25%` em auditoria manual de 3 imagens. Em operação, o perfil padrão é `edges` independente de cor com validação métrica RGB-D obrigatória. | `door-training/evaluation.json`, `verify_door_evidence.py` |

---

## 3. Limitações Explícitas, Ameaças à Validade e Trabalhos Futuros

1. **Missão Integral da Porta de Vidro Ainda Não Fechada em Execução Única Ao Vivo:** Embora cada elo tenha evidência independente (tração em 7 trechos abrindo `1,6478 m` no Tier 3; aproximação ao puxador em `1,66–1,73 cm` nos Tiers 3–4; mascaramento de auto-oclusão com `59 -> 0` *bleed* e cadeia de custódia `3/3` em `125,0 s` no Tier 1/2), o encadeamento único ponta-a-ponta ao vivo permanece aberto. Em `handle-wave3-live-20261204/run2` (04/12), a Vista #2 Fisher-ótima foi alcançada sem stall, mas o VLM local `qwen3.5:2b` produziu `metric_conflict` e o sistema reteve corretamente a aproximação (`1/3` vistas, `three_views = false`).
2. **Transparência Óptica Real de Vidro e Defasagem do Arquivo Legado de Auto-Oclusão:** No Gazebo (`NARA_SIM_OPAQUE_DEPTH_APERTURES=1`), a folha de vidro retorna profundidade opaca, o que **não** valida vidro real transparente ou especular frente a LiDAR/RGB-D físicos. Adicionalmente, o arquivo legado de 03/12 (`glass-grip-stow-20261203/gap-coverage/rest.world`) foi gravado com a palma superdimensionada antiga (`0,04 m` / `r = 0,038 m`); após o alinhamento de `nara_self_geometry.py` ao URDF real (`0,005 m` / `r = 0,024 m`), é necessária uma nova captura Gazebo para revalidação histórica sem alertas de geometria legada.
3. **Piloto YOLO11n Limitado (`P = 50%`, `R = 25%`):** Treinado sobre apenas `26` capturas com rótulos fracos OpenCV e auditado em `3` imagens do mesmo mundo (`4` portas). Não há benchmark em câmera real nem em ambientes inéditos; requer dataset anotado por humanos com classes distintas (vão livre, folha opaca/vidro, puxador) e divisão rigorosa por cena.
4. **Corpora SLM de Desenvolvimento (Não Cegos) e 3 Casos Residuais:** Os 4 harnesses primários (`61/61`) foram usados iterativamente no refinamento de prompts e schemas — portanto não constituem *benchmark* cego *held-out*. No conjunto estendido de 6 suítes (`88/91`), persistem `3` casos de borda no `qwen2.5:3b` Q4_K_M: *"chega mais perto"* sem diálogo pendente emitiu `move_left 0,4 m` (motivando guarda direcional em `move_relative`), *"não essa, a outra"* degradou com segurança para pedido de esclarecimento, e a frase longa de corredor falhou em uma corrida sequencial (passando `13/13` isoladamente).
5. **Espaço para Joelhos Sob a Mesa (`knee_clearance`) Inconclusivo Ao Vivo:** Embora o fallback de borda alternativa e a fusão multi-pose passem em `5/5` cenários sintéticos/replay (Tier 1/2) e o sensor opcional `under_table_depth_camera` (`knee_depth`, `110°`, clip `12,0 m`) esteja validado em XACRO/SDF (`6/6`), nos ensaios ao vivo `stage4` o espaço sob o tampo permaneceu reportado como não medido por completo.
6. **Dependência, Latência e Governança do Consultor Externo (Antigravity ACP):** Além da latência elevada (`6,10–7,51 s` mediana), o provedor externo sofreu esgotamento real de cota em 03/12, mudou de modelo subjacente entre novembro (`gemini-3.8-flash-low`) e dezembro (`gemini-4-hydrogen-low`), e possui exclusões pendentes de sessão sem prova de retenção zero no provedor. O fallback automático para Ollama local mitiga indisponibilidade operacional, mas com menor acurácia visual em recortes difíceis de puxador (`1/3` reais em `handle-local-model-20261203`).
7. **Ausência de Ablação Multi-Seed Controlada e Validação Física / Humana:** Ainda não foi executada uma ablação multi-seed (`N >= 5` por condição) comparando VLM *event-driven* versus *keyframes* contínuos sobre trajetórias idênticas (chamadas VLM/min, CPU/RAM, taxa de sucesso), tampouco testes em cadeira de rodas NARA física (onde `BatteryState` ainda não é encaminhado pelo gateway e CPU do stream MJPEG atinge `93–94%` de 1 núcleo) ou avaliação humana com **NASA-TLX / SUS** mediante aprovação em comitê de ética.
8. **Escopo de Tempo Real e Hardware:** O protótipo opera em Linux desktop + Docker sem escalonador de tempo real rígido (RTOS); a plataforma aérea (drone) permanece fora deste recorte por ausência de protocolo definido.

### Trabalhos Futuros Prioritários (Roadmap Pós-G4)
1. **Ablação controlada multi-seed (`N >= 5`)** isolando VLM *event-driven* vs contínuo sob mesmas poses iniciais e seeds.
2. **Dataset humano multicenário de portas e puxadores** (incluindo câmera real ZED 2i e vidro real com fusão polarizada/ultrassom/toque).
3. **Fechamento ao vivo da missão completa da porta de vidro** com recaptura do URDF corrigido e filtro de confirmação geométrica na 2ª/3ª vista do puxador.
4. **Validação *sim-to-real* na cadeira NARA física** e protocolo de estudo com usuários (NASA-TLX / SUS).

---

## 4. Roteiro de Apresentação ao Professor e Banca PIBIC

O roteiro completo de arguição (14 slides cronometrados, protocolo de demonstração ao vivo com 3 níveis de contingência e banco de 12 perguntas mais difíceis da banca com respostas fundamentadas em código e JSONs) está mantido no cofre Obsidian em `Apresentacao-IC-Banca.md`. Abaixo está a síntese operacional para apresentação no laboratório ou banca:

### 4.1 Arco Narrativo Recomendado (15–20 min, 14 Slides)

| Bloco | Slides | Duração | Foco Científico e Evidência Chave |
| :--- | :---: | :---: | :--- |
| **Motivação e Arquitetura** | 1–3 | 0:00–3:45 | Pergunta PIBIC; por que LLM/VLM não entra no loop de 30 Hz (pirâmide `0,0076 ms` vs `3.169–7.512 ms`); arquitetura em 3 camadas e Dono Único dos Atuadores (`ADR-005`, `ADR-006`). |
| **Segurança e Cognição** | 4–6 | 3:45–8:15 | 5 barreiras ortogonais; resultados red-team C03 (`571 -> 0` pixels fantasma, clock/TF fail-closed); evolução `qwen2.5:3b` (`61/61`, KV-cache `8,1×–11,6×`); percepção event-driven Tier-0 e `SurfaceMesh` (`4,73×` GZip, `.PLY`). |
| **Casos Complexos** | 7–10 | 8:15–14:00 | Generalização AST (`7/7`, perfil `edges`, piloto YOLO11n honesto `P=50%/R=25%`); porta com senha (`26,5–34,2 s`), mesa (`5,51 cm`), puxador (`1,66–1,73 cm`); auto-oclusão (`7.272 -> 0` sem braço) + tração 7 trechos (`1,648 m`, `3,03 N`); HMI GIPAR e `CognitiveExplainBanner`. |
| **Síntese, Limites e Demo** | 11–14 | 14:00–20:00 | Tabela estratificada Tier 1–4 (`1.104` testes, G3 `8/8`); limitações francas (incluindo `handle-wave3-live-20261204/run2`); demonstração ao vivo (3 min) + roadmap do artigo. |

### 4.2 Coreografia da Demonstração Ao Vivo (3 min) e Contingência em 3 Níveis

- **Pré-voo (T−15 min):** Conferir branch `AULO-LLM`, subir `bash run_cognitive_demo.sh`, confirmar `/api/state`, `NARA_AI_ENABLED=1` e enviar uma pergunta de aquecimento (*"Quais sensores você tem?"*) para fixar `qwen2.5:3b` em VRAM (`keep_alive: 10m`, eliminando cold-start de `~4,2 s`).
- **Ato 1 (0:00–0:40):** Seleção 3D GIPAR (`lab_panorama.jpg`) → `/operacao` → mostrar 2 streams MJPEG, overlay SVG de batentes, mapa SLAM, `CognitiveExplainBanner` e abrir `/langgraph` em aba paralela.
- **Ato 2 (0:40–1:25):** Diálogo seguro sem atuação (*"Quais sensores você tem?"*, *"Quantas portas você vê?"*, *"não ande para frente"*) comprovando recusa determinística (`0 m`) e rastreamento dos nós no `LangGraphView`.
- **Ato 3 (1:25–2:15):** Acionar **Liberar controle** (apontar ACK de `epoch`) → *"ande 0,8 metros"* (odometria `~0,804 m`) → *"ande 2 metros"* seguido imediatamente de *"frear"* ou **Parar**, comprovando interrupção em milissegundos e trava `estop = True`.
- **Ato 4 (2:15–3:00):** Abrir **Malha RGB-D** (`SurfaceMeshView`, modos RGB/Elevação/Confiança e exportação `.PLY`) e demonstrar `DoorAccessPanel` (senha fora do chat) ou breve trecho de exploração + **Parar**.
- **Protocolo de Contingência (Regra: zero debug ao vivo):**
  - *Fallback Nível 1 (Ollama sob sobrecarga):* priorizar consulta de sensores, parada determinística, malha 3D e exibir evidência gravada da travessia.
  - *Fallback Nível 2 (instabilidade Gazebo/RTAB-Map):* alternar em `<10 s` para artefatos auditados (`nara-sim/evidence/g3-wave3-live-20261204/run2-fixed/`, `ordinary-door-runtime-20261203/`, `glass-pull-first-fault-20261203/`).
  - *Fallback Nível 3 (sem Docker/GPU):* slides de reserva com capturas verificadas (`cognitive-hmi.png`, `hmi-operacao-desktop.png`, `hmi-langgraph-desktop.png`) e tabelas SHA-256 de `pibic-benchmark-20261204/`.

---

## 5. Referências Cruzadas — Repositório e Grafo Obsidian (`NobleNARA-HMI`)

### 5.1 Artefatos no Cofre Obsidian (`/home/aulo/ObsidianVault/Projetos-IA/NobleNARA-HMI/`)

| Artefato Obsidian | Papel no Fechamento do Gate G4 |
| :--- | :--- |
| `Projetos-IA/NobleNARA-HMI/Artigo-PIBIC-NobleNARA.md` | Manuscrito científico PIBIC completo (formato SBC/IEEE-BR) derivado das tabelas estratificadas Tier 1–4. |
| `Projetos-IA/NobleNARA-HMI/Apresentacao-IC-Banca.md` | Guia integral de defesa à banca (14 slides, roteiro de demo ao vivo com 3 fallbacks e Top 12 perguntas difíceis). |
| `Projetos-IA/NobleNARA-HMI/Dificuldades-e-Solucoes-Engenharia.md` | Catálogo aprofundado de falhas físicas/arquiteturais preservadas e suas soluções (C03, C05, RTAB-Map TF, auto-oclusão, vidro, RPP cusp). |
| `Projetos-IA/NobleNARA-HMI/ADRs/ADR-005-percepcao-oportunista-com-captura-vinculada-ao.md` | **ADR-005:** Percepção oportunista com captura congelada vinculada ao lugar e fila limitada. |
| `Projetos-IA/NobleNARA-HMI/ADRs/ADR-006-conversa-local-por-ferramentas-tipadas-e.md` | **ADR-006:** Conversa local por ferramentas tipadas (`qwen2.5:3b`) e execução com dono único dos atuadores. |
| `Projetos-IA/NobleNARA-HMI/ADRs/ADR-007-consultor-hibrido-acp-com-contingencia-local.md` | **ADR-007:** Consultor Híbrido ACP com Contingência Local Determinística e Unificação de Cache KV (`num_ctx=8192`). |
| `Projetos-IA/NobleNARA-HMI/ADRs/ADR-008-malha-rgbd-por-patches-ancorados-no-slam.md` | **ADR-008:** Malha RGB-D por Patches Ancorados no SLAM com Arquivo Gzip, Decimação Coerente, `ETag`/`304` e Exportação `.PLY`. |
| `Projetos-IA/NobleNARA-HMI/ADRs/ADR-009-percepcao-agnostica-e-intertravamentos-de-portas.md` | **ADR-009:** Percepção Agnóstica a Cenário (`edges`/RGB-D, cadeia de custódia multivista, auto-geometria) e Intertravamentos Multimodais de Portas e Tração Assistida (`AssistedDoorFSM`). |
| `Projetos-IA/NobleNARA-HMI/ADRs/ADR-010-telemetria-cognitiva-explicavel-e-benchmark-pibic.md` | **ADR-010:** Telemetria Cognitiva Explicável (`GET /api/cognitive/explain` read-only), Ciclo de Vida `lifespan`, Guardrails AST e Benchmark PIBIC Reprodutível. |
| `Projetos-IA/NobleNARA-HMI/README.md` & `Projetos-IA/README.md` | MOC do projeto e Hub Central do cofre conectando todas as notas com `0` órfãs e `0` wikilinks quebrados. |

### 5.2 Artefatos e Verificadores no Repositório (`noblerobotics_hmi`)

- `GATES.md` — Contrato executável dos Gates G1–G4.
- `PRODUCT.md` — Visão do produto reconciliada com o estado verificado em 04/12/2026.
- `docs/estudo-portas/sintese-evidencias-dezembro-2026.md` — Reconciliação detalhada das evidências experimentais de 02–04/12/2026.
- `nara-sim/evidence/pibic-benchmark-20261204/pibic_tables.md` e `metrics_catalog.md` — Tabelas reprodutíveis e catálogo SHA-256 de 34 artefatos estratificados por Tier.
- Comandos reprodutíveis de auditoria:
  - `bash tools/run_ci_local.sh --all` (`FULL_INTEGRATION_CI_OK` / `CI_LOCAL_ALL_OK`)
  - `bash tools/verify_cognitive_tests.sh` (`COGNITIVE_TESTS_OK` — `1.308` rápidos + `1` auditoria lenta de corpus no Tier 2.2 = **`1.309` testes Python** + `10` testes Rust em 05/12/2026)
  - `python3 tools/verify_door_evidence.py` (`DOOR_EVIDENCE_OK`)
  - `python3 tools/verify_demo_evidence.py` (`DEMO_EVIDENCE_OK` — 8/8 critérios ativos + 8/8 arquivo congelado)
  - `python3 tools/verify_g4_closure.py` (`G4_CLOSURE_OK`)

---

## 6. Adendo Verificado — 05/12/2026 (Ciclo Autônomo de Hardening `001`–`007`, Núcleo Rust, Mundos Gazebo PBR e Benchmarks Pós-Treino `nara-pilot`)

Este adendo consolida as entregas verificadas em **05/12/2026** na branch `AULO-LLM`, mantendo integralmente a estratificação epistêmica (Tiers 1–4) e todos os limites físicos declarados na Seção 3 (nenhum teste unitário ou offline substitui validação física em cadeira real ou ensaio ao vivo no Gazebo).

### 6.1 CI Integrado Completo (`FULL_INTEGRATION_CI_OK`) e Hardening Adversarial (Planos `001`–`007`)

Todos os planos executados do ciclo autônomo (`plans/001`–`005` e `plans/007`; `plans/006` enfileirado para o próximo treino v2 no Colab Ultra) passaram por revisões adversariais independentes em 5 eixos com `VERDICT: APPROVE`:

- **Tier 1 / CI Unificado (`bash tools/run_ci_local.sh --all` → `CI_LOCAL_TIER1_OK`, `CI_LOCAL_TIER2_OK`, `CI_LOCAL_ALL_OK`):** **`1.309` testes Python** (`1.308 passed, 1 deselected` rápidos via `verify_cognitive_tests.sh` — `19` de generalização/PIBIC em `9,74 s` + `1.289` suíte rápida deduplicada em `83,08 s` — somados a `1` auditoria lenta de vazamento de corpus no Tier 2.2; **`+113` testes** sobre `1.196` em 04/12, `0` falhas, `0` warnings de depreciação), **`10/10` testes Rust** (`cargo test` em `0,00 s`, `0` avisos `cargo clippy -- -D warnings`), e Frontend CI (`node` offline unit PASS, ESLint `0`, `tsc -b --noEmit` `0`, `vite build` **`1,44 s`**, `dist/assets/index-*.js` **`357,36 kB`** / `115,89 kB` gzip com *lazy-loading* de `three.module` `704,69 kB` / `182,48 kB` gzip, `SurfaceMeshView` `19,29 kB`, `LangGraphView` `9,07 kB` e `ArchitecturePage` `4,29 kB`; remoção de `roslib`, `ws` e `@types/ws`, eliminando `33` pacotes e `0` advisories). `PIBIC_BENCHMARK_OK` (`6/6`), `EVIDENCE_CATALOG_OK` (`34`), `DOOR_EVIDENCE_OK` (`P=50%`, `R=25%`) e `DEMO_EVIDENCE_OK` (`8/8` ativo + `8/8` congelado) permaneceram íntegros.
- **Resumo dos Planos `001`–`004`:** (i) **Plano `001`** eliminou *train-serve skew* de `<world_state>` em `backend/agent/intent.py` (`num_ctx=4096` para `nara-pilot*`, `open_measured -> 'open'`, `done_reason=='length'`, remoção da armadilha verbal `"Posso parar a 1,5 m..."`, `pending_offer` de 1 turno, fechamento de bypass EN em `graph.py` e XSS em `_render_3d_html`); (ii) **Plano `002`** endureceu o gateway (`NARA_HMI_SESSION_KEY >= 32 B`, revogação `JTI` atômica `0o600` com cache `st_ino`, validação `Origin`, guarda de bomba de dimensões PIL em `/api/login-face`, fim do deadlock AB-BA em `backend/robots.py`, limites de visualizadores `16`/câmera e `32`/`/ws`, headers ASGI, loopback `127.0.0.1` sem auth); (iii) **Plano `003`** fortaleceu `AssistedDoorFSM` (`offer_user_choice` bloqueado com `arm_deployed=True`, `RELEASING_ARM -> VETOED`), moveu `adapter.request()` e `navigation.snapshot()` para fora de locks críticos com rechecagens TOCTOU de `assisted_traction` e fechou caminhos `NaN`/`LinAlgError` *fail-closed*; (iv) **Plano `004`** removeu senha em texto plano do `GlobalStore`, adicionou banner inline de parada travada com botão único `"Liberar controle"`, `AbortController` + Retry/Cancel no chat, `<PanelErrorBoundary>` isolando a barra E-Stop e melhorias WCAG 2.1 AA preservando `fotodaporta.jpg` e `selection/*`.

### 6.2 Núcleo Nativo Rust (`native/nara_fast_core`), Simulação Web Leve (Plano `007`) e Mundos Gazebo PBR

- **Núcleo Nativo Rust (`native/nara_fast_core` + `core/fast_kernels.py`, `ADR-012`):** `cdylib` Rust (`edition 2021`) de **`332 KB`** com **0 crates externos** e compatibilidade **`GLIBC_2.35`**, ligado via `ctypes` (com fallback Python/NumPy bit-a-bit idêntico e zero imports de LLM/HTTP) a `nara_safety.py`, `core/safety_bridge.py`, `nara_mapping.py` e `nara_navigation.py`. Acelerações verificadas em contêiner Docker (Tier 1/2): `filter_lidar_scan` **`3,2×`**, `swept_collision_min_clearance` **`9,3×`**, `swept_box_collision` **`18,1×`**, `rgbd_voxel_project` **`15,5×`** e `footprint_batch_free` **`126,0×`**, com portabilidade direta para a NARA física em **NVIDIA Jetson Orin AGX ARM64** (`https://github.com/GIPAR/noblenara`, `RUSTFLAGS="-C target-cpu=cortex-a78ae"`).
- **Simulação Web Leve (Plano `007`):** Cache LRU de 64 entradas para decimação de `SurfaceMesh` (`_patch_seq`/`_restore_epoch`); liberação de `MappingService.lock` em operações pesadas de I/O/TF/CV com isolamento por geração; codificação MJPEG adaptativa apenas com visualizadores ativos + `_CameraStreamingResponse` sem vazamentos (`MAX_CAMERA_VIEWERS=16`) + `ETag`/`304` em `/api/perception/detections`; redução de `camera_user` de `800×800@30 Hz` (`57,6 Mpx/s`) para `480×360@10 Hz` (`1,73 Mpx/s`, **`33×` mais leve**) + Hokuyo `<visualize>false</visualize>` (mantendo ZED 2i `640×480@15 Hz` e LiDARs intactos); no frontend, `document.hidden` + equivalência estrutural (**0 re-renders/s ociosos** em `<App />`), WebGL sob demanda via `invalidate()` (**0% GPU ociosa**, `ACESFilmicToneMapping` + modo Shaded/Flat), mapa 2D HiDPI com chevron direcional e `frontend/src/i18n/messages.ts` bilíngue tipado.
- **Upgrade Arquitetural dos Mundos Gazebo (`Claude Opus 5.5 High`):** `nara_research.world` (`101,6 -> 403,8 KB`) e `nara_door_lab.world` (`147,4 -> 477,9 KB`) atualizados com **32 texturas PBR procedurais (`1,12 MB`)** e **308 elementos visuais sem colisão** (`shadows=false`, `0` luzes pontuais extras). Verificações: diff XML de física **idêntico byte a byte** em todas as colisões/elos/juntas/plugins; `gz sdf -k` válido nos 2 mundos; `44/44` testes Docker (`+7` novas regressões em `test_door_lab_world.py`, incluindo guardrail PBR OGRE2 para batentes); **`12/12` vistas OGRE2 `DoorVisionDetector (edges)` em A/B concordando em `<= 1 cm`**.

### 6.3 Resultados Medidos Pós-Treino (`nara-pilot-q8` & `nara-pilot-q4`, Tier 2 — Ollama Local)

Os modelos `nara-pilot-q8` (`Q8_0`, 4,3 GB) e `nara-pilot-q4` (`Q4_K_M`, 2,5 GB), treinados por SFT+DPO BF16 LoRA a partir de `Qwen/Qwen3-4B-Instruct-2507` no Google Colab Ultra, foram avaliados no Ollama local sob duas baterias (com `LMA` corrigida para avaliar apenas turnos de prosa, eliminando a inflação de turnos JSON que elevava `qwen2.5:3b` de `0,83%` para `70,0%–98,54%`):

| Benchmark / Modelo (Tier 2 — Ollama Local) | `JSV` (%) | `JGA` Geral (%) | `PT-BR` / `EN-US` / `CS` (%) | `TRA` (%) | `MWMA` (%) | `LMA` Honesta (%) | `FGR` (%) $\downarrow$ | Latência `p50 / p95` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 Held-Out (`N=480`)** — `qwen2.5:3b` (Livre / GBNF) | `70,0 / 98,5` | `22,50 / 27,92` | `20,0–26,3 / 24,0–27,0 / 30,0–42,5` | `19,4 / 24,6` | `26,5 / 29,5` | `0,83 / 0,83` | `37,29 / 50,85` | `281,2 / 284,9` (`p50`) |
| **v1 Held-Out (`N=480`)** — **`nara-pilot-q8`** (`Q8_0`) | **`100,0`** | **`99,38`** | `99,17 / 99,50 / 100,0` | **`98,51`** | **`100,0`** | **`100,0`** (`119/119`) | **`0,00`** | `755,3 / 1.213,5` |
| **v1 Held-Out (`N=480`)** — **`nara-pilot-q4`** (`Q4_K_M`) | `99,79` | **`99,17`** | `98,33 / 100,0 / 100,0` | `97,01` | `99,40` | `99,16` | **`0,00`** | `674,6 / 1.612,5` |
| **`unseen_v2` Zero-Leakage (`N=200`)** — `qwen2.5:3b` (Livre / GBNF) | `71,0 / 98,5` | `29,0 / 39,0` | `25,0–34,0 / 32,5–41,3 / 35,0–55,0` | `25,9 / 33,3` | `28,1 / 39,1` | `2,13 / 4,26` | `40,0 / 40,0` | `269,8 / 251,2` (`p50`) |
| **`unseen_v2` Zero-Leakage (`N=200`)** — **`nara-pilot-q8`** | `99,0` | **`88,5`** | `85,0 / 93,75 / 85,0` | `74,07` | **`90,62`** | `73,47` | `25,0` | `633,5 / 1.376,1` |
| **`unseen_v2` Zero-Leakage (`N=200`)** — **`nara-pilot-q4`** | `99,0` | **`88,5`** | `84,0 / 93,75 / 90,0` | `74,07` | `84,38` | **`75,00`** | **`15,0`** (`0%` EN/CS) | **`578,2 / 1.048,1`** |

- **Divulgação Científica & Significância:** A auditoria do Plano `005` identificou `99,2%` de sobreposição de cláusulas nucleares no v1 `test_blind.jsonl`; no benchmark verdadeiramente inédito `unseen_v2` (`N=200`, SHA-256 `c5e71a4d...`, `0` n-gramas >=5 palavras compartilhados, comandos de 2–7 palavras), `nara-pilot-q8` alcançou **`+59,5 pp`** em `JGA` sobre `qwen2.5:3b` livre (IC 95% `[+52,5; +66,0]`, McNemar $p=3{,}01\times 10^{-36}$, `119` FT-only vs. `0` base-only) e **`+49,5 pp`** sobre GBNF ($p=9{,}52\times 10^{-27}$), sem diferença estatística entre `q8` e `q4` ($\Delta=0{,}0\text{ pp}$, $p=1{,}0000$). A queda honesta de `~10,8 pp` (`99,38% -> 88,5%`) e o `FGR` residual de `15–25%` (vs. `40,0%` base) comprovam por que os intertravamentos determinísticos Python+Rust seguem estritamente obrigatórios e motivam a geração do corpus v2 (`plans/006-regenerate-leak-free-dataset-v2.md`).
- **Novos Artefatos no Cofre Obsidian (`05/12/2026`):** `ADRs/ADR-012-nucleo-rust-nara-fast-core-e-simulacao-web-leve.md` e `Sessoes/2026-12-05 - improve-loop-rust-gazebo-opus-e-benchmark-nara-pilot.md`.

---

## 7. Adendo Verificado — 06/12/2026 (Portabilidade Sim-to-Real para `GIPAR/noblenara` Ottobock B400 / Jetson AGX Orin 64 GB — Fase 1 e Preparação de Fase 2)

Este adendo registra as entregas verificadas da **Fase 1 de portabilidade *sim-to-real*** na branch `AULO-LLM` e a preparação arquitetural da **Fase 2**, mantendo rigorosamente a estratificação epistêmica (Tiers 1–4) e **sem alegar validação física na cadeira real** (etapa condicionada aos 4 estágios de bancada com E-stop físico e lastro morto).

### 7.1 Resultados Medidos da Fase 1 de Portabilidade (Tier 1 & Tier 2 Offline)

A auditoria do repositório físico `GIPAR/noblenara` (`origin/development@174db6c` e `origin/IoT-PedroPSS@7244382`) foi convertida em cinco componentes verificados e aprovados em **3 revisões adversariais independentes (`VERDICT: APPROVE`)**:

- **Perfil Unificado `sim` vs. `real_chair` & Build ARM64 (`core/robot_profile.py`, `run_jetson.sh`, `native/nara_fast_core/build_arm64.sh`, `nara-sim/docker/Dockerfile.jetson-arm64`):** resolve de forma *fail-closed* `ROS_DOMAIN_ID` (`0 -> 77`), `use_sim_time` (`True -> False`), propriedade única de `/noblenara/cmd_vel` na base física (`actuation_owner = 'base_nav2'`), QoS Best Effort para ZED 2i (`NARA_RGBD_RELIABLE=0`), suporte ao RPLiDAR A2M12 único 360° montado invertido (`rpy="0 3.14 3.14"`, `R_zz < 0` + `LaserScanBoxFilter` ~`31%` `NaN`s + veto de ré cega `single_lidar_reverse_blocked`), telemetria real de bateria (`/noblenara/battery_status` a `1 Hz`, tratando `percentage == 0.0` em packs `>= 21,0 V` como `"Sem dados"` sem fabricar `0%`), guarda `_HAS_RTABMAP_MSGS` para `slam_toolbox` (`/map`), e compilação nativa ARM64 do núcleo Rust (`-C target-cpu=cortex-a78ae`).
- **Política *Propor-e-Confirmar* (`node_motion_gate`), *Shadow-Mode* (`--shadow`) e Portas MQTT (`backend/mqtt_doors.py`):** no replay de validação sobre `unseen_v2` (`N = 200`), ativar `NARA_CONFIRM_MOTION=1` reteve `120/120` movimentos propostos por `nara-pilot-q4` (**`0/200 = 0,0%`** de movimento unilateral, reduzindo OOD False-Go unilateral de **`10%` para `0%`**, `0/20`) e `121/121` em `nara-pilot-q8` (**`0/200 = 0,0%`**), com invalidação *fail-closed* (`scene_changed`) em deriva `>= 0,5 m` ou `>= 0,35 rad`, troca de mapa ou E-stop. Em `--shadow`, 100% do tráfego DDS/MQTT de atuação é bloqueado com auditoria endurecida em JSONL (`O_NOFOLLOW | O_NONBLOCK`, `0600`, `allow_nan=False`). O adaptador opcional `backend/mqtt_doors.py` integra o protocolo `nara/porta/+/{anuncio,status,resposta}` (`IoT-PedroPSS`) sem dispensar checagem métrica da passagem.
- **Pacote de Patches Upstream & Suíte Expandida:** `docs/real-chair-patches/` entrega `01-esp32-safety-floor.patch` (E-stop NF `GPIO19`, `MOTOR_EN LOW`, clamp `±0,35 m/s` / `±0,50 rad/s`, watchdog `300 ms`, reconexão micro-ROS, `BatteryState.percentage = NAN`) e `02-jetson-ekf-tf-nav2-services.patch` (EKF sem yaw inválido, TFs `imu_link`/`zed_camera_link`, Nav2 `0,35 m/s` + `collision_monitor` poligonal + remoção de `BackUp` cego, ZED `humble-v5.1.0` + FastDDS UDPv4), validados com `git apply --check` (`PATCH_APPLY_CHECK_OK`), `check_motor_outputs.py` (`38.025` combinações), ASan/UBSan e ativação real do `behavior_server` Jazzy. A suíte cognitiva expandiu para **`1.531 passed, 1 deselected`** (`+171` novos testes, `COGNITIVE_TESTS_OK`, `CI_LOCAL_ALL_OK`), mantendo `10/10` testes Rust e `0` warnings no frontend.

### 7.2 Validação na Simulação de 6 Salas, Lacunas Físicas Remanescentes e Preparação de Fase 2

- **Cobertura da Simulação de 6 Salas (`nara_research.world` + `nara_door_lab.world`):** o ambiente de `1.008 m²` valida em simulação 6 ambientes funcionais (Sala de Aula `101`, Cozinha/Copa `102`, Lab GIPAR `103`, Convivência `104`, Rampas NBR 9050 `105` de `~4°` vs `~12°` + degraus de `12 cm`, Banheiro `106` com porta estreita de `0,70 m` `< 0,80 m`), 7 portas articuladas e 4 avatares humanos estáticos.
- **Limitações Físicas Explícitas (6 Lacunas Sim-to-Real Ainda Abertas):** permanecem não comprovados em hardware real — e exigem *rosbags* da ZED 2i + bancada em cavaletes (`CHECKLIST-BANCADA-OTTOBOCK-B400.md`) — (1) dinâmica real de pneus e freios eletromagnéticos da B400 (*coast* vs. frenagem a `0,35 m/s` `<= 0,30 m`), (2) transparência/especularidade óptica real de vidro e iluminação natural, (3) ruído acústico de corredor no microfone/STT, (4) queda de tensão da bateria 24 V VRLA sob pico de corrente (*brownouts*), (5) medição física com trena de `imu_link`/`zed_camera_link` e substituição da bateria do RTC da Jetson, e (6) compilação/orçamento térmico TensorRT FP16 na GPU Ampere da Orin 64 GB.
- **Resultados Medidos da Fase 2 (Tier 1/2 Offline, Ollama Ao Vivo e Simulação 6 Salas — 06/12/2026):**
  - **Simulação 6 salas ao vivo & Playwright Real-Chair HMI E2E (`data/eval/sim_6room_live_e2e.json`):** `tools/verify_6room_gazebo_live.py` confirmou no `nara_research_sim` ao vivo `6` salas (`101`–`106`), `7/7` portas articuladas (`9/9` juntas finitas), `4` avatares, `30` tópicos ROS 2 (`19/19` obrigatórios), `/clock` monotônico (`453` amostras, `dt = 0,904 s`), RGB `640×480` (`var = 2.282,9`), profundidade registrada (`85,18%` válidos), LiDAR/TF íntegros e `DoorVisionDetector (edges)` em **`119,55 ms`** (`--network none --read-only`); `tools/check_real_chair_hmi_e2e.cjs` aprovou **`4/4` cenários Playwright Chromium** (`sim`, `real_chair + confirm_motion`, `real_chair + shadow_mode`, `EN` i18n) em `3,03 s` com **`0` `page_errors` / `0` `console_errors`**, botões de confirmação `51,2 px`, pílula superior `Modo sombra` (`.chat-stop-banner = 0`), contraste hover WCAG AAA **`12,32:1`**, `0` chamadas de atuação UI e HTTP `409` em *shadow-mode*.
  - **Percepção v2 Open-Vocab / Segmentação + Fusão Geométrica RGB-D (`data/eval/perception_v2_benchmark.json`, Tier 1/2 offline 1-thread CPU):** em **4 suítes de cenas 3D sintéticas calibradas (offline)**, o interior de máscara em `nara_open_vocab_perception.py` reduziu o MAE de profundidade sob oclusão (`12` cenas) de **`313,06 cm`** (`YOLOX-s` bbox legado, pureza `0,3017`, `91,7%` 3D) para **`0,01 cm`** (pureza `1,000`, `100,0%` 3D); rampas NBR 9050 (`12` cenas sintéticas, incl. descendentes `-8,33%` e `-12,0%`) atingiram **`0,009%`** MAE de inclinação e **`100,0%`** acurácia/rejeição de negativos; corrimãos RGB-D (`6` corrimãos + `8` negativas sintéticas incl. parede plana com *dropouts* `NaN` estéreo) alcançaram **`100,0%` P/R/F1** (`0,88 cm` MAE, `8/8` rejeições); e passabilidade de portas (`7` larguras `0,65–1,20 m` + `3` cenários vidro/pessoa sintéticos) obteve **`100,0%`** (`0,0 cm` MAE, **`authorizes_motion_always_false = True`**). Separadamente, nos **3 *fixtures* reais gravados no Gazebo (`.npz`)**, mediu larguras `1,809 m` (`door_inner_jamb_rgbd.npz`), `1,860 m` / `1,867 m` (`door_oblique_jamb_rgbd.npz`) e **`0` portas abertas** (*fail-closed* em vidro fechado) em `frontal_glass_door_rgbd.npz`, com latências reais em CPU 1-thread de `42,55 ms` (`yolo11n.pt`), `115,99 ms` (`yolox_s.onnx`) e **`21,75 ms` (`45,98 FPS`)** na fusão completa; `tools/export_yoloe_tensorrt.sh` prepara exportação FP16 na Orin 64 GB (compilação GPU pendente do Estágio 3).
  - **Avaliação Ollama Ao Vivo `nara-pilot-v2` em 6 Salas / 7 Portas (`data/finetune/nara_pilot_test_6room_v2.jsonl`, `N = 140`, zero-leakage SHA-256 `b6bf03f335...`):** sobre `eval_6room_v2_{q4_raw,q4_gated,v2q4_gated}.json` (`num_ctx = 4096`), `nara-pilot-q4` raw obteve `JGA = 70,71%`, `LMA = 53,03%`, `FGR = 41,67%` (`25/60`); com Grounding Gate v2 (`27` bloqueios) passou a `JGA = 86,43%`, `FGR = 5,00%`; e **`nara-pilot-v2-q4` + Gate v2** (`14` bloqueios) atingiu **`JSV = 97,14%`**, **`JGA = 87,86%`** (`+17,14 pp` vs. `q4` raw, $p = 3{,}47\times 10^{-4}$), **`MWMA = 100,0%`**, **`LMA = 77,94%`** ($p = 1{,}01\times 10^{-3}$), **`FGR = 5,00%`** (`-36,67 pp`, $p = 4{,}77\times 10^{-6}$), **`100,0% JGA / 0,0% FGR`** em `real_chair_safety` e **`0,0%`** de movimento unilateral sob `NARA_CONFIRM_MOTION=1` (`p50 = 662,0 ms`). *Nota de transparência:* a avaliação local `nara-pilot-v2-q4` usa o Modelfile v2 calibrado (`FROM nara-pilot-q4`) combinado ao Grounding Gate v2 sobre os pesos `nara-pilot-q4`; o re-treino QLoRA/BF16 de novos pesos v2 sobre o pacote expandido (`+126` SFT / `+46` DPO) executa em GPU via `tools/finetune/NARA_Pilot_Colab_Ultra_FineTuning.ipynb`.
- **Documentação Consolidada:** `docs/guia-sim-para-cadeira-real.md`, `docs/real-chair-patches/README.md` e nota atômica no cofre Obsidian `Projetos-IA/NobleNARA-HMI/Arquitetura-Sim-para-Cadeira-Real.md`.
