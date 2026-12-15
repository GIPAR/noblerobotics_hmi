# Síntese e Reconciliação das Evidências Experimentais — Dezembro de 2026 (02–04/12/2026)

- **Escopo:** Atualização documental oficial de `docs/estudo-portas/`, reconciliando o hiato entre o último registro consolidado em 27/11/2026 (`698` testes em `continuidade-e-faixa-de-travessia.md` / `door-feedback-executor`) e o conjunto integral de evidências verificadas de **02/12 a 04/12/2026** (**`1.104` testes**, benchmark PIBIC reprodutível, auditoria adversarial C03/C05 + remediação R01/R02, avaliação Ollama ao vivo, e execuções ao vivo no Gazebo Sim 8).
- **Branch:** `AULO-LLM` (base `ffd33e761d2702421cb65f326b8060b765dd0d48`, `main` e `development` intocadas).
- **Regra Epistêmica:** Toda métrica abaixo é transcrita diretamente dos artefatos arquivados em `nara-sim/evidence/` e classificada explicitamente por nível de validação (**Tier 1** unitário/contrato, **Tier 2** replay/SLM sem atuação, **Tier 3** Gazebo isolado, **Tier 4** HMI compilada + Qwen + Gazebo ao vivo). Resultados negativos, falhas preservadas e limitações residuais são registrados integralmente.

---

## 1. Evolução da Suíte Automatizada e Saúde de Engenharia (`698 → 855 → 1.104` Testes)

Entre 27/11 e 04/12/2026, a cobertura automatizada no contêiner isolado `nara-hmi:vision` (`--network none --read-only`) cresceu em **+406 testes**, eliminando integralmente os 2 avisos de depreciação do FastAPI (`@app.on_event("startup")` migrado para `@asynccontextmanager lifespan` em `nara_web_server.py`):

| Data | Marco Experimental | Testes (`pytest`) | Falhas | Warnings | Duração | Fonte Verificada (SHA-256 prefixo) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 27/11/2026 | Executor de feedback de porta com senha | `698` | `0` | `2` | — | `nara-sim/evidence/crossing-side-20261127/door-feedback-executor/tests-final.log` |
| 27/11/2026 | Consentimento HMI para porta de vidro | `700` | `0` | `2` | `18,46 s` | `nara-sim/evidence/glass-hmi-consent-20261127/tests.log` (`b8369d01a9`) |
| 02/12/2026 | Inventário de entrada em cômodo | `710` | `0` | `2` | — | `nara-sim/evidence/room-entry-inventory-20261202/tests-acceptance.log` |
| 03/12/2026 | Par de inspeção de porta (aberta vs vidro) | `720` | `0` | `2` | `15,25 s` | `nara-sim/evidence/door-inspection-pair-20261203/suite-final.log` |
| 03/12/2026 | Reaquisição de porta após aproximação | `750` | `0` | `2` | — | `nara-sim/evidence/door-reacquire-after-approach-20261203/suite.log` |
| 03/12/2026 | Filtro automático de inventário mobiliado | `800` | `0` | `2` | — | `nara-sim/evidence/glass-entry-inventory-20261203/automatic-furnished-inventory-filter/run/suite-refinement.log` |
| 03/12/2026 | Faixa de abertura no despacho (`aperture`) | `820` | `0` | `2` | `28,67 s` | `nara-sim/evidence/door-aperture-at-dispatch-20261203/suite.log` (`69d23d4232`) |
| 03/12/2026 | Pacote atual de porta e folga local do puxador | `845 → 850` | `0` | `2` | — | `door-current-packet-20261203/suite.log`, `handle-local-clearance-20261203/suite.log` |
| 03/12/2026 | Preflight do puxador e retentativa de vista | `855` | `0` | `2` | `30,85–43,04 s` | `handle-preflight-live-20261203/suite-verified.log` (`918b62c27d`) |
| **04/12/2026** | **Pós-Wave 2 + Wave 3B (R01/R02 + Live Fixes)** | **`1.104`** | **`0`** | **`0`** | — | `bash tools/verify_cognitive_tests.sh` (`COGNITIVE_TESTS_OK`) |

Verificações paralelas confirmadas em 04/12/2026:
- **Frontend CI:** `npm run lint` (`0` erros, `0` warnings), `npm run typecheck` (`0` erros), `npm run build` (`2,59 s`), `node --test tools/test_assistant_events.cjs tools/test_speech_service.cjs` (`2/2 PASS`).
- **Generalização sem Hardcoding (`nara-sim/tests/test_generalization_invariants.py`):** **7/7 PASS** em `3,88 s` (75 módulos de produção Python sem coordenadas/nomes de salas/regras HSV padrão; 17 módulos de segurança/geometria com `0` imports de LLM/VLM/HTTP).

---

## 2. Consolidação dos Ensaios de 02–03/12/2026 (88 Diretórios de Evidência)

Entre 02 e 03/12/2026, 88 subdiretórios foram gerados em `nara-sim/evidence/` cobrindo cinco frentes experimentais críticas que antes constavam apenas no diário Obsidian:

### 2.1 Portas Comuns, Faixa Livre RGB-D e Reprojeção de Bordas Internas (Tiers 2–4)
- **Medição de faixa contínua (`ordinary-door-runtime-20261203/`):** Com câmera elevada a `1,60 m` e inclinação padrão de `0,10 rad` (`NARA_SIM_OPAQUE_DEPTH_APERTURES=1`), o sistema mediu **`1,756 m`** de faixa livre contínua sobre o vão de `1,805–1,809 m`.
  - **Tier 4 (`hmi-pitched/run/result.json`, SHA-256 `80ad811dfa`):** Pedido `"Ande 90 centímetros em frente."` percorreu `0,938 m`; pedido `"Pode atravessar a porta à minha frente?"` concluiu travessia via HMI compilada + Qwen + RTAB-Map + Nav2 em **`26,486 s`**, registrando **`1 EVENT_ROOM_TRANSITION`** (`region-1 -> region-2`, largura `1,805 m`).
  - **Tier 3 controle negativo (`closed/run/result.json`, SHA-256 `631e5f3889`):** Folha simulada fechada resultou em `expected_opening_veto = True`, `nav_status = idle`, `nav_token = 0` (**`0` metas Nav2**).
- **Reprojeção de bordas internas vs externas (`door-jamb-reprojection-20261203/live-inner-replay.log`):** Em duas capturas RGB-D ao vivo (`01.npz` idade `0,467 s`; `02.npz` idade `0,698 s`), a reprojeção interna (*inner-rim*) obteve **`20/20` acertos** em ambos os batentes (erro mediano **`0,4 cm` e `0,8 cm`** no quadro 1; **`0,7 cm` e `1,1 cm`** no quadro 2) contra apenas `7–9/20` na borda externa (*outer-rim*, erro `8,9–9,7 cm`), confirmando **`1,756 m`** de vão livre.

### 2.2 Folha de Vidro Recuada e Separação Sensor vs Semântica (Tiers 2–3)
- **Ajuste RANSAC da folha de vidro (`focused-glass-surface-20261203/slab-replay.log`):** `9.220` pontos centrais de profundidade (`3,275–3,300 m`) e `3.329` pontos na fatia 3D ajustaram um plano vertical de largura **`1,532–1,537 m`**, altura `1,799 m`, com **`83,1%–99,2%` de inliers**, bloqueando travessia (`0` metas Nav2) e disparando a oferta de auxílio / aproximação ao puxador na HMI.
- **Achado crítico de confiança semântica:** No mesmo diagnóstico, `qwen3.5:2b` classificou **tanto o vidro fechado quanto o vão aberto como "porta fechada"**, reforçando empiricamente que a transitabilidade física deve depender exclusivamente de geometria RGB-D/LiDAR/mecanismo, jamais da resposta textual de um VLM.

### 2.3 Estacionamento em Dois Estágios em Mesa Mobiliada (Tiers 2 e 4)
- **Orientação do tampo (`furnished-room-table-hmi-20261203/table-heading-comparison.json`, SHA-256 `2fa10a6a3d`):** Substituir PCA cru por alinhamento de envoltória reduziu o erro de normal da borda de **`15,88°` para `1,44°`** sobre o mesmo tampo RGB-D gravado.
- **Filtragem por costmap (`table-costmap-20261203/replay.json`):** Em distâncias de afastamento de `0,18 / 0,33 / 0,43 m`, os candidatos SLAM (`30 / 22 / 22`) filtraram para `0 / 0 / 14` poses livres no costmap; `table-bay-ranking-20261203/replay-fixed.json` validou `20` candidatos de baia.
- **Execução completa HMI (`stage4/run/result.json`, SHA-256 `0d0385628e`):** Senha incorreta HTTP `409` → senha válida HTTP `202` → travessia de porta → estacionamento em dois estágios (`EVENT_TABLE_ALIGNED` a `0,5955 m` restantes) atingindo `terminalPose = [5,337; -0,156; -1,548]` frente à meta `[5,3309; -0,2107; -1,5652]` (**erro `5,51 cm` / `0,99°`**), malha acumulada de **`71.265` triângulos** e aviso explícito de que o espaço para joelhos ainda não havia sido medido por completo.

### 2.4 Aproximação Centimétrica ao Puxador e Preservação de Falha de TTL (Tiers 3–4)
- **Aproximação em estágios bem-sucedida (03/12):**
  - **Tier 3 isolado (`handle-staging-scan-20261203/arrival-summary.json`, SHA-256 `b0faeb6b6c`):** `mission_status = succeeded`, `20` rotas distintas (~`2,03 s` de intervalo), erro final **`1,66 cm` / `0,0055 rad`**.
  - **Tier 4 HMI (`handle-staging-scan-20261203/hmi-arrival-summary.json`, SHA-256 `54423c3077`):** `mission_status = succeeded`, `15` rotas distintas (~`2,03 s`), erro final **`1,69 cm` / `0,0077 rad`**.
  - **Retenção pós-chegada (`handle-arrival-context-20261203/settled-geometry-summary.log`):** Erro final **`1,682 cm` / `0,00438 rad`** (estacionário `0,00697 rad`), estado `at_handle` mantido por `11,72 s` em `50` amostras.
- **Falha preservada que motivou a Cadeia de Custódia (`handle-preflight-live-20261203/recovered-context/result.json`, SHA-256 `e85f24d4f9`):** Sob TTL estático de `120 s`, a Vista #1 expirou enquanto o robô deslocava-se para a Vista #3 (`three_views = false`), motivando diretamente a implementação da cadeia de custódia limitada (`120 s` entre vistas / `240 s` teto total) na Wave 2.

### 2.5 Auto-Oclusão do Braço, Geometria de Repouso e Tração Assistida em 7 Trechos (Tiers 2–3)
- **Folga dedo-coxa na pose de repouso:** Corrigida de interseção (`-42,5 mm` frontal / `-39,7 mm` traseiro) para folga positiva (`+51,2 mm` / `+34,2 mm`).
- **Ablação óptica de 16 vistas (`glass-grip-stow-20261203/arm-projection-ablation.jsonl`, SHA-256 `cc2b591d23`, `209.920` amostras):**

| Condição Experimental (16 Vistas Gazebo) | Tolerância (m) | Livres | Superfície | Desconhecidas | Status Resultante |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gap-coverage` (avatar completo) | `0,000` | `202.475` | `7.272` | `173` | `near_observed_surface` |
| `gap-coverage` (projeção `stationary_arm_depth`) | `0,004` | `205.562` | `1.694` | `2.664` | `near_observed_surface` (veto conservado) |
| `gap-coverage-external` (avatar + caixa externa) | `0,000` | `193.389` | `13.453` | `3.078` | `near_observed_surface` |
| `gap-coverage-external` (projeção `0,004 m`) | `0,004` | `196.466` | `7.847` | `5.607` | `near_observed_surface` (obstáculo preservado) |
| `gap-forearm-optical-control` (sem antebraço/mão/dedos) | `0,000` | **`209.920`** | **`0`** | **`0`** | **`observed_free`** (prova causa óptica) |
| `gap-forearm-external-control` (sem braço + caixa externa) | `0,000` | `200.823` | **`6.195`** | **`2.902`** | `near_observed_surface` (caixa bloqueada) |

- **Tração assistida sobre rodas em 7 trechos (`glass-pull-first-fault-20261203/full-opening.json`, SHA-256 `4eabae4240`, Tier 3):** Abertura **`1,5859 m`** no 7º trecho e **`1,6478 m`** após soltura/recolhimento; curso da cadeira `1,601 m`; `6.702` comandos emitidos pelo escritor final independente; velocidade `0,0 m/s` antes de cada um dos `14` turnos de consentimento; pico de força **`3,03 N`** na tração e **`7,855 N`** no recolhimento; deslocamento durante o recolhimento **`3,54×10^-13 m`** (`< 0,001 mm`); tempo de tração `50,53 s` (`178,07 s` total); `door_motor = False`, `human_biomechanics_validated = False`.
- **Fallback de cota externa e recorte local (`entry-room-advisor-20261203/`, `handle-local-model-20261203/`):** Quando o Antigravity ACP esgotou cota (`JSONDecodeError` com aviso de 106 caracteres), o fallback automático para `qwen3.5:2b` local analisou a entrada em `13,902 s` (frio) e `3,114 s` (aquecido). Em recortes locais de puxador (`3` reais + `3` controles negativos deslocados), `qwen3.5:2b` acertou `1/3` reais e `0/3` falsos positivos (`1,81 s`/recorte), enquanto `qwen3-vl:2b` produziu `0` JSONs válidos.

---

## 3. Evidências da Rodada de 04/12/2026 — Benchmarks, Red-Team C03, Ollama e Gazebo Ao Vivo

### 3.1 Benchmark Reprodutível PIBIC e Catálogo Estratificado (`nara-sim/evidence/pibic-benchmark-20261204/`)
Gerado deterministicamente por `tools/run_pibic_benchmark.py` e `tools/export_evidence_catalog.py`:
- **Catálogo de proveniência (`metrics_catalog.json`):** `34` artefatos verificados por SHA-256 (`Tier 1 = 6`, `Tier 2 = 13`, `Tier 3 = 4`, `Tier 4 = 11`, incluindo `2` artefatos de falha preservados), `62` documentos Markdown indexados e `152` diretórios de evidência varridos (`0` arquivos ilegíveis).
- **Resultados offline determinísticos (`benchmark_report.json`, SHA-256 `6534a3a819`, `6/6 PASS`):**
  1. **L0 E-Stop:** `200/200` (`100,0%`), `0` chamadas LLM, p50 `0,0076 ms` / p95 `0,0116 ms` / p99 `0,0253 ms`.
  2. **Safety & Interlocks (`721` pts LiDAR):** `16/16` vetos preservados (`0` falsas aprovações), p50 `0,7208 ms` / p95 `0,9020 ms` / p99 `0,9408 ms`.
  3. **Handle Multi-View & Tier-0 Queue:** `3/3` vistas retidas em `125,0 s` (vs `2/3` TTL estático), `6/6` controles negativos rejeitados, `50/50` preempções com reembolso de orçamento, p50 `0,0047 ms` / p95 `0,0062 ms` / p99 `0,0167 ms`.
  4. **Kinematic Self-Occlusion Masking:** Falsas superfícies de *bleed* reduzidas de **`59 → 0`** (`64/64` livres recuperados), `4/4` controles negativos vetados (`0` liberações falsas), p50 `6,328 ms` / p95 `6,746 ms` / p99 `6,840 ms`.
  5. **Table Free-Slot & Alternate-Edge Fallback:** `4/4` layouts rotacionados, `5/5` cenários de fallback (`0` seleções ocupadas, fail-closed quando todas as bordas bloqueadas), p50 `29,115 ms` / p95 `47,173 ms` / p99 `47,277 ms`.
  6. **Multi-Turn Anaphora & Veto Boundaries:** `3/3` anáforas + `16/16` limites de veto preservados (`100%` rejeição de cena obsoleta e `0` movimento pré-consentimento).

### 3.2 Auditoria Adversarial Red-Team (C03), Revisão Cruzada (C05) e Remediação (R01/R02)
- **Descoberta C03 (19 probes em Docker `--read-only`, `ROS_DOMAIN_ID=223`):** Apesar de `277` testes de segurança passarem em `27,20 s`, o auditor quebrou `INV2`, `INV3` e `INV4` (enquanto `INV1` e `INV5` passaram limpos):
  - **INV2:** `nara_self_geometry.py` modelava palma com `+35 mm` de deslocamento e `+14 mm` de raio face a `occupant_arm.xacro:43`, gerando **`571` pixels fantasma de ar** que ocultaram `169/169` pixels de um suporte externo `20×20×4 mm` e reduziram falsamente `absence_ratio` (`0,103 -> 0,071`); Case C falhava aberto com `<8` pixels interiores; guarda de silhueta testava só o link mais próximo `k*`.
  - **INV3:** `ManualPullAdapter.read_measurements()` ecoava `op['scene']` sem ler `node.mapping` (mantendo `0,04 m/s` após troca de mapa/relocalização); `begin_manual_grip()` burlava `AssistedDoorFSM` não-terminal após `confirm_release()`; `_validate_scene()` aceitava teleporte de `5 m` com `navigation_token = None`.
  - **INV4:** `SafetyNavigationBridge` deixava `NARA_SAFETY_REQUIRE_ODOM_TF=0` por padrão, falhava aberto com `ros_clock_ns <= 0`, aceitava scans sem timestamp após o relógio iniciar e não validava finitude/norma unitária de TF; `run_unified.sh` omitia `NARA_USE_SIM_TIME=1`.
- **Descoberta C05 (466 pontos de lock auditados):** `8` bloqueadores — crash React em `CognitiveExplainBanner.tsx`, `3` deadlocks AB-BA (`node.lock <-> adapter.lock`, `adapter.lock <-> session.lock`, `nav.lock <-> mapping.lock`), `TypeError` silencioso em `_perception_queue_snapshot()`, descarte de `4` estágios proativos em `LLMService.ts`, falso-verde em `HandleFreshnessMeter.tsx` sob `chain_of_custody`, e I/O em disco sob `mapping.lock`.
- **Remediação verificada (R01 + R02):** Todos os `10` bloqueios C03 e `8` bloqueadores C05 corrigidos e revalidados em Docker (`385` testes direcionados com `-W error::DeprecationWarning` + suíte global `1.104` testes / `0` warnings; `phantom_air_pixels = 0`; troca de mapa derruba tração para `0,0 m/s` com `assistance_interrupted`; `npm run lint`/`typecheck`/`build` limpos; SSR React 19 + Chromium `4/4` suítes PASS).

### 3.3 Avaliação Ollama Ao Vivo (`qwen2.5:3b`, `num_ctx = 8192`) e Benchmark de Malha 3D (C02)
- **Ollama ao vivo (`nara-sim/evidence/wave3-eval-20261204/` + reexecução pós-R01):**
  - 4 suítes oficiais primárias: **`58/61` (`95,08%`) em C06 → `61/61` (`100,00%`) pós-R01** (`check_natural_intents 16/16`, `check_manual_door_intents 16/16`, `check_pull_consent_intents 17/17` com `0` falsas autorizações, `check_table_intents 12/12`).
  - Agregado estendido (6 suítes C06): **`84/91` (`92,31%`) → `88/91` (`96,70%`)** (`eval_multiturn_live 15/17`; `check_contextual_commands 12/13` sequencial / `13/13` isolado).
  - **Estabilidade de VRAM e KV-cache:** `qwen2.5:3b` residente em `2,24 GiB` de VRAM (`0` recargas em 26 chamadas), `load_ms` p50 **`1,44 ms`** (vs `4.198,20 ms` a frio), aceleração de `prompt_eval_ms` de **`8,1×`** (`208,33 ms -> 25,82 ms`) e **`11,6×`** (`289,01 ms -> 25,00 ms`).
  - **Smoke Playwright na HMI compilada (C06):** `5` rotas auditadas, `0` erros de página, `0` erros/warnings/404 nas `4` rotas autenticadas (`/operacao`, `/langgraph`, `/codigo`, `/robos`), `0 px` overflow mobile (`390×844`), `10` nós `.graph-state` renderizados.
- **Benchmark da malha 3D RGB-D no gateway (C02, arquivo real de 73 patches — `52.748` vértices, `86.346` triângulos prévia, `302.302` arquivados):**
  - `GET /api/mapping/surface.json?annotations=true`: `3.957.728 B -> 836.529 B` gzip (**`4,73×`**, `-78,9%` de banda); `10` consultas `If-None-Match` retornaram `HTTP 304` (`0 B`) em **`0,575 ms` p50** (`1,68 ms` máx).
  - `GET /api/mapping/surface.ply`: `3.390.495 B -> 865.103 B` gzip (**`3,92×`**) em **`190,85 ms`**.

### 3.4 Execuções Ao Vivo no Gazebo Sim 8 em 04/12/2026 (Tier 4)
1. **Gate G3 Sincronizado (`g3-wave3-live-20261204/run2-fixed/` → `cognitive-demo.json` + `cognitive-ui.json`) — APROVADO `8/8` (`DEMO_EVIDENCE_OK`):**
   - `run1` (C08) falhou exclusivamente em `exploration_and_nav2` (`7/8`, `nav2_ros_status_4 = False`) devido ao corte rígido de `1,00 s` em `nara_exploration.py:_pose()` diante dos intervalos de `1,09–1,31 s` do RTAB-Map a `1 Hz`.
   - Após ampliar a tolerância para `-0,25 s..+1,80 s` com *debounce* de `2 s`, `run2-fixed` atingiu **8/8 PASS** (`0,0 h` skew): movimento `0,800 m -> 0,804 m` (`+4 mm`), parada HTTP **`1,94 ms`** interrompendo `2,00 m` em `0,072 m` (`latched = True`), exploração **`4,149 m`** com **`nav2_ros_status_4 = True`** (`NAV_STATUSES = [4]`), VLM `qwen3.5:2b` `ready` (`3,336 s`), parada final `stopped`, e Playwright `0 page_errors`.
2. **Ensaio Ao Vivo de 3 Vistas do Puxador (`handle-wave3-live-20261204/run1` → `run2`) — Progresso Parcial Honesto:**
   - Em `run1` (C07), dois bloqueios ao vivo impediram o despacho da Vista #2: ausência de `NARA_USE_SIM_TIME=1` em `tools/start_table_navigation_test.sh:55` (rejeitando `100%` de scans/odom) e contenção de `nav.lock` durante `inspection_candidates()` em `backend/agent/manual_door.py:299` (causando stall de `5,18 s` e `gateway_watchdog_latched`).
   - Ambos os bloqueios foram corrigidos antes de `run2`: em `run2`, a Vista #1 foi confirmada (`closed-door-e4bac2cfdf26`, `92` pts, `1/3`, `remaining = 116,77 s / 120 s`), a Vista #2 Fisher-ótima foi despachada e alcançada pelo Nav2 com **zero stall de watchdog** (`fisher_info_gain = 3,089`, incidência `6,88°`, setor `left`, `ros_status = 4`), e `GET /api/cognitive/explain` respondeu `HTTP 200` com `authority_independent = True` em todos os marcos.
   - **Limitação residual preservada:** Na Vista #2 (`view-3`, `stamp_s = 36,626`), o VLM local `qwen3.5:2b` terminou com `measured_handle = false` e `retry_skipped_reason = "metric_conflict"` (`has_conflict = true`, `count = 1/3`, `remainingFreshness = 98,921 s`). A guarda fail-closed **reteve corretamente a aproximação final** (`passed = false`, `three_views = false`), impedindo movimento sem corroboração de 3 vistas.

---

## 4. Limitações Explícitas e Pendências Abertas após 04/12/2026

- **Fechamento ao vivo da porta de vidro ponta-a-ponta:** Resolver o conflito métrico do VLM local na 2ª vista do puxador (`handle-wave3-live-20261204/run2`) para exercitar ao vivo a janela `120 s -> 240 s` de cadeia de custódia, aproximação, preflight com URDF atualizado, pegada, tração assistida, soltura e travessia em execução única.
- **Recaptura do arquivo de auto-oclusão com o URDF atual:** Substituir `glass-grip-stow-20261203/gap-coverage/rest.world` (gravado com a palma legada de `r = 0,038 m`) por nova captura com a palma corrigida (`r = 0,024 m` em `occupant_arm.xacro:43`).
- **Vidro real, dataset humano de portas e espaço de joelhos ao vivo:** Validar sensores físicos contra vidro transparente, construir dataset anotado por humanos para substituir o piloto YOLO11n (`P = 50%`, `R = 25%`), e exercitar `under_table_depth_camera` (`knee_depth`) em cenário mobiliado ao vivo.
- **Ablação controlada multi-seed e hardware real:** Executar ablação `N >= 5` (VLM event-driven vs contínuo), testes cegos *held-out* de intenções PT-BR (incluindo guarda direcional em `move_relative` para *"chega mais perto"*), integração na cadeira NARA física e avaliação NASA-TLX/SUS.

---

## 5. Remissões Documentais

- Relatório científico e de fechamento do Gate G4: `docs/relatorio-ic-g4-2026-12.md`
- Estado reconciliado do produto: `PRODUCT.md`
- Contrato de Gates: `GATES.md`
- Tabelas e catálogo SHA-256: `nara-sim/evidence/pibic-benchmark-20261204/pibic_tables.md`, `nara-sim/evidence/pibic-benchmark-20261204/metrics_catalog.md`
- Registros anteriores da série de portas: `docs/estudo-portas/README.md`, `docs/estudo-portas/continuidade-e-faixa-de-travessia.md`
