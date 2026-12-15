# NOBLENARA HMI — AULO-LLM

Interface GIPAR preservada, integrada a Gazebo Harmonic (ROS 2 Jazzy), Nav2, RTAB-Map RGB-D, orquestração cognitiva local (`LangGraph` + Ollama `nara-pilot-q8`/`q4` ou `qwen2.5:3b` + VLM `qwen3.5:2b`), núcleo nativo em Rust (`native/nara_fast_core`) e seleção 3D de robôs por perfis persistentes. A atuação por IA é habilitada explicitamente via `NARA_AI_ENABLED=1` (mantendo parada inicial travada e segurança física independente da IA).

## Estado Verificado — 05/12/2026 (`AULO-LLM`)

- **CI Integrado Completo (`FULL_INTEGRATION_CI_OK`):** `bash tools/run_ci_local.sh --all` (`CI_LOCAL_ALL_OK`) com **`1.309` testes Python** (`1.308` rápidos via `bash tools/verify_cognitive_tests.sh` + `1` auditoria lenta de vazamento de corpus no Tier 2.2, `0` falhas, `0` warnings de depreciação), **`10/10` testes Rust** (`cargo test` / `0` avisos `cargo clippy -- -D warnings`), Frontend CI (`0` erros ESLint/TypeScript, `vite build` em `1,44 s`, `dist/assets/index-*.js` de `357,36 kB` / `115,89 kB` gzip com *lazy-loading* de `three.module`, `SurfaceMeshView`, `LangGraphView` e `ArchitecturePage`), `PIBIC_BENCHMARK_OK` (`6/6`), `EVIDENCE_CATALOG_OK` (`34` entradas), `DOOR_EVIDENCE_OK` (`P=50%`, `R=25%` — piloto limitado) e `DEMO_EVIDENCE_OK` (`8/8` ativo + `8/8` congelado).
- **Hardening Adversarial (Planos `001`–`007`):** 7 planos executados e aprovados em revisões adversariais independentes (5 eixos, `VERDICT: APPROVE`), cobrindo runtime/UX do chatbot bilíngue (`nara-pilot`), segurança e concorrência do gateway FastAPI, invariantes *fail-closed* de `SafetyNavigationBridge`/`AssistedDoorFSM`, confiabilidade/acessibilidade WCAG 2.1 AA do frontend, integridade de avaliação *fine-tuning* (`unseen_v2`) e otimização de simulação web leve.
- **Núcleo Nativo Rust (`native/nara_fast_core` + `core/fast_kernels.py`):** biblioteca `cdylib` de `332 KB` com **0 crates externos** (`GLIBC_2.35`), acelerações verificadas em Docker de **`3,2×` a `126,0×`** frente a NumPy/Python (`filter_lidar_scan` `3,2×`, `swept_collision_min_clearance` `9,3×`, `swept_box_collision` `18,1×`, `rgbd_voxel_project` `15,5×`, `footprint_batch_free` `126,0×`), portável diretamente para a NARA física em **NVIDIA Jetson Orin AGX ARM64**.
- **Mundos Gazebo PBR (`Claude Opus 5.5 High`):** `nara_research.world` (`403,8 KB`) e `nara_door_lab.world` (`477,9 KB`) enriquecidos com **32 texturas PBR procedurais (`1,12 MB`)** e **308 elementos visuais sem colisão** (`shadows=false`, `0` luzes extras), preservando física XML idêntica byte a byte (`gz sdf -k` válido e `12/12` vistas OGRE2 `DoorVisionDetector (edges)` concordando em `<= 1 cm`).
- **SLM Especializado (`nara-pilot-q8` / `nara-pilot-q4`, SFT+DPO sobre `Qwen/Qwen3-4B-Instruct-2507`):** avaliado localmente via Ollama no conjunto *held-out* v1 (`N=480`: `JGA 99,38%` / `99,17%`, `FGR 0,00%`, `LMA` honesta apenas em prosa `100,0%` / `99,16%`) e no novo benchmark independente **zero-core-leakage** `nara_pilot_test_unseen_v2.jsonl` (`N=200`, `0` n-gramas >=5 palavras compartilhados: **`JGA 88,5%`** para ambos vs. `29,0%` livre / `39,0%` GBNF em `qwen2.5:3b`, McNemar $p=3{,}01\times 10^{-36}$, expondo honestamente lacuna OOD de `~10,8 pp` e `FGR` residual de `15–25%` que reforça a obrigatoriedade dos intertravamentos determinísticos Python+Rust e motiva o Plano `006`).
- **Documentação Principal:**
  - [Visão de produto reconciliada (05/12/2026)](PRODUCT.md)
  - [Relatório científico Gate G4 e adendo 05/12/2026](docs/relatorio-ic-g4-2026-12.md)
  - [Dossiê de Fine-Tuning Colab Ultra e Benchmarks `nara-pilot`](docs/estudo-chatbot-finetuning-colab.md) · [Pipeline `tools/finetune/`](tools/finetune/README.md)
  - [Seleção 3D, arquitetura atual e documentação do código](docs/interface/README.md)
  - [Executar a aplicação unificada](docs/unified/RUN.md) · [Arquitetura e responsabilidades](docs/unified/ARCHITECTURE.md) · [Validação e limites](docs/unified/VALIDATION.md)
  - [FASE 2: metas Nav2 e travessia de portas RGB-D](docs/phase2-navigation-doors.md) · [Demonstração cognitiva NARA](docs/cognitive-demo-2026-11.md)
  - [Estado histórico do projeto — 16/10/2026](docs/revisao-2026-10-16/RELATORIO.md) · [Explicação detalhada do código](docs/revisao-2026-10-16/CODIGO.md) · [Pesquisa sobre VLMs e avaliação](docs/revisao-2026-10-16/PESQUISA-VLM.md)
  - [Tutorial da interface original (legado)](docs/unified/README-legacy.md)

O gateway FastAPI atende a NARA simulada local. Outros robôs podem usar perfis ROSBridge e web_video_server com tópicos configuráveis. A entrada é `backend/app.py`; `backend/main.py` permanece como importação de compatibilidade, não como servidor independente de reconhecimento.

```bash
npm ci --prefix frontend
npm run build --prefix frontend
# Com a imagem base nara-sim:jazzy disponível:
docker build -f nara-sim/docker/Dockerfile.unified -t nara-hmi:jazzy .
bash nara-sim/tools/start_research_stack.sh
```

HMI: http://localhost:8000

Os relatórios HTML/PDF e o índice de blocos são gerados localmente e ficam fora do Git.
O build gera `docs/interface/code-map.json`. Para gerar o PDF da interface e o
relatório completo da revisão, sem iniciar ROS ou Gazebo:

```bash
npm exec --prefix frontend -- playwright install chromium
node tools/render_interface_report.cjs
node tools/render_research_review.cjs
```

Saídas: `docs/interface/arquitetura-interface.pdf` e
`docs/revisao-2026-10-16/relatorio.pdf`. As fontes Markdown e os geradores são versionados.

O robô inicia com parada travada. NARA_AI_ENABLED=0 mantém a atuação LLM/VLM pausada; a segurança continua independente da interface. Leia o guia de execução para reutilizar os mapas existentes e configurar os modelos e perfis opcionais.

As instruções anteriores à unificação estão preservadas em [README histórico](docs/unified/README-legacy.md). Elas documentam outra arquitetura e não devem ser combinadas com a inicialização atual.

Modo cognitivo e resultados medidos: [demonstração NARA](docs/cognitive-demo-2026-11.md) e [relatório científico Gate G4](docs/relatorio-ic-g4-2026-12.md). Iniciar: `bash run_cognitive_demo.sh` ou `./run_unified.sh` (com `NARA_AI_ENABLED=1` e `NARA_LLM_MODEL=nara-pilot-q8` ou `qwen2.5:3b`).

*Marcos históricos preservados (novembro/2026):*
- Atualização de percepção (14/11/2026, época dos `495` testes): [batentes, inventário aberto e caixa por RGB-D](docs/estudo-portas/batentes-e-objetos-observados-2026-11-14.md).
- Estudo de portas (14/11/2026, época dos `508` testes): [rota por poses observadas e contato antecipado](docs/estudo-portas/aproximacao-por-poses-e-contato-antecipado.md).
- Síntese consolidada (dezembro/2026): [síntese de evidências dezembro 2026](docs/estudo-portas/sintese-evidencias-dezembro-2026.md).

> **Escopo de Segurança:** Todas as validações documentadas ocorrem em simulação física (Gazebo Sim 8 / ROS 2 Jazzy) e suítes offline/unitárias; não constituem certificação física ou clínica para transporte humano em cadeira de rodas real.
