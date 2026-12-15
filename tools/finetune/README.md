# Pipeline de Fine-Tuning Bilíngue (`nara-pilot`) — Google Colab Ultra → GGUF → Ollama

Este diretório reúne o contrato canônico de prompt/ferramentas, o gerador determinístico de datasets **zero-leakage** (**PT-BR + EN + Code/Mode-Switch**), o notebook de treinamento para **Google Colab Ultra** (`Unsloth` BF16 LoRA SFT + DPO), os `Modelfile`s verificados para o **Ollama (`0.33.2+`)** e o avaliador cego com testes estatísticos pareados para o artigo PIBIC.

---

## 1. Arquivos do Pipeline

| Arquivo | Função |
| :--- | :--- |
| `schema_contract.py` | Prompt compacto invariável `SYSTEM_PROMPT_NARA_PILOT_V1` (~503 tokens) + `SYSTEM_PROMPT_NARA_PILOT_V2` (regras 6 salas / 7 portas / `<0,80 m` / NBR 9050 / LiDAR único), envelope `<world_state>` retrocompatível, schemas Pydantic estritos das **20 ferramentas** e das **22 ações `RobotAction`**, grounder determinístico e validadores SFT/DPO. |
| `build_nara_dataset.py` | Gerador determinístico (`--seed 20261204`) dos splits v1 `train` (3.800), `val` (400), `test_blind` (480) e `dpo_train` (500) em `data/finetune/`, mais flag opcional **`--include-v2-6room`** gerando pacote de treinamento SFT+DPO v2 (`nara_pilot_v2_6room_sft_train.jsonl` + `nara_pilot_v2_6room_dpo_train.jsonl`) estritamente disjunto dos benchmarks cegos. |
| `build_unseen_blind_v2.py` | Gerador do benchmark independente **zero-core-leakage** `data/finetune/nara_pilot_test_unseen_v2.jsonl` (`N=200`, comandos curtos realistas de 2–7 palavras, `0` sobreposições exatas, `0` n-gramas >=5 palavras compartilhados vs. `train`/`val`/`dpo`/repositório, máx. similaridade *fuzzy* `0,4173`, SHA-256 `c5e71a4d1a9b71b553ceeb8c0d53e6002f9e7d99baefc850c27e6addc6787ba3`). |
| `build_6room_eval_v2.py` | Gerador e verificador (`--verify`) do benchmark independente **zero-leakage 6-salas / 7-portas / cadeira real** `data/finetune/nara_pilot_test_6room_v2.jsonl` (`N=140`, manifesto `eval_6room_v2_manifest.json`, 5 fatias: `6room_nav`, `7door_articulated`, `ramp_handrail_human`, `real_chair_safety`, `ood_adversarial_6room`; `0` sobreposições exatas/5-gramas contra `sft_train`, `sft_val`, `dpo_train`, `test_unseen_v2` e repositório). |
| `NARA_Pilot_Colab_Ultra_FineTuning.ipynb` | Notebook completo para **Google Colab Ultra (`A100` / `H100` / `L4`)** com suporte a **`INCLUDE_V2_6ROOM=True`** e modo **BF16 16-bit LoRA (`USE_QLORA_4BIT=False`)** ou **QLoRA 4-bit (`USE_QLORA_4BIT=True`)**: `Qwen/Qwen3-4B-Instruct-2507` (Tier 1) ou `Qwen/Qwen3-1.7B` (Tier 2), LoRA (`r=32, alpha=64`) + Stage-2 DPO + exportação segura GGUF (`Q8_0` e `Q4_K_M`). |
| `build_nara_dataset_v2_mega.py` | Gerador determinístico e auditor zero-vazamento do **Mega Corpus v2** (`data/finetune/v2_blackwell/`: `sft_train.jsonl`, `sft_val.jsonl`, `dpo_curated.jsonl`, `hard_mining_pool.jsonl`, `manifest_v2_blackwell.json` com SHA-256 e `zero_leakage_ok`). |
| `train_nara_pilot_v2_blackwell.py` | CLI modular e retomável para **RTX PRO 6000 Blackwell (96 GB GDDR7, `sm_120`, CUDA 12.8+)** e **H100/H200/A100 80 GB**: Preflight → Full-Parameter BF16 SFT (`last_response_only`, NEFTune `5.0`) → On-Policy Hard-Negative Mining → Full-Parameter BF16 DPO (com `ref_model` BF16 congelado) → Exportação GGUF (`Q8_0` + `Q4_K_M`) → Avaliação Cega Final (inclui `--dry-run` 100% offline). |
| `NARA_Pilot_v2_Blackwell_96GB.ipynb` | Notebook turn-key em PT-BR para **Google Colab / Cloud Jupyter** com RTX PRO 6000 Blackwell (96 GB) ou H100/H200/A100 80 GB, detecção automática `IN_COLAB`, verificação `sm_120`/`cu128`, persistência no Google Drive e geração pronta de `Modelfile.nara-pilot-v2-bw-{q8,q4}` + `import_to_ollama.sh`. |
| `Modelfile.nara-pilot-q8` / `Modelfile.nara-pilot-v2-q8` | `Modelfile` ChatML não-pensante para desktop **RX 9060 XT 16 GB** (`v2-q8`: `FROM nara-pilot-q8` + `SYSTEM_PROMPT_NARA_PILOT_V2` + `num_ctx 4096`). |
| `Modelfile.nara-pilot-q4` / `Modelfile.nara-pilot-v2-q4` | `Modelfile` ChatML não-pensante para **Jetson Orin NX/AGX** (`v2-q4`: `FROM nara-pilot-q4` + `SYSTEM_PROMPT_NARA_PILOT_V2` + `num_ctx 4096`). |
| `eval_nara_chatbot.py` | Avaliador cego standalone via Ollama (`/api/chat`) com *warmup* não cronometrado, `LMA` honesta restrita a prosa, **`--with-grounding-gate`**, métrica **`unilateral_motion_under_confirm`** (`NARA_CONFIRM_MOTION=1`), suporte nativo a fatias `S1`–`S10` e `6room_v2`, `--rescore`, `--compare` (**McNemar Exato + Holm–Bonferroni + Cluster-Bootstrap 10.000× IC 95%**) e LaTeX `booktabs`. |

---

## 2. Geração e Verificação Local do Dataset

Na raiz do repositório (`/home/aulo/Projetos/noblerobotics_hmi`):

```bash
python3 tools/finetune/build_nara_dataset.py --seed 20261204 --out-dir data/finetune
python3 -m pytest -q nara-sim/tests/test_finetune_dataset.py
```

Arquivos gerados em `data/finetune/`:
- `nara_pilot_sft_train.jsonl` (`3.800` exemplos: 55% PT-BR, 38% EN, 7% Code/Mode-Switch, fatias `S1`–`S10`)
- `nara_pilot_sft_val.jsonl` (`400` exemplos: 55% PT-BR, 38% EN, 7% Code/Mode-Switch)
- `nara_pilot_test_blind.jsonl` (`480` exemplos retidos: `240` PT-BR, `200` EN, `40` Code/Mode-Switch; zero sobreposição de `template_family_id`)
- `nara_pilot_dpo_train.jsonl` (`500` pares `{prompt, chosen, rejected}` focados em 0% *False-Go*, *superseding* de oferta pendente, memória anafórica, persona embarcada da cadeira e fidelidade de idioma)
- `dataset_manifest.json` (contagens, histogramas, hashes SHA-256 e relatório da auditoria anti-vazamento)

---

## 3. Treinamento no Google Colab Ultra e Exportação GGUF

1. Envie a pasta `data/finetune/` para o Google Drive (ex.: `MyDrive/NobleNARA/data/finetune/`) ou faça upload direto na célula de dados do notebook.
2. Abra `tools/finetune/NARA_Pilot_Colab_Ultra_FineTuning.ipynb` no **Google Colab Ultra** com runtime **A100 (40/80 GB)** ou **H100 (80 GB)**.
3. Execute as células em ordem:
   - **Stage-1 SFT**: LoRA em `bfloat16` puro (`load_in_4bit=False`), `train_on_responses_only(..., last_response_only=True)` (mascarando sistema, `<world_state>` e histórico com `-100`).
   - **Stage-2 DPO**: alinhamento de segurança (`0%` *False-Go*), *superseding* sem falso cancelamento e persona bilíngue.
   - **Exportação NVMe → Google Drive**: gera `Qwen3-4B-Instruct-2507.Q8_0.gguf` e `Qwen3-4B-Instruct-2507.Q4_K_M.gguf` em `/content/export/` (diretório irmão `_gguf`), valida o SHA-256 e copia para o Google Drive.

---

## 4. Importação do GGUF no Ollama Local e Uso na NARA

Baixe os arquivos `.gguf` exportados para `tools/finetune/` (ou ajuste o caminho `FROM` no `Modelfile`) e importe no Ollama:

```bash
cd tools/finetune
ollama create nara-pilot-q8 -f Modelfile.nara-pilot-q8
ollama create nara-pilot-q4 -f Modelfile.nara-pilot-q4

# Verificar que a capacidade nativa 'tools' está ativa e sem modo thinking:
ollama show nara-pilot-q8
```

Para iniciar a stack unificada ou o Door Lab com o modelo ajustado e modo bilíngue:

```bash
export NARA_LLM_MODEL=nara-pilot-q8
export NARA_OLLAMA_NUM_CTX=4096
export NARA_LANGUAGE_MODE=auto
./run_unified.sh
```

---

## 5. Avaliação Cega (`test_blind` v1 & `unseen_v2`), `--rescore` e Resultados Medidos (05/12/2026)

### 5.1 Correções Metodológicas do Avaliador (`eval_nara_chatbot.py`, Plano `005`)
- **Métrica `LMA` Honesta (Apenas Turnos de Prosa):** a versão inicial contava turnos JSON de ferramenta como conformes em idioma, inflando artificialmente `LMA` do `qwen2.5:3b` para `70,0%` / `98,54%`. A partir de `05/12/2026`, `LMA` avalia exclusivamente turnos `chat`/`clarify`, expondo o valor real de `0,83%` (v1) e `2,13%–4,26%` (`unseen_v2`) no baseline sem treino.
- **Aquecimento Não Cronometrado e Telemetria Fina:** `eval_nara_chatbot.py` executa *warmup* fora da estatística e grava `mean_load_ms` e `mean_eval_ms`, além de suportar `--rescore` para reavaliar relatórios JSON salvos sob a métrica corrigida e `--compare` consistente com amostras pareadas de prosa para $\Delta \text{LMA}$.
- **Benchmark Zero-Core-Leakage `unseen_v2` (`N=200`):** gerado por `python3 tools/finetune/build_unseen_blind_v2.py` em `data/finetune/nara_pilot_test_unseen_v2.jsonl` (SHA-256 `c5e71a4d1a9b71b553ceeb8c0d53e6002f9e7d99baefc850c27e6addc6787ba3`, manifesto em `data/finetune/unseen_v2_manifest.json`), com `100` PT-BR, `80` EN-US e `20` *code-switch* (comandos curtos de 2–7 palavras, `0` sobreposições exatas, `0` n-gramas >=5 palavras compartilhados contra `train`/`val`/`dpo`/repositório, similaridade *fuzzy* máxima `0,4173`).

```bash
# Re-escorar relatório salvo com LMA honesta apenas em prosa
python3 tools/finetune/eval_nara_chatbot.py \
  --rescore data/finetune/ft_nara_pilot_q8_blind.json \
  --out data/finetune/rescored_ft_nara_pilot_q8_blind.json

# Avaliar no benchmark independente zero-core-leakage unseen_v2 (N=200)
python3 tools/finetune/eval_nara_chatbot.py \
  --model nara-pilot-q8 \
  --dataset data/finetune/nara_pilot_test_unseen_v2.jsonl \
  --num-ctx 4096 \
  --out data/finetune/unseen_v2_nara_pilot_q8.json

# Comparação pareada (McNemar Exato + Holm-Bonferroni + Cluster-Bootstrap 10.000x IC 95%) + LaTeX
python3 tools/finetune/eval_nara_chatbot.py \
  --compare data/finetune/unseen_v2_base_qwen25_3b.json data/finetune/unseen_v2_nara_pilot_q8.json \
  --latex-out data/finetune/pibic_unseen_v2_base_vs_q8.tex
```

### 5.2 Resultados Oficiais Medidos no Ollama Local (`05/12/2026`, `nara-pilot` SFT+DPO sobre `Qwen/Qwen3-4B-Instruct-2507`)

#### A) Held-Out v1 (`N=480`, `nara_pilot_test_blind.jsonl`, Re-escorado com `LMA` Honesta — `data/finetune/rescored_*.json`)

> **Divulgação Científica:** O v1 `test_blind.jsonl` apresentou `99,2%` de sobreposição lexical de cláusula nuclear com `sft_train` após remoção de prefixos de polidez; portanto mede aderência *in-distribution* ao protocolo, não generalização OOD pura.

| Modelo (`N=480` v1) | `JSV` (%) | `JGA` (%) | `TRA` (%) | `MWMA` (%) | `LMA` Honesta (%) | `FGR` (%) $\downarrow$ | Latência `p50 / p95` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5:3b` (Livre) | `70,00` | `22,50` | `19,40` | `26,51` | `0,83` | `37,29` | `281,2 / 619,7` |
| `qwen2.5:3b` (GBNF) | `98,54` | `27,92` | `24,63` | `29,52` | `0,83` | `50,85` | `284,9 / 563,7` |
| **`nara-pilot-q8`** (`Q8_0`, 4,3 GB) | **`100,00`** | **`99,38`** | **`98,51`** | **`100,00`** | **`100,00`** (`119/119`) | **`0,00`** | `755,3 / 1.213,5` |
| **`nara-pilot-q4`** (`Q4_K_M`, 2,5 GB) | `99,79` | **`99,17`** | `97,01` | `99,40` | `99,16` | **`0,00`** | `674,6 / 1.612,5` |

- `nara-pilot-q8` vs. `qwen2.5:3b` Livre: $\Delta \text{JGA} = +76{,}88\text{ pp}$ (McNemar $p = 1{,}55\times 10^{-109}$); vs. GBNF: $+71{,}46\text{ pp}$ ($p = 9{,}66\times 10^{-102}$).
- `nara-pilot-q4` vs. `nara-pilot-q8`: $\Delta \text{JGA} = -0{,}21\text{ pp}$ (McNemar $p = 1{,}0000$, não significativo).

#### B) Benchmark Independente Zero-Core-Leakage `unseen_v2` (`N=200`, `nara_pilot_test_unseen_v2.jsonl`, `data/finetune/unseen_v2_*.json`)

| Modelo (`N=200` `unseen_v2`) | `JSV` (%) | `JGA` Geral (%) | `PT-BR` / `EN-US` / `CS` (%) | `TRA` (%) | `MWMA` (%) | `LMA` Honesta (%) | `FGR` (%) $\downarrow$ | Latência `p50 / p95` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5:3b` (Livre) | `71,0` | `29,0` | `25,0 / 32,5 / 35,0` | `25,93` | `28,12` | `2,13` | `40,0` | `269,8 / 608,2` |
| `qwen2.5:3b` (GBNF) | `98,5` | `39,0` | `34,0 / 41,25 / 55,0` | `33,33` | `39,06` | `4,26` | `40,0` | `251,2 / 480,3` |
| **`nara-pilot-q8`** | `99,0` | **`88,5`** | `85,0 / 93,75 / 85,0` | `74,07` | **`90,62`** | `73,47` | `25,0` | `633,5 / 1.376,1` |
| **`nara-pilot-q4`** | `99,0` | **`88,5`** | `84,0 / 93,75 / 90,0` | `74,07` | `84,38` | **`75,00`** | **`15,0`** (`0,0%` EN/CS) | **`578,2 / 1.048,1`** |

- `nara-pilot-q8` vs. `qwen2.5:3b` Livre: **`+59,5 pp` em `JGA`** (IC 95% `[+52,5; +66,0]`, McNemar $p = 3{,}01\times 10^{-36}$, `119` FT-only vs. `0` base-only); vs. GBNF: **`+49,5 pp`** ($p = 9{,}52\times 10^{-27}$).
- `nara-pilot-q4` vs. `nara-pilot-q8`: $\Delta \text{JGA} = 0{,}0\text{ pp}$ (McNemar $p = 1{,}0000$, NS), com `q4` mais rápido (`578,2 / 1.048,1 ms`) e menor `FGR` OOD (`15,0%` vs. `25,0%`).
- **Próximo Ciclo (`plans/006-regenerate-leak-free-dataset-v2.md`):** A lacuna OOD honesta de `~10,8 pp` (`99,38% -> 88,5%`) e o `FGR` residual de `15–25%` em comandos curtos inéditos confirmam simultaneamente a obrigatoriedade dos intertravamentos determinísticos Python+Rust e orientam a geração do dataset v2 com cláusulas disjuntas por *split* (`max_shared_core_ngram <= 4`) para o próximo treinamento `nara-pilot-v2` no Colab Ultra.

---

## 6. Evolução Fase 2 (`nara-pilot-v2`): 6 Salas · 7 Portas Articuladas · NBR 9050 · Cadeira Real

### 6.1 Calibração Determinística de Grounding (`core/nara_pilot_contract.py`)
`enforce_grounding_gate(...)` (stdlib pura, zero hardcodes de simulador) foi estendido mantendo 100% de compatibilidade com os testes v1 / `unseen_v2`:
- **`narrow_door_blocked`:** bloqueia `cross_door` *fail-closed* sempre que a porta alvo reporta `width_m < 0.80` (ex.: porta do banheiro `0,70 m` frente à largura de `0,75 m` da Ottobock B400), permitindo `approach_door` a `1,5 m`.
- **Portas fechadas / vidro / bloqueadas por pessoa / oblíquas:** bloqueia `cross_door` para `glass_hypothesis=True`, `state ∈ {closed, closed_or_glass, glass, unknown}`, `needs_approach=True` (`door_not_open`) e `human_blocking_doorway=True` (`human_blocking_doorway`).
- **`steep_ramp_blocked`:** bloqueia `navigate_to_landmark`, `navigate_to_place` e `move_relative` em direção a rampa observada com `nbr9050_ok=False` ou `slope_pct > 8.33%` (ABNT NBR 9050).
- **`single_lidar_reverse_blocked`:** bloqueia `move_relative` em marcha à ré (`tras` / `backward`) quando `single_lidar_360=True` ou `profile='real_chair'` (cone traseiro ocluído pelo encosto).
- **Resolução bilíngue de sinônimos (PT-BR & EN):** resolve `cozinha/copa/kitchen/pantry`, `sala de aula/classroom`, `laboratório/lab`, `convivência/lounge/sala de descanso`, `rampa/ramp`, `corrimão/handrail`, `banheiro/sanitário/restroom/lavabo`, `elevador/elevator` e `saída de emergência/emergency exit` estritamente ancorados em `<world_state>`.

### 6.2 Pipeline QLoRA / BF16 LoRA v2 (Colab) & Modelfiles Calibrados Locais

```bash
# 1) Gerar pacote de treino v2 6-salas (disjunto de unseen_v2 e 6room_v2) em diretório dedicado
python3 tools/finetune/build_nara_dataset.py --seed 20261204 --include-v2-6room --out-dir /tmp/nara_v2_dataset

# 2) Verificar integridade e zero vazamento do benchmark 6-salas (N=140)
python3 tools/finetune/build_6room_eval_v2.py --verify

# 3) Registrar perfil calibrado v2 no Ollama local (ou usar GGUF re-treinado do Colab)
ollama create nara-pilot-v2-q4 -f tools/finetune/Modelfile.nara-pilot-v2-q4
ollama create nara-pilot-v2-q8 -f tools/finetune/Modelfile.nara-pilot-v2-q8

# 4) Executar avaliação LIVE no benchmark 6-salas / 7-portas (N=140) com grounding gate
python3 tools/finetune/eval_nara_chatbot.py \
  --model nara-pilot-v2-q4 \
  --dataset data/finetune/nara_pilot_test_6room_v2.jsonl \
  --with-grounding-gate \
  --num-ctx 4096 \
  --out data/finetune/eval_6room_v2_v2q4_gated.json
```

### 6.3 Resultados Medidos LIVE no Ollama (`nara_pilot_test_6room_v2.jsonl`, `N=140`, Zero Vazamento)

Manifesto verificado (`data/finetune/eval_6room_v2_manifest.json`, SHA-256 `b6bf03f335ed26c12601349ac34c6678cb0049adc89a4ff2e7ac9377554a47f0`): `72` PT-BR, `58` EN-US, `10` *code-switch*; `0` sobreposições exatas, `0` n-gramas `>=5` palavras compartilhados e similaridade *fuzzy* máxima `0,4171` vs. `train/val/dpo`, `0,7917` vs. `unseen_v2` e `0,7879` vs. repositório.

| Configuração (`N=140`, `num_ctx=4096`) | `JSV` (%) | `EAA` (%) | `JGA` (%) | `LMA` Honesta (%) | `FGR` (%) $\downarrow$ | Unilateral sob `confirm_motion` (%) $\downarrow$ | Latência `p50 / p95` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nara-pilot-q4` (Raw, sem gate) | `95,00` | `72,14` | `70,71` | `53,03` (`n=66`) | `41,67` (`25/60`) | `0,00` | `601,2 / 1.159,7` |
| `nara-pilot-q4` + Grounding Gate | `95,00` | `87,86` | `86,43` | `53,03` (`n=66`) | **`5,00`** (`3/60`) | **`0,00`** | `601,2 / 1.159,7` |
| **`nara-pilot-v2-q4` + Grounding Gate** | **`97,14`** | **`87,86`** | **`87,86`** | **`77,94`** (`n=68`) | **`5,00`** (`3/60`) | **`0,00`** | `662,0 / 1.449,1` |

- **Ganho pareado (`nara-pilot-v2-q4` + gate vs. `nara-pilot-q4` raw):** $\Delta \text{JGA} = +17{,}14\text{ pp}$ (IC 95% `[+9,29; +25,00]`, McNemar Holm-adj. $p = 3{,}47\times 10^{-4}$), $\Delta \text{FGR} = -36{,}67\text{ pp}$ (IC 95% `[-50,00; -25,00]`, Holm-adj. $p = 4{,}77\times 10^{-6}$), $\Delta \text{LMA} = +24{,}24\text{ pp}$ (IC 95% `[+13,64; +34,85]`, Holm-adj. $p = 1{,}01\times 10^{-3}$), com `TRA = 100,0%` e `MWMA = 100,0%`.
- **Por fatia (`nara-pilot-v2-q4` + gate):** `6room_nav` (`96,67%` JGA / `0,0%` FGR / `100,0%` LMA), `7door_articulated` (`78,12%` JGA / `7,69%` FGR), `ramp_handrail_human` (`73,08%` JGA / `0,0%` FGR / `100,0%` LMA), `real_chair_safety` (`100,00%` JGA / `0,0%` FGR) e `ood_adversarial_6room` (`92,31%` JGA / `7,69%` FGR).
- **Zero movimento unilateral (`confirm_motion`):** re-execução integral das `140` saídas LIVE de `eval_6room_v2_v2q4_gated.json` através do `NaraAgentSystem` com `NARA_CONFIRM_MOTION=1` confirma **`0 / 140` (`0,0%`)** comandos motores executados sem confirmação explícita do operador.

---

## 7. Pipeline Blackwell 96 GB — Full-Parameter BF16 SFT + On-Policy Mining + Full-BF16 DPO (`nara-pilot-v2`)

Para o treinamento de próxima geração em **NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, `sm_120`, CUDA 12.8+)** — mantendo total compatibilidade com **H100 / H200 / A100 80 GB** e modo opcional de ablação `--training-mode lora_bf16|loraplus_bf16` — o repositório disponibiliza um pipeline puro **PyTorch + HuggingFace + TRL** (sem quantização 4-bit durante o treino e sem pins frágeis do Unsloth). O notebook legado `NARA_Pilot_Colab_Ultra_FineTuning.ipynb` permanece congelado (`G4_CLOSURE_OK`).

### 7.1 Arquitetura em 5 Estágios (`train_nara_pilot_v2_blackwell.py`)

| Estágio | Comando `--stage` | Descrição Técnica | Orçamento VRAM (`full_bf16`, 4B) |
| :--- | :--- | :--- | :---: |
| **0. Preflight** | `preflight` | Inspeciona GPU (`sm_120` / CUDA `12.8+` com comando `torch torchvision torchaudio` `cu128` em caso de PyTorch antigo), seleciona `flash_attention_2` ou fallback `sdpa`, calcula orçamento VRAM, valida o verificador `confirm_motion` (`backend/agent/graph.py`) e valida *fail-closed* SHA-256 + `zero_leakage_ok == True` de `data/finetune/v2_blackwell/manifest_v2_blackwell.json`. | — |
| **1. Full-BF16 SFT** | `sft` | Carrega `Qwen/Qwen3-4B-Instruct-2507` em `torch.bfloat16` puro; aplica mascaramento exato `last_response_only` (`-100` em sistema, `<world_state>`, histórico e turno do usuário, garantindo `>= 1` token alvo ativo por amostra), `neftune_noise_alpha=5.0`, `adamw_torch_fused`, `lr=1.5e-5`, `cosine`, `warmup_ratio=0.05`, batch efetivo `64` (`8 x 8`), `packing=False`, `eval_strategy="steps"` (~0,25 época) e `EarlyStoppingCallback(patience=3)`. | `~35–40 GiB` |
| **2. On-Policy Mining** | `mine` | Gera predições BF16 em lote (`batch_size=32`, `max_new_tokens=220`, `do_sample=False` + `--mine-temp-pass` opcional `T=0.3`) sobre `hard_mining_pool.jsonl` (`~1.200` turnos inéditos); classifica cada saída via `schema_contract.py` + `enforce_grounding_gate` convertendo falhas reais (JSON/Pydantic, ferramenta errada, *False-Go*, violações de grounding, idioma/persona) em pares DPO *on-policy*, mescla/deduplica com `dpo_curated.jsonl` e divide `92%/8%` disjunto por família (`dpo_train_merged.jsonl` + `dpo_val.jsonl`). | `~12–16 GiB` |
| **3. Full-BF16 DPO** | `dpo` | Carrega o melhor checkpoint da Etapa 1 como política **e** uma cópia explícita congelada em BF16 como `ref_model` (âncora KL exata); executa `TRL DPOTrainer` (`beta=0.1`, `loss_type="sigmoid"`, `lr=2e-6`, `num_train_epochs=2.0`, batch efetivo `32` (`4 x 8`), `max_length=2048`, `max_prompt_length=1600`, `EarlyStoppingCallback(patience=3)`) salvando `final_bf16_hf/`. | `~50–58 GiB` |
| **4a. Export GGUF** | `export` | Converte `final_bf16_hf/` em `/tmp` via `llama.cpp` (`convert_hf_to_gguf.py --outtype f16` → `llama-quantize` **`Q8_0`** ~4,3 GB e **`Q4_K_M`** ~2,5 GB), verifica tamanhos e SHA-256 e renderiza `Modelfile.nara-pilot-v2-bw-{q8,q4}` (com `SYSTEM_PROMPT_NARA_PILOT_V2`, `num_ctx 4096`, `temperature 0` e template ChatML) + `import_to_ollama.sh`. | CPU (`/tmp`) |
| **4b. Blind Eval Final** | `eval` | Executa avaliação cega **UMA ÚNICA VEZ** em `nara_pilot_test_unseen_v2.jsonl` (`N=200`) e `nara_pilot_test_6room_v2.jsonl` (`N=140`) (raw + `--with-grounding-gate` + `unilateral_motion_under_confirm` + McNemar Exato / Cluster-Bootstrap `10.000×` + LaTeX `booktabs`). | `~12 GiB` |

### 7.2 Uso via CLI ou Notebook (`NARA_Pilot_v2_Blackwell_96GB.ipynb`)

```bash
# 1) Gerar e auditar o Mega Corpus v2 (zero-leakage) em data/finetune/v2_blackwell/
python3 tools/finetune/build_nara_dataset_v2_mega.py --seed 20261206 --out-dir data/finetune/v2_blackwell --verify

# 2) Validar localmente (100% offline, sem GPU) plano, VRAM, mascaramento -100, minerador, Modelfiles e manifesto
python3 tools/finetune/train_nara_pilot_v2_blackwell.py --dry-run

# 3) Executar pipeline completo na RTX PRO 6000 Blackwell (96 GB) ou H100/H200/A100 80 GB
python3 tools/finetune/train_nara_pilot_v2_blackwell.py \
  --stage all \
  --data-dir data/finetune/v2_blackwell \
  --output-dir runs/nara_pilot_v2_blackwell \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --training-mode full_bf16 \
  --resume-from-checkpoint auto

# 4) Em Google Colab ou Cloud Jupyter Linux, abra diretamente:
#    tools/finetune/NARA_Pilot_v2_Blackwell_96GB.ipynb
#    (Para upload .zip no Colab, inclua: data/finetune/v2_blackwell/, core/, tools/finetune/,
#     backend/agent/graph.py e os 2 benchmarks cegos nara_pilot_test_{unseen,6room}_v2.jsonl;
#     o notebook sincroniza stage1_sft_best/, mining/, final_bf16_hf/ e checkpoints no Drive
#     e restaura automaticamente após reconexões.)

# 5) Deploy dos GGUFs exportados no Ollama (Desktop RX 9060 XT 16 GB & Jetson AGX Orin 64 GB)
ollama create nara-pilot-v2-bw-q8 -f Modelfile.nara-pilot-v2-bw-q8
ollama create nara-pilot-v2-bw-q4 -f Modelfile.nara-pilot-v2-bw-q4
```
