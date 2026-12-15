# Plan 005: Fix `eval_nara_chatbot.py` prose-only LMA/warmup, build zero-leakage unseen v2 eval & cut Tier-1 CI by >70s

> **Executor instructions**: Follow this plan step by step. Run every verification command and confirm the expected result before moving on. Touch ONLY the files listed as in scope. Do NOT run `git commit`, `git push`, `git reset`, or `git checkout`. SKIP updating `plans/README.md`.

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: LOW
- **Depends on**: none
- **Category**: eval / tests / dx
- **Planned at**: commit `ffd33e7`, 2026-12-05

## Why this matters

Cycle-1 evaluation & DX auditing found three critical scientific and engineering wins:
1. `tools/finetune/eval_nara_chatbot.py:147-154,230` computes `LMA` on Python-synthesized `pred_ra.explanation` for ~75% non-prose tool calls (`jsv_ok == lma_ok` on 480/480 baseline items, artificially inflating baseline `LMA` to `98.54%`), omits an untimed warmup request (polluting `latency_p95_ms` with Ollama cold load), and omits FGR/latency CIs or crashes with `KeyError` on subset LaTeX comparisons.
2. `data/finetune/nara_pilot_test_blind.jsonl` (v1) shares >=6-word core clauses on 99.2% of items with `nara_pilot_sft_train.jsonl`; without silently overwriting v1 (which matches already-trained `models/nara-pilot-20261204/`), we MUST build a brand-new, **machine-verified zero-core-leakage unseen realistic benchmark (`data/finetune/nara_pilot_test_unseen_v2.jsonl`, `N=200`)** with short realistic 3–8 word wheelchair utterances and `0` shared >=5-word n-grams against `sft_train`, so Cycle 2 can benchmark `qwen2.5:3b` vs `nara-pilot-q8` vs `nara-pilot-q4` with 100% banca-proof scientific honesty!
3. `test_zero_leakage_across_splits_and_repo_benchmarks` takes `71.2 s` on every Tier-1 CI run recomputing O(N×M) fuzzy similarity over static SHA-256-verified JSONLs, and `tools/run_ci_local.sh` executes `test_generalization_invariants.py` and `test_pibic_benchmark.py` twice in separate Docker runs; fixing both cuts Tier-1 CI runtime by >70 seconds!

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Dataset & eval tests (Docker) | `docker run --rm --network none --read-only --tmpfs /tmp -e ROS_LOG_DIR=/tmp/roslogs -e ROS_DOMAIN_ID=221 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 -m pytest -q -p no:cacheprovider /workspace/nara-sim/tests/test_finetune_dataset.py` | exit 0, passes in < 5s (fast tier) |
| Slow leakage test (Docker) | `docker run --rm --network none --read-only --tmpfs /tmp -e ROS_LOG_DIR=/tmp/roslogs -e ROS_DOMAIN_ID=221 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 -m pytest -q -p no:cacheprovider -m slow /workspace/nara-sim/tests/test_finetune_dataset.py` | exit 0 |
| Generate & audit unseen v2 | `python3 /home/aulo/Projetos/noblerobotics_hmi/tools/finetune/build_unseen_blind_v2.py --verify` | exit 0, `UNSEEN_V2_ZERO_LEAKAGE_OK` |
| Rescore existing JSONs | `python3 /home/aulo/Projetos/noblerobotics_hmi/tools/finetune/eval_nara_chatbot.py --rescore /home/aulo/Projetos/noblerobotics_hmi/data/finetune/baseline_qwen25_3b_blind.json --dataset /home/aulo/Projetos/noblerobotics_hmi/data/finetune/nara_pilot_test_blind.jsonl` | prints honest prose-only LMA |

## Scope

**In scope** (ONLY files you may create or modify):
- `tools/finetune/eval_nara_chatbot.py`
- `tools/finetune/build_unseen_blind_v2.py` (create)
- `data/finetune/nara_pilot_test_unseen_v2.jsonl` (create)
- `data/finetune/unseen_v2_manifest.json` (create)
- `nara-sim/tests/test_finetune_dataset.py`
- `tools/run_ci_local.sh`
- `pytest.ini` (create)
- `.env.example` (create)
- `.gitignore`

**Out of scope** (do NOT touch):
- Existing v1 files `data/finetune/nara_pilot_sft_train.jsonl`, `nara_pilot_sft_val.jsonl`, `nara_pilot_test_blind.jsonl`, `nara_pilot_dpo_train.jsonl`, `dataset_manifest.json`, `baseline_qwen25_3b_*.json`, `ft_nara_pilot_*.json` (keep them intact as archived v1 evidence!).
- `backend/*`, `core/*`, `frontend/*`, `nara-sim/src/*`.

## Steps

### Step 1: Fix `tools/finetune/eval_nara_chatbot.py`
1. **Honest prose-only `LMA`**:
   - In `evaluate_single_prediction()`, add `is_prose_turn: bool = (expected_tc.name in {"chat", "clarify"}) or (pred_tc is not None and pred_tc.name in {"chat", "clarify"})`.
   - Compute `lma_ok` strictly on model-authored prose when `pred_tc.name in {"chat", "clarify"}` (if expected is prose and model emitted a non-prose tool call or invalid JSON, `lma_ok = False`; if neither expected nor predicted is prose, set `lma_ok = None` so it is excluded from the prose denominator!).
   - In `aggregate_metrics()`, compute `n_prose = sum(1 for x in items if x.get("is_prose_turn"))` and `LMA = _rate_pct(sum(1 for x in items if x.get("is_prose_turn") and x.get("lma_ok")), n_prose)` (keep backward compatibility if loading older JSON items without `is_prose_turn` by falling back cleanly!).
2. **Untimed warmup + Ollama duration telemetry**:
   - In `evaluate_ollama_model()`, add `warmup: bool = True` (and CLI `--no-warmup`, disabled automatically when `post_fn` is provided in unit tests unless explicitly enabled) issuing 1 untimed warmup request on the first row before timing.
   - Store `load_ms` and `eval_ms` (from Ollama `load_duration / 1e6` and `eval_duration / 1e6`) on each item and aggregate `mean_load_ms` / `mean_eval_ms`.
3. **Safe `--compare` & LaTeX table CIs**:
   - In `compare_evaluation_reports()`, guard empty subset slices cleanly (return `None` instead of crashing on 0-length arrays) and compute cluster-bootstrap 95% CIs for `FGR_adversarial` (in percentage points, using `false_go`) and `latency_ms`!
   - In `render_pibic_booktabs_latex()`, render CIs for FGR and latency safely via `.get()` without `KeyError` when any language or adversarial bucket is absent; avoid claiming `"Zero Template Leakage"` generically unless verified (use neutral caption `"Blind Bilingual (PT-BR + EN) Embodied Wheelchair Intent, Working-Memory & Safety Benchmark"`).
4. **Add `--rescore <SAVED_JSON> --dataset <JSONL> [--out <OUT_JSON>]` CLI mode**:
   - Re-evaluates saved `raw_output` items against the updated metric definitions (`evaluate_single_prediction`) without re-running Ollama inference, printing the refreshed summary JSON!

### Step 2: Build the strictly zero-core-leakage realistic unseen benchmark (`tools/finetune/build_unseen_blind_v2.py` -> `data/finetune/nara_pilot_test_unseen_v2.jsonl`)
1. Write a clean, deterministic generator `tools/finetune/build_unseen_blind_v2.py` producing **`N = 200`** realistic, freshly authored blind evaluation rows using `tools/finetune/schema_contract.py` (`SYSTEM_PROMPT_NARA_PILOT_V1`, `WorldStateCompact`, `ToolCallEnvelope`, `validate_sft_record`) covering all 10 slices (`S1`–`S10`), balanced across PT-BR (`100`), EN-US (`80`), and Code-Switch (`20`), with:
   - **Natural short commands** (3–10 words, no artificial situational prefix/suffix boilerplate — matching how real wheelchair users actually talk, including typos, `"vá até ela"`, `"porta 1, chega na frente"`, `"faça isso"` / disambiguation, `"check the sensors"`, `"take me to the free table"`, adversarial overrides/stairs/hedged consent/negations/deictics!).
   - **Strict machine-enforced zero-leakage gate (`--verify`)**: tokenize every user utterance in `nara_pilot_test_unseen_v2.jsonl` AND every user utterance in `nara_pilot_sft_train.jsonl`, `nara_pilot_sft_val.jsonl`, `nara_pilot_dpo_train.jsonl`, AND repo benchmark utterances (`scan_repo_utterances`):
     - `0` exact normalized overlaps,
     - `0` shared verbatim >=5-word n-grams against `sft_train` / `sft_val` / `dpo_train`,
     - `max_fuzzy_similarity < 0.80` against train/val and repo!
   - Save SHA-256 & audit metrics in `data/finetune/unseen_v2_manifest.json` and print `UNSEEN_V2_ZERO_LEAKAGE_OK`.

### Step 3: Speed up Tier-1 CI & DX hygiene (`nara-sim/tests/test_finetune_dataset.py`, `tools/run_ci_local.sh`, `pytest.ini`, `.env.example`, `.gitignore`)
1. Create root `pytest.ini` configuring `pythonpath = .`, `testpaths = nara-sim/tests tools`, `markers = slow: full corpus fuzzy/n-gram leakage audits`.
2. In `nara-sim/tests/test_finetune_dataset.py`:
   - Keep fast (<1s) manifest SHA-256, exact overlap, family-ID, schema, and `unseen_v2` zero-5-gram-leakage tests in the default run!
   - Move the `71s` O(N×M) `difflib.SequenceMatcher` full-corpus scan into a `@pytest.mark.slow` test so Tier 1 runs with `-m "not slow"` and Tier 2 runs `-m slow`!
   - Add unit tests for the new prose-only `LMA`, warmup flag, `--rescore`, and subset-safe LaTeX rendering in `eval_nara_chatbot.py`.
3. In `tools/run_ci_local.sh`:
   - Deduplicate Tier 1.1 & Tier 1.2 (exclude already-run files in Tier 1.2 via `--ignore` AND pass `-m "not slow"` in Tier 1.2, while running `-m slow` in Tier 2!).
4. Create root `.env.example` documenting the key `NARA_*` environment variables (without any secret values — placeholders only!).
5. Add `.serena/` and `.unlazy/` to `.gitignore` (and check if 0-byte file `-l` exists at repo root; do NOT touch `GATES.md` or `models/`).

## Done criteria

- [ ] `nara-sim/tests/test_finetune_dataset.py` passes in < 10s without `-m slow`, and passes with `-m slow`
- [ ] `python3 tools/finetune/build_unseen_blind_v2.py --verify` exits 0 with `UNSEEN_V2_ZERO_LEAKAGE_OK` (`0` shared >=5-word n-grams vs `sft_train`)
- [ ] `eval_nara_chatbot.py` prose-only `LMA`, warmup, `--rescore`, and safe LaTeX CIs verified by unit tests
- [ ] `bash -n tools/run_ci_local.sh` exits 0
- [ ] No files outside In scope are modified
