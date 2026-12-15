# Plan 006: Redesign split-disjoint core-clause SFT/DPO dataset v2 for next Colab Ultra training run

> **Executor instructions**: Deferred to the next Colab Ultra fine-tuning iteration (do NOT run automatically during Cycle 1, because `models/nara-pilot-20261204/` and `data/finetune/baseline_qwen25_3b_*.json` are tied to the v1 dataset manifest). Follow when ready to train `nara-pilot-v2`.

## Status

- **Priority**: P2
- **Effort**: L
- **Risk**: MED
- **Depends on**: `plans/005-finetune-eval-integrity-and-ci-speed.md`
- **Category**: eval / direction
- **Planned at**: commit `ffd33e7`, 2026-12-05

## Why this matters

Cycle-1 audit `[EVAL-01]` discovered that `tools/finetune/build_nara_dataset.py` (`lines 450-599, 816-920, 1821-1983, 2063`) shares core clauses verbatim across `sft_train`, `sft_val`, and `test_blind` (476/480 = 99.2% of v1 blind rows share a >=6-word span with `sft_train`) and embeds `{split}` inside `template_family_id`. Additionally, v1 training templates contain `"Posso parar a 1,5 m..."` prose (which primes users to trigger L0 E-Stop) and lack a dedicated `pending_offer` (`"faça isso"`) slice. Redesigning v2 with strict split-disjoint core templates, realistic short 3–10 word unframed wheelchair utterances, `pending_offer` turns, and a hard `max_shared_core_ngram <= 4` leakage gate will make `nara-pilot-v2` both more robust in live operation and scientifically bulletproof for publication.

## Scope

**In scope** (when executed):
- `tools/finetune/build_nara_dataset.py`
- `tools/finetune/schema_contract.py`
- `data/finetune/v2/*` (versioned output directory so v1 archive stays reproducible)
- `nara-sim/tests/test_finetune_dataset.py`

**Out of scope**:
- Overwriting archived v1 `data/finetune/baseline_qwen25_3b_*.json` or `ft_nara_pilot_*.json`.

## Steps (high-level blueprint for v2 run)

1. Partition every slice (`S1`–`S10`) core template pool strictly by split (`train` / `val` / `test_blind`) BEFORE decoration, with at least 40% short unframed realistic commands (3–10 words).
2. Key `template_family_id` on the semantic template family (WITHOUT `{split}` prefix) so cross-split family disjointness is genuinely non-vacuous.
3. Replace `"Posso parar a 1,5 m..."` / `"I can stop safely 1.5 m..."` templates with `"Posso me aproximar a 1,5 m..."` / `"I can position myself 1.5 m..."` and add an explicit `S11` `pending_offer` (`"faça isso"` vs 2-option disambiguation) slice.
4. Enforce `max_shared_core_ngram <= 4` (on stripped core clauses) inside `run_zero_leakage_audit()`.
5. Re-run `NARA_Pilot_Colab_Ultra_FineTuning.ipynb` on v2 data and evaluate `qwen2.5:3b` vs `nara-pilot-v2-q8`/`q4` via `eval_nara_chatbot.py`.

## Done criteria

- [ ] `run_zero_leakage_audit()` passes with `0` shared >=5-word n-grams across `train`/`val`/`test_blind`
- [ ] All v2 records pass `validate_sft_record` / `validate_dpo_record`
- [ ] Zero `"Posso parar"` offer phrasing remains in v2 templates
