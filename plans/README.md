# Implementation Plans — NobleNARA HMI (`AULO-LLM`)

Generated and executed by the `improve` multi-cycle advisor loop on **2026-12-05** (planned against commit `ffd33e7`, branch `AULO-LLM`, with fresh-context adversarial 5-axis code review on every plan).

> **Git Safety Rule:** Branch `AULO-LLM` has extensive uncommitted working-tree state. Executors MUST operate directly on their declared in-scope files only, MUST NOT run `git commit`, `git push`, `git reset`, or `git checkout`, and MUST NOT touch `main` or `development`.

## Execution order & status

| Plan | Title | Priority | Effort | Depends on | Status |
|------|-------|----------|--------|------------|--------|
| [001](001-nara-pilot-runtime-and-chatbot-ux.md) | Align `nara-pilot` runtime contract, fix VLM `closed_solid`, anaphora, `"faça isso"` offers & bilingual vetoes | P1 | M | — | DONE (Adversarial Review APPROVE) |
| [002](002-security-and-gateway-hardening.md) | Harden web gateway XSS/DoS/locks, `DoorRuntime` fsync, `robots.py` deadlock & `run_unified.sh` | P1 | M | — | DONE (Adversarial Review APPROVE) |
| [003](003-core-safety-fsm-and-ros-concurrency.md) | Fix `AssistedDoorFSM` deadlock, fail-open `NaN`/TF gates, lock inversions & $O(N^2)$ door scans | P1 | M | — | DONE (Adversarial Review APPROVE) |
| [004](004-frontend-reliability-security-a11y-and-ux.md) | Fix Chat stop-latched UX/retry, remove vulnerable `roslib`/`ws`, add Error Boundaries & WCAG AA fixes | P1 | M | — | DONE (Adversarial Review APPROVE) |
| [005](005-finetune-eval-integrity-and-ci-speed.md) | Fix `eval_nara_chatbot.py` prose-only LMA/warmup, build zero-leakage unseen v2 eval & cut Tier-1 CI by >70s | P1 | M | — | DONE (Adversarial Review APPROVE) |
| [006](006-regenerate-leak-free-dataset-v2.md) | Redesign split-disjoint core-clause SFT/DPO dataset v2 for next Colab Ultra training run | P2 | L | 005 | TODO (Next Colab run) |
| [007](007-lightweight-web-sim-and-rust-acceleration.md) | Wire `nara_fast_core` Rust kernels & cut web-simulation CPU/RAM/GPU load while upgrading visual quality | P1 | L | 002, 003, 004 | DONE (Adversarial Review APPROVE) |

Status values: `TODO | IN PROGRESS | DONE | BLOCKED | REJECTED`

## Additional Verified Deliverables (Cycle 1–2)

- **Native Rust Fast Core (`native/nara_fast_core` + `core/fast_kernels.py`):** DONE (Adversarial FFI Review APPROVE — 332 KB, `GLIBC_2.35`, 0 Clippy warnings, 10/10 Rust tests, 38/38 Docker `-W error` tests, `2.9×`–`126.0×` measured speedups over NumPy/Python, ARM64 Jetson Orin AGX portable).
- **Gazebo World Visual Realism & Lightweight Upgrade (`opus-gazebo-world` — Claude Opus 5.5 High):** DONE (Verified — byte-identical physics XML diff, 32 procedural PBR textures `1.12 MB`, 308 visual-only collision-free decor elements, `shadows=false`, `gz sdf -k` Valid on both worlds, 12/12 headless OGRE2 RGB-D `DoorVisionDetector` perception A/B match within `1 cm`, 44/44 Docker pytest pass).

## Dependency notes

- Plans **001–005** (Cycle 1) and **007** (Cycle 2, split cleanly across disjoint backend/Rust/ROS/Gazebo and frontend/i18n executors) all completed with fresh-context adversarial 5-axis reviews (`code-review-and-quality` + `doubt-driven-development`), empirical Docker repro fixes, and Round-2 `VERDICT: APPROVE`.
- Plan **006** stays queued for the next Google Colab Ultra training pass (`nara-pilot-v2`), preserving archived v1 manifest reproducibility while benchmarking v1 models on both v1 (`N=480`) and zero-leakage unseen v2 (`N=200`).

## Findings considered and rejected

- **Compressing/replacing `frontend/src/assets/Intro/fotodaporta.jpg` (6.4 MB)**: Rejected — `PRODUCT.md:34,36` explicitly mandates preserving login and its original `fotodaporta.jpg` unchanged.
- **Windows-only `cross-spawn` CRITICAL advisory in `npm audit`**: Rejected — dev-dependency-only and unreachable on the Linux runtime/CI environment.
- **Unauthenticated `POST /api/explore/stop`**: Rejected (by-design) — immediate panic-stop and `run_unified.sh` shutdown require unauthenticated fast-path; mitigated via loopback-default binding and fail-closed safety bridge.
- **`BatteryState` returning `null` ("Sem dados" vs "Sem conexão")**: Preserved by design per `PRODUCT.md:40`.
- **Weakening L0 E-Stop regex `STOP` for `"pare perto da porta"`**: Rejected — L0 E-Stop MUST remain strictly independent of LLM/VLM and fail-closed; fixed at the root cause in Plan 001 by eliminating NARA's `"Posso parar a 1,5 m..."` offer phrasing.
