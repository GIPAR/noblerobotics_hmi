#!/usr/bin/env bash
# Unified 3-tier local CI verification pipeline for NobleNARA HMI (branch AULO-LLM).
#
# Tiers:
#   --tier 1 (default): Fast offline CI (generalization guardrails, deduplicated
#            fast containerized pytest `-m "not slow"` with warnings summary,
#            Node.js offline unit tests, frontend ESLint + tsc typecheck + Vite
#            build, door evidence SHA-256 verifier).
#   --tier 2: Scientific reproducibility & evidence audit (PIBIC offline benchmark
#            into ephemeral /tmp, slow full-corpus leakage pytest `-m slow`,
#            stratified evidence catalog hash check, offline demo evidence audit
#            on frozen archive + advisory check on active G3).
#   --tier 3: Gate G3 live-artifact strict check + Gate G4 closure & Obsidian
#            graph health verifier (G4_CLOSURE_OK).
#   --all:   Run Tier 1 + Tier 2 sequentially.
#
# Safety & hygiene: Never mutates tracked source files, never runs Gazebo motors,
# and keeps Docker pytest strictly --network none --read-only --tmpfs /tmp.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

TIER="1"
STRICT_G3="0"
SKIP_FRONTEND_BUILD="0"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-212}"
DOCKER_IMAGE="${NARA_CI_IMAGE:-nara-hmi:vision}"

usage() {
  cat <<'EOF'
Usage: bash tools/run_ci_local.sh [--tier 1|2|3|--all] [--strict-g3] [--skip-frontend-build]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier)
      TIER="${2:-}"
      shift 2
      ;;
    --all)
      TIER="all"
      shift
      ;;
    --strict-g3)
      STRICT_G3="1"
      shift
      ;;
    --skip-frontend-build)
      SKIP_FRONTEND_BUILD="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

run_step() {
  local label="$1"
  shift
  local start_s
  start_s=$(date +%s)
  echo "================================================================"
  echo "[CI] ${label}"
  echo "================================================================"
  "$@"
  local end_s
  end_s=$(date +%s)
  echo "[CI] PASS (${label}) in $((end_s - start_s))s"
}

docker_pytest() {
  docker run --rm --network none --read-only --tmpfs /tmp \
    -e ROS_LOG_DIR=/tmp/roslogs \
    -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID" \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/workspace \
    -e MPLCONFIGDIR=/tmp/matplotlib \
    -e YOLO_CONFIG_DIR=/tmp/nara-yolo \
    -e OPENBLAS_NUM_THREADS=1 \
    -e OMP_NUM_THREADS=1 \
    -v "$REPO_ROOT:/workspace:ro" \
    "$DOCKER_IMAGE" \
    bash -c "$1"
}

run_tier1() {
  run_step "Tier 1.1 — Generalization Guardrails & PIBIC Benchmark Tests (Docker)" \
    docker_pytest 'python3 -m pytest -q -r w -p no:cacheprovider /workspace/nara-sim/tests/test_generalization_invariants.py /workspace/tools/test_pibic_benchmark.py'

  run_step "Tier 1.2 — Fast Python Test Suite with Warnings Summary (Docker, deduplicated)" \
    docker_pytest 'python3 -m pytest -q -r w -p no:cacheprovider -m "not slow" --ignore=/workspace/nara-sim/tests/test_generalization_invariants.py --ignore=/workspace/tools/test_pibic_benchmark.py /workspace/nara-sim/tests /workspace/tools'

  run_step "Tier 1.3 — Offline Node.js Frontend Unit Tests" \
    bash -c 'node tools/test_assistant_events.cjs && node tools/test_speech_service.cjs'

  run_step "Tier 1.4 — Frontend ESLint & TypeScript Typecheck" \
    bash -c 'npm run lint --prefix frontend && npm run typecheck --prefix frontend'

  if [[ "$SKIP_FRONTEND_BUILD" == "0" ]]; then
    run_step "Tier 1.5 — Frontend Production Build (Vite)" \
      npm run build --prefix frontend
  fi

  run_step "Tier 1.6 — Door Training Evidence Provenance Verifier (Gate G2)" \
    python3 tools/verify_door_evidence.py

  echo "CI_LOCAL_TIER1_OK"
}

run_tier2() {
  run_step "Tier 2.1 — Reproducible PIBIC Benchmark Suite into Ephemeral /tmp (Docker)" \
    docker_pytest 'python3 /workspace/tools/run_pibic_benchmark.py --out-dir /tmp/nara-ci-pibic-bench && test -f /tmp/nara-ci-pibic-bench/sha256_manifest.json && test -f /tmp/nara-ci-pibic-bench/pibic_tables.tex'

  run_step "Tier 2.2 — Slow Full-Corpus Leakage Audit Suite (Docker)" \
    docker_pytest 'python3 -m pytest -q -r w -p no:cacheprovider -m slow /workspace/nara-sim/tests /workspace/tools'

  run_step "Tier 2.3 — Stratified Evidence Catalog Hash Verification" \
    python3 tools/export_evidence_catalog.py --verify-hashes

  run_step "Tier 2.4 — Offline Demo Evidence Audit (Frozen Nov 6 Archive)" \
    python3 tools/verify_demo_evidence.py --offline \
      --demo-file nara-sim/evidence/cognitive-2026-11/cognitive-demo.json \
      --ui-file nara-sim/evidence/cognitive-2026-11/cognitive-ui.json

  echo "================================================================"
  echo "[CI] Tier 2.5 — Active cognitive-demo.json Status Check (strict=${STRICT_G3})"
  echo "================================================================"
  if [[ "$STRICT_G3" == "1" ]]; then
    python3 tools/verify_demo_evidence.py --offline
  else
    python3 tools/verify_demo_evidence.py --offline || echo "[CI] ADVISORY: Active cognitive-demo.json requires a fresh Wave 3 Gazebo run."
  fi

  echo "CI_LOCAL_TIER2_OK"
}

run_tier3() {
  run_step "Tier 3.1 — Strict Active Gate G3 Demo Evidence Audit" \
    python3 tools/verify_demo_evidence.py --offline

  run_step "Tier 3.2 — Gate G4 Closure & Obsidian Graph Health Verifier" \
    python3 tools/verify_g4_closure.py

  echo "CI_LOCAL_TIER3_OK"
}

case "$TIER" in
  1)
    run_tier1
    ;;
  2)
    run_tier2
    ;;
  3)
    run_tier3
    ;;
  all)
    run_tier1
    run_tier2
    echo "CI_LOCAL_ALL_OK"
    ;;
  *)
    echo "Invalid --tier value: ${TIER} (expected 1, 2, 3, or all)" >&2
    exit 2
    ;;
esac
