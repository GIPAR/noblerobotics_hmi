#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
docker run --rm --network none --read-only --tmpfs /tmp \
 -e ROS_LOG_DIR=/tmp/roslogs -e ROS_DOMAIN_ID=217 \
 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace \
 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
 -v "$PWD:/workspace:ro" nara-hmi:vision bash -c \
 'python3 -m pytest -q -p no:cacheprovider /workspace/nara-sim/tests /workspace/tools'
echo COGNITIVE_TESTS_OK
