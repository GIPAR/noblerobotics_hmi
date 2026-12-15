#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/nara_fast_core_target}"

# Locate cargo (prefer rustup stable when available, otherwise PATH cargo)
if [[ -z "${CARGO_BIN:-}" ]]; then
    if [[ -x "${CARGO_HOME:-$HOME/.cargo}/bin/cargo" ]]; then
        CARGO_BIN="${CARGO_HOME:-$HOME/.cargo}/bin/cargo"
    else
        CARGO_BIN="$(command -v cargo)"
    fi
fi

TOOLCHAIN_ARG=()
if "${CARGO_BIN}" +stable --version >/dev/null 2>&1; then
    TOOLCHAIN_ARG=(+stable)
fi

echo "[nara_fast_core] Building release cdylib/rlib (CARGO_TARGET_DIR=${CARGO_TARGET_DIR})"
"${CARGO_BIN}" "${TOOLCHAIN_ARG[@]}" build --release --manifest-path "${SCRIPT_DIR}/Cargo.toml"

SO_SRC="${CARGO_TARGET_DIR}/release/libnara_fast_core.so"
SO_DST="${SCRIPT_DIR}/libnara_fast_core.so"
if [[ ! -f "${SO_SRC}" ]]; then
    echo "[nara_fast_core] ERROR: expected ${SO_SRC} not found" >&2
    exit 1
fi

SO_TMP="${SO_DST}.tmp.$$"
trap 'rm -f "${SO_TMP}"' EXIT
cp -f "${SO_SRC}" "${SO_TMP}"
chmod 755 "${SO_TMP}"
mv -f "${SO_TMP}" "${SO_DST}"
trap - EXIT
echo "[nara_fast_core] Built ${SO_DST} ($(du -h "${SO_DST}" | awk '{print $1}'))"

if [[ "${1:-}" == "--test" ]]; then
    echo "[nara_fast_core] Running Rust unit tests..."
    "${CARGO_BIN}" "${TOOLCHAIN_ARG[@]}" test --manifest-path "${SCRIPT_DIR}/Cargo.toml"
fi
