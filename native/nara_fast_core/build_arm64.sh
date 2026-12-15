#!/usr/bin/env bash
# Build the native nara_fast_core cdylib for ARM64 (NVIDIA Jetson Orin AGX).
#
# Usage: native/nara_fast_core/build_arm64.sh [--target TRIPLE] [--no-test]
#   On an aarch64 host: native release build tuned with -C target-cpu=cortex-a78ae,
#   then `cargo test --release` (same flags), then an atomic copy of the .so to
#   native/nara_fast_core/libnara_fast_core.so.
#   --target aarch64-unknown-linux-gnu   cross-compile from another host (tests are
#   skipped because the binaries cannot run natively; set CARGO_TARGET_*_LINKER).
# Build artifacts live in CARGO_TARGET_DIR (default /tmp/nara_fast_core_arm64_target);
# no native/nara_fast_core/target/ directory is ever left in the repository.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/nara_fast_core_arm64_target}"
NARA_TARGET_CPU="${NARA_TARGET_CPU:-cortex-a78ae}"

TARGET_TRIPLE=""
RUN_TESTS=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            [[ $# -ge 2 && -n "$2" ]] || { echo "[nara_fast_core] ERROR: --target needs a triple" >&2; exit 2; }
            TARGET_TRIPLE="$2"; shift 2 ;;
        --target=*) TARGET_TRIPLE="${1#*=}"; shift ;;
        --no-test) RUN_TESTS=0; shift ;;
        -h|--help) sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[nara_fast_core] ERROR: unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "${CARGO_TARGET_DIR}" in
    "${SCRIPT_DIR}"|"${SCRIPT_DIR}"/*)
        echo "[nara_fast_core] ERROR: CARGO_TARGET_DIR must live outside ${SCRIPT_DIR}" >&2
        exit 2 ;;
esac

HOST_ARCH="$(uname -m)"
if [[ -z "${CARGO_BIN:-}" ]]; then
    if [[ -x "${CARGO_HOME:-$HOME/.cargo}/bin/cargo" ]]; then
        CARGO_BIN="${CARGO_HOME:-$HOME/.cargo}/bin/cargo"
    else
        CARGO_BIN="$(command -v cargo || true)"
    fi
fi
[[ -n "${CARGO_BIN}" ]] || { echo "[nara_fast_core] ERROR: cargo not found" >&2; exit 1; }

TOOLCHAIN_ARG=()
if "${CARGO_BIN}" +stable --version >/dev/null 2>&1; then
    TOOLCHAIN_ARG=(+stable)
fi

TARGET_ARG=()
OUT_DIR="${CARGO_TARGET_DIR}/release"
CROSS=0
if [[ -n "${TARGET_TRIPLE}" ]]; then
    TARGET_ARG=(--target "${TARGET_TRIPLE}")
    OUT_DIR="${CARGO_TARGET_DIR}/${TARGET_TRIPLE}/release"
    [[ "${TARGET_TRIPLE}" == "${HOST_ARCH}-"* ]] || CROSS=1
fi

# Tune for the Orin's Cortex-A78AE cores whenever the produced code is aarch64.
if [[ "${HOST_ARCH}" == aarch64 && -z "${TARGET_TRIPLE}" ]] || [[ "${TARGET_TRIPLE}" == aarch64-* ]]; then
    export RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C target-cpu=${NARA_TARGET_CPU}"
else
    echo "[nara_fast_core] WARNING: host ${HOST_ARCH} without --target aarch64-unknown-linux-gnu; building a generic ${HOST_ARCH} library" >&2
fi

echo "[nara_fast_core] Building release cdylib (host=${HOST_ARCH}, target=${TARGET_TRIPLE:-native}, RUSTFLAGS=${RUSTFLAGS:-<none>}, CARGO_TARGET_DIR=${CARGO_TARGET_DIR})"
"${CARGO_BIN}" "${TOOLCHAIN_ARG[@]}" build --release --manifest-path "${SCRIPT_DIR}/Cargo.toml" "${TARGET_ARG[@]}"

if [[ "${RUN_TESTS}" == 1 ]]; then
    if [[ "${CROSS}" == 1 ]]; then
        echo "[nara_fast_core] Skipping cargo test (cross-compiled ${TARGET_TRIPLE} binaries cannot run on ${HOST_ARCH})"
    else
        echo "[nara_fast_core] Running Rust unit tests..."
        "${CARGO_BIN}" "${TOOLCHAIN_ARG[@]}" test --release --manifest-path "${SCRIPT_DIR}/Cargo.toml" "${TARGET_ARG[@]}"
    fi
fi

SO_SRC="${OUT_DIR}/libnara_fast_core.so"
SO_DST="${SCRIPT_DIR}/libnara_fast_core.so"
[[ -f "${SO_SRC}" ]] || { echo "[nara_fast_core] ERROR: expected ${SO_SRC} not found" >&2; exit 1; }

SO_TMP="${SO_DST}.tmp.$$"
trap 'rm -f "${SO_TMP}"' EXIT
cp -f "${SO_SRC}" "${SO_TMP}"
chmod 755 "${SO_TMP}"
mv -f "${SO_TMP}" "${SO_DST}"
trap - EXIT

# Never leave an in-tree cargo target directory behind.
if [[ -d "${SCRIPT_DIR}/target" ]]; then
    rm -rf -- "${SCRIPT_DIR:?}/target"
fi

if command -v file >/dev/null 2>&1; then
    echo "[nara_fast_core] $(file -b "${SO_DST}")"
fi
echo "[nara_fast_core] Built ${SO_DST} ($(du -h "${SO_DST}" | awk '{print $1}'))"
