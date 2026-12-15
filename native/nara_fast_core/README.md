# `nara_fast_core` — Native Rust Robotics & Perception Kernels

Zero-dependency Rust `cdylib` + `rlib` accelerating NobleNARA's performance-critical safety, LiDAR filtering, RGB-D voxel projection, and occupancy footprint clearance kernels, wrapped by [`core/fast_kernels.py`](../../core/fast_kernels.py) with a 100% bit-for-bit identical pure-Python/NumPy fallback.

## Design Properties

- **Zero external crates**: `[dependencies]` is intentionally empty, enabling 100% offline release builds in **< 1 second** (`opt-level = 3`, `lto = true`, `codegen-units = 1`, `strip = "symbols"`, `panic = "abort"`, ~332 KB `.so`).
- **Fail-closed C ABI (`ABI v1`)**: Every `#[no_mangle] pub unsafe extern "C" fn` validates pointers, dimensions, rotation unit norm, and IEEE-754 finiteness, failing closed on any `NaN`, `Inf`, null pointer, or malformed geometry.
- **Portable across Simulation & Physical NARA**:
  - **x86_64 Simulation** (host Linux & `nara-hmi:vision` Ubuntu 24.04 ROS 2 Jazzy container): highest required symbol version is `GLIBC_2.35`, so the compiled `.so` loads directly on both host Linux (`glibc 2.44`) and Ubuntu 22.04/24.04 containers (`glibc 2.35`/`2.39`).
  - **ARM64 Physical Wheelchair (`GIPAR/noblenara`, NVIDIA Jetson Orin AGX, ROS 2 Jazzy)**: compiles natively offline on `aarch64-unknown-linux-gnu` with ARMv8 NEON auto-vectorization using the same `build.sh` script.
- **Zero-risk automatic fallback**: If `libnara_fast_core.so` is absent, built for another architecture, or disabled via `NARA_FAST_KERNELS_BACKEND=python`, `core/fast_kernels.py` transparently falls back to its pure-Python/NumPy implementation with exact numerical parity.

## Exported C ABI Kernels

| C Symbol | Python Wrapper (`core/fast_kernels.py`) | Purpose & Fail-Closed Contract |
|---|---|---|
| `nara_fast_core_abi_version` | Loaded internally | Returns `1` for ABI verification on `ctypes.CDLL` load. |
| `nara_filter_lidar_scan` | `filter_lidar_scan(...)` | Filters `LaserScan` ranges (`range_min..range_max`), preserves contiguous `< range_min` close-obstacle clusters (matching `SafetyNavigationBridge`), transforms beams via `(cos_y, sin_y, tx, ty)`, drops self-footprint hits, and fails closed on low usable ratio (`< 0.8`) or invalid/non-unit TF. |
| `nara_swept_collision_min_clearance` | `swept_collision_min_clearance(...)` | Evaluates differential-drive circular swept-footprint arc `(v, w, horizon_s, steps, robot_radius, margin)` against `N` 2D obstacle points; returns exact Euclidean clearance (`>= 0.0`, `+inf` if empty) or `-1.0` fail-closed on any `NaN`/`Inf`/invalid parameter. |
| `nara_swept_box_collision` | `swept_box_collision(...)` | Exact bit-for-bit drop-in for `nara_safety.swept_collision` (URDF rectangular rounded footprint + straight slow egress invariant); returns `1` (blocked/fail-closed) or `0` (clear). |
| `nara_rgbd_voxel_project` | `rgbd_voxel_project(...)` | Projects strided `(H x W)` float32 depth + uint8 RGB + 3×3 intrinsics + 4×4 optical-to-fixed transform with open-addressing spatial voxel hash deduplication into `(x, y, z, r, g, b)` + `(kx, ky, kz)` keys, skipping non-finite and out-of-range depths. |
| `nara_footprint_batch_free` | `footprint_batch_free(...)` | Evaluates exact circle-vs-cell occupancy clearance (`grid[H*W]`, `origin_x/y`, `resolution`, `footprint_radius`, `occ_threshold`) across `M` candidate `(x, y)` poses in one C call (`0` = blocked/unknown/out-of-bounds/NaN, `1` = free). |

## Building & Testing

Keep Rust's build directory outside the git repository via `CARGO_TARGET_DIR`:

```bash
# Release build (produces native/nara_fast_core/libnara_fast_core.so) + Rust unit tests
CARGO_TARGET_DIR=/tmp/nara_fast_core_target ./native/nara_fast_core/build.sh --test

# Python parity & generalization guardrail tests inside Docker (nara-hmi:vision)
docker run --rm --network none --read-only --tmpfs /tmp \
  -e ROS_DOMAIN_ID=223 -e PYTHONPATH=/workspace \
  -v "$PWD":/workspace:ro nara-hmi:vision \
  python3 -m pytest -q -p no:cacheprovider \
    /workspace/nara-sim/tests/test_rust_fast_kernels.py \
    /workspace/nara-sim/tests/test_generalization_invariants.py
```

## Measured Microbenchmark (x86_64)

Measured with `python3 nara-sim/tests/test_rust_fast_kernels.py` against the equivalent vectorized NumPy/Python implementation:

| Kernel Workload | Host Py (3.14) | Host Rust | Host Speedup | Docker Py (3.12) | Docker Rust | Docker Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `filter_lidar_scan` (720 rays) | 0.0405 ms | 0.0156 ms | **2.6×** | 0.0477 ms | 0.0160 ms | **3.0×** |
| `swept_collision_min_clearance` (720 pts × 45 steps) | 0.1709 ms | 0.0197 ms | **8.7×** | 0.2166 ms | 0.0195 ms | **11.1×** |
| `swept_box_collision` (720 corridor pts, full horizon) | 0.2005 ms | 0.0117 ms | **17.1×** | 0.2594 ms | 0.0145 ms | **17.9×** |
| `rgbd_voxel_project` (640×480, stride=4, 7 cm voxel) | 8.9004 ms | 0.5841 ms | **15.2×** | 10.3421 ms | 0.6427 ms | **16.1×** |
| `footprint_batch_free` (400×400 grid, 256 poses, r=0.45 m) | 15.6876 ms | 0.1496 ms | **104.9×** | 24.5342 ms | 0.1875 ms | **130.9×** |

## Deploying on Physical NARA (NVIDIA Jetson Orin AGX, ARM64)

1. Ensure Rust stable is installed on the Jetson (`rustc --version` >= 1.75; `apt install rustc cargo` or `rustup`).
2. Build natively on the Orin AGX (zero internet access required):
   ```bash
   CARGO_TARGET_DIR=/tmp/nara_fast_core_target ./native/nara_fast_core/build.sh --test
   ```
   Optional Cortex-A78AE tuning on Orin AGX:
   ```bash
   RUSTFLAGS="-C target-cpu=cortex-a78ae" CARGO_TARGET_DIR=/tmp/nara_fast_core_target \
     ./native/nara_fast_core/build.sh --test
   ```
3. Verify the ARM64 `.so` loads cleanly from Python (`backend_name() == 'rust'`):
   ```bash
   PYTHONPATH=. python3 -c "import core.fast_kernels as fk; print(fk.backend_name(), fk.rust_available())"
   ```
4. If the repository is synced from an x86_64 workstation before rebuilding on ARM64, `ctypes.CDLL` rejects the wrong-arch ELF cleanly (`OSError`) and `core/fast_kernels.py` automatically falls back to pure Python/NumPy without crashing safety or navigation nodes.
