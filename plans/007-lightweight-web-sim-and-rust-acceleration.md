# Plan 007: Wire `nara_fast_core` Rust kernels & cut web-simulation CPU/RAM/GPU load while upgrading visual quality

> **Executor instructions**: Follow this plan step by step. Run every verification command and confirm the expected result before moving to the next step. If anything in the "STOP conditions" section occurs, stop and report — do not improvise. Touch ONLY the files listed under Scope. Do NOT run `git commit`, `git push`, `git reset`, or `git checkout`. When done, update the status row for this plan in `plans/README.md` — unless a reviewer dispatched you and told you they maintain the index.
>
> **Drift check (run first)**: `git diff --stat ffd33e7..HEAD -- core/safety_bridge.py nara-sim/src/smartwheelchair/scripts/nara_safety.py nara-sim/src/smartwheelchair/scripts/nara_mapping.py nara-sim/src/smartwheelchair/scripts/nara_surface_mesh.py nara-sim/src/smartwheelchair/scripts/nara_navigation.py nara-sim/src/smartwheelchair/scripts/nara_rgbd_mapping.py nara-sim/src/smartwheelchair/scripts/nara_agent_node.py nara-sim/src/smartwheelchair/scripts/nara_web_server.py nara-sim/src/smartwheelchair/urdf/narawheelchair.gazebo frontend/src/App.tsx frontend/src/services/useRobotControl.ts frontend/src/Components/Map.tsx frontend/src/Components/SurfaceMeshView.tsx frontend/src/Components/SceneView.tsx frontend/src/Components/Research.tsx frontend/src/Components/Dashboard/DetectionCamera.tsx`
> Note: Cycle-1 plans 002, 003, and 004 modify several of these files in the live working tree. Always read the live file around each target symbol before applying edits; if a Cycle-1 fix already resolved a sub-item, preserve it and do not regress it.

## Status

- **Priority**: P1
- **Effort**: L
- **Risk**: LOW-MED
- **Depends on**: `plans/002-security-and-gateway-hardening.md`, `plans/003-core-safety-fsm-and-ros-concurrency.md`, `plans/004-frontend-reliability-security-a11y-and-ux.md` (Cycle-1 changes to `safety_bridge.py`, `nara_web_server.py`, `nara_navigation.py`, `App.tsx`, `useRobotControl.ts`, `SurfaceMeshView.tsx`, `DetectionCamera.tsx`)
- **Category**: perf / dx / architecture
- **Planned at**: commit `ffd33e7`, 2026-12-05

## Why this matters

During live Gazebo + ROS 2 Jazzy + Web HMI simulation sessions, CPU, RAM, and browser GPU utilization stay unnecessarily high even when the wheelchair or camera is stationary:

1. **Hot Python/NumPy loops**: 20–30 Hz LiDAR filtering (`SafetyNavigationBridge.on_scan`), 30 Hz swept-footprint checks (`nara_safety.swept_collision`), RGB-D voxel projection (`RGBDMap.fuse`), and batch occupancy clearance (`nara_navigation.py`) burn significant Python/NumPy allocation overhead. Cycle 1 already built and verified the zero-dependency Rust library `native/nara_fast_core` + `core/fast_kernels.py` with **3.0×–130.9× measured speedups** in `nara-hmi:vision` (and bit-for-bit Python fallback).
2. **Backend/Gazebo waste & lock contention**: `nara_agent_node.py:499` encodes 640×480 JPEGs on every camera callback even with 0 `/api/camera_stream` viewers; `nara_web_server.py:1789` polls at 50 Hz in `camera_stream`; `narawheelchair.gazebo:242-261` renders an `800×800 @ 30 Hz` noisy `camera_user` stream (`57.6 Mpx/s`) continuously; `SurfaceMesh.snapshot()` (`PERF-01`) re-decompresses `.json.gz` patches and re-decimates triangles on 1 mm SLAM pose updates; and `nara_rgbd_mapping.py` (`BUG-05`) holds `self.lock` across TF lookups, `record_detector_view()`, and `analyzed_coverage()`.
3. **Frontend GPU/CPU waste & visual clarity**: `useRobotControl.ts` polls `/api/state` at 2 Hz with no `document.hidden` pause and unconditionally calls `setState(snapshot)`, re-rendering `<App />` at 2 Hz; `SceneView.tsx:121-126` runs an unconditional 60 FPS `requestAnimationFrame` WebGL loop forever; `Map.tsx:89-130` re-rasterizes full `ImageData` on every pose tick without DPR scaling; `SurfaceMeshView.tsx` uses flat `MeshBasicMaterial` without tone mapping or smooth orbit damping; and `App.tsx` eagerly bundles `ArchitecturePage`, `LangGraphView`, and `SurfaceMeshView` into the 336 KB initial JS bundle.

Landing this plan makes the web simulation dramatically lighter (near-0% idle GPU/camera-encoding burn, lower backend RAM and lock latency, smaller initial JS bundle) while visibly sharpening 2D/3D rendering quality and porting seamlessly to the physical NARA wheelchair (NVIDIA Jetson Orin AGX, ARM64 Linux, ROS 2 Jazzy, `GIPAR/noblenara`).

## Current state

### Native Rust fast core (already built & verified in Cycle 1)
- `native/nara_fast_core/` (`Cargo.toml`, `src/lib.rs`, `build.sh`, `README.md`, `libnara_fast_core.so` — 332 KB, zero external crates, builds offline in ~0.6 s, max symbol version `GLIBC_2.35`, verified on both host `glibc 2.44` and Docker `nara-hmi:vision` Ubuntu 24.04 `glibc 2.39`, 10 Rust tests + `clippy --all-targets -- -D warnings` clean).
- `core/fast_kernels.py` — typed `ctypes` bridge exposing:
  - `backend_name() -> Literal['rust', 'python']`, `rust_available() -> bool`
  - `filter_lidar_scan(...)` (**3.0×** faster in Docker)
  - `swept_collision_min_clearance(...)` (**11.1×** faster in Docker)
  - `swept_box_collision(...)` (**17.9×** faster in Docker; exact bit-for-bit drop-in for `nara_safety.swept_collision`)
  - `rgbd_voxel_project(...)` (**16.1×** faster in Docker)
  - `footprint_batch_free(...)` (**130.9×** faster in Docker)
- `nara-sim/tests/test_rust_fast_kernels.py` — 30 tests (with `test_generalization_invariants.py`) verified passing inside `nara-hmi:vision`.

### Hot code locations & excerpts (verified before Cycle-1 edits)
- `core/safety_bridge.py:589-622` — `SafetyNavigationBridge.on_scan()` manually runs `np.convolve` close-cluster detection, `transform_xy`, and `FOOTPRINT` self-filtering on every 20–30 Hz LiDAR message.
- `nara-sim/src/smartwheelchair/scripts/nara_safety.py:36-117` — `swept_collision()` runs a Python `for t in times:` loop (up to 500 steps) allocating NumPy arrays on every 30 Hz safety tick.
- `nara-sim/src/smartwheelchair/scripts/nara_mapping.py:155-189` — `RGBDMap.fuse()` projects strided RGB-D pixels via `project_pixels()` + `np.unique(keys, axis=0, return_index=True)`.
- `nara-sim/src/smartwheelchair/scripts/nara_surface_mesh.py:217-357` — `SurfaceMesh` keeps only a single `(cache_key, cache)` entry, stores Python float lists for positions/colors, and re-reads `.json.gz` archive files + re-runs `_decimate_patch_triangles()` on every cache miss (`PERF-01`).
- `nara-sim/src/smartwheelchair/scripts/nara_navigation.py:31-80` — `footprint_is_free()` / `footprint_clearance()` / `local_path_hits_obstacle()` allocate `np.meshgrid` per pose in Python loops.
- `nara-sim/src/smartwheelchair/scripts/nara_rgbd_mapping.py:229-244, 1700-1739, 3356-3453` — `self.lock` is held across TF lookups, `memory.track_pose()`, `_inspect_region()`, `memory.lock` + `map.surface_objects()`, and the entire `_detect_doors` commit + `record_detector_view()` (`BUG-05`).
- `nara-sim/src/smartwheelchair/scripts/nara_agent_node.py:496-508` — `camera_callback()` unconditionally runs `cv2.imencode(".jpg", cv_img, [cv2.IMWRITE_JPEG_QUALITY, 70])` on every frame regardless of active viewers.
- `nara-sim/src/smartwheelchair/scripts/nara_web_server.py:1760-1797` — `camera_stream()` sleeps `0.02s` in a tight loop without tracking active viewer count or adaptive FPS/quality; `/api/perception/detections` (`lines 1962-1965`) lacks `ETag`/`304`.
- `nara-sim/src/smartwheelchair/urdf/narawheelchair.gazebo:170-266` — `camera_user` renders `800×800 @ 30 Hz` with per-pixel Gaussian noise (`always_on=true`); `hokuyo_link` sets `<visualize>true</visualize>`.
- `frontend/src/services/useRobotControl.ts:72-114` — polls `/api/state` every 500 ms with no `document.hidden` pause and calls `setState(snapshot)` unconditionally (re-rendering `<App />` at 2 Hz).
- `frontend/src/App.tsx:1-31, 227-244` — eagerly imports `ArchitecturePage` and `GraphPage`; `frontend/src/Components/Map.tsx:12` eagerly imports `SurfaceMeshView`.
- `frontend/src/Components/Map.tsx:89-130` — ROS-direct `<canvas>` sets raw `g.info.width × g.info.height` and redraws full `ImageData` on every pose callback.
- `frontend/src/Components/SurfaceMeshView.tsx:153-181` — uses `MeshBasicMaterial`, `enableDamping = false`, `pixelRatio <= 1.5`, no tone mapping, unthrottled `pointermove` raycasting.
- `frontend/src/Components/SceneView.tsx:121-147` — unconditional 60 FPS `requestAnimationFrame(render)` loop + unpaused 250 ms/1800 ms pollers.
- `frontend/src/Components/Dashboard/DetectionCamera.tsx:45-125` — polls `/api/perception/detections` every 350 ms without `If-None-Match` / `304`.

### Repo conventions & invariants (MUST preserve)
- **Safety independence (`test_generalization_invariants.py`)**: `core/*` and all safety/geometry scripts in `nara-sim/src/smartwheelchair/scripts/` MUST import ZERO LLM/VLM/HTTP/agent packages. `core/fast_kernels.py` already complies.
- **No world/scenario hardcoding**: Never add scenario names, world coordinates, or HSV color shortcuts.
- **Preserve brand & product constraints**: Do NOT touch `frontend/src/assets/Intro/fotodaporta.jpg`, `frontend/public/assets/selection/*`, or the GIPAR green/turquoise palette and login flow.
- **Canonical lock ordering**: `node.lock -> navigation.lock` (never `node.lock -> mapping.lock`, never `mapping.lock -> memory.lock -> map.lock` across heavy I/O or TF lookups).
- **Keep `CARGO_TARGET_DIR=/tmp/nara_fast_core_target`**: Never leave a `target/` directory inside the git repository.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Build & test Rust crate | `CARGO_TARGET_DIR=/tmp/nara_fast_core_target ./native/nara_fast_core/build.sh --test` | exit 0, 9+ Rust tests pass, `.so` ~352 KB |
| Rust parity + safety + mapping Docker pytest | `docker run --rm --network none --read-only --tmpfs /tmp -e ROS_LOG_DIR=/tmp/roslogs -e ROS_DOMAIN_ID=224 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 -m pytest -q -p no:cacheprovider /workspace/nara-sim/tests/test_rust_fast_kernels.py /workspace/nara-sim/tests/test_nara_safety.py /workspace/nara-sim/tests/test_nara_mapping.py /workspace/nara-sim/tests/test_surface_mesh.py /workspace/nara-sim/tests/test_nara_navigation.py /workspace/nara-sim/tests/test_unified_gateway.py /workspace/nara-sim/tests/test_generalization_invariants.py /workspace/tools/test_safety_bridge.py` | exit 0, all pass |
| Microbenchmark (Docker) | `docker run --rm --network none --read-only --tmpfs /tmp -e ROS_DOMAIN_ID=224 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 /workspace/nara-sim/tests/test_rust_fast_kernels.py` | exit 0, `backend: rust`, speedups printed |
| Frontend lint + typecheck + build | `npm run lint --prefix /home/aulo/Projetos/noblerobotics_hmi/frontend && npm run typecheck --prefix /home/aulo/Projetos/noblerobotics_hmi/frontend && npm run build --prefix /home/aulo/Projetos/noblerobotics_hmi/frontend` | exit 0, 0 errors/warnings; lazy chunks emitted |
| Full Tier-1 local CI | `/home/aulo/Projetos/noblerobotics_hmi/tools/run_ci_local.sh --tier 1` | exit 0, `CI_LOCAL_TIER1_OK` |

## Scope

**In scope** (the only files you should modify or create):
- `core/safety_bridge.py`
- `nara-sim/src/smartwheelchair/scripts/nara_safety.py`
- `nara-sim/src/smartwheelchair/scripts/nara_mapping.py`
- `nara-sim/src/smartwheelchair/scripts/nara_surface_mesh.py`
- `nara-sim/src/smartwheelchair/scripts/nara_navigation.py`
- `nara-sim/src/smartwheelchair/scripts/nara_rgbd_mapping.py`
- `nara-sim/src/smartwheelchair/scripts/nara_agent_node.py`
- `nara-sim/src/smartwheelchair/scripts/nara_web_server.py`
- `nara-sim/src/smartwheelchair/urdf/narawheelchair.gazebo`
- `nara-sim/src/smartwheelchair/launch/noblenara.launch.py`
- `frontend/src/App.tsx`
- `frontend/src/services/useRobotControl.ts`
- `frontend/src/Components/Map.tsx`
- `frontend/src/Components/SurfaceMeshView.tsx`
- `frontend/src/Components/SceneView.tsx`
- `frontend/src/Components/Research.tsx`
- `frontend/src/Components/Dashboard/DetectionCamera.tsx`
- `nara-sim/tests/test_web_sim_performance.py` (create)

**Out of scope** (do NOT touch):
- `native/nara_fast_core/*` and `core/fast_kernels.py` (unless a verified ABI bug blocks wiring — in which case STOP and report first).
- `frontend/src/assets/Intro/fotodaporta.jpg`, `frontend/public/assets/selection/*`, login/auth logic, or `backend/agent/*` LLM/VLM prompts.
- Perception camera `camera_link_zed2i` (`640×480 @ 15 Hz`) and LiDAR scan rates/resolutions (`hokuyo_link` 720 rays @ 20 Hz, `rear_safety_sensor` 181 rays @ 30 Hz) — NEVER degrade safety or perception accuracy.

## Git workflow

- Operate directly on the live working tree on branch `AULO-LLM` (do NOT run `git commit`, `git push`, `git reset`, `git checkout`, or `git clean`).

## Steps

### Step 1: Wire `core/fast_kernels.py` into `core/safety_bridge.py` & `nara_safety.py` (Zero Behavior Drift)
1. In `nara-sim/src/smartwheelchair/scripts/nara_safety.py`:
   - Lazily/safely import `swept_box_collision` from `core.fast_kernels` (guarding `ImportError` so standalone script imports without repo root on `sys.path` still work cleanly).
   - Inside `swept_collision(points, linear, angular, horizon=1.2, margin=SAFETY_MARGIN)`:
     - Keep all existing Python type/finiteness/shape guards (`_finite_number`, `horizon < 0`, `margin < 0`, `linear == 0 and angular == 0`, `_to_points`).
     - When `swept_box_collision` is available and `horizon == 1.2` or arbitrary valid `(horizon, margin)`, delegate the inner swept loop to `swept_box_collision(arr, float(linear), float(angular), float(horizon), float(margin), FOOTPRINT)`.
     - Keep the existing NumPy implementation intact as fallback if `core.fast_kernels` cannot be imported.
2. In `core/safety_bridge.py`:
   - Import `filter_lidar_scan` from `core.fast_kernels`.
   - In `SafetyNavigationBridge.on_scan()` (`lines 589-622`):
     - Compute `yaw` and `(c, s, tx, ty)` from validated `tf`.
     - Call `res = filter_lidar_scan(msg.ranges, msg.range_min, msg.range_max, msg.angle_min, msg.angle_increment, cos_y=c, sin_y=s, tx=p.x, ty=p.y, max_keep_range=6.0, footprint=FOOTPRINT, min_usable_ratio=0.8, close_cluster_min=3)`.
     - If `not res.ok`: `return` (fail-closed — identical to old `if (usable | close_cluster).mean() < 0.8: return`).
     - Set `filtered = res.points_xy` (set `write=False` flag on non-empty arrays, or `_EMPTY_POINTS` when empty).

**Verify**:
`docker run --rm --network none --read-only --tmpfs /tmp -e ROS_DOMAIN_ID=224 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 -m pytest -q -p no:cacheprovider /workspace/nara-sim/tests/test_nara_safety.py /workspace/tools/test_safety_bridge.py /workspace/nara-sim/tests/test_generalization_invariants.py` → exit 0, all pass with BOTH `NARA_FAST_KERNELS_BACKEND=rust` and `NARA_FAST_KERNELS_BACKEND=python`.

### Step 2: Wire `core/fast_kernels.py` into `nara_mapping.py` & `nara_navigation.py`
1. In `nara-sim/src/smartwheelchair/scripts/nara_mapping.py` (`RGBDMap.fuse`, `lines 155-189`):
   - Import `rgbd_voxel_project` from `core.fast_kernels` (with `ImportError` fallback).
   - After validating shapes/intrinsics/transform finiteness, call `proj = rgbd_voxel_project(depth, rgb, k, optical_to_fixed, stride=self.stride, min_depth=0.25, max_depth=8.0, voxel_m=self.voxel_m)`.
   - If `proj.ok and proj.points_xyzrgb.shape[0] > 0`, fuse `(proj.voxel_keys, proj.points_xyzrgb)` directly into `self.voxels` under `self.lock` (using the exact same `0.5 * (old + value)` EMA and LRU eviction). Return `int(proj.points_xyzrgb.shape[0])` (or `0` when empty).
   - Confirm every existing `test_nara_mapping.py` assertion passes unchanged!
2. In `nara-sim/src/smartwheelchair/scripts/nara_navigation.py` (`local_path_hits_obstacle`, `lines 62-80`):
   - Import `footprint_batch_free` from `core.fast_kernels` (with `ImportError` fallback).
   - Pre-collect all interpolated `(x, y, yaw)` sample poses along the path, then run a single conservative circumscribed-disk batch pre-filter via `footprint_batch_free(...)`:
     - Compute the asymmetric URDF footprint geometric center `cx = 0.5 * (xmin + xmax)`, `cy = 0.5 * (ymin + ymax)` and exact centered circumscribed radius `circumscribed_radius = math.hypot(0.5 * (xmax - xmin) + SAFETY_MARGIN, 0.5 * (ymax - ymin) + SAFETY_MARGIN)`.
     - For each sampled pose `(x, y, yaw)`, transform the footprint center into map coordinates: `centers_xy[i] = (x + math.cos(yaw) * cx - math.sin(yaw) * cy, y + math.sin(yaw) * cx + math.cos(yaw) * cy)` (alternatively, pass raw `(x, y)` with origin-centered `math.hypot(max(abs(xmin), abs(xmax)) + SAFETY_MARGIN, max(abs(ymin), abs(ymax)) + SAFETY_MARGIN)` — the rotated-center disk is tighter and strictly encloses every corner of NARA's padded rotated rectangle!).
     - Call `batch_free = footprint_batch_free(grid, origin[0], origin[1], resolution, circumscribed_radius, centers_xy, occ_threshold=25)` in one C call.
     - **Conservative exact short-circuit** (ZERO false negatives, ZERO false positives):
       - Any pose where `batch_free[i] == 1` (the enclosing disk is completely free inside the map) is **mathematically guaranteed** to have zero occupied cells inside the padded rotated rectangle -> skip `_footprint_indices()` completely!
       - Any pose where `batch_free[i] == 0` (disk touches an occupied cell, unknown cell, or map boundary) falls through to the exact `_footprint_indices()` rotated box check (preserving `local_path_hits_obstacle`'s exact semantics where out-of-bounds and unknown `-1` cells do not trigger a hit while `>= 25` does)!

**Verify**:
`docker run --rm --network none --read-only --tmpfs /tmp -e ROS_DOMAIN_ID=224 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 -m pytest -q -p no:cacheprovider /workspace/nara-sim/tests/test_nara_mapping.py /workspace/nara-sim/tests/test_nara_navigation.py /workspace/nara-sim/tests/test_nara_exploration.py` → exit 0, all pass.

### Step 3: Optimize `SurfaceMesh` RAM & decimation cache (`PERF-01`) and fix `nara_rgbd_mapping.py` lock contention (`BUG-05`)
1. In `nara-sim/src/smartwheelchair/scripts/nara_surface_mesh.py`:
   - Add a bounded per-patch decimation LRU cache `self._decimation_cache: OrderedDict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]]` (max 64 entries, keyed by `(patch_id, per_patch)` storing compact `(positions_f32, colors_f32_or_u8, indices_i32)`).
   - When `snapshot(poses, max_triangles)` runs after a 1 mm SLAM pose update, load decimated patch geometry from `self._decimation_cache` instead of re-opening `.json.gz` files and re-running `_decimate_patch_triangles()`, then apply only the fast vectorized 2D yaw+xy rebase!
   - Clear `self._decimation_cache` in `restore()` and cap memory cleanly. Preserve exact JSON schema (`vertices`, `colors`, `triangles`, `version`, `patch_ranges`, `elevation_bounds`, etc.) and `.PLY` export output.
2. In `nara-sim/src/smartwheelchair/scripts/nara_rgbd_mapping.py` (`BUG-05`):
   - **`_track_visits()` (`lines 229-244`)**: Snapshot `(suspended, localization, fixed_frame, generation)` under `self.lock`, release `self.lock`, execute `self.tf.lookup_transform(...)`, `self.memory.track_pose(...)`, and `_inspect_region(...)` OUTSIDE `self.lock` (re-acquiring `self.lock` only for brief status/event state updates).
   - **`_schedule_doors()` (`lines 3356-3377`)**: Read `(packet, last_door_stamp, fixed_frame, slam_poses)` under `self.lock`, release `self.lock` BEFORE calling `self.tf.lookup_transform(...)` and `self.memory.reserve(capture)`, then re-acquire `self.lock` to verify `packet[4] > self.last_door_stamp` and submit `self.door_future`.
   - **`_detect_doors()` (`lines 3422-3453`)**: Perform `memory.register_doors()`, `memory.corroborate_jambs()`, `bind_door_ids()`, and `record_detector_view()` (which invokes `self.map.add_proposals()`) OUTSIDE `self.lock`; hold `self.lock` ONLY for the short state-swap assigning `self.detection_preview`, appending `self.detection_frames`, checking `generation == self.generation`, and updating `self.status['door_detector']`.
   - **`surface_snapshot()` (`lines 1700-1739`)**: Release `self.lock` BEFORE calling `self.map.surface_objects()` and acquiring `self.memory.lock` (matching canonical lock ordering).

**Verify**:
`docker run --rm --network none --read-only --tmpfs /tmp -e ROS_DOMAIN_ID=224 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 -m pytest -q -p no:cacheprovider /workspace/nara-sim/tests/test_surface_mesh.py /workspace/nara-sim/tests/test_rgbd_mapping.py /workspace/nara-sim/tests/test_nara_doors.py /workspace/nara-sim/tests/test_generalization_invariants.py` → exit 0, all pass.

### Step 4: On-demand MJPEG encoding, adaptive FPS/quality & conditional `/api/perception/detections` (`nara_agent_node.py` + `nara_web_server.py`)
1. In `nara-sim/src/smartwheelchair/scripts/nara_agent_node.py`:
   - Add thread-safe viewer counter methods (`register_camera_viewer()` / `unregister_camera_viewer()`, or atomic counter `self._camera_viewers = 0` + `self._camera_viewers_lock`) plus configurable env vars:
     - `NARA_MJPEG_FPS` (default `15`, clamped `1..30`)
     - `NARA_MJPEG_QUALITY` (default `78` for crisper web video, clamped `45..95`)
     - `NARA_MJPEG_ALWAYS_ENCODE` (default `0`; set `1` only for legacy callers/tests that expect eager JPEG bytes without a viewer).
   - In `camera_callback()` (`lines 496-508`):
     - Always store `self.latest_cv_frame = cv_img` and `self.last_camera_time = now` (preserving `get_latest_frame_b64()` for VLM snapshots!).
     - **Skip `cv2.imencode()` completely when `self._camera_viewers <= 0` and `NARA_MJPEG_ALWAYS_ENCODE != '1'`** (OR throttle encoding to `1.0 / NARA_MJPEG_FPS` seconds even when viewers are connected!).
     - Publish immutable tuple `self.latest_camera_frame = (seq, jpeg_bytes)` and notify an optional wakeup callback/event so `/api/camera_stream` wakes immediately on new frames instead of polling!
2. In `nara-sim/src/smartwheelchair/scripts/nara_web_server.py`:
   - In `camera_stream()` (`lines 1768-1796`):
     - Support optional query params `?fps=15&quality=78` (clamped safely) and enforce a bounded viewer cap (e.g. `MAX_CAMERA_VIEWERS = 16`, HTTP 429 if exceeded).
     - Increment `ros_node.register_camera_viewer()` on connect and guarantee `unregister_camera_viewer()` in `finally:` on disconnect/cancel!
     - Pace frames adaptively (`1.0 / min(req_fps, max_fps)`, backing off to `0.25s` wait when no new frames arrive instead of tight `0.02s` 50 Hz wakeups!).
   - In `/api/perception/detections` (`lines 1962-1966`):
     - Compute a lightweight `ETag` from `(ready, overlay_valid, stamp_s, len(doors), len(door_candidates), len(objects), door_inspection_sig, handle_sig)` and return HTTP `304 Not Modified` when `If-None-Match` matches (preserving exact 200 JSON response shape!).

**Verify**:
`docker run --rm --network none --read-only --tmpfs /tmp -e ROS_DOMAIN_ID=224 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 -m pytest -q -p no:cacheprovider /workspace/nara-sim/tests/test_unified_gateway.py /workspace/tools/test_gateway_security_hardening.py` → exit 0, all pass.

### Step 5: Lightweight, sharper Frontend (`useRobotControl.ts`, `App.tsx`, `Map.tsx`, `SurfaceMeshView.tsx`, `SceneView.tsx`, `Research.tsx`, `DetectionCamera.tsx`)
1. **`frontend/src/services/useRobotControl.ts`**:
   - Pause `/api/state` polling when `document.hidden === true`, aborting any in-flight request via `AbortController`, and trigger an immediate poll on `visibilitychange` when the tab becomes visible.
   - Shallow-compare the serialized/key operational fields of `snapshot` (excluding monotonically ticking sub-second `safety_bridge.age_s` unless it crosses the `0.5s` health boundary!) against `lastStateRef.current` before calling `setState(snapshot)` so idle operation produces **0 unnecessary `<App />` re-renders/s** instead of 2 full-tree re-renders/s!
2. **`frontend/src/App.tsx` & `frontend/src/Components/Map.tsx` (Code splitting)**:
   - Convert `GraphPage`, `ArchitecturePage` in `App.tsx` and `SurfaceMeshView` in `Map.tsx` to `React.lazy(...)` wrapped in `<Suspense fallback={...}>` (keep `PanelErrorBoundary` around them!).
3. **`frontend/src/Components/Map.tsx` (Crisp HiDPI 2D SLAM Map)**:
   - Cache the rasterized occupancy grid into an offscreen scratch `<canvas>` rebuilt ONLY when `grid.current` actually updates (never re-loop `ImageData` on every pose tick!).
   - Size the display `<canvas>` with `window.devicePixelRatio` (clamped `<= 2`), composite the cached grid with `ctx.imageSmoothingEnabled = false` for razor-sharp walls, and draw a crisp directional robot heading chevron/marker instead of a low-res blurry circle!
4. **`frontend/src/Components/SurfaceMeshView.tsx` (Crisper 3D Mesh, 0% Idle GPU)**:
   - Upgrade renderer settings: `renderer.toneMapping = THREE.ACESFilmicToneMapping`, `renderer.toneMappingExposure = 1.05`, `renderer.setPixelRatio(Math.min(devicePixelRatio, 2))`.
   - Enable smooth `controls.enableDamping = true; controls.dampingFactor = 0.10` backed by a **demand-driven `invalidate()` scheduler**: start a rAF loop ONLY on `controls 'change'` / resize / mesh update / hover change, and **automatically cancel rAF once camera position + target delta `< 1e-4` for 2 consecutive frames** (`0%` idle GPU usage!).
   - Compute vertex normals (`geometry.computeVertexNormals()`) and add soft studio hemisphere + directional key/fill lights with a toolbar toggle **"Iluminação 3D" / shaded vs flat** (`MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide })` default for crisp depth perception, switching cleanly to `MeshBasicMaterial` on toggle).
   - Throttle `pointermove` raycasting to at most once per `requestAnimationFrame`.
5. **`frontend/src/Components/SceneView.tsx` & `frontend/src/Components/Research.tsx`**:
   - Replace the unconditional 60 FPS `requestAnimationFrame(render)` loop in `SceneView.tsx:121-126` with the same demand-driven `invalidate()` scheduler (re-render only on `controls 'change'`, resize, keyboard pan, pose delta `> 1e-3`, cloud update, or damping settle!).
   - Pause `SceneView.tsx` (`/api/state`, `/api/navigation`, `/api/mapping`) and `Research.tsx` (`MissionBar` `/api/state`) pollers when `document.hidden === true`, resuming cleanly on `visibilitychange`, and pass `ETag`/`If-None-Match` (`gatewayConditional`) on `/api/navigation` and `/api/mapping`.
6. **`frontend/src/Components/Dashboard/DetectionCamera.tsx`**:
   - Use `gatewayConditional` (or `If-None-Match` header with `lastEtag`) on `/api/perception/detections` so unchanged `304` responses skip JSON parsing and React state updates completely.

**Verify**:
`npm run lint --prefix /home/aulo/Projetos/noblerobotics_hmi/frontend && npm run typecheck --prefix /home/aulo/Projetos/noblerobotics_hmi/frontend && npm run build --prefix /home/aulo/Projetos/noblerobotics_hmi/frontend` → exit 0, 0 errors/warnings; confirm `frontend/dist/assets/` emits separate lazy JS chunks for `SurfaceMeshView`, `LangGraphView`, and `ArchitecturePage` and smaller main `index-*.js`.

### Step 6: Gazebo Sensor Optimization (`narawheelchair.gazebo` & `noblenara.launch.py`)
1. In `nara-sim/src/smartwheelchair/urdf/narawheelchair.gazebo`:
   - Add xacro arguments (with safe lightweight defaults) in `noblenara.launch.py` and `narawheelchair.gazebo`:
     - `user_camera_rate` default `10` (down from `30.0` Hz!)
     - `user_camera_width` default `480`, `user_camera_height` default `360` (down from `800×800` — reduces `camera_user` Gazebo pixel throughput from **57.6 Mpx/s** to **1.73 Mpx/s**, a **33× reduction** in unused secondary camera rendering load!).
     - Set Hokuyo LiDAR `<visualize>false</visualize>` (line 203) to avoid rendering 720 debug ray lines in Gazebo GUI while preserving exact 720-ray @ 20 Hz physics/scan data.
   - Leave `camera_link_zed2i` (`640×480 @ $(arg camera_rate)` default 15 Hz RGB-D) and both safety LiDARs (`hokuyo_link` 720 @ 20 Hz, `rear_safety_sensor` 181 @ 30 Hz) **100% unchanged** in resolution and rate!

**Verify**:
`docker run --rm --network none --read-only --tmpfs /tmp -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision xacro /workspace/nara-sim/src/smartwheelchair/urdf/narawheelchair.xacro robot_name:=alfa camera_type:=rgbd_camera camera_rate:=15 camera_height:=1.10 camera_pitch:=0.0 > /tmp/nara_check.urdf && grep -c "camera_link_zed2i" /tmp/nara_check.urdf` → exit 0, valid URDF XML output.

### Step 7: Write `nara-sim/tests/test_web_sim_performance.py` & Run Full Verification
Create `nara-sim/tests/test_web_sim_performance.py` testing:
1. `nara_safety.swept_collision()` uses Rust `swept_box_collision` and produces 100% identical outputs with `NARA_FAST_KERNELS_BACKEND=rust` vs `python`.
2. `SafetyNavigationBridge.on_scan()` produces identical obstacle points and close-cluster counts with Rust vs Python fallback.
3. `RGBDMap.fuse()` produces identical voxel keys/values with Rust vs Python fallback.
4. `SurfaceMesh.snapshot()` hits its per-patch decimation cache on SLAM pose rebasing without re-reading `.json.gz` archive files from disk (`PERF-01`).
5. `NaraRosNode.camera_callback()` skips `cv2.imencode()` when 0 viewers are registered and resumes encoding immediately when a viewer registers.
6. `/api/perception/detections` returns `ETag` and `304 Not Modified` on unchanged `If-None-Match`.
7. `nara_navigation.local_path_hits_obstacle()` produces identical results with and without the Rust circular pre-filter across free, occupied, unknown, and boundary paths.

**Verify**:
Run the full Docker pytest command from "Commands you will need" AND `/home/aulo/Projetos/noblerobotics_hmi/tools/run_ci_local.sh --tier 1` → exit 0, `CI_LOCAL_TIER1_OK`.

## Physical NARA Deployment Note (NVIDIA Jetson Orin AGX, ARM64, `GIPAR/noblenara`)

1. **Zero-dependency native ARM64 build**: `native/nara_fast_core` uses zero external crates and Rust edition 2021. On the physical Jetson Orin AGX (ROS 2 Jazzy, Ubuntu 24.04 ARM64 or JetPack 6 Ubuntu 22.04 ARM64), build natively offline in `< 2 s`:
   ```bash
   RUSTFLAGS="-C target-cpu=cortex-a78ae" CARGO_TARGET_DIR=/tmp/nara_fast_core_target \
     ./native/nara_fast_core/build.sh --test
   ```
2. **Real-hardware sensor contract preserved**: None of the Gazebo URDF tuning affects the physical wheelchair (`GIPAR/noblenara` uses physical ZED 2i + Hokuyo drivers). The exact same Rust `libnara_fast_core.so` kernels accelerate on-board safety filtering (`SafetyNavigationBridge`, `nara_safety`), RGB-D voxel mapping (`RGBDMap`), and Nav2 occupancy clearance on ARM64 NEON, cutting Jetson CPU usage and freeing thermal/memory headroom for local VLM/YOLO inference.
3. **Graceful fallback**: If the repo is copied from an `x86_64` workstation to the Jetson without rebuilding `.so`, `ctypes.CDLL` cleanly rejects the foreign ELF architecture and `core/fast_kernels.py` falls back transparently to pure Python/NumPy with zero downtime.

## Done criteria

Machine-checkable. ALL must hold:

- [ ] `CARGO_TARGET_DIR=/tmp/nara_fast_core_target ./native/nara_fast_core/build.sh --test` exits 0
- [ ] All targeted Docker pytest suites (`test_rust_fast_kernels.py`, `test_web_sim_performance.py`, `test_nara_safety.py`, `test_nara_mapping.py`, `test_surface_mesh.py`, `test_nara_navigation.py`, `test_unified_gateway.py`, `test_generalization_invariants.py`, `test_safety_bridge.py`) pass with 0 failures and 0 warnings
- [ ] `npm run lint`, `npm run typecheck`, and `npm run build` in `frontend/` exit 0 with 0 warnings and emit lazy chunks for `SurfaceMeshView`, `LangGraphView`, and `ArchitecturePage`
- [ ] `xacro` renders `narawheelchair.xacro` cleanly with updated `camera_user` args and untouched ZED 2i + LiDAR rates
- [ ] `/home/aulo/Projetos/noblerobotics_hmi/tools/run_ci_local.sh --tier 1` exits 0 (`CI_LOCAL_TIER1_OK`)
- [ ] No `target/` directory exists inside `native/nara_fast_core/` and no files outside Scope are modified (`git status`)

## STOP conditions

Stop and report back (do not improvise) if:

- Any existing test in `test_nara_safety.py`, `test_safety_bridge.py`, `test_nara_mapping.py`, or `test_nara_navigation.py` changes behavior between `NARA_FAST_KERNELS_BACKEND=rust` and `NARA_FAST_KERNELS_BACKEND=python`.
- `test_generalization_invariants.py` flags any import or literal in modified `core/*` or `nara-sim/src/smartwheelchair/scripts/*` files.
- A Cycle-1 edit in `nara_web_server.py`, `safety_bridge.py`, `SurfaceMeshView.tsx`, or `useRobotControl.ts` conflicts structurally with an excerpt above and cannot be reconciled cleanly without altering Cycle-1 security/safety guarantees.
- Wiring `camera_callback` viewer-gated encoding breaks any test in `test_unified_gateway.py` that reads `latest_jpeg_bytes` directly without opening `/api/camera_stream` (mitigate via `NARA_MJPEG_ALWAYS_ENCODE=1` or lazy encoding on `latest_jpeg_bytes` property — do NOT weaken tests).

## Maintenance notes

- Any change to `FOOTPRINT` or `SAFETY_MARGIN` in `nara_safety.py` is passed dynamically into `swept_box_collision` and `filter_lidar_scan` (no footprint constants are hardcoded in `native/nara_fast_core/src/lib.rs`).
- If `native/nara_fast_core/src/lib.rs` changes C struct fields or function signatures in the future, bump `NARA_FAST_CORE_ABI_VERSION` and `EXPECTED_ABI_VERSION` in `core/fast_kernels.py` in lockstep so stale `.so` files trigger clean Python fallback rather than ABI corruption.
- Follow-up deferred out of this plan: WebRTC/H.264 hardware-accelerated video streaming on Jetson NVENC (out of scope for CPU-only x86_64 simulation containers; viewer-gated adaptive MJPEG solves >90% of current CPU/bandwidth overhead with zero extra native codec dependencies).
