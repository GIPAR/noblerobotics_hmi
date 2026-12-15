# Plan 002: Harden web gateway XSS/DoS/locks, `DoorRuntime` fsync, `robots.py` deadlock & `run_unified.sh`

> **Executor instructions**: Follow this plan step by step. Run every verification command and confirm the expected result before moving on. Touch ONLY the files listed as in scope. Do NOT run `git commit`, `git push`, `git reset`, or `git checkout`. SKIP updating `plans/README.md`.

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: LOW-MED
- **Depends on**: none
- **Category**: security / bug / dx
- **Planned at**: commit `ffd33e7`, 2026-12-05

## Why this matters

Cycle-1 security and gateway auditing confirmed multiple concrete production bugs and security hazards across the FastAPI gateway and backend modules: broadcast DOM XSS in `/research-legacy` (`appendStateLog`), unbounded `ChatRequest.message` and `/api/mapping/surface.ply?max_triangles=` memory amplification, HTTP 500 `KeyError` on `POST /api/mapping/observe` when `NARA_AI_ENABLED=0` and offline `None` dereferences, `DoorRuntime.password()`/`bind()` holding `access.lock` across `os.fsync()` (violating `core/door_access.py:63-66`), an AB-BA deadlock hazard in `backend/robots.py:169-196`, unsynchronized `RESET_SERVICE`/`SHARED_STATE` mutations and sequential head-of-line WebSocket broadcasts, unpersisted session revocations and missing `_check_origin` on mutating `session()`/`admin()` routes, synchronous `cv2.imdecode` on the event loop in `/api/login-face`, and dropped env vars + hardcoded image tag in `run_unified.sh`.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Targeted Docker pytest | `docker run --rm --network none --read-only --tmpfs /tmp -e ROS_LOG_DIR=/tmp/roslogs -e ROS_DOMAIN_ID=219 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 -m pytest -q -p no:cacheprovider /workspace/tools/test_gateway_security_hardening.py /workspace/tools/test_robot_registry.py /workspace/tools/test_door_access_api.py /workspace/nara-sim/tests/test_unified_gateway.py /workspace/nara-sim/tests/test_generalization_invariants.py` | exit 0, all pass |
| Shell syntax check | `bash -n /home/aulo/Projetos/noblerobotics_hmi/run_unified.sh` | exit 0 |

## Scope

**In scope** (ONLY files you may create or modify):
- `backend/auth.py`
- `backend/people.py`
- `backend/robots.py`
- `backend/doors.py`
- `nara-sim/src/smartwheelchair/scripts/nara_web_server.py`
- `run_unified.sh`
- `tools/test_gateway_security_hardening.py` (create)

**Out of scope** (do NOT touch):
- `backend/agent/*`, `core/*`, `frontend/*`, other `nara-sim/src/*` files, `tools/finetune/*`.
- Preserve `POST /api/explore/stop` unauthenticated panic-stop contract and existing local-dev test fixtures in `test_robot_registry.py` and `test_door_access_api.py` (do NOT break tests that rely on default dev login when `NARA_HMI_PASSWORD` is unset, while refusing non-loopback `0.0.0.0` binding without explicit `NARA_HMI_PASSWORD` if safe — verify existing tests!).

## Steps

### Step 1: Harden `backend/auth.py`
1. In `signing_key()`, validate `len(configured.encode()) >= 32` when `NARA_HMI_SESSION_KEY` is explicitly set (raise `RuntimeError` if too short — check existing tests first to ensure none pass a short test key; if any existing test passes a short key, inspect it first!).
2. Persist `_REVOKED_JTIS` atomically to `DATA_ROOT / '.revoked-jtis.json'` (`0o600`, pruned on load/save, failing gracefully if `DATA_ROOT` is read-only during tests) and load on demand so logouts survive restarts. Keep `clear_revocations()` clearing both memory and file (if writable).
3. In `session()` and `admin()`, enforce `_check_origin(request.headers)` on mutating HTTP methods (`POST`, `PUT`, `PATCH`, `DELETE`) when `auth_enforced()` is True (matching `require_session_if_configured`).
4. Make `_decode_token` reject tokens missing `jti` ONLY if all existing tests issue tokens via `issue_session()` (verify before tightening; keep backwards-safe if any test crafts raw payload without `jti` — check tests!).

### Step 2: Harden `backend/people.py`
1. Bound `_LOGIN_FAILURES` total entries (e.g. max 2048 keys with expired-entry sweep + oldest eviction) and add a per-IP aggregate rate-limit bucket (e.g. max 20 failures / 60 s per IP) so rotating usernames cannot bypass rate limiting or exhaust memory.
2. In `/api/login-face`:
   - Add per-IP rate limit (e.g. 15 req / 60 s) so concurrent 5 MB uploads cannot saturate workers.
   - Short-circuit before decoding when `PEOPLE.collection is None` (returning the same status message without running `cv2.imdecode`).
   - Move `cv2.imdecode` inside `asyncio.to_thread` (never block the FastAPI event loop) and guard extreme image dimensions (e.g. reject > 4096×4096 px).

### Step 3: Fix `backend/robots.py` AB-BA deadlock & model-serving headers
1. Split `LOCK` into `_PROFILE_LOCK` (profiles + uploads) and `_STREAM_LOCK` (camera stream registry).
2. In `robot_camera()`:
   - Validate topic type includes `'sensor_msgs/msg/Image'` from `get_topic_names_and_types()`.
   - Cap concurrent MJPEG viewers per topic (e.g. max 16) returning HTTP 429 if exceeded.
   - Perform `node.create_subscription(...)` and `node.destroy_subscription(...)` OUTSIDE `_STREAM_LOCK` (detach/attach under lock, run rclpy calls via `asyncio.to_thread` outside lock) so disconnecting the last viewer can never AB-BA deadlock with `receive()`.
3. In `GET /api/robot-models/{filename}`, add headers `X-Content-Type-Options: nosniff` and `Content-Disposition: attachment; filename="<filename>"`. In `upload_model`, enforce a total directory quota (e.g. 500 MB) in `DATA_ROOT / 'models'`.

### Step 4: Fix `backend/doors.py` lock/persistence invariant violation
1. Read `core/door_access.py:60-110` (read-only) to confirm `DoorAccess.set_password()` signature.
2. Refactor `DoorRuntime.password(device_id, password)` to delegate to `self.access.set_password(device_id, password, persist=...)` (or hash + persist atomic snapshot OUTSIDE `self.access.lock`, mutating `self.access.devices` and clearing `self.access.failures[device_id]` only after persistence succeeds).
3. Refactor `DoorRuntime.bind(device_id, observation_id)` so `save_config()` (`os.fsync`) NEVER executes while holding `self.access.lock` and mutates `self.bindings` only after disk persistence succeeds.

### Step 5: Fix `nara-sim/src/smartwheelchair/scripts/nara_web_server.py` & `run_unified.sh`
1. **DOM XSS fix (`nara_web_server.py:3174-3182`)**: Rewrite `appendStateLog()` to build `<span>` elements using `textContent` (zero `innerHTML` with untrusted `state`/`desc`/`timeStr`), and replace `Math.random()` in `legacyConvId` (`line 3298`) with `crypto.getRandomValues`.
2. **Input & DoS bounds**:
   - Set `ChatRequest.message: str = Field(..., min_length=1, max_length=2000)`.
   - Cap `max_triangles` in `export_surface_ply` (`Query(default=..., ge=1, le=500_000)` and clamp `full=True` to `500_000` so a single request cannot OOM the container).
3. **Security headers middleware**: Add lightweight HTTP middleware attaching `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`, and `X-Frame-Options: SAMEORIGIN` (compatible with 3D selection same-origin iframe!).
4. **Add `GET /api/health`**: Unauthenticated minimal readiness probe returning `{"status": "ok"}`.
5. **Fix HTTP 500 offline bugs**:
   - `observe_mapping()` (`line 1620`): use `result.get("reason") or result.get("detail") or "Observação recusada"` instead of crashing on `result["reason"]`.
   - `approve_semantic_goal` (`line 1214`), `configure_vision` (`line 1725`), `_read_annotated_detection_jpeg` (`line 1969`): guard `SHARED_STATE["ros_node"]`, `SHARED_STATE["agent_system"]`, and `node.mapping` against `None`, returning clean `HTTPException(503, ...)`.
6. **Fix concurrency & WebSocket DoS**:
   - Guard `RESET_SERVICE` lazy init (`line 287`) and `SHARED_STATE["state_history"]` / `SHARED_STATE["last_chat_messages"]` mutations/reads with a dedicated `threading.RLock`.
   - Cap active `/ws` clients (e.g. `MAX_WS_CLIENTS = 32`, rejecting excess with code `1008`).
   - Broadcast via `asyncio.gather(..., return_exceptions=True)` with bounded per-send timeout and explicitly `await ws.close(code=1008)` on timed-out/failed clients before dropping them.
7. **`run_unified.sh`**:
   - Forward `NARA_HMI_ADMIN_PASSWORD`, `NARA_HMI_SESSION_KEY`, `NARA_BIND_HOST`, `NARA_PROMPT_CONTRACT`, and `NARA_OLLAMA_KEEP_ALIVE` in the env allowlist (`line 73`).
   - Replace hardcoded `nara-hmi:jazzy` on `line 66` (`nara_safety_bridge`) with `"$NARA_HMI_IMAGE"`.
   - Use `http://127.0.0.1:8000/api/health` for the readiness curl probe (`line 81`) so startup succeeds even when `NARA_HMI_PASSWORD` is configured!

### Step 6: Write `tools/test_gateway_security_hardening.py`
Test every single fix cleanly offline:
- `appendStateLog` uses `textContent` (zero `div.innerHTML` assignment in `HTML_CONTENT`) and `legacyConvId` uses `crypto.getRandomValues`.
- `ChatRequest` rejects messages > 2000 chars (422); `export_surface_ply` rejects `max_triangles > 500_000` (422).
- `GET /api/health` returns 200 `{"status": "ok"}` even with `NARA_HMI_PASSWORD` set; security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`) are present.
- `/ws` rejects unauthorized/cross-origin upgrades when `NARA_HMI_PASSWORD` is set; mutating `admin()`/`session()` routes reject cross-origin `Origin` header when `auth_enforced()`.
- Session revocations persist across clearing in-memory `_REVOKED_JTIS` and reloading from disk.
- `/api/mapping/observe` handles missing `'reason'` key cleanly (HTTP 409, no 500); offline `approve_semantic_goal` / `configure_vision` return HTTP 503.
- `DoorRuntime.password()` clears prior lockouts and does not hold `access.lock` during disk persistence; `DoorRuntime.bind()` does not hold `access.lock` during disk persistence.
- `backend/robots.py` model download includes `nosniff` + `attachment` headers; `/api/login-face` rate-limits & rejects oversized/missing collection cleanly without blocking.

## Done criteria

- [ ] All targeted Docker pytest suites pass with 0 failures and 0 warnings
- [ ] `bash -n run_unified.sh` exits 0
- [ ] No files outside In scope are modified
- [ ] Never reproduce secret values in code/tests/logs

## STOP conditions

- If any existing test in `test_robot_registry.py`, `test_door_access_api.py`, or `test_unified_gateway.py` breaks because of an auth/signing-key assumption, inspect carefully and adapt minimally while preserving security properties — or stop and report if an out-of-scope test must change.
