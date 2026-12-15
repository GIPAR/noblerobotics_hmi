# Plan 003: Fix `AssistedDoorFSM` deadlock, fail-open `NaN`/TF gates, lock inversions & $O(N^2)$ door scans

> **Executor instructions**: Follow this plan step by step. Run every verification command and confirm the expected result before moving on. Touch ONLY the files listed as in scope. Do NOT run `git commit`, `git push`, `git reset`, or `git checkout`. SKIP updating `plans/README.md`.

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: LOW-MED
- **Depends on**: none
- **Category**: bug / perf / safety
- **Planned at**: commit `ffd33e7`, 2026-12-05

## Why this matters

Cycle-1 core safety & ROS auditing uncovered high-impact safety/concurrency bugs: `AssistedDoorFSM` can raise `ValueError` on safety vetoes or wedge permanently in `RELEASING_ARM` on scene changes; `transform_matrix()`, `verify_alignment_entry_gate()`, `knee_space()`, `NavigationService._map()`, `surface_in_measured_passage()`, and `inspect_pad_path()` contain fail-open `NaN` or unhandled `LinAlgError` paths; `SafetyNavigationBridge.tick()` holds `bridge.lock` across `adapter.request()` and 6 sites call `navigation.snapshot()` inside `node.lock`; `ManualPullAdapter` has FSM/session split-brain, fabricated `grip_stable_s=0.30`, and `bool(None)` veto bugs; `ClosedDoorObservations` performs $O(N^2)$ deepcopies at 2 Hz and misses SLAM rebasing in `record_transparent_hypothesis()`; `ExplorationService`/`NavigationService`/`NaraRosNode`/`SemanticMemory` have unprotected recovery/eviction/lock hazards; and `trajectory_points` grows unboundedly.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Targeted Docker pytest | `docker run --rm --network none --read-only --tmpfs /tmp -e ROS_LOG_DIR=/tmp/roslogs -e ROS_DOMAIN_ID=220 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 -m pytest -q -p no:cacheprovider /workspace/nara-sim/tests/test_core_safety_hardening.py /workspace/nara-sim/tests/test_assisted_door_fsm.py /workspace/nara-sim/tests/test_assisted_opening_e2e.py /workspace/nara-sim/tests/test_nara_safety.py /workspace/nara-sim/tests/test_nara_exploration.py /workspace/nara-sim/tests/test_nara_mapping.py /workspace/nara-sim/tests/test_nara_semantic_memory.py /workspace/nara-sim/tests/test_generalization_invariants.py /workspace/tools/test_safety_bridge.py /workspace/tools/test_manual_pull.py` | exit 0, all pass |

## Scope

**In scope** (ONLY files you may create or modify):
- `core/assisted_door_fsm.py`
- `core/safety_bridge.py`
- `backend/agent/manual_door.py`
- `nara-sim/src/smartwheelchair/scripts/nara_mapping.py`
- `nara-sim/src/smartwheelchair/scripts/nara_agent_node.py`
- `nara-sim/src/smartwheelchair/scripts/nara_table_approach.py`
- `nara-sim/src/smartwheelchair/scripts/nara_navigation.py`
- `nara-sim/src/smartwheelchair/scripts/nara_gripper_clearance.py`
- `nara-sim/src/smartwheelchair/scripts/nara_manual_pull_adapter.py`
- `nara-sim/src/smartwheelchair/scripts/nara_exploration.py`
- `nara-sim/src/smartwheelchair/scripts/nara_assistance_preflight.py`
- `nara-sim/src/smartwheelchair/scripts/nara_door_vision.py`
- `nara-sim/src/smartwheelchair/scripts/nara_closed_doors.py`
- `nara-sim/src/smartwheelchair/scripts/nara_semantic_memory.py`
- `nara-sim/src/smartwheelchair/scripts/nara_visit_memory.py`
- `nara-sim/tests/test_core_safety_hardening.py` (create)

**Out of scope** (do NOT touch):
- `backend/agent/intent.py`, `backend/agent/graph.py`, `nara_web_server.py`, `nara_rgbd_mapping.py` (deferred to Cycle 2), `frontend/*`, `tools/finetune/*`.
- Maintain strict `test_generalization_invariants.py` compliance (zero LLM/VLM/HTTP imports in `core/*` or geometry/safety scripts!).

## Steps

### Step 1: Fix `core/assisted_door_fsm.py` deadlock & veto crash
1. In `offer_user_choice()` (`lines 487-504`), reject if `self.arm_deployed` is `True` (`raise ValueError('Cannot offer user choice while arm is deployed')`).
2. In `_fail_closed()` (`lines 375-378`), when `self.state == AssistedDoorState.RELEASING_ARM` and `not self.arm_deployed`, transition `RELEASING_ARM -> VETOED` (`emit_notice='mission_vetoed'`) so scene violations after confirmed release in `confirm_arm_released()` terminate cleanly in `VETOED` instead of wedging in `RELEASING_ARM`.

### Step 2: Fix fail-open `NaN`/non-finite TF, pose, and `LinAlgError` gates
1. `nara_mapping.py:18-31` (`transform_matrix()`): check `all(math.isfinite(v) for v in (x, y, z, w, p.x, p.y, p.z))` and `abs(norm - 1.0) <= 0.05` (or non-zero finite norm — check existing tests to make sure non-unit test quaternions don't fail; if any test passes unnormalized finite quaternion like `(0,0,0,2)`, enforce `math.isfinite(norm) and norm >= 1e-6` plus all components finite!).
2. `nara_agent_node.py:247-290` (`update_safety_scan()`): guard `transform_matrix()` finiteness (if non-finite, do NOT refresh `self.scan_times[side]`!) and preserve contiguous `< range_min` close-obstacle clusters (matching `core/safety_bridge.py:576-609`!). Also bound `self.trajectory_points` using `collections.deque(maxlen=5000)` (or trim safely keeping list interface if tests index/slice it — check tests!) and protect `self.safety_reason` / `self.motion_progress` updates under `self.lock`.
3. `nara_table_approach.py:272,696-701`: check `all(math.isfinite(v) for v in (rx, ry, ryaw, ax, ay, ayaw))` in `verify_alignment_entry_gate()` (reject `'alignment_pose_error'` if non-finite) and check `math.isfinite(z)` / `np.isfinite` in `knee_space()` so `NaN` fails closed.
4. `nara_navigation.py:160-179` (`_map()`): validate `msg.info.width > 0`, `msg.info.height > 0`, `math.isfinite(msg.info.resolution) and msg.info.resolution > 0`, finite origin/quaternion, and `len(msg.data) == msg.info.width * msg.info.height`. Also protect `navigator_active`, `lifecycle_future`, and `_door_precision_restore` under `self.lock` (`lines 141-158, 389-458`), resetting stale `_door_precision_restore` if Nav2 lifecycle goes inactive!
5. `nara_gripper_clearance.py:739,889`: validate matrix finiteness before `evaluate_self_mask()` and catch `np.linalg.LinAlgError` fail-closed.
6. `nara_door_vision.py:1049,1124-1164`: validate finite `bbox`, `x`, `y`, `yaw`, `width_m` at the top of `surface_in_measured_passage()` and catch `np.linalg.LinAlgError` + non-finite inputs in `_fit_passage_plane()`.

### Step 3: Fix lock ordering & 30 Hz critical section (`core/safety_bridge.py`, `nara_manual_pull_adapter.py`, `nara_exploration.py`, `nara_assistance_preflight.py`, `backend/agent/manual_door.py`)
1. In `core/safety_bridge.py:647-656`: snapshot `(assisted, adapter, snap_epoch)` under `self.lock`, run `adapter.request(snap_epoch)` OUTSIDE `self.lock`, then re-acquire `self.lock` and re-verify `not self.estop and self.epoch == snap_epoch and self.assisted_adapter is adapter` before accepting the speed (mirroring `limit_velocity` at `lines 762-784`).
2. Remove `navigation.snapshot()` calls from inside `node.lock` across `nara_manual_pull_adapter.py:865`, `nara_exploration.py:284,311`, `nara_assistance_preflight.py:67-69`, and `backend/agent/manual_door.py:428` (read `nav_snap = node.navigation.snapshot()` BEFORE acquiring `node.lock`!).

### Step 4: Fix `ManualPullAdapter` split-brain, fabricated grip stability & `direction_ok=None` (`nara_manual_pull_adapter.py`)
1. In `begin_manual_grip()` (`lines 597-643`): validate `session.begin()` preconditions first or roll back / fail-closed `self.fsm` if `self.session.begin()` raises `ValueError` so FSM never sticks with `arm_deployed=True` while `session.active=False`.
2. In `_sync_choice()` (`lines 740-783`): on `confirm_grip`, require live `grip_since is not None` and `self.clock() - grip_since >= 0.30` (never fabricate `0.30` when `grip_since is None`!); if `self.fsm.*` raises `ValueError`, interrupt/roll back `ManualPullSession` so session and FSM stay synchronized.
3. In `_sync_tick()` (`lines 813-814`): when `measured_motion.get('direction_ok')` is `None`, resolve from `ManualPull`'s alignment check instead of `bool(None) -> False`; require `measured_motion.get('clearance_ok') is True` (fail closed when omitted!).
4. In `read_measurements()` (`lines 854-877`): when `self._opening_updated_at is None`, fail closed instead of treating opening telemetry as fresh `0.0`.

### Step 5: Fix `ClosedDoorObservations` $O(N^2)$ deepcopies & SLAM rebasing, `ExplorationService` error recovery & `SemanticMemory` disk-I/O lock
1. `nara_closed_doors.py:583-660`: match against `self.snapshot(poses)` in `record_transparent_hypothesis()`.
2. `nara_closed_doors.py:719,1002,1138-1142`: pass an already-computed snapshot list into `region_candidates(..., snapshot=snap)` and compute `snapshot(poses)` ONCE before the loop in `add()` and `projected_preview()`, eliminating $O(N^2)$ deepcopies!
3. `nara_exploration.py:303,370,454,464,509`: wrap post-recovery `self._pose()` in the existing `localization_fault` handler, guard `grid is None` before `grid.copy()`, and check the full latched-stop status set (`{'estop', 'estop_handshake_required', 'gateway_watchdog_latched', 'rogue_cmd_vel_publisher'}`).
4. `nara_semantic_memory.py:442,474,482,604-610` & `nara_visit_memory.py:165-169`: replace bare `next(...)` with `next(..., None)` (handling evicted keyframes cleanly without `StopIteration`); in `SemanticMemory.persist()`, copy snapshot payload under `self.lock` and perform JSON serialization + atomic file write OUTSIDE `self.lock`; remove duplicate `self.persist()` in `VisitMemory.add()` when already persisted by caller (verify tests first!).

### Step 6: Write `nara-sim/tests/test_core_safety_hardening.py`
Add focused regression tests for every fix above (`AssistedDoorFSM` `arm_deployed` + `RELEASING_ARM` scene-change -> `VETOED`, `transform_matrix` NaN, `verify_alignment_entry_gate` NaN, `knee_space` NaN, `NavigationService._map` invalid dims, `surface_in_measured_passage` NaN bbox, `SafetyNavigationBridge.tick` unlocked `adapter.request`, `ManualPullAdapter` `begin_manual_grip` rollback + `direction_ok=None` + `grip_since=None`, `ClosedDoorObservations` `record_transparent_hypothesis` SLAM rebase + single-snapshot call count, `SemanticMemory` evicted keyframe handling).

## Done criteria

- [ ] All targeted Docker pytest suites pass with 0 failures and 0 warnings
- [ ] `test_generalization_invariants.py` passes 100%
- [ ] No files outside In scope are modified
