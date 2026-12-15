# Plan 001: Align `nara-pilot` runtime contract, fix VLM `closed_solid`, anaphora, `"faça isso"` offers & bilingual vetoes

> **Executor instructions**: Follow this plan step by step. Run every verification command and confirm the expected result before moving on. Touch ONLY the files listed as in scope. Do NOT run `git commit`, `git push`, `git reset`, or `git checkout`. SKIP updating `plans/README.md` (the coordinator maintains it).

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: LOW-MED
- **Depends on**: none
- **Category**: bug / tests / security
- **Planned at**: commit `ffd33e7`, 2026-12-05

## Why this matters

Full `N=480` blind evaluation confirms `nara-pilot-q8` achieves `99.38%` JGA / `0.00%` FGR (`nara-pilot-q4`: `99.17%` / `0.00%`), yet live runtime performance degraded because `_build_nara_pilot_world_state()` and `_nara_pilot_single_pass()` in `backend/agent/intent.py` suffered severe train-serve skew (`open_measured` mapped to `uncertain`, `robot.lidar_m`/`estop`/`mode` missing/wrong, `pending.type` mismatched, `places[].label` instead of `name`, `focus.last_event` hardcoded `"action:done"`, prior turns wrapped as JSON instead of plain text, missing `approach_door` goal preservation, over-broad `_uncertain_consent`, and read-only queries wiping pending dialogues). Simultaneously, `door_detail.py:209,218` instructs the local VLM to output `kind="solid"` which `VisualFrontalDoorRegion` (`visual_observation.py:78`) rejects with `ValidationError`, `door_dialogue.py` misses `"ela"`/`"ele"` anaphora and overwrites live `open_measured` state with stale closed state, NARA's `"Posso parar a 1,5 m..."` phrasing primes users into triggering L0 E-Stop, `"faça isso"` lacks scene-gated `pending_offer` handling, English queries bypass `graph.py:1629` accessibility veto and `graph.py:537` room listing, and `graph.py:2024-2088` embeds unescaped JSON into `<script>` and writes predictable `/tmp/nara_semantic_map_3d.html`.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Targeted Docker pytest | `docker run --rm --network none --read-only --tmpfs /tmp -e ROS_LOG_DIR=/tmp/roslogs -e ROS_DOMAIN_ID=218 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/workspace -v /home/aulo/Projetos/noblerobotics_hmi:/workspace:ro nara-hmi:vision python3 -m pytest -q -p no:cacheprovider /workspace/nara-sim/tests/test_nara_pilot_runtime.py /workspace/nara-sim/tests/test_chatbot_intelligence_bilingual.py /workspace/nara-sim/tests/test_active_door_inspection.py /workspace/nara-sim/tests/test_generalization_invariants.py /workspace/tools/test_intent_parser.py /workspace/tools/test_door_dialogue.py` | exit 0, all pass |

## Scope

**In scope** (ONLY files you may create or modify):
- `backend/agent/intent.py`
- `backend/agent/door_detail.py`
- `backend/agent/visual_observation.py`
- `backend/agent/door_dialogue.py`
- `backend/agent/graph.py`
- `backend/agent/binary_router.py`
- `nara-sim/tests/test_nara_pilot_runtime.py` (create)
- `nara-sim/tests/test_active_door_inspection.py`
- `nara-sim/tests/test_chatbot_intelligence_bilingual.py`

**Out of scope** (do NOT touch):
- `core/*`, `frontend/*`, `backend/auth.py`, `backend/people.py`, `backend/robots.py`, `backend/doors.py`, `nara-sim/src/*`, `tools/finetune/*`, `data/*`, `run_unified.sh`.
- NEVER weaken L0 `STOP` regex or `test_generalization_invariants.py` (no scenario/coordinate/color hardcoding, no LLM/VLM imports in safety/geometry).

## Steps

### Step 1: Fix `_canonical_pilot_door_state`, `_build_nara_pilot_world_state`, and `_nara_pilot_single_pass` (`backend/agent/intent.py` & `backend/agent/binary_router.py`)
1. Check `tools/finetune/schema_contract.py` (read-only!) for exact `project_prompt_world_state` field names (`robot.mode` in `idle|navigating|manual_assist|estop`, `robot.estop`, `robot.lidar_m`, `doors` sorted by `opt` omitting `dist_m` when `None`, `landmarks` capped at 6 with optional `free`, `places[].name`, `pending.type` in `door_choice|landmark_choice|corridor_side|manual_door|detour`, `focus.salient_door_opt`, `focus.salient_landmark_opt`, `focus.rejected_door_opts`, `focus.last_event`).
2. Fix `_canonical_pilot_door_state(door)` (`intent.py:751-770`):
   - Map `state in {'open', 'confirmed_open', 'open_measured'}` or `opening == 'open'` -> `'open'`.
   - Recognize glass cues (`glass_cues`, `glass_cues_visible`, `glass_barrier_detected`, `glass_hypothesis`, `glass_detected`, `glass`, `'glass'` in state/door_kind/kind, `'vidro'` in label). Only return `'closed_glass'` when glass cues are present or `state == 'closed_glass'` (do NOT mislabel a solid door with `blocking_surface_measured=True` and no glass cues as `'closed_glass'` — map solid blocking surface to `'closed_solid'` or `'closed'`).
3. Fix `_build_nara_pilot_world_state(context, lang)` (`intent.py:773-871`):
   - Read `telemetry = context.get('telemetry') if isinstance(context.get('telemetry'), dict) else {}` (as well as legacy top-level fallbacks) for `lidar_m` (`telemetry.get('lidar_front_m')` / `telemetry.get('front_min_m')` / `context.get('lidar_front_m')`), `estop` (`telemetry.get('stop_latched')` / `context.get('stop_latched')`), and `mode` (`'estop'` if estop, `'manual_assist'` if `pending_manual_door`, `'navigating'` if `telemetry.get('navigation_active')` or `context.get('conversation_only')`, else `'idle'`).
   - Sort `doors_list` by `opt` ascending; omit `'dist_m'` when `distance_m` is `None` or non-finite.
   - Cap `landmarks_list` to 6 (`[:6]`); include `'free': bool(lm['free'])` when present in `lm`.
   - Emit `places_list` with `'name'` (matching `schema_contract.py`), not `'label'`.
   - Emit trained `pending.type`: `'door_choice'` (for `pending_door`), `'landmark_choice'` (for `pending_landmark`), `'corridor_side'` (for `pending_route`), `'manual_door'`, `'detour'`. Include `pending_offer` cleanly when present.
   - Populate `focus`: read `discourse_focus` / `dialogue_focus` / `door_focus`, fall back to `pm.get('target_id') or pm.get('door_id')`, compute `salient_landmark_opt`, and format `last_event` from `last_action` (`action_type`/`target_id`/`safety_approved` when `tool`/`status` absent).
4. Fix `_nara_pilot_single_pass()` (`intent.py:874-1134`):
   - Pass plain-text alternating `user`/`assistant` turns from `compact_dialogue_window` (do NOT wrap assistant replies as `{"name":"chat",...}` JSON!).
   - Reject truncated responses (`payload.get('done') is False or payload.get('done_reason') == 'length'`), and accept native Ollama `message.tool_calls` fallback when `content` is empty.
   - Preserve `pending_door.get('goal') == 'approach_door'` when `name == 'cross_door'` during a pending approach-door choice (`effective_goal = 'approach_door'`).
   - Normalize `door_state` `'closed_glass'` -> `'glass'` and `'closed_solid'` -> `'closed'` before `model_validate`.
   - In `assist_door`: scope `_uncertain_consent(text)` strictly to physical/consent choices (`confirm_grip`, `authorize_pull`, `continue_pull`, `release_arm`) — allow polite questions for `request_help`, `approach_handle`, `inspect_viewpoint`, `verify_grip`, `status`; read `discourse_focus` (`salient_door_id`/`last_target_door_id`) before legacy keys; validate `allowed_choices` & `pm.get('invalidated')` & bare-`"sim"` safety interlock matching `_manual_door_turn`.
   - Keep `clear_dialogue=False` and `clear_manual_door=False` on read-only tools (`query_sensors`, `query_map`, `describe_scene`, `query_visible_doors`).
   - Validate `follow_corridor` ordinal lexical grounding (matching `_interpret_robot_intent`) and `cancel_clarification` false-cancel superseding guard.
   - In `binary_router.py`: add helper `ollama_num_ctx(model: str | None = None)` defaulting to `4096` for `nara-pilot*` models when `NARA_OLLAMA_NUM_CTX` env var is unset (keeping `8192` default for `qwen2.5:3b` and honoring explicit `NARA_OLLAMA_NUM_CTX` override!). Also replace `"para parar de frente"` in `binary_router.py:59` with `"para se posicionar de frente"`.

### Step 2: Fix local VLM `closed_solid` schema contradiction (`backend/agent/door_detail.py` & `backend/agent/visual_observation.py`)
1. In `backend/agent/visual_observation.py:78`, add `'solid'` to `VisualDoorRegion.kind` (`Literal['sliding','hinged','automatic','glass_sliding','solid','unknown']`) AND keep `consistent_candidate` fail-closed (`open_passage` / `state=='open'` still cannot have `kind == 'glass_sliding'` or `'solid'`!).
2. Verify `door_detail.py:209,218` parses a `closed_solid` + `kind="solid"` response cleanly into `VisualFrontalDoorRegion` while rejecting contradictory `open_passage` + `kind="solid"` fail-closed!

### Step 3: Fix `"ela"`/`"ele"` anaphora & stale closed-door overwrite (`backend/agent/door_dialogue.py`)
1. In `_ANAPHORA_RE['this']` (`door_dialogue.py:116-125`), add PT-BR prepositional pronoun forms `(?:para|pra|ate|por|com|a|de)\s+el[ae]s?` and EN `(?:face|open|reach|check|inspect|toward|towards)\s+it`.
2. At `door_dialogue.py:502-512`, merge live sensor state over stale option metadata (`merged = {**p, **live, 'option': p['option']}`) so a door that transitions `closed_hypothesis` -> `open_measured` reflects fresh live telemetry while preserving its displayed `option` number.

### Step 4: Fix `"Posso parar..."` E-Stop phrasing trap, scene-gated `pending_offer` (`"faça isso"`), English vetoes & 3D HTML export XSS (`backend/agent/graph.py`)
1. Replace outbound `"Posso parar a 1,5 m..."` / `"parar a 1,5 m"` standoff offer phrasing in `graph.py` (check all occurrences via grep) with `"Posso me aproximar a 1,5 m..."` / `"I can position myself 1.5 m..."` so NARA never primes users to say `"pare..."`.
2. Add scene-gated, TTL-bounded `pending_offer` state (modeled on `pending_navigation`) in `graph.py` + `intent.py`:
   - When NARA makes a single unambiguous actionable offer (e.g., approach nearest/target door at 1.5 m), record `pending_offer` with `map_id`, `generation`, `scene_stamp`, `tool`, `target_id`, and `options`.
   - When the user replies affirmatively (`"faça isso"`, `"pode fazer"`, `"beleza, vai"`, `"do it"`, `"go ahead"`), execute ONLY if the scene/target is still valid and there is a single unambiguous option; if a 2-option offer (`A ou B`) is active, concisely ask which option they prefer (1 or 2) — strictly fail-closed!
   - In `graph.py:1040-1057` (`node_approach_door` already-settled closed door), explicitly surface the offered assistance choices in the reply when `manual_door_dialogues.offer(...)` is called so the user knows what choices are active.
3. In `graph.py:1629`, expand the unverified-accessibility safety veto to cover English (`"accessible"`, `"step-free"`, `"step free"`, `"ramp"`, `"narrow"`, `"wheelchair accessible"`) and localize the refusal message via `tr(lang, ...)`.
4. In `graph.py:537-538`, expand mapped-room query detection to cover English (`"room"`, `"rooms"`, `"place"`, `"places"`, `"mapped"`, `"corridor"`, `"hallway"`, `"areas"`) and localize responses via `tr(lang, ...)`.
5. In `graph.py:2024-2088` (`node_map_3d_exporter` & `_render_3d_html`):
   - Escape `<`, `>`, `&`, `\u2028`, `\u2029` when serializing `traj_json` and `landmarks_json` inside `<script>` (`_safe_inline_json`).
   - Never fall back to predictable `/tmp/nara_semantic_map_3d.html`; write atomically via `tempfile.mkstemp(prefix='nara_semantic_map_3d_', suffix='.html', dir=...)` in a private/allowlisted directory.
   - Remove unused `cv2`/`base64` top-level imports in `graph.py` ONLY if verified completely unused across the entire file.

### Step 5: Write comprehensive characterization & regression tests
1. Create `nara-sim/tests/test_nara_pilot_runtime.py` covering:
   - `_build_nara_pilot_world_state` with real `observed_context()` shapes (`open_measured`, `closed_glass`, `closed_solid` with `blocking_surface_measured=True`, `telemetry` `lidar_m`/`estop`/`mode`, sorted `doors`, omitted `dist_m=None`, `places[].name`, `pending.type`, `focus.last_event` from `action_type`/`target_id`/`safety_approved`).
   - `_nara_pilot_single_pass` (mocked HTTP): plain-text history (no JSON wrapping), `done_reason=='length'` rejection, native `message.tool_calls`, `pending_door.goal=='approach_door'` preservation on `"1"`, polite `assist_door` questions (`"pode chamar ajuda?"`, `"como está?"`), read-only queries preserving pending dialogues, `closed_glass`/`closed_solid` normalization, `nara-pilot*` default `num_ctx=4096`.
   - `"vá até ela"` / `"fique de frente para ela"` anaphora resolution and live `closed -> open_measured` refresh in `door_dialogue.py`.
   - Scene-gated `"faça isso"` `pending_offer` acceptance (single offer executes; 2-option offer disambiguates; stale scene/map rejects fail-closed).
   - English accessibility veto (`"take me to the accessible panel"` refused!) and English mapped-room query (`"what rooms are mapped?"`).
   - `_render_3d_html` escapes `</script>` breakout payloads safely.
2. Add a `closed_solid` + `kind="solid"` test (and negative `open_passage` + `kind="solid"` rejection test) in `nara-sim/tests/test_active_door_inspection.py`.
3. Add `node_approach_door` branch tests (already-settled standoff open & closed with surfaced offer, `view_geom is None`, e-stop latch veto) in `nara-sim/tests/test_chatbot_intelligence_bilingual.py`.

## Done criteria

- [ ] All targeted Docker pytest suites pass with 0 failures and 0 warnings
- [ ] `test_generalization_invariants.py` passes 100%
- [ ] No files outside In scope are modified
- [ ] L0 E-Stop regex untouched and fail-closed

## STOP conditions

- If any test outside In scope fails due to an unexpected contract break, stop and report instead of editing out-of-scope files.
