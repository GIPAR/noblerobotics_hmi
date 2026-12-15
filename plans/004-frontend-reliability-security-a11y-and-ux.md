# Plan 004: Fix Chat stop-latched UX/retry, remove vulnerable `roslib`/`ws`, add Error Boundaries & WCAG AA fixes

> **Executor instructions**: Follow this plan step by step. Run every verification command and confirm the expected result before moving on. Touch ONLY the files listed as in scope. Do NOT run `git commit`, `git push`, `git reset`, or `git checkout`. SKIP updating `plans/README.md`.

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: LOW-MED
- **Depends on**: none
- **Category**: security / bug / a11y / perf
- **Planned at**: commit `ffd33e7`, 2026-12-05

## Why this matters

Cycle-1 frontend auditing confirmed 5 HIGH production npm advisories solely from unused `roslib`/`ws`, plaintext login passwords retained in `GlobalStore` for the whole session, Chat deadlocking users in `"Parada travada"` with no inline unlock button or retry/cancel on backend errors, voice-chat stale languageMode closures, Enter-key double-submit, Settings stop button desyncing `useRobotControl`, Spacebar flooding 10 POST/s to `/api/explore/stop`, zero React Error Boundaries protecting the E-Stop bar, Web Speech TTS `onend` hangs, 1 Hz assertive screen-reader spam in `DoorHelpNotice`, unreadable low-contrast `MessageLog` error toasts, and `document.documentElement.lang` staying stuck on `pt-BR` in EN mode.

## Commands you will need

| Purpose | Command | Expected on success |
|---|---|---|
| Remove dead deps / verify audit | `npm audit --prefix /home/aulo/Projetos/noblerobotics_hmi/frontend --omit=dev` | 0 HIGH vulnerabilities from `roslib`/`ws` |
| Node unit tests | `node /home/aulo/Projetos/noblerobotics_hmi/tools/test_assistant_events.cjs && node /home/aulo/Projetos/noblerobotics_hmi/tools/test_speech_service.cjs` | exit 0, all pass |
| ESLint & TypeScript | `npm run lint --prefix /home/aulo/Projetos/noblerobotics_hmi/frontend && npm run typecheck --prefix /home/aulo/Projetos/noblerobotics_hmi/frontend` | exit 0, 0 errors/warnings |
| Vite production build | `npm run build --prefix /home/aulo/Projetos/noblerobotics_hmi/frontend` | exit 0 |

## Scope

**In scope** (ONLY files you may create or modify):
- `frontend/package.json`, `frontend/package-lock.json`
- `frontend/src/App.tsx`
- `frontend/src/Components/PanelErrorBoundary.tsx` (create)
- `frontend/src/Components/Chat.tsx`, `frontend/src/Components/Chat.css`
- `frontend/src/Components/Intro.tsx`, `frontend/src/Components/Intro.css`
- `frontend/src/Components/Configuration.tsx`, `frontend/src/Components/Configuration.css`
- `frontend/src/Components/DoorAccessPanel.tsx`
- `frontend/src/Components/DoorHelpNotice.tsx`
- `frontend/src/Components/MessageLog.tsx`, `frontend/src/Components/MessageLog.css`
- `frontend/src/Components/SurfaceMeshView.tsx`
- `frontend/src/Components/Dashboard/DetectionCamera.tsx`
- `frontend/src/contexts/Store.ts`
- `frontend/src/services/GatewayAPI.ts`
- `frontend/src/services/LLMService.ts`
- `frontend/src/services/ROS2Service.ts`
- `frontend/src/services/RobotRegistry.ts`
- `frontend/src/services/SpeechService.ts`
- `frontend/src/services/TeleopService.tsx`
- `frontend/src/services/useRobotControl.ts`
- `frontend/.env.example`
- `tools/test_assistant_events.cjs`
- `tools/test_speech_service.cjs`

**Out of scope** (do NOT touch):
- `frontend/src/assets/Intro/fotodaporta.jpg` (MUST be preserved per `PRODUCT.md`!)
- `frontend/public/assets/selection/*` (3D selection panorama & iframe visual design MUST be preserved!)
- GIPAR green/turquoise palette, Rajdhani/Trebuchet fonts, light/dark theme tokens.
- Any Python backend/core/nara-sim files.

## Steps

### Step 1: Remove dead vulnerable dependencies (`roslib`, `ws`, `@types/ws`) & update `frontend/.env.example`
1. Confirm zero imports of `roslib` or `ws` across `frontend/src/`.
2. Remove `roslib`, `ws`, and `@types/ws` using `npm uninstall --prefix frontend roslib ws @types/ws` (if network is unavailable, edit `package.json` cleanly or verify `npm uninstall` offline — note `npm uninstall` works offline with local cache/lockfile!).
3. Update `frontend/.env.example` to document `VITE_GATEWAY_URL=http://localhost:8000` instead of legacy `VITE_GEMINI_API_KEY`.

### Step 2: Stop retaining plaintext login password & harden gateway URLs (`Store.ts`, `Intro.tsx`, `DoorAccessPanel.tsx`, `RobotRegistry.ts`)
1. Move login `password` input state to local `useState('')` inside `Intro.tsx`, clearing it immediately on login success and unmount; remove plaintext password storage from `GlobalStore` (check all callers of `GlobalStore` across `frontend/src/` first!).
2. In `Store.ts`: make `logout()` route through `gatewayURL('/api/logout')`, wrap `localStorage.removeItem(...)` in `try/catch`, and sync `document.documentElement.lang` when `ChatStore.setLanguageMode()` changes (`'en-US'` -> `'en'`, `'pt-BR'`/`'auto'` -> `'pt-BR'`).
3. In `Intro.tsx`: route `/api/login-face` and `/api/login-form` through `gatewayURL(...)`, check `response.ok` before parsing JSON (handling non-JSON error responses gracefully), drop `User.name` from `applyLoginSuccess` deps so typing a username doesn't restart the face-login loop, and attach an `AbortController` to abort in-flight `/api/login-face` requests on cleanup.
4. In `DoorAccessPanel.tsx` & `RobotRegistry.ts`: route capture URLs through `gatewayURL(...)` and wrap dynamic path segments (`op.id`, `robot.id`, `keyframe_id`) with `encodeURIComponent(...)`.

### Step 3: Fix Chat stop-latched UX, error retry/cancel, voice stale closure & Enter double-submit (`App.tsx`, `Chat.tsx`, `Chat.css`, `LLMService.ts`, `GatewayAPI.ts`)
1. In `GatewayAPI.ts` & `LLMService.ts`: add optional `signal?: AbortSignal` support to `gateway(...)` and `askAssistantDetailed(prompt, languageModeOverride?, signal?)`, and return `ok: boolean` (and `aborted?: boolean`) on `AssistantReplyDetail` — keeping `askAssistant()` returning `Promise<string>` 100% backwards-compatible!
2. In `App.tsx`: pass `stopLatched={Boolean(control.state?.stop_latched)}`, `controlPending={control.pending}`, and `onReleaseControl={() => void control.release()}` into `<Chat />`, AND pass `onStop={() => void control.stop()}` into `<ConfigurationMenu />`. Stabilize `control.stop` / Escape listener dependency so 2 Hz polling doesn't churn the global `keydown` listener!
3. In `Chat.tsx` & `Chat.css`:
   - Render a clear, high-contrast inline stop-latched banner above the composer whenever `stopLatched` is true, with a one-click **"Liberar controle" / "Release control"** button (`disabled={controlPending}`) so operators never loop on `"Parada travada"`!
   - When `askAssistantDetailed` returns `ok: false` (and not aborted), do NOT speak the transport error via TTS; display an inline error status with a **"Tentar novamente" / "Retry"** button that resends the exact failed prompt (and while `Loading` is true, allow cancelling an in-flight request via `AbortController`).
   - Read `ChatStore.getState().languageMode` inside `askAssistant` so `SpeechtoText` never sends a stale language after switching `Auto | PT | EN`.
   - Guard Enter key (`if (Loading) return;`) so pressing Enter cannot bypass the disabled Send button.
   - Localize the remaining hardcoded PT-BR `aria-label` attributes in `Chat.tsx`.

### Step 4: Fix safety stop desync, Spacebar flood, `ROS2Service` epoch sync, Error Boundaries & `SpeechService` watchdog
1. `Configuration.tsx`: invoke `onStop()` prop (falling back to `ros.stopRobot()` only if omitted) so Settings Stop updates `useRobotControl` and closes WASD teleop consistently.
2. `TeleopService.tsx`: make Spacebar stop edge-triggered (`if (e.repeat) return;`, ignore when focus is on `button,a,[role="button"],input,textarea,select`), reset joystick handle transform in `clearInput()`, and add `role="application"`, `aria-label`, and `onPointerCancel` on the joystick control.
3. `ROS2Service.ts` & `useRobotControl.ts`: clear prior `this.reconnect` timer before scheduling a new one; expose `syncMotionEpoch(epoch: number)` on `ROS2Service` and call it when `useRobotControl.release()` succeeds.
4. Create `frontend/src/Components/PanelErrorBoundary.tsx` and wrap `<Dashboard />`, `<Chat />`, and secondary views/modals inside `App.tsx` so `<header className="operation-bar">` (E-Stop & Release) NEVER crashes if a child panel throws.
5. `SurfaceMeshView.tsx`: validate `Array.isArray(data.vertices) && Array.isArray(data.triangles)` before reading `.length`, and hoist a reusable scratch `Vector3` out of the per-frame marker render loop.
6. `DoorAccessPanel.tsx`: add `AbortController` unmount cleanup in `refresh()` and eliminate nested `setState` inside `setDoor`'s updater.
7. `SpeechService.ts`: add a bounded watchdog timer in `speak()` (checking `speechSynthesis.speaking` / fallback timeout) so a dropped Chromium `utterance.onend` event clears `this.speaking` and resumes STT cleanly.
8. `DetectionCamera.tsx`: skip `setSnapshot` / label-layout recomputation when `stamp_s` is unchanged.

### Step 5: WCAG 2.1 AA fixes (`DoorHelpNotice.tsx`, `MessageLog.tsx`, `MessageLog.css`, `Intro.css`, `Configuration.css`)
1. `DoorHelpNotice.tsx`: keep the static urgent message in `role="alert"` and mark the 1-second countdown `<span aria-live="off">` (no nested `role="status"` inside `role="alert"`).
2. `MessageLog.tsx` & `MessageLog.css`: add `role="alert"` (for errors) / `role="status"` (for info), upgrade colors to WCAG AA ≥4.5:1 contrast, replace fixed `height: 1.5rem` with `min-height: 1.5rem; height: auto;` so wrapped messages never clip, and add `@media (prefers-reduced-motion: reduce)`.
3. `Intro.css` & `Configuration.css`: add crisp `:focus-visible` outlines wherever `outline: none` was set on interactive elements.

### Step 6: Extend Node unit tests (`tools/test_assistant_events.cjs` & `tools/test_speech_service.cjs`)
1. Add assertions in `tools/test_assistant_events.cjs` for `askAssistantDetailed()` `ok: true`/`ok: false` + `AbortSignal` propagation and `askAssistant()` string backwards-compatibility.
2. Add a test in `tools/test_speech_service.cjs` verifying that `SpeechService.speak()` recovers from a dropped `utterance.onend` event via its watchdog timer and resumes listening.

## Done criteria

- [ ] `npm audit --prefix frontend --omit=dev` shows 0 advisories from `roslib`/`ws`
- [ ] `node tools/test_assistant_events.cjs && node tools/test_speech_service.cjs` exit 0
- [ ] `npm run lint --prefix frontend && npm run typecheck --prefix frontend && npm run build --prefix frontend` exit 0 with 0 errors/warnings
- [ ] `fotodaporta.jpg` and `frontend/public/assets/selection/*` untouched
- [ ] No files outside In scope are modified
