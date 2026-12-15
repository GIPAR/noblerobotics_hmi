// Offline Node.js unit & structural regression tests for frontend I18N, HTTP 401/503 handling,
// useRobotControl stop() rejection safety, Chat role="log" a11y, SurfaceMeshView WebGL hygiene,
// and hidden-tab AbortController polling in LLMService & LangGraphView.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('../node_modules/typescript');

const REPO_ROOT = path.resolve(__dirname, '../..');
const flush = () => new Promise((resolve) => setImmediate(resolve));

function readSource(relPath) {
  return fs.readFileSync(path.resolve(REPO_ROOT, relPath), 'utf8');
}

function transpile(relPath) {
  let source = readSource(relPath);
  source = source.replace(/import\.meta\.env/g, '({ VITE_GATEWAY_URL: "" })');
  return ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      jsx: ts.JsxEmit.ReactJSX,
    },
  }).outputText;
}

// Minimal zustand `create` (curried + direct) for offline vm sandboxes.
function miniCreate(init) {
  const build = (initializer) => {
    let state;
    const listeners = new Set();
    const api = {
      getState: () => state,
      setState: (partial) => {
        const patch = typeof partial === 'function' ? partial(state) : partial;
        state = { ...state, ...patch };
        for (const l of listeners) l();
      },
      subscribe: (l) => {
        listeners.add(l);
        return () => listeners.delete(l);
      },
    };
    state = initializer(api.setState, api.getState, api);
    const hook = (sel) => (sel ? sel(state) : state);
    return Object.assign(hook, api);
  };
  return init ? build(init) : build;
}

const frontendRequire = require('node:module').createRequire(path.resolve(__dirname, '../package.json'));

(async () => {
  // 1. GatewayAPI: GatewayHttpError status preservation (401 vs 503) & bilingual formatGatewayError.
  const localStore = new Map();
  const mockDocument = { documentElement: { lang: 'pt-BR' } };
  let nextResponse = { status: 401, ok: false, body: { detail: 'Sessão expirada' } };
  const gatewayFetchCalls = [];
  const gatewaySandbox = {
    exports: {},
    AbortController,
    AbortSignal,
    DOMException,
    setTimeout,
    clearTimeout,
    localStorage: {
      getItem: (k) => localStore.get(k) ?? null,
      setItem: (k, v) => localStore.set(k, String(v)),
    },
    document: mockDocument,
    fetch: async (url, opts) => {
      gatewayFetchCalls.push({ url, opts });
      return {
        ok: nextResponse.ok,
        status: nextResponse.status,
        headers: new Map(),
        json: async () => nextResponse.body,
      };
    },
  };
  vm.runInNewContext(transpile('frontend/src/services/GatewayAPI.ts'), gatewaySandbox);
  const gw = gatewaySandbox.exports;

  await assert.rejects(gw.gateway('/api/session'), (err) => {
    assert.equal(err.status, 401);
    assert.equal(err.message, 'Sessão expirada');
    assert.equal(gw.isUnauthorizedError(err), true, 'HTTP 401 with JSON detail must be recognized as unauthorized');
    return true;
  });

  nextResponse = { status: 503, ok: false, body: { detail: 'Gateway restarting' } };
  await assert.rejects(gw.gateway('/api/session'), (err) => {
    assert.equal(err.status, 503);
    assert.equal(gw.isUnauthorizedError(err), false, 'HTTP 503 must NEVER trigger logout');
    return true;
  });
  assert.equal(gw.isUnauthorizedError(new TypeError('Failed to fetch')), false);
  assert.equal(gw.isUnauthorizedError(new DOMException('signal timed out', 'TimeoutError')), false);

  // Bilingual formatGatewayError (explicit lang + resolved localStorage/document lang for Map.tsx 2-arg calls).
  const timeoutErr = new DOMException('signal timed out', 'TimeoutError');
  const netErr = new TypeError('Failed to fetch');
  const http500Err = new gw.GatewayHttpError(500, 'Gateway: HTTP 500');

  assert.match(gw.formatGatewayError(timeoutErr, 'Não foi possível enviar o destino ao Nav2.'), /Tempo esgotado/);
  assert.match(gw.formatGatewayError(netErr, 'Não foi possível enviar o destino ao Nav2.'), /Falha de conexão/);

  localStore.set('nara_language_mode', 'en-US');
  mockDocument.documentElement.lang = 'en';
  assert.equal(
    gw.formatGatewayError(timeoutErr, 'Could not send goal to Nav2.'),
    'Communication with the robot timed out. Please try again shortly.',
    '2-arg formatGatewayError in Map.tsx must resolve EN mode without leaking PT-BR',
  );
  assert.equal(
    gw.formatGatewayError(netErr, 'Could not send goal to Nav2.'),
    'Failed to connect to the robot gateway.',
  );
  assert.equal(
    gw.formatGatewayError(http500Err, 'Could not send goal to Nav2.'),
    'Could not send goal to Nav2.',
  );
  assert.equal(gw.formatGatewayError(http500Err), 'Could not communicate with the robot.');
  assert.match(gw.formatGatewayError(timeoutErr, undefined, 'pt'), /Tempo esgotado/);

  // 1b. Propose-and-confirm endpoints reuse gateway() (same-origin cookies, JSON, error formatting, 480s confirm timeout).
  let lastTimeoutMs = null;
  const origSetTimeout = gatewaySandbox.setTimeout;
  gatewaySandbox.setTimeout = (fn, ms) => {
    lastTimeoutMs = ms;
    return origSetTimeout(fn, ms);
  };
  gatewayFetchCalls.length = 0;
  nextResponse = { status: 200, ok: true, body: { status: 'confirmed', proposal_id: 'p-42', safety_approved: true } };
  const confirmReply = await gw.confirmMotionProposal('p-42');
  assert.equal(confirmReply.status, 'confirmed');
  assert.equal(confirmReply.safety_approved, true);
  assert.equal(lastTimeoutMs, 480000, 'confirmMotionProposal must use a 480 s timeout matching /api/chat');
  assert.equal(gatewayFetchCalls[0].url, '/api/agent/confirm-proposal');
  assert.equal(gatewayFetchCalls[0].opts.method, 'POST');
  assert.equal(gatewayFetchCalls[0].opts.headers['Content-Type'], 'application/json');
  assert.deepEqual(JSON.parse(gatewayFetchCalls[0].opts.body), { proposal_id: 'p-42' });
  assert.ok(gatewayFetchCalls[0].opts.signal, 'confirmMotionProposal carries an AbortSignal timeout');

  nextResponse = { status: 200, ok: true, body: { status: 'canceled' } };
  await gw.cancelMotionProposal('  p-42  ');
  assert.equal(lastTimeoutMs, 10000, 'cancelMotionProposal keeps fast 10 s timeout');
  gatewaySandbox.setTimeout = origSetTimeout;
  assert.equal(gatewayFetchCalls[1].url, '/api/agent/cancel-proposal');
  assert.equal(gatewayFetchCalls[1].opts.method, 'POST');
  assert.deepEqual(JSON.parse(gatewayFetchCalls[1].opts.body), { proposal_id: 'p-42' });

  await gw.cancelMotionProposal();
  assert.deepEqual(JSON.parse(gatewayFetchCalls[2].opts.body), {}, 'Missing proposal id still POSTs {}');

  nextResponse = { status: 409, ok: false, body: { detail: 'Proposta expirada' } };
  await assert.rejects(gw.confirmMotionProposal('p-old'), (err) => {
    assert.equal(err.status, 409);
    assert.equal(err.message, 'Proposta expirada');
    assert.equal(gw.formatGatewayError(err, 'fallback', 'pt'), 'Proposta expirada');
    return true;
  });

  // Shared i18n module (messages.ts) used by useRobotControl, Battery.tsx and Chat.tsx sandboxes.
  const overlay = {};
  vm.runInNewContext(transpile('frontend/src/Components/Dashboard/detectionOverlayModel.ts'), {
    exports: overlay,
  });
  const meta = {};
  vm.runInNewContext(transpile('frontend/src/services/langGraphMeta.ts'), { exports: meta });
  let storeLangMode = 'auto';
  const i18nSandbox = {
    exports: {},
    require(name) {
      if (name === 'zustand') return { useStore: (s, sel) => sel(s.getState()) };
      if (name === '../contexts/Store') return { ChatStore: { getState: () => ({ languageMode: storeLangMode }) } };
      if (name === '../Components/Dashboard/detectionOverlayModel') return overlay;
      throw new Error(`Unexpected require in messages.ts: ${name}`);
    },
  };
  vm.runInNewContext(transpile('frontend/src/i18n/messages.ts'), i18nSandbox);
  const i18n = i18nSandbox.exports;

  // 2. LLMService watchAssistantEvents: pause on document.hidden, resume on visibilitychange, AbortController cleanup.
  const visibilityListeners = new Set();
  const docMock = {
    hidden: false,
    addEventListener(type, fn) {
      if (type === 'visibilitychange') visibilityListeners.add(fn);
    },
    removeEventListener(type, fn) {
      if (type === 'visibilitychange') visibilityListeners.delete(fn);
    },
  };
  const timers = new Map();
  let timerSeq = 0;
  const fetchCalls = [];
  const llmSandbox = {
    exports: {},
    crypto: require('node:crypto').webcrypto,
    AbortController,
    AbortSignal,
    DOMException,
    document: docMock,
    localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
    sessionStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
    setTimeout(fn) {
      timers.set(++timerSeq, fn);
      return timerSeq;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    fetch(url, opts) {
      const record = { url, signal: opts.signal, aborted: false, resolve: null };
      opts.signal?.addEventListener('abort', () => {
        record.aborted = true;
      });
      fetchCalls.push(record);
      return new Promise((resolve, reject) => {
        record.resolve = resolve;
        opts.signal?.addEventListener(
          'abort',
          () => reject(new DOMException('Aborted', 'AbortError')),
          { once: true },
        );
      });
    },
    require(name) {
      assert.equal(name, './GatewayAPI');
      return gw;
    },
  };
  vm.runInNewContext(transpile('frontend/src/services/LLMService.ts'), llmSandbox);

  const received = [];
  const stopWatch = llmSandbox.exports.watchAssistantEvents((ev) => received.push(ev));
  assert.equal(visibilityListeners.size, 1, 'watchAssistantEvents registers visibilitychange');
  assert.equal(fetchCalls.length, 1, 'Initial poll starts when visible');
  assert.ok(fetchCalls[0].signal, 'In-flight poll carries an AbortSignal');

  // Hide tab while fetch #1 is in flight -> aborts fetch #1 and schedules 0 timers!
  docMock.hidden = true;
  for (const fn of visibilityListeners) fn();
  await flush();
  assert.equal(fetchCalls[0].aborted, true, 'Hiding document aborts in-flight /api/chat/events poll');
  assert.equal(timers.size, 0, 'No poll timer remains active while document.hidden is true');
  assert.equal(fetchCalls.length, 1, 'No new poll starts while hidden');

  // Reveal tab -> immediately resumes polling!
  docMock.hidden = false;
  for (const fn of visibilityListeners) fn();
  assert.equal(fetchCalls.length, 2, 'Revealing tab resumes polling immediately');

  // Unmount/stop while fetch #2 is in flight -> aborts fetch #2 and removes listener!
  stopWatch();
  await flush();
  assert.equal(fetchCalls[1].aborted, true, 'Stopping watcher aborts in-flight poll');
  assert.equal(visibilityListeners.size, 0, 'Stopping watcher removes visibilitychange listener');
  assert.equal(timers.size, 0, 'Stopping watcher leaves 0 timers');

  // 3. useRobotControl.ts: stop() catches stopRobot() rejection without unhandled promise rejection.
  let langMode = 'en-US';
  let capturedError = '';
  let capturedPending = false;
  let hookIdx = 0;
  const reactState = [];
  const batteryWrites = [];
  const mockRos = {
    batteryData: { voltage: null, percentage: null, status: 'Sem dados' },
    setbatteryData(next) {
      batteryWrites.push(next);
      mockRos.batteryData = next;
    },
  };
  const controlSandbox = {
    exports: {},
    require(name) {
      if (name === 'react') {
        return {
          useCallback: (fn) => fn,
          useEffect: () => {},
          useRef: (v) => ({ current: v }),
          useState(initial) {
            const idx = hookIdx++;
            reactState[idx] = initial;
            return [
              reactState[idx],
              (val) => {
                reactState[idx] = val;
                if (idx % 4 === 1) capturedPending = val;
                if (idx % 4 === 2) capturedError = val;
              },
            ];
          },
        };
      }
      if (name === './GatewayAPI') return gw;
      if (name === './LLMService') return { getLanguageMode: () => langMode };
      if (name === 'zustand') return { create: miniCreate };
      if (name === '../contexts/Store') return { ROStore: { getState: () => mockRos } };
      if (name === '../i18n/messages') return i18n;
      throw new Error(`Unexpected require: ${name}`);
    },
  };
  vm.runInNewContext(transpile('frontend/src/services/useRobotControl.ts'), controlSandbox);

  hookIdx = 0;
  const ctl = controlSandbox.exports.useRobotControl(true, async () => {
    throw new Error('');
  });
  const stopResult = await ctl.stop();
  assert.equal(stopResult, false, 'Rejected stopRobot() resolves cleanly to false');
  assert.equal(capturedPending, false, 'Pending flag resets after rejected stopRobot()');
  assert.equal(capturedError, 'Stop not confirmed: check the connection.');

  langMode = 'pt-BR';
  hookIdx = 0;
  const ctlCustomErr = controlSandbox.exports.useRobotControl(true, async () => {
    throw new Error('Falha WebSocket');
  });
  assert.equal(await ctlCustomErr.stop(), false);
  assert.equal(capturedError, 'Falha WebSocket');

  hookIdx = 0;
  const ctlDefaultPt = controlSandbox.exports.useRobotControl(true, async () => {
    throw new Error('');
  });
  assert.equal(await ctlDefaultPt.stop(), false);
  assert.equal(capturedError, 'Parada não confirmada: verifique a conexão.');

  // 3b. isOperationalStateEquivalent: battery / mission_proposal / runtime_profile, 0 idle re-renders.
  const rc = controlSandbox.exports;
  const baseState = {
    status: 'idle',
    stop_latched: true,
    motion_epoch: 3,
    battery: { voltage: 24.31, percentage: 81, status: 'discharging' },
    mission_proposal: null,
    runtime_profile: { mode: 'real_chair', shadow_mode: false, confirm_motion: true, push_to_talk_default: true },
  };
  const withPatch = (patch) => ({ ...baseState, ...patch });
  assert.equal(rc.isOperationalStateEquivalent(baseState, withPatch({})), true, 'Identical idle snapshot is equivalent');
  assert.equal(
    rc.isOperationalStateEquivalent(baseState, withPatch({ battery: { voltage: 24.33, percentage: 81.2, status: 'discharging' } })),
    true,
    'Sub-0.1 V / sub-1 % battery jitter must not re-render <App />',
  );
  assert.equal(
    rc.isOperationalStateEquivalent(baseState, withPatch({ battery: { voltage: 24.31, percentage: 79, status: 'discharging' } })),
    false,
  );
  assert.equal(
    rc.isOperationalStateEquivalent(baseState, withPatch({ battery: { voltage: 24.31, percentage: 81, status: 'charging' } })),
    false,
  );
  assert.equal(rc.isOperationalStateEquivalent(baseState, withPatch({ battery: null })), false);
  assert.equal(
    rc.isOperationalStateEquivalent(baseState, withPatch({ battery: { voltage: null, percentage: null, status: 'unknown' } })),
    false,
    'Battery going null must re-render (never stale %)',
  );
  const proposalA = { proposal_id: 'p-1', action_type: 'navigate_to', summary: 'Ir até a mesa (2,1 m)', remaining_s: 19.6 };
  const withProposal = withPatch({ mission_proposal: proposalA });
  assert.equal(rc.isOperationalStateEquivalent(baseState, withProposal), false, 'New proposal re-renders');
  assert.equal(
    rc.isOperationalStateEquivalent(withProposal, withPatch({ mission_proposal: { ...proposalA, remaining_s: 18.1 } })),
    true,
    'remaining_s countdown alone must not re-render <App />',
  );
  assert.equal(
    rc.isOperationalStateEquivalent(withProposal, withPatch({ mission_proposal: { ...proposalA, proposal_id: 'p-2' } })),
    false,
  );
  assert.equal(
    rc.isOperationalStateEquivalent(withProposal, withPatch({ mission_proposal: { ...proposalA, summary: 'Atravessar a porta' } })),
    false,
  );
  assert.equal(rc.isOperationalStateEquivalent(withProposal, baseState), false, 'Cleared proposal re-renders');
  for (const key of ['mode', 'actuation_owner', 'shadow_mode', 'confirm_motion', 'push_to_talk_default']) {
    const flipped = {
      ...baseState.runtime_profile,
      [key]: key === 'mode' ? 'sim' : key === 'actuation_owner' ? 'safety_bridge' : !baseState.runtime_profile[key],
    };
    assert.equal(
      rc.isOperationalStateEquivalent(baseState, withPatch({ runtime_profile: flipped })),
      false,
      `runtime_profile.${key} change must re-render`,
    );
  }
  assert.equal(rc.isOperationalStateEquivalent(baseState, withPatch({ runtime_profile: null })), false);

  // 3b-ii. base_nav2 control release & normalizeMissionProposal kind filter.
  assert.equal(
    rc.isSnapshotControlReleased(
      {
        stop_latched: false,
        motion_epoch: 4,
        safety_bridge: { status: 'external_base_nav2', age_s: 120, epoch: -1, enabled: false },
        runtime_profile: { mode: 'real_chair', actuation_owner: 'base_nav2', shadow_mode: false },
      },
      -1,
    ),
    true,
    'real_chair (base_nav2, !shadow_mode) stays released without safety_bridge.enabled',
  );
  assert.equal(
    rc.isSnapshotControlReleased(
      {
        stop_latched: false,
        motion_epoch: 4,
        safety_bridge: { status: 'external_base_nav2', age_s: 0, epoch: -1, enabled: false },
        runtime_profile: { mode: 'real_chair', actuation_owner: 'base_nav2', shadow_mode: false },
      },
      4,
    ),
    false,
    'Local stop() epoch guard still blocks base_nav2 until next epoch',
  );
  assert.equal(
    rc.isSnapshotControlReleased(
      {
        stop_latched: true,
        motion_epoch: 5,
        safety_bridge: { status: 'external_base_nav2', age_s: 0, epoch: -1, enabled: false },
        runtime_profile: { mode: 'real_chair', actuation_owner: 'base_nav2', shadow_mode: false },
      },
      -1,
    ),
    false,
  );
  assert.equal(
    rc.isSnapshotControlReleased(
      {
        stop_latched: false,
        motion_epoch: 5,
        safety_bridge: { status: 'shadow_readonly', age_s: 0, epoch: -1, enabled: false },
        runtime_profile: { mode: 'real_chair', actuation_owner: 'base_nav2', shadow_mode: true },
      },
      -1,
    ),
    false,
    'shadow_mode never treats control as released',
  );
  assert.equal(
    rc.normalizeMissionProposal({
      proposal_id: 'legacy-1',
      summary: 'Meta semântica legada',
      kind: 'semantic_goal',
    }),
    null,
    'Legacy semantic_goal proposals must be ignored by normalizeMissionProposal',
  );
  assert.equal(
    rc.normalizeMissionProposal({
      proposal_id: 'mc-1',
      summary: 'Avançar 1,0 m',
      kind: 'motion_confirmation',
    })?.proposal_id,
    'mc-1',
  );

  // 3c. applyOperationalSnapshot: battery sync only when present, null stays null (never 0%).
  batteryWrites.length = 0;
  rc.applyOperationalSnapshot({ stop_latched: true, motion_epoch: 1 });
  rc.applyOperationalSnapshot({ stop_latched: true, motion_epoch: 1, battery: null });
  assert.equal(batteryWrites.length, 0, 'Absent/null state.battery must not touch ROStore');

  rc.applyOperationalSnapshot({ battery: { voltage: Number.NaN, percentage: null, status: 'unknown' } });
  assert.equal(batteryWrites.length, 0, 'Unchanged null reading does not rewrite ROStore');
  mockRos.batteryData = { voltage: 24.9, percentage: 80, status: 'Carregada' };
  rc.applyOperationalSnapshot({ battery: { voltage: Number.NaN, percentage: null, status: 'unknown' } });
  assert.equal(batteryWrites.length, 1, 'A stale reading is replaced by the null reading');
  assert.deepEqual({ ...batteryWrites[0] }, { voltage: null, percentage: null, status: 'Sem dados' });

  rc.applyOperationalSnapshot({ battery: { voltage: 24.318, percentage: 12.4, status: 'discharging' } });
  assert.deepEqual({ ...mockRos.batteryData }, { voltage: 24.32, percentage: 12, status: 'Depletada' });
  rc.applyOperationalSnapshot({ battery: { voltage: 24.318, percentage: 12.4, status: 'discharging' } });
  assert.equal(batteryWrites.length, 2, 'Identical battery snapshot must not rewrite ROStore');
  rc.applyOperationalSnapshot({ battery: { voltage: 25.1, percentage: 55, status: 'charging' } });
  assert.equal(mockRos.batteryData.status, 'Carregando');
  rc.applyOperationalSnapshot({ battery: { voltage: null, percentage: 0, status: '' } });
  assert.equal(mockRos.batteryData.percentage, 0, 'A real 0 % reading is preserved as 0, distinct from null');
  assert.equal(mockRos.batteryData.status, 'Depletada');

  const runtimeStore = rc.OperationalRuntimeStore;
  let runtimeNotifications = 0;
  runtimeStore.subscribe(() => {
    runtimeNotifications += 1;
  });
  rc.applyOperationalSnapshot({ mission_proposal: proposalA, runtime_profile: baseState.runtime_profile });
  assert.equal(runtimeStore.getState().missionProposal.proposal_id, 'p-1');
  assert.equal(runtimeStore.getState().runtimeProfile.push_to_talk_default, true);
  assert.equal(runtimeNotifications, 1);
  rc.applyOperationalSnapshot({ mission_proposal: { ...proposalA, remaining_s: 12 }, runtime_profile: { ...baseState.runtime_profile } });
  assert.equal(runtimeNotifications, 1, 'Countdown-only snapshot must not notify the runtime store');
  rc.applyOperationalSnapshot({ mission_proposal: { proposal_id: '', summary: 'x' } });
  assert.equal(runtimeStore.getState().missionProposal, null, 'Invalid proposal (no id) is dropped');
  rc.applyOperationalSnapshot({ battery: { voltage: 24, percentage: 50, status: 'ok' } });
  assert.equal(runtimeStore.getState().runtimeProfile.mode, 'real_chair', 'Snapshots without the key keep the last profile');
  rc.resetOperationalRuntime();
  assert.equal(runtimeStore.getState().runtimeProfile, null);

  // 3d. ROS2Service WS TELEMETRY applies operational snapshot (battery, runtime_profile, mission_proposal).
  {
    let liveWs = null;
    const rosMockStore = {
      ...mockRos,
      isConnected: false,
      setisConnected(v) {
        rosMockStore.isConnected = v;
      },
      computeLinks() {},
      setrosapiData() {},
    };
    const rosSandbox = {
      exports: {},
      window: { location: { hostname: '127.0.0.1', href: 'http://127.0.0.1:8000/operacao' } },
      WebSocket: class {
        static OPEN = 1;
        constructor(url) {
          this.url = url;
          this.readyState = 1;
          liveWs = this;
        }
        send() {}
        close() {
          this.readyState = 3;
        }
      },
      URL,
      setTimeout,
      clearTimeout,
      Date,
      require(name) {
        if (name === '../contexts/Molecule') return { LogAtom: {} };
        if (name === '../contexts/Store') return { ROStore: { getState: () => rosMockStore } };
        if (name === 'jotai') return { getDefaultStore: () => ({ set() {} }) };
        if (name === './GatewayAPI') {
          return {
            ...gw,
            gateway: async (url) => {
              if (url === '/api/state') return { motion_epoch: 8, robot_codename: 'alfa' };
              return {};
            },
          };
        }
        if (name === './useRobotControl') return rc;
        throw new Error(`Unexpected require in ROS2Service.ts: ${name}`);
      },
    };
    vm.runInNewContext(transpile('frontend/src/services/ROS2Service.ts'), rosSandbox);
    const svc = new rosSandbox.exports.ROS2Service();
    svc.configure({
      id: 'nara-real',
      name: 'NARA B400',
      transport: 'gateway',
      namespace: '/noblenara/alfa',
      bridge_url: '',
      video_url: '',
      frame_map: 'map',
      topics: { pose: '/odometry/filtered', battery: '/noblenara/battery_status' },
    });
    const poseMsgs = [];
    svc.subscribe('/odometry/filtered', 'nav_msgs/msg/Odometry', (msg) => poseMsgs.push(msg));
    assert.equal(await svc.connect(), true);
    liveWs.onopen();
    assert.equal(rosMockStore.isConnected, true);
    liveWs.onmessage({
      data: JSON.stringify({
        type: 'TELEMETRY',
        payload: {
          x: 1.25,
          y: -0.4,
          yaw: 0,
          laser: { front: 2.1, left: 1.0, right: 1.1 },
          motion_epoch: 9,
          battery: { voltage: 25.4, percentage: 92, status: 'Carregada' },
          runtime_profile: {
            mode: 'real_chair',
            actuation_owner: 'base_nav2',
            shadow_mode: false,
            confirm_motion: true,
            push_to_talk_default: true,
          },
          mission_proposal: {
            proposal_id: 'ws-p1',
            summary: 'Atravessar a porta (2,3 m)',
            kind: 'motion_confirmation',
            remaining_s: 19.8,
          },
        },
      }),
    });
    assert.equal(poseMsgs.length, 1);
    assert.deepEqual({ ...mockRos.batteryData }, { voltage: 25.4, percentage: 92, status: 'Carregada' });
    assert.equal(runtimeStore.getState().runtimeProfile.actuation_owner, 'base_nav2');
    assert.equal(runtimeStore.getState().missionProposal.proposal_id, 'ws-p1');
    // Legacy semantic_goal over WS clears/ignores Chat motion proposal card.
    liveWs.onmessage({
      data: JSON.stringify({
        type: 'TELEMETRY',
        payload: {
          x: 1.25,
          y: -0.4,
          yaw: 0,
          laser: { front: 2.1, left: 1.0, right: 1.1 },
          mission_proposal: { proposal_id: 'sem-1', summary: 'x', kind: 'semantic_goal' },
        },
      }),
    });
    assert.equal(runtimeStore.getState().missionProposal, null);
    svc.disconnect();
    rc.resetOperationalRuntime();
  }

  // 4. Complete UI_MESSAGES & helper coverage in messages.ts + langGraphMeta.ts parity.
  assert.deepEqual(
    Object.keys(i18n.UI_MESSAGES.en).sort(),
    Object.keys(i18n.UI_MESSAGES.pt).sort(),
    'PT and EN message catalogs have 100% key parity',
  );
  assert.deepEqual(
    Object.keys(i18n.LANGGRAPH_DESCRIPTIONS_EN).sort(),
    Object.keys(meta.LANGGRAPH_DESCRIPTIONS).sort(),
    'LANGGRAPH_DESCRIPTIONS_EN covers every node in LANGGRAPH_DESCRIPTIONS',
  );
  assert.deepEqual(
    Object.keys(meta.LANGGRAPH_LABELS_EN).sort(),
    Object.keys(meta.LANGGRAPH_LABELS).sort(),
    'LANGGRAPH_LABELS_EN covers every node in LANGGRAPH_LABELS',
  );
  assert.deepEqual(
    Object.keys(meta.SAFETY_BRIDGE_CATALOG_EN).sort(),
    Object.keys(meta.SAFETY_BRIDGE_CATALOG).sort(),
    'SAFETY_BRIDGE_CATALOG_EN covers every status in SAFETY_BRIDGE_CATALOG',
  );
  assert.equal(meta.formatLangGraphNode('motion_gate', 'pt'), 'Confirmar movimento');
  assert.equal(meta.formatLangGraphNode('motion_gate', 'en'), 'Confirm motion');
  assert.equal(meta.formatLangGraphNode('approach_door', 'pt'), 'Aproximar da porta');
  assert.equal(meta.formatLangGraphNode('approach_door', 'en'), 'Approach door');
  assert.equal(meta.describeSafetyBridge('external_base_nav2', 'pt').severity, 'ok');
  assert.equal(meta.describeSafetyBridge('external_base_nav2', 'en').label, 'Base Nav2 control');
  assert.equal(meta.isClearSafetyBridgeStatus('external_base_nav2'), true);
  assert.equal(meta.describeSafetyBridge('shadow_readonly', 'pt').severity, 'warn');
  assert.equal(meta.describeSafetyBridge('shadow_readonly', 'en').label, 'Shadow mode (read-only)');
  assert.equal(i18n.getChatQuickChips('en')[0].label, 'Describe surroundings');
  assert.equal(i18n.getChatQuickChips('pt')[0].label, 'Descrever ambiente');
  assert.match(i18n.getChatVoiceErrorMessage('not-allowed', 'en'), /Allow microphone access/);
  assert.match(i18n.getChatVoiceErrorMessage('audio-capture', 'pt'), /microfone disponível/);
  assert.equal(i18n.formatDoorHelpKind('glass_sliding', 'en'), 'the sliding glass door');
  assert.equal(i18n.formatDoorHelpKind('glass_sliding', 'pt'), 'a porta de vidro de correr');
  assert.equal(i18n.UI_MESSAGES.pt.shadowModeBadge, 'MODO SOMBRA (SOMENTE LEITURA)');
  assert.equal(i18n.UI_MESSAGES.en.shadowModeBadge, 'SHADOW MODE (READ-ONLY)');
  assert.equal(i18n.UI_MESSAGES.pt.proposalConfirmBtn, 'Confirmar movimento');
  assert.equal(i18n.UI_MESSAGES.en.proposalConfirmBtn, 'Confirm movement');
  assert.equal(i18n.UI_MESSAGES.en.pushToTalkActive, 'Push-to-Talk active (physical chair)');
  assert.equal(i18n.formatBatteryStatus('Sem dados', null, 'en'), 'No data');
  assert.equal(i18n.formatBatteryStatus('Fraca', 20, 'en'), 'Low');
  assert.equal(i18n.formatBatteryStatus('discharging', 85, 'pt'), 'Carregada');
  assert.equal(i18n.formatBatteryStatus('unknown', null, 'pt'), 'Sem dados', 'Unknown status + null % never becomes 0 %');
  assert.equal(i18n.resolveBatteryStatusKey('Depletada', null), 'critical');

  // 5. Structural source checks on Chat.tsx, SurfaceMeshView.tsx, App.tsx, and LangGraphView.tsx.
  const chatSrc = readSource('frontend/src/Components/Chat.tsx');
  assert.equal(
    /\b(isEn|isEnglish|voiceEn|errEn)\s*\?/.test(chatSrc),
    false,
    'Chat.tsx must have zero inline isEn/isEnglish ternaries',
  );
  assert.match(chatSrc, /role="log"/);
  assert.match(chatSrc, /aria-relevant="additions"/);
  assert.equal(/<textarea[^>]*aria-live/.test(chatSrc), false, 'Chat.tsx must not put aria-live on <textarea>');
  assert.match(chatSrc, /confirmMotionProposal\(proposal\.proposal_id,\s*\{/);
  assert.match(chatSrc, /cancelMotionProposal\(proposal\.proposal_id,\s*\{/);
  assert.match(chatSrc, /safety_approved === false \? 'error' : 'ok'/);
  assert.match(chatSrc, /proposalBusyRef\.current\) return;/, 'Proposal buttons guard against double-submit');
  assert.match(chatSrc, /!pushToTalk,\s*setVoiceActive/, 'Push-to-Talk disables continuous auto-restart listening');
  const chatCss = readSource('frontend/src/Components/Chat.css');
  assert.match(
    chatCss,
    /\.chat-proposal-confirm,\s*\.chat-proposal-cancel\s*\{[^}]*min-height:\s*44px/,
    'Proposal buttons keep >=44 px touch targets',
  );

  // 5b. Behavioral SSR render of Chat.tsx (shadow badge, proposal card, push-to-talk hint).
  {
    const React = frontendRequire('react');
    const jsxRuntime = frontendRequire('react/jsx-runtime');
    const { renderToStaticMarkup } = frontendRequire('react-dom/server');
    const chatState = {
      History: [],
      clearUnread: () => {},
      ttsMuted: false,
      setTtsMuted: () => {},
      lastReply: '',
      setLanguageMode: () => {},
      setHistory: () => {},
      get languageMode() {
        return storeLangMode;
      },
    };
    const runtimeStoreState = { missionProposal: null, runtimeProfile: null };
    const chatSandbox = {
      exports: {},
      require(name) {
        if (name === 'react') return React;
        if (name === 'react/jsx-runtime') return jsxRuntime;
        if (name === 'zustand') return { useStore: (s, sel) => sel(s.getState()) };
        if (name === '../contexts/Store') return { ChatStore: { getState: () => chatState } };
        if (name === '../services/useRobotControl') {
          return { OperationalRuntimeStore: { getState: () => runtimeStoreState } };
        }
        if (name === '../services/GatewayAPI') return gw;
        if (name === '../services/LLMService') return { askAssistantDetailed: async () => ({}) };
        if (name === '../services/SpeechService') {
          return { speechService: { setLanguageMode() {}, stopListening() {}, speak() {} } };
        }
        if (name === '../i18n/messages') return i18n;
        if (name === './HandleFreshnessMeter') return { HandleFreshnessMeter: () => null };
        if (name === './DoorAccessPanel') return { DoorAccessPanel: () => null };
        if (name === './Chat.css') return {};
        throw new Error(`Unexpected require in Chat.tsx: ${name}`);
      },
    };
    vm.runInNewContext(transpile('frontend/src/Components/Chat.tsx'), chatSandbox);
    const Chat = chatSandbox.exports.default;
    const render = (props) => renderToStaticMarkup(React.createElement(Chat, props));

    storeLangMode = 'pt-BR';
    const idle = render({});
    assert.equal(/MODO SOMBRA/.test(idle), false, 'No shadow badge without runtime_profile');
    assert.equal(/chat-proposal-card/.test(idle), false);

    const shadowHtml = render({
      stopLatched: true,
      onReleaseControl: () => {},
      runtimeProfile: { mode: 'real_chair', shadow_mode: true },
      missionProposal: { proposal_id: 'p-9', summary: 'Ir até a mesa livre', remaining_s: 20 },
    });
    assert.match(shadowHtml, /class="chat-shadow-badge" role="status"/);
    assert.match(shadowHtml, /MODO SOMBRA \(SOMENTE LEITURA\)/);
    assert.equal(/chat-proposal-card/.test(shadowHtml), false, 'Shadow mode never offers a motion confirmation');
    assert.equal(/chat-stop-banner/.test(shadowHtml), false, 'Shadow mode suppresses chat-stop-banner even when stopLatched=true');
    assert.equal(/Liberar controle/.test(shadowHtml), false, 'Shadow mode must not render Release control button inside Chat');

    const proposalHtml = render({
      stopLatched: true,
      onReleaseControl: () => {},
      runtimeProfile: { mode: 'real_chair', shadow_mode: false, confirm_motion: true, push_to_talk_default: true },
      missionProposal: { proposal_id: 'p-9', summary: 'Ir até a mesa livre (2,1 m)', remaining_s: 20 },
    });
    assert.match(proposalHtml, /<section class="chat-proposal-card" role="region" aria-label="Proposta de movimento da NARA aguardando sua confirmação"/);
    assert.match(proposalHtml, /Ir até a mesa livre \(2,1 m\)/);
    assert.match(proposalHtml, /<button type="button" class="chat-proposal-confirm"[^>]*>Confirmar movimento<\/button>/);
    assert.match(proposalHtml, /<button type="button" class="chat-proposal-cancel"[^>]*>Cancelar<\/button>/);
    assert.match(proposalHtml, /Push-to-Talk ativo \(cadeira física\)/);
    assert.match(proposalHtml, /aria-describedby="chat-ptt-hint"/);
    assert.match(proposalHtml, /class="chat-stop-banner"/, 'Non-shadow stopLatched keeps chat-stop-banner visible');
    assert.match(proposalHtml, />Liberar controle<\/button>/, 'Non-shadow stopLatched keeps Release control button visible');

    storeLangMode = 'en-US';
    runtimeStoreState.runtimeProfile = { mode: 'real_chair', shadow_mode: true };
    const enShadow = render({ stopLatched: true, onReleaseControl: () => {} });
    assert.match(enShadow, /SHADOW MODE \(READ-ONLY\)/, 'Chat falls back to the live runtime store');
    assert.equal(/chat-stop-banner/.test(enShadow), false, 'EN shadow mode suppresses chat-stop-banner');
    runtimeStoreState.runtimeProfile = { mode: 'real_chair', shadow_mode: false };
    runtimeStoreState.missionProposal = { proposal_id: 'p-10', summary: 'Cross the doorway' };
    const enProposal = render({});
    assert.match(enProposal, />Confirm movement<\/button>/);
    assert.match(enProposal, />Cancel<\/button>/);
    assert.equal(/Push-to-Talk/.test(enProposal), false);

    // 5b-ii. Interactive Chat confirm handler: surfaces res.reply into History + TTS, and flags safety_approved===false as an error alert!
    {
      const historyLog = [];
      const spokenLog = [];
      let mockConfirmResult = {
        status: 'confirmed',
        proposal_id: 'p-veto',
        safety_approved: false,
        reply: 'Movimento bloqueado: obstáculo a 0,38 m no LiDAR frontal.',
        language: 'pt-BR',
      };
      const hookSlots = [];
      const hookRefs = [];
      let sIdx = 0;
      let rIdx = 0;
      const collectButtons = (node, out = []) => {
        if (!node || typeof node !== 'object') return out;
        if (Array.isArray(node)) {
          node.forEach((c) => collectButtons(c, out));
          return out;
        }
        if (node.type === 'button') out.push(node);
        if (node.props?.children) collectButtons(node.props.children, out);
        return out;
      };
      const collectDivs = (node, out = []) => {
        if (!node || typeof node !== 'object') return out;
        if (Array.isArray(node)) {
          node.forEach((c) => collectDivs(c, out));
          return out;
        }
        if (node.type === 'div') out.push(node);
        if (node.props?.children) collectDivs(node.props.children, out);
        return out;
      };
      const interactiveChatSandbox = {
        exports: {},
        AbortController,
        require(name) {
          if (name === 'react') {
            return {
              useState(init) {
                const i = sIdx++;
                if (!(i in hookSlots)) hookSlots[i] = typeof init === 'function' ? init() : init;
                return [
                  hookSlots[i],
                  (v) => {
                    hookSlots[i] = typeof v === 'function' ? v(hookSlots[i]) : v;
                  },
                ];
              },
              useRef(init) {
                const i = rIdx++;
                if (!(i in hookRefs)) hookRefs[i] = { current: init };
                return hookRefs[i];
              },
              useEffect: () => {},
            };
          }
          if (name === 'react/jsx-runtime') {
            const h = (type, props) => ({ type, props: props || {} });
            return { jsx: h, jsxs: h, Fragment: 'Fragment' };
          }
          if (name === 'zustand') return { useStore: (s, sel) => sel(s.getState()) };
          if (name === '../contexts/Store') {
            return {
              ChatStore: {
                getState: () => ({
                  History: historyLog,
                  clearUnread: () => {},
                  ttsMuted: false,
                  setTtsMuted: () => {},
                  lastReply: '',
                  languageMode: 'pt-BR',
                  setLanguageMode: () => {},
                  setHistory: (role, content) => historyLog.push({ role, content }),
                }),
              },
            };
          }
          if (name === '../services/useRobotControl') {
            return { OperationalRuntimeStore: { getState: () => ({ missionProposal: null, runtimeProfile: null }) } };
          }
          if (name === '../services/GatewayAPI') {
            return {
              ...gw,
              confirmMotionProposal: async () => mockConfirmResult,
              cancelMotionProposal: async () => ({ status: 'canceled', reply: 'Proposta cancelada pelo usuário.' }),
            };
          }
          if (name === '../services/LLMService') return { askAssistantDetailed: async () => ({}) };
          if (name === '../services/SpeechService') {
            return {
              speechService: {
                setLanguageMode() {},
                stopListening() {},
                speak: (t, l) => spokenLog.push({ text: t, lang: l }),
              },
            };
          }
          if (name === '../i18n/messages') return i18n;
          if (name === './HandleFreshnessMeter') return { HandleFreshnessMeter: () => null };
          if (name === './DoorAccessPanel') return { DoorAccessPanel: () => null };
          if (name === './Chat.css') return {};
          throw new Error(`Unexpected require in interactive Chat test: ${name}`);
        },
      };
      vm.runInNewContext(transpile('frontend/src/Components/Chat.tsx'), interactiveChatSandbox);
      const InteractiveChat = interactiveChatSandbox.exports.default;
      const runRender = (props) => {
        sIdx = 0;
        rIdx = 0;
        return InteractiveChat(props);
      };

      // Vetoed execution (safety_approved: false): must push reply to History + TTS AND render error alert!
      let tree = runRender({
        runtimeProfile: { mode: 'real_chair', shadow_mode: false, confirm_motion: true },
        missionProposal: { proposal_id: 'p-veto', summary: 'Avançar 1,0 m', remaining_s: 20 },
      });
      const confirmBtn = collectButtons(tree).find((b) => b.props.className === 'chat-proposal-confirm');
      assert.ok(confirmBtn, 'Confirm button found');
      confirmBtn.props.onClick();
      await flush();
      await flush();
      assert.deepEqual(historyLog, [
        { role: 'assistant', content: 'Movimento bloqueado: obstáculo a 0,38 m no LiDAR frontal.' },
      ]);
      assert.deepEqual(spokenLog, [
        { text: 'Movimento bloqueado: obstáculo a 0,38 m no LiDAR frontal.', lang: 'pt-BR' },
      ]);
      tree = runRender({
        runtimeProfile: { mode: 'real_chair', shadow_mode: false, confirm_motion: true },
        missionProposal: null,
      });
      const vetoNotice = collectDivs(tree).find((d) =>
        String(d.props.className || '').includes('chat-proposal-notice'),
      );
      assert.ok(vetoNotice, 'Proposal notice rendered after vetoed confirmation');
      assert.equal(vetoNotice.props.className, 'chat-proposal-notice error');
      assert.equal(vetoNotice.props.role, 'alert');
      assert.equal(vetoNotice.props.children, 'Movimento bloqueado: obstáculo a 0,38 m no LiDAR frontal.');

      // Approved execution (safety_approved: true): renders status ok notice + pushes reply to History!
      mockConfirmResult = {
        status: 'confirmed',
        proposal_id: 'p-ok',
        safety_approved: true,
        reply: 'Cheguei ao destino com segurança.',
        language: 'pt-BR',
      };
      tree = runRender({
        runtimeProfile: { mode: 'real_chair', shadow_mode: false, confirm_motion: true },
        missionProposal: { proposal_id: 'p-ok', summary: 'Ir até a mesa', remaining_s: 20 },
      });
      collectButtons(tree)
        .find((b) => b.props.className === 'chat-proposal-confirm')
        .props.onClick();
      await flush();
      await flush();
      assert.equal(historyLog.length, 2);
      assert.equal(historyLog[1].content, 'Cheguei ao destino com segurança.');
      tree = runRender({
        runtimeProfile: { mode: 'real_chair', shadow_mode: false, confirm_motion: true },
        missionProposal: null,
      });
      const okNotice = collectDivs(tree).find((d) =>
        String(d.props.className || '').includes('chat-proposal-notice'),
      );
      assert.equal(okNotice.props.className, 'chat-proposal-notice');
      assert.equal(okNotice.props.role, 'status');
      assert.equal(okNotice.props.children, 'Cheguei ao destino com segurança.');
    }

    runtimeStoreState.runtimeProfile = null;
    runtimeStoreState.missionProposal = null;
    storeLangMode = 'auto';

    // 5c. Battery.tsx null-safe bilingual display (never 0 % for missing readings).
    const batteryState = {
      isConnected: true,
      ros: { subscribe: () => ({ unsubscribe() {} }) },
      batteryData: { voltage: null, percentage: null, status: 'Sem dados' },
      robotData: { topic_battery: '' },
      setbatteryData: () => {},
    };
    const batterySandbox = {
      exports: {},
      require(name) {
        if (name === 'react') return React;
        if (name === 'react/jsx-runtime') return jsxRuntime;
        if (name === 'zustand') return { useStore: (s, sel) => sel(s.getState()) };
        if (name === 'jotai') return { useAtom: () => [true, () => {}], useSetAtom: () => () => {} };
        if (name === '../contexts/Store') {
          return {
            ROStore: { getState: () => batteryState },
            ChatStore: { getState: () => ({ languageMode: storeLangMode }) },
          };
        }
        if (name === '../contexts/Molecule') return { BatteryAtom: {}, LogAtom: {} };
        if (name === '../i18n/messages') return i18n;
        if (name === './Battery.css') return {};
        throw new Error(`Unexpected require in Battery.tsx: ${name}`);
      },
    };
    vm.runInNewContext(transpile('frontend/src/Components/Battery.tsx'), batterySandbox);
    const BatteryView = batterySandbox.exports.BatteryView;
    const renderBattery = () => renderToStaticMarkup(React.createElement(BatteryView));

    storeLangMode = 'pt-BR';
    let html = renderBattery();
    assert.match(html, /<button class="Battery-summary" type="button"/, 'Native <button> summary preserved');
    assert.match(html, /class="Battery-value">Sem dados</);
    assert.match(html, /Aguardando a leitura da bateria\./);
    assert.equal(/0%/.test(html), false, 'Missing reading must never render 0%');
    storeLangMode = 'en-US';
    html = renderBattery();
    assert.match(html, /aria-label="Robot battery"/);
    assert.match(html, /class="Battery-value">No data</);
    assert.match(html, /Waiting for the battery reading\./);
    assert.equal(/0%/.test(html), false);

    batteryState.batteryData = { voltage: 24.5, percentage: null, status: 'Sem dados' };
    html = renderBattery();
    assert.match(html, /<dt>Voltage<\/dt><dd>24\.50 V<\/dd>/);
    assert.match(html, /<dt>Charge<\/dt><dd>Not reported<\/dd>/);
    assert.equal(/<rect x="4"/.test(html), false, 'SVG gauge stays empty without a percentage');

    batteryState.batteryData = { voltage: 22.1, percentage: 12, status: 'Depletada' };
    html = renderBattery();
    assert.match(html, /class="Battery Battery-warning"/);
    assert.match(html, /class="Battery-value">12%</);
    assert.match(html, /<p>Depleted<\/p>/);
    assert.match(html, /<rect x="4" y="6" width="1\.92"/);
    storeLangMode = 'pt-BR';
    html = renderBattery();
    assert.match(html, /<p>Depletada<\/p>/);
    assert.match(html, /<dt>Tensão<\/dt>/);

    batteryState.isConnected = false;
    html = renderBattery();
    assert.match(html, /class="Battery-value">Sem conexão</);
    assert.equal(/Battery-warning/.test(html), false);

    // 5d. CognitiveExplainBanner.tsx: shadow mode preserves 'shadow_readonly' pill even when stop_latched=true.
    const explainSandbox = {
      exports: {},
      require(name) {
        if (name === 'react') return React;
        if (name === 'react/jsx-runtime') return jsxRuntime;
        if (name === '../services/GatewayAPI') return gw;
        if (name === '../services/langGraphMeta') return meta;
        if (name === './HandleFreshnessMeter') return { HandleFreshnessMeter: () => null };
        if (name === '../i18n/messages') return i18n;
        if (name === './CognitiveExplainBanner.css') return {};
        throw new Error(`Unexpected require in CognitiveExplainBanner.tsx: ${name}`);
      },
    };
    vm.runInNewContext(transpile('frontend/src/Components/CognitiveExplainBanner.tsx'), explainSandbox);
    const CognitiveExplainBanner = explainSandbox.exports.CognitiveExplainBanner;
    const renderExplain = (state) =>
      renderToStaticMarkup(React.createElement(CognitiveExplainBanner, { state, enabled: true, aiEnabled: true }));

    storeLangMode = 'pt-BR';
    const ptShadowPill = renderExplain({
      stop_latched: true,
      motion_epoch: 10,
      safety_bridge: { status: 'shadow_readonly', age_s: 0.05, enabled: false },
      runtime_profile: { mode: 'real_chair', shadow_mode: true },
    });
    assert.match(ptShadowPill, /class="hud-nav-trigger hud-nav-warn"/);
    assert.match(ptShadowPill, />Modo sombra<\/span>/);
    assert.match(ptShadowPill, /Modo sombra \(somente leitura\)/);
    assert.equal(/E-Stop/.test(ptShadowPill), false, 'PT shadow mode must NOT display E-Stop pill when stop_latched=true');

    const ptShadowProfileOnly = renderExplain({
      stop_latched: true,
      motion_epoch: 10,
      safety_bridge: { status: 'estop', age_s: 0.05, enabled: false },
      runtime_profile: { mode: 'real_chair', shadow_mode: true },
    });
    assert.match(ptShadowProfileOnly, />Modo sombra<\/span>/);
    assert.equal(/E-Stop/.test(ptShadowProfileOnly), false, 'runtime_profile.shadow_mode=true preserves shadow_readonly pill');

    const ptShadowBridgeOnly = renderExplain({
      stop_latched: true,
      motion_epoch: 10,
      safety_bridge: { status: 'shadow_readonly', age_s: 0.05, enabled: false },
    });
    assert.match(ptShadowBridgeOnly, />Modo sombra<\/span>/);
    assert.equal(/E-Stop/.test(ptShadowBridgeOnly), false, 'safety_bridge.status=shadow_readonly preserves shadow_readonly pill');

    storeLangMode = 'en-US';
    const enShadowPill = renderExplain({
      stop_latched: true,
      motion_epoch: 10,
      safety_bridge: { status: 'shadow_readonly', age_s: 0.05, enabled: false },
      runtime_profile: { mode: 'real_chair', shadow_mode: true },
    });
    assert.match(enShadowPill, /class="hud-nav-trigger hud-nav-warn"/);
    assert.match(enShadowPill, />Shadow mode<\/span>/);
    assert.match(enShadowPill, /Shadow mode \(read-only\)/);
    assert.equal(/E-Stop/.test(enShadowPill), false, 'EN shadow mode must NOT display E-Stop pill when stop_latched=true');

    // Non-shadow stop_latched behavior remains 100% unchanged (-> E-Stop).
    const nonShadowEstop = renderExplain({
      stop_latched: true,
      motion_epoch: 10,
      safety_bridge: { status: 'external_base_nav2', age_s: 0.05, enabled: false },
      runtime_profile: { mode: 'real_chair', shadow_mode: false },
    });
    assert.match(nonShadowEstop, /class="hud-nav-trigger hud-nav-danger"/);
    assert.match(nonShadowEstop, />E-Stop<\/span>/);
    assert.equal(/Shadow mode|Modo sombra/.test(nonShadowEstop), false);

    // 5e. App.css active pressed operation-bar button hover contrast guards (light + dark themes).
    const appCss = readSource('frontend/src/App.css');
    assert.match(
      appCss,
      /\.operation-bar button\[aria-pressed='true'\]:hover:not\(:disabled\)/,
      'App.css must guard active pressed operation-bar button contrast on :hover',
    );
    assert.match(
      appCss,
      /:root\[data-theme='dark'\] \.operation-bar button\[aria-pressed='true'\]:hover:not\(:disabled\)/,
      'App.css must guard dark-theme active pressed operation-bar button contrast on :hover',
    );
    storeLangMode = 'auto';
  }

  const meshSrc = readSource('frontend/src/Components/SurfaceMeshView.tsx');
  assert.match(meshSrc, /renderer\.dispose\(\);\s*renderer\.forceContextLoss\(\);/);
  assert.match(meshSrc, /addEventListener\('webglcontextlost'/);
  assert.match(meshSrc, /event\.preventDefault\(\)/);
  assert.match(meshSrc, /gatewayConditional<SurfaceData>/);
  assert.equal(/\bfetch\(/.test(meshSrc), false, 'SurfaceMeshView.tsx must reuse gatewayConditional instead of raw fetch');
  const markerLoopMatch = meshSrc.match(/for\s*\(const marker of[\s\S]*?if\s*\(marker\.label\.visible\)\s*occupied\.push\(box\);\s*\}/);
  assert.ok(markerLoopMatch, 'SurfaceMeshView marker projection loop found');
  assert.equal(
    /clientWidth|clientHeight/.test(markerLoopMatch[0]),
    false,
    'clientWidth/clientHeight must be hoisted outside the per-marker loop',
  );

  const appSrc = readSource('frontend/src/App.tsx');
  assert.match(appSrc, /isUnauthorizedError/);
  assert.match(appSrc, /if\s*\(checking\)\s*return;/);
  assert.equal(
    (appSrc.match(/\blistRobots\(/g) || []).length,
    1,
    'App.tsx must deduplicate listRobots() into a single call site',
  );

  // 6. Behavioral App.tsx session/listRobots race & 401/503 logout regression test.
  {
    const appCode = ts.transpileModule(
      appSrc.replace(/import\.meta\.env/g, '({ VITE_GATEWAY_URL: "" })'),
      {
        compilerOptions: {
          module: ts.ModuleKind.CommonJS,
          target: ts.ScriptTarget.ES2022,
          jsx: ts.JsxEmit.ReactJSX,
        },
      },
    ).outputText;

    let sessionPromiseFactory = () => new Promise(() => {});
    let robotsPromiseFactory = () => Promise.resolve({ robots: [], ai_enabled: true });
    let logoutCalls = 0;
    let listRobotsCalls = 0;
    let rosConnectCalls = 0;
    const stateSlots = [];
    const refSlots = [];
    const prevDeps = [];
    let stateCursor = 0;
    let refCursor = 0;
    let effectCursor = 0;
    const pendingEffects = [];

    const mockGlobalState = {
      userConfig: { Login: true, isAdmin: true, Intro: false },
      setuserConfig: (cfg) => {
        mockGlobalState.userConfig = cfg;
      },
      logout: () => {
        logoutCalls += 1;
        mockGlobalState.userConfig = { Login: false, isAdmin: false, Intro: true };
      },
    };
    const mockRosState = {
      selectedRobot: null,
      isConnected: false,
      selectRobot(p) {
        this.selectedRobot = p;
      },
      ros: {
        connect: async () => {
          rosConnectCalls += 1;
        },
        disconnect: () => {},
        stopRobot: async () => true,
        syncMotionEpoch: () => {},
      },
    };
    const mockChatState = {
      unreadCount: 0,
      languageMode: 'auto',
      setLanguageMode: () => {},
      setHistory: () => {},
      setLastReply: () => {},
      incrementUnread: () => {},
    };

    const appSandbox = {
      exports: {},
      location: { pathname: '/operacao' },
      history: { pushState: () => {} },
      window: { addEventListener: () => {}, removeEventListener: () => {}, dispatchEvent: () => {} },
      document: { querySelector: () => null },
      localStorage: { getItem: (k) => (k === 'nara:last-robot' ? 'nara-alfa' : null), setItem: () => {} },
      require(name) {
        if (name === 'react/jsx-runtime') return { jsx: () => null, jsxs: () => null, Fragment: 'Fragment' };
        if (name === 'react') {
          return {
            lazy: () => () => null,
            Suspense: 'Suspense',
            useState(init) {
              const i = stateCursor++;
              if (!(i in stateSlots)) stateSlots[i] = typeof init === 'function' ? init() : init;
              return [
                stateSlots[i],
                (v) => {
                  stateSlots[i] = typeof v === 'function' ? v(stateSlots[i]) : v;
                },
              ];
            },
            useRef(init) {
              const i = refCursor++;
              if (!(i in refSlots)) refSlots[i] = { current: init };
              return refSlots[i];
            },
            useEffect(fn, deps) {
              const i = effectCursor++;
              const old = prevDeps[i];
              const changed = !old || !deps || deps.some((d, k) => !Object.is(d, old[k]));
              prevDeps[i] = deps;
              if (changed) pendingEffects.push(fn);
            },
          };
        }
        if (name === 'zustand') return { useStore: (store, sel) => sel(store.getState()) };
        if (name === 'jotai') return { useAtom: () => ['light', () => {}], useSetAtom: () => () => {} };
        if (name === './contexts/Store') {
          return {
            GlobalStore: { getState: () => mockGlobalState },
            ROStore: { getState: () => mockRosState },
            ChatStore: { getState: () => mockChatState },
          };
        }
        if (name === './contexts/Molecule') {
          return { applyDocumentTheme: () => {}, DashboardAtom: {}, ShowTeleopAtom: {}, ThemeAtom: {} };
        }
        if (name === './services/GatewayAPI') {
          return {
            gateway: (url) => {
              assert.equal(url, '/api/session');
              return sessionPromiseFactory();
            },
            isUnauthorizedError: gw.isUnauthorizedError,
          };
        }
        if (name === './services/RobotRegistry') {
          return {
            listRobots: () => {
              listRobotsCalls += 1;
              return robotsPromiseFactory();
            },
          };
        }
        if (name === './services/LLMService') {
          return { isLanguageMode: () => false, LANGUAGE_MODE_STORAGE_KEY: 'nara_language_mode', watchAssistantEvents: () => () => {} };
        }
        if (name === './services/SpeechService') return { speechService: { speak: () => {} } };
        if (name === './services/useRobotControl') {
          return {
            useRobotControl: () => ({ released: false, pending: false, error: '', stop: async () => true, release: async () => true, state: null }),
          };
        }
        if (name === './i18n/messages') return { useUiLanguage: () => ({ messages: i18n.UI_MESSAGES.pt }) };
        return {};
      },
    };
    vm.runInNewContext(appCode, appSandbox);
    const App = appSandbox.exports.default;

    const renderApp = () => {
      stateCursor = 0;
      refCursor = 0;
      effectCursor = 0;
      pendingEffects.length = 0;
      App();
      for (const eff of [...pendingEffects]) eff();
    };

    // Step A: Initial mount with hydrated Login=true while /api/session is still pending (checking=true).
    let rejectSession;
    sessionPromiseFactory = () => new Promise((_res, rej) => { rejectSession = rej; });
    renderApp();
    assert.equal(stateSlots[3], true, 'checking starts true on initial mount');
    assert.equal(listRobotsCalls, 0, 'listRobots() MUST NOT fire while checking === true');
    assert.equal(rosConnectCalls, 0, 'ros.connect() MUST NOT fire while checking === true');

    // Step B: /api/session fails transiently with 503 -> logout NOT called, checking becomes false.
    rejectSession(new gw.GatewayHttpError(503, 'Gateway: HTTP 503'));
    await flush();
    await flush();
    assert.equal(logoutCalls, 0, 'Transient 503 on /api/session must not call logout()');
    assert.equal(stateSlots[3], false, 'checking becomes false after /api/session settles');

    // Step C: Re-render after checking=false; if listRobots() returns 401 (expired cookie), logout() IS called!
    robotsPromiseFactory = () => Promise.reject(new gw.GatewayHttpError(401, 'Sessão expirada'));
    renderApp();
    await flush();
    await flush();
    assert.equal(listRobotsCalls, 1, 'listRobots() fires once after checking becomes false');
    assert.equal(logoutCalls, 1, 'HTTP 401 from listRobots() must trigger logout()');

    // React re-renders once after logout() sets Login=false, then user logs back in (Login=true).
    renderApp();

    // Step D: If logged in again and listRobots() fails with transient 503, logout() is NOT called!
    mockGlobalState.userConfig = { Login: true, isAdmin: true, Intro: false };
    robotsPromiseFactory = () => Promise.reject(new gw.GatewayHttpError(503, 'Temporary 503'));
    renderApp();
    await flush();
    await flush();
    assert.equal(listRobotsCalls, 2);
    assert.equal(logoutCalls, 1, 'Transient 503 from listRobots() must NOT trigger logout()');
    assert.equal(stateSlots[0], false, 'aiEnabled falls back to false on 503');
  }

  const graphSrc = readSource('frontend/src/Components/LangGraphView.tsx');
  assert.match(graphSrc, /document\.hidden/);
  assert.match(graphSrc, /visibilitychange/);
  assert.match(graphSrc, /new AbortController\(\)/);

  console.log('Frontend I18N, 401/503 auth guard, propose-and-confirm API, operational battery/proposal/profile equivalence, Chat shadow badge + proposal card SSR, Battery null-safe bilingual display, useRobotControl stop safety, Chat role="log" a11y, SurfaceMeshView WebGL hygiene, and hidden-tab AbortController polling tests passed.');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
