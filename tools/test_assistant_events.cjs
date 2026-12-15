// Actual TypeScript client, overlay, gateway & safety-meta tests; no ROS/model/robot commands.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('../frontend/node_modules/typescript');

const REPO_ROOT = path.resolve(__dirname, '..');
const flush = () => new Promise((resolve) => setImmediate(resolve));

function transpile(filePath) {
  const resolved = path.isAbsolute(filePath) ? filePath : path.resolve(REPO_ROOT, filePath);
  let source = fs.readFileSync(resolved, 'utf8');
  // Vite import.meta.env shim for Node CommonJS VM evaluation.
  source = source.replace(/import\.meta\.env/g, '({ VITE_GATEWAY_URL: "" })');
  return ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
    },
  }).outputText;
}

function loadGatewayModule(fetchImpl, extraGlobals = {}) {
  const sandbox = {
    exports: {},
    fetch: fetchImpl,
    AbortController,
    AbortSignal,
    DOMException,
    setTimeout,
    clearTimeout,
    ...extraGlobals,
  };
  vm.runInNewContext(transpile('frontend/src/services/GatewayAPI.ts'), sandbox);
  return sandbox.exports;
}

function loadPureModule(filePath) {
  const sandbox = { exports: {} };
  vm.runInNewContext(transpile(filePath), sandbox);
  return sandbox.exports;
}

function fixture(blockStorage = false, options = {}) {
  const store = new Map();
  const localStore = new Map(Object.entries(options.initialLocalStorage || {}));
  const timers = new Map();
  const requests = [];
  const pending = [];
  let serial = 0;
  const gatewayHelpers = loadGatewayModule(() => {
    throw new Error('unused');
  });
  const sandbox = {
    exports: {},
    crypto: require('node:crypto').webcrypto,
    localStorage: {
      getItem(k) {
        if (blockStorage) throw Error('storage denied');
        return localStore.get(k) || null;
      },
      setItem(k, v) {
        if (blockStorage) throw Error('storage denied');
        localStore.set(k, String(v));
      },
      removeItem(k) {
        localStore.delete(k);
      },
    },
    sessionStorage: {
      getItem(k) {
        if (blockStorage) throw Error('storage denied');
        return store.get(k) || null;
      },
      setItem(k, v) {
        if (blockStorage) throw Error('storage denied');
        store.set(k, v);
      },
      removeItem(k) {
        store.delete(k);
      },
    },
    AbortSignal: { timeout: () => undefined },
    fetch(url, opts) {
      requests.push({ url, ...JSON.parse(opts.body) });
      return new Promise((resolve) => pending.push(resolve));
    },
    setTimeout(fn) {
      timers.set(++serial, fn);
      return serial;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    require(name) {
      assert.equal(name, './GatewayAPI');
      return {
        gatewayURL: (p) => p,
        formatGatewayError: gatewayHelpers.formatGatewayError,
        isCallerAbortError: gatewayHelpers.isCallerAbortError,
        gateway: async (url, body, reqOptions) => {
          requests.push({ url, ...body, signal: reqOptions?.signal });
          if (typeof options.gatewayImpl === 'function') {
            return options.gatewayImpl(url, body, reqOptions);
          }
          if (options.gatewayError) throw options.gatewayError;
          if (typeof options.chatResponse === 'function') {
            return options.chatResponse(body, reqOptions);
          }
          return options.chatResponse || { reply: 'ok' };
        },
      };
    },
  };
  vm.runInNewContext(transpile('frontend/src/services/LLMService.ts'), sandbox);
  return {
    service: sandbox.exports,
    store,
    localStore,
    timers,
    requests,
    respond(events, ok = true) {
      assert.ok(pending.length);
      pending.shift()({ ok, json: async () => ({ events }) });
    },
    tick() {
      const current = [...timers.values()];
      timers.clear();
      current.forEach((f) => f());
    },
  };
}

const event = {
  id: 'operation:at_handle',
  text: 'Cheguei à aproximação; ainda não autorizei puxar.',
  stage: 'at_handle',
  navigation_token: 1,
  motion_epoch: 5,
};

(async () => {
  // 1. Existing assistant event tests (private conversation, dedupe, bounded polling, remount, logout, storage fallback).
  const f = fixture();
  const received = [];
  let stop = f.service.watchAssistantEvents((e) => received.push(e));
  assert.equal(f.requests.length, 1);
  f.tick();
  assert.equal(f.requests.length, 1, 'No overlap while fetch is pending');
  f.respond([event]);
  await flush();
  assert.equal(received.length, 1);
  f.tick();
  f.respond([event, { ...event, id: 'bad', stage: 'authorize_pull' }, { id: 'missing' }]);
  await flush();
  assert.equal(received.length, 1, 'Duplicate and invalid events ignored');
  f.tick();
  f.respond([], false);
  await flush();
  assert.equal(f.timers.size, 1, 'Network failure retries without replacing chat');
  stop();
  assert.equal(f.timers.size, 0);
  stop = f.service.watchAssistantEvents((e) => received.push(e));
  f.respond([event]);
  await flush();
  assert.equal(received.length, 1, 'Remount preserves receipt cursor');
  f.tick();
  stop();
  f.respond([{ ...event, id: 'late' }]);
  await flush();
  assert.equal(received.length, 1, 'Unmount suppresses late events');

  const fallback = fixture(true);
  const seen = [];
  const end = fallback.service.watchAssistantEvents((e) => seen.push(e));
  const owner = fallback.requests[0].conversation_id;
  await fallback.service.askAssistant('Já chegou?');
  assert.equal(fallback.requests[1].conversation_id, owner, 'Blocked sessionStorage keeps same conversation');
  fallback.respond([event]);
  await flush();
  assert.equal(seen.length, 1);
  fallback.tick();
  fallback.service.resetAssistantConversation();
  await fallback.service.askAssistant('Nova conversa');
  assert.notEqual(fallback.requests.at(-1).conversation_id, owner);
  fallback.respond([{ ...event, id: 'other-user-stale' }]);
  await flush();
  assert.equal(seen.length, 1);
  end();

  const inspection = fixture();
  const inspectionNotices = [];
  const finishInspection = inspection.service.watchAssistantEvents((e) => inspectionNotices.push(e));
  const inspectionEvent = {
    ...event,
    id: 'operation:inspection_arrived',
    stage: 'inspection_arrived',
    text: 'Cheguei a uma nova vista para medir o puxador.',
  };
  const tableEvent = {
    ...event,
    id: 'table:table_arrived',
    stage: 'table_arrived',
    text: 'Cheguei e parei diante da mesa. A nova leitura detectou um obstáculo.',
  };
  inspection.respond([inspectionEvent, tableEvent]);
  await flush();
  assert.deepEqual(
    inspectionNotices,
    [inspectionEvent, tableEvent],
    'The HMI shows camera inspection and table arrivals',
  );
  finishInspection();

  const grip = fixture();
  const gripNotices = [];
  const finishGrip = grip.service.watchAssistantEvents((e) => gripNotices.push(e));
  const gripEvent = {
    ...event,
    id: 'grip:1:ready',
    stage: 'grip_ready',
    text: 'Os sensores indicam uma pegada firme.',
  };
  const interrupted = {
    ...event,
    id: 'grip:3:interrupted',
    stage: 'pull_interrupted',
    text: 'A assistência foi interrompida.',
  };
  grip.respond([gripEvent]);
  await flush();
  grip.tick();
  grip.respond([gripEvent, interrupted]);
  await flush();
  assert.deepEqual(gripNotices, [gripEvent, interrupted], 'Repeated reads deliver each grip notice once');
  assert(grip.requests.every((request) => request.url === '/api/chat/events'));
  finishGrip();

  const wave2 = fixture();
  const wave2Notices = [];
  const finishWave2 = wave2.service.watchAssistantEvents((e) => wave2Notices.push(e));
  const segmentComplete = {
    ...event,
    id: 'pull:2:pull_segment_complete',
    stage: 'pull_segment_complete',
    text: 'O trecho autorizado de tração terminou e a cadeira está parada.',
  };
  const pullReleased = {
    ...event,
    id: 'pull:pull_released',
    stage: 'pull_released',
    text: 'A soltura e o recolhimento do braço foram confirmados pelos sensores com a cadeira parada.',
  };
  const tableRetrying = {
    ...event,
    id: 'table:table_edge_retrying:2',
    stage: 'table_edge_retrying',
    text: 'Detectei obstáculo sob a borda nesta vaga da mesa. Enviei outra borda livre ao Nav2.',
  };
  const tableNoFreeEdge = {
    ...event,
    id: 'table:table_no_free_edge',
    stage: 'table_no_free_edge',
    text: 'Verifiquei as bordas acessíveis da mesa, mas todas apresentaram obstáculo sob o tampo.',
  };
  wave2.respond([segmentComplete, pullReleased, tableRetrying, tableNoFreeEdge]);
  await flush();
  assert.deepEqual(
    wave2Notices,
    [segmentComplete, pullReleased, tableRetrying, tableNoFreeEdge],
    'All 4 Wave 2 proactive stages are delivered',
  );
  wave2.tick();
  wave2.respond([
    segmentComplete,
    pullReleased,
    { ...event, id: 'pull:bad', stage: 'unknown_wave2_stage' },
  ]);
  await flush();
  assert.equal(wave2Notices.length, 4, 'Wave 2 stages are deduplicated and unknown stages remain filtered');
  finishWave2();

  // 2. NEW: Proactive door-inspection event stages (door_approaching_to_inspect, door_inspection_confirmed_crossing, door_inspection_blocked + lifecycle companions).
  const doorFlow = fixture();
  const doorNotices = [];
  const finishDoorFlow = doorFlow.service.watchAssistantEvents((e) => doorNotices.push(e));
  const doorApproaching = {
    ...event,
    id: 'door:1:approaching',
    stage: 'door_approaching_to_inspect',
    text: 'Vou me aproximar de frente para a porta à direita para confirmar a abertura antes de passar.',
  };
  const doorConfirmedCrossing = {
    ...event,
    id: 'door:1:confirmed_crossing',
    stage: 'door_inspection_confirmed_crossing',
    text: 'Confirmei com a câmera e o LiDAR que a porta está aberta e livre. Iniciando a travessia.',
  };
  const doorBlocked = {
    ...event,
    id: 'door:1:blocked',
    stage: 'door_inspection_blocked',
    text: 'A porta está fechada ou obstruída. Parei com segurança antes do vão.',
  };
  const doorComplete = {
    ...event,
    id: 'door:1:complete',
    stage: 'door_crossing_complete',
    text: 'Porta atravessada com sucesso.',
  };
  doorFlow.respond([doorApproaching, doorConfirmedCrossing, doorBlocked, doorComplete]);
  await flush();
  assert.deepEqual(
    doorNotices,
    [doorApproaching, doorConfirmedCrossing, doorBlocked, doorComplete],
    'All proactive door-inspection stages are delivered in order',
  );
  doorFlow.tick();
  const doorClosed = {
    ...event,
    id: 'door:2:closed',
    stage: 'door_inspection_closed',
    text: 'Identifiquei que a porta está fechada ou é de vidro. Parei com segurança.',
  };
  const doorInterrupted = {
    ...event,
    id: 'door:2:interrupted',
    stage: 'door_inspection_interrupted',
    text: 'A aproximação para inspeção da porta foi interrompida.',
  };
  doorFlow.respond([
    doorApproaching,
    doorClosed,
    doorInterrupted,
    { ...event, id: 'door:bad', stage: 'door_force_override' },
  ]);
  await flush();
  assert.equal(doorNotices.length, 6, 'Door stages deduplicate and reject unauthorized stages');
  assert.deepEqual(doorNotices.slice(4), [doorClosed, doorInterrupted]);
  finishDoorFlow();

  // 3. NEW: askAssistant friendly Portuguese errors (never leaking raw TimeoutError or Failed to fetch).
  const timeoutChat = fixture(false, {
    gatewayError: new DOMException('signal timed out', 'TimeoutError'),
  });
  const timeoutReply = await timeoutChat.service.askAssistant('Atravesse a porta');
  assert.doesNotMatch(timeoutReply, /TimeoutError|signal timed out/i);
  assert.match(timeoutReply, /Tempo esgotado/i);

  const networkChat = fixture(false, {
    gatewayError: new TypeError('Failed to fetch'),
  });
  const networkReply = await networkChat.service.askAssistant('Status');
  assert.doesNotMatch(networkReply, /Failed to fetch|TypeError/i);
  assert.match(networkReply, /Falha de conexão/i);

  // 4. NEW: GatewayAPI conditional ETag/304, caller abort, timeout & PT-BR error formatting.
  const seenHeaders = [];
  let jsonCalledOn304 = false;
  let fetchStep = 0;
  const gatewayApi = loadGatewayModule(async (_url, opts) => {
    seenHeaders.push(opts.headers || {});
    fetchStep += 1;
    if (fetchStep === 1) {
      return {
        ok: true,
        status: 200,
        headers: new Map([['ETag', '"nav-v1"']]),
        json: async () => ({ grid: { version: 1 }, detail: 'OK', stop_latched: false, active: false }),
      };
    }
    if (fetchStep === 2) {
      return {
        ok: false,
        status: 304,
        headers: new Map([['ETag', '"nav-v1"']]),
        json: async () => {
          jsonCalledOn304 = true;
          throw new Error('must not parse 304 body');
        },
      };
    }
    return new Promise((_resolve, reject) => {
      opts.signal.addEventListener('abort', () => reject(opts.signal.reason), { once: true });
    });
  });

  const nav200 = await gatewayApi.gatewayConditional('/api/navigation', { timeoutMs: 5000 });
  assert.equal(nav200.status, 200);
  assert.equal(nav200.etag, '"nav-v1"');
  assert.equal(nav200.data.grid.version, 1);

  const nav304 = await gatewayApi.gatewayConditional('/api/navigation', {
    etag: nav200.etag,
    timeoutMs: 5000,
  });
  assert.equal(nav304.status, 304);
  assert.equal(nav304.etag, '"nav-v1"');
  assert.equal(seenHeaders[1]['If-None-Match'], '"nav-v1"');
  assert.equal(jsonCalledOn304, false, 'HTTP 304 never parses JSON body');

  const unmountController = new AbortController();
  const inFlight = gatewayApi.gatewayConditional('/api/navigation', {
    signal: unmountController.signal,
    timeoutMs: 5000,
  });
  unmountController.abort();
  await assert.rejects(inFlight, (err) => {
    assert.equal(gatewayApi.isCallerAbortError(err, unmountController.signal), true);
    return true;
  });

  assert.equal(
    gatewayApi.isTimeoutOrAbortError(new DOMException('signal timed out', 'TimeoutError')),
    true,
  );
  assert.equal(
    gatewayApi.formatGatewayError(new Error('Parada ativa')),
    'Parada ativa',
    'Structured FastAPI error messages are preserved',
  );
  assert.doesNotMatch(
    gatewayApi.formatGatewayError(new DOMException('signal timed out', 'TimeoutError')),
    /TimeoutError|signal timed out/i,
  );

  // 5. NEW: Honest 4-state real-sensor detectionOverlayModel tests (fail-closed, zero-cheat, zero overlap).
  const overlay = loadPureModule('frontend/src/Components/Dashboard/detectionOverlayModel.ts');

  // 5a. Fail-closed classification invariants.
  const obliqueCandidate = {
    id: 'jamb-0ec1b3727c25',
    component: 'door_frame',
    frame_geometry_status: 'jamb_depth_measured',
    frame_span_m: 1.941,
    state: 'opening_uncertain',
    measurement_state: 'unconfirmed',
    visual_tracking: 'rgbd_reprojected',
    capture_age_s: 1.0,
    bbox: [0.61, 0.25, 0.67, 0.78],
  };
  assert.equal(overlay.isDoorDetection(obliqueCandidate), true);
  assert.equal(overlay.classifyDoorStatus(obliqueCandidate), 'needs_approach');
  const obliqueBadge = overlay.formatDoorBadge(obliqueCandidate, 'needs_approach');
  assert.equal(obliqueBadge, 'Porta · aproximar');
  assert.doesNotMatch(obliqueBadge, /abertura incerta|reprojetado|1[.,]94/i);

  // width_m with state='unknown' must NEVER promote to open_confirmed.
  const unknownWithWidth = {
    id: 'portal-unknown',
    component: 'door_frame',
    width_m: 1.6,
    state: 'unknown',
    bbox: [0.2, 0.2, 0.4, 0.8],
  };
  assert.equal(overlay.classifyDoorStatus(unknownWithWidth), 'needs_approach');

  // Explicit open_measured with calibrated width_m -> green open_confirmed + 'Aberta · 1,60 m'.
  const openDoor = {
    id: 'portal-1',
    component: 'door_frame',
    width_m: 1.6,
    state: 'open_measured',
    bbox: [0.55, 0.2, 0.75, 0.85],
  };
  assert.equal(overlay.classifyDoorStatus(openDoor), 'open_confirmed');
  assert.equal(overlay.formatDoorBadge(openDoor, 'open_confirmed'), 'Aberta · 1,60 m');
  assert.equal(
    overlay.formatDoorBadge(openDoor, 'open_confirmed', {
      active: true,
      target_id: 'portal-1',
      stage: 'door_inspection_confirmed_crossing',
    }),
    'Atravessando · 1,60 m',
  );

  // Blocking surface or glass ALWAYS overrides to closed_or_glass (fail-closed!).
  assert.equal(
    overlay.classifyDoorStatus({ ...openDoor, blocking_surface_measured: true }),
    'closed_or_glass',
  );
  assert.equal(
    overlay.classifyDoorStatus({ ...openDoor, glass_detected: true }),
    'closed_or_glass',
  );
  assert.equal(
    overlay.classifyDoorStatus({ id: 'leaf-1', component: 'door_leaf', bbox: [0.1, 0.2, 0.3, 0.8] }),
    'closed_or_glass',
  );
  assert.equal(overlay.formatDoorBadge(openDoor, 'closed_or_glass'), 'Fechada / Vidro');

  // Active inspection target promotes unconfirmed door to verifying (amber dashed).
  assert.equal(
    overlay.classifyDoorStatus(obliqueCandidate, {
      active: true,
      target_id: 'jamb-0ec1b3727c25',
      stage: 'door_approaching_to_inspect',
    }),
    'verifying',
  );
  assert.equal(overlay.formatDoorBadge(obliqueCandidate, 'verifying'), 'Verificando…');
  assert.equal(overlay.formatInspectionBannerText(null), null);
  assert.equal(
    overlay.formatInspectionBannerText({
      active: true,
      target_id: 'jamb-0ec1b3727c25',
      stage: 'door_approaching_to_inspect',
    }),
    'Aproximando para verificar abertura',
  );

  // 5b. Zero AABB pill overlap on simultaneous left/right corridor doors and tightly adjacent doors.
  const rects = overlay.resolveLabelRects(
    [
      { key: 'left', label: 'Aberta · 1,60 m', bbox: [0.22, 0.18, 0.30, 0.80] },
      { key: 'mid', label: 'Verificando…', bbox: [0.28, 0.19, 0.36, 0.80] },
      { key: 'right', label: 'Fechada / Vidro', bbox: [0.33, 0.18, 0.42, 0.80] },
      { key: 'far', label: 'Porta · aproximar', bbox: [0.62, 0.20, 0.68, 0.78] },
    ],
    640,
    480,
    56,
  );
  assert.equal(rects.length, 4);
  for (let i = 0; i < rects.length; i++) {
    const a = rects[i];
    assert.ok(a.x >= 6 && a.x + a.w <= 634, `Pill ${a.key} inside horizontal bounds`);
    assert.ok(a.y >= 8 && a.y + a.h <= 424, `Pill ${a.key} above bottom controls`);
    for (let j = i + 1; j < rects.length; j++) {
      const b = rects[j];
      const overlaps =
        a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
      assert.equal(overlaps, false, `Pills ${a.key} and ${b.key} must not overlap`);
    }
  }

  // 5c. Clean grammatical bottom status summary (no '1 batentes · 0 vãos medidos · 0 hipóteses de objetos').
  assert.equal(
    overlay.formatDetectionSummary({
      ready: true,
      overlay_valid: true,
      doors: [openDoor],
      door_candidates: [],
      objects: [],
      object_detector_enabled: false,
    }),
    '1 porta · 1 aberta',
  );
  assert.equal(
    overlay.formatDetectionSummary({
      ready: true,
      overlay_valid: true,
      doors: [openDoor],
      door_candidates: [obliqueCandidate],
      objects: [],
      object_detector_enabled: false,
    }),
    '2 portas · 1 aberta · 1 a aproximar',
  );
  assert.equal(
    overlay.formatDetectionSummary({
      ready: true,
      overlay_valid: true,
      doors: [],
      door_candidates: [{ ...obliqueCandidate, component: 'door_leaf' }],
      objects: [],
    }),
    '1 porta · 1 fechada',
  );

  // 6. NEW: langGraphMeta safety-bridge 'idle' standby & fail-closed compact navbar state.
  const meta = loadPureModule('frontend/src/services/langGraphMeta.ts');
  const idleInfo = meta.describeSafetyBridge('idle');
  assert.equal(idleInfo.label, 'Pronto');
  assert.equal(idleInfo.severity, 'ok');
  assert.equal(meta.isClearSafetyBridgeStatus('idle'), true);

  // command_watchdog remains a truthful warning (never masked silently!).
  const cmdWatchdog = meta.describeSafetyBridge('command_watchdog');
  assert.equal(cmdWatchdog.label, 'Sem comando seguro recente');
  assert.equal(cmdWatchdog.severity, 'warn');
  assert.equal(meta.isClearSafetyBridgeStatus('command_watchdog'), false);

  assert.deepEqual({ ...meta.compactSafetyNavLabel('idle') }, { label: 'Pronto', dot: 'ok' });
  assert.deepEqual(
    { ...meta.compactSafetyNavLabel('idle', { scanStale: true }) },
    { label: 'Sensores', dot: 'danger' },
    'Stale LiDAR overrides idle standby fail-closed',
  );
  assert.deepEqual(
    {
      ...meta.compactSafetyNavLabel('idle', {
        doorInspectionActive: true,
        doorInspectionStage: 'door_approaching_to_inspect',
      }),
    },
    { label: 'Verificando porta', dot: 'verifying' },
  );
  assert.deepEqual(
    {
      ...meta.compactSafetyNavLabel('idle', {
        doorInspectionActive: true,
        doorInspectionStage: 'door_inspection_confirmed_crossing',
      }),
    },
    { label: 'Atravessando', dot: 'ok' },
  );
  assert.deepEqual({ ...meta.compactSafetyNavLabel('estop') }, { label: 'E-Stop', dot: 'danger' });
  assert.equal(meta.describeSafetyBridge('external_base_nav2', 'pt').severity, 'ok');
  assert.equal(meta.describeSafetyBridge('external_base_nav2', 'en').label, 'Base Nav2 control');
  assert.equal(meta.isClearSafetyBridgeStatus('external_base_nav2'), true);
  assert.deepEqual({ ...meta.compactSafetyNavLabel('external_base_nav2') }, { label: 'Base Nav2', dot: 'ok' });
  assert.equal(meta.describeSafetyBridge('shadow_readonly', 'pt').severity, 'warn');
  assert.equal(meta.describeSafetyBridge('shadow_readonly', 'en').label, 'Shadow mode (read-only)');
  assert.equal(meta.isClearSafetyBridgeStatus('shadow_readonly'), false);
  assert.deepEqual({ ...meta.compactSafetyNavLabel('shadow_readonly', { lang: 'en' }) }, { label: 'Shadow mode', dot: 'warn' });
  assert.equal(meta.formatLangGraphNode('motion_gate', 'pt'), 'Confirmar movimento');
  assert.equal(meta.formatLangGraphNode('motion_gate', 'en'), 'Confirm motion');
  assert.equal(meta.formatLangGraphNode('approach_door', 'pt'), 'Aproximar da porta');
  assert.equal(meta.formatLangGraphNode('approach_door', 'en'), 'Approach door');

  // 7. NEW: Bilingual language_mode ('auto' | 'pt-BR' | 'en-US') persistence, API payload compatibility, and SpeechService STT/TTS/emoji handling.
  const biling = fixture(false, {
    chatResponse(body) {
      if (body.language_mode === 'en-US') {
        return {
          reply: '✅ I stopped safely 1.5 m before the closed glass door.',
          language: 'en-US',
          language_mode: 'en-US',
        };
      }
      if (/switch to english|doorway/i.test(body.message)) {
        return {
          reply: '🗺️ Moving to stand in front of the left doorway.',
          language: 'en-US',
          language_mode: 'auto',
        };
      }
      // Legacy backend shape without `language` field (backwards-compatibility check).
      return { reply: '✅ Vou verificar a porta à esquerda.' };
    },
  });

  assert.equal(biling.service.getLanguageMode(), 'auto', 'Default language mode is auto');
  const legacyDetail = await biling.service.askAssistantDetailed('Atravesse a porta');
  assert.equal(biling.requests.at(-1).language_mode, 'auto');
  assert.equal(legacyDetail.reply, '✅ Vou verificar a porta à esquerda.');
  assert.equal(legacyDetail.language, undefined, 'Legacy payload omits language cleanly');

  const autoEnDetail = await biling.service.askAssistantDetailed('Stand before the doorway');
  assert.equal(biling.requests.at(-1).language_mode, 'auto');
  assert.equal(autoEnDetail.language, 'en-US');

  assert.equal(biling.service.setLanguageMode('en-US'), 'en-US');
  assert.equal(biling.localStore.get('nara_language_mode'), 'en-US');
  const enReply = await biling.service.askAssistant('Cross the doorway.');
  assert.equal(biling.requests.at(-1).language_mode, 'en-US');
  assert.match(enReply, /stopped safely/i);

  const enTimeout = fixture(false, {
    initialLocalStorage: { nara_language_mode: 'en-US' },
    gatewayError: new DOMException('signal timed out', 'TimeoutError'),
  });
  assert.equal(enTimeout.service.getLanguageMode(), 'en-US');
  const enTimeoutReply = await enTimeout.service.askAssistant('Cross the doorway.');
  assert.match(enTimeoutReply, /timed out/i);

  // SpeechService STT/TTS language switching, auto session tracking, and leading emoji stripping.
  let speechRec = null;
  const spokenUtterances = [];
  const speechTimers = new Map();
  let speechTimerSerial = 0;
  const speechStore = new Map();
  const localStorageMock = {
    getItem: (k) => speechStore.get(k) || null,
    setItem: (k, v) => speechStore.set(k, String(v)),
    removeItem: (k) => speechStore.delete(k),
  };
  class MockRecognition {
    constructor() {
      speechRec = this;
      this.lang = '';
      this.starts = 0;
      this.stops = 0;
    }
    start() {
      this.starts++;
    }
    stop() {
      this.stops++;
      this.onend?.();
    }
  }
  const speechSandbox = {
    exports: {},
    localStorage: localStorageMock,
    window: {
      localStorage: localStorageMock,
      SpeechRecognition: MockRecognition,
      speechSynthesis: {
        cancel() {},
        speak(u) {
          spokenUtterances.push(u);
        },
        getVoices: () => [
          { lang: 'pt-BR', name: 'Mock PT' },
          { lang: 'en-US', name: 'Mock EN' },
        ],
      },
    },
    SpeechSynthesisUtterance: class {
      constructor(text) {
        this.text = text;
        this.lang = '';
      }
    },
    setTimeout(fn) {
      speechTimers.set(++speechTimerSerial, fn);
      return speechTimerSerial;
    },
    clearTimeout(id) {
      speechTimers.delete(id);
    },
  };
  vm.runInNewContext(transpile('frontend/src/services/SpeechService.ts'), speechSandbox);
  const { speechService, sanitizeForSpeech, detectSpeechLanguage } = speechSandbox.exports;
  const flushSpeechTimers = () => {
    const callbacks = [...speechTimers.values()];
    speechTimers.clear();
    callbacks.forEach((fn) => fn());
  };

  assert.equal(
    sanitizeForSpeech('🗺️ ⚠️ Rota iniciada para a porta.'),
    'Rota iniciada para a porta.',
  );
  assert.equal(
    sanitizeForSpeech('✅ 🛑 I stopped safely before the glass door.'),
    'I stopped safely before the glass door.',
  );
  assert.equal(
    sanitizeForSpeech('1: à esquerda, a 3,3 m'),
    '1: à esquerda, a 3,3 m',
    'Leading digits must never be stripped as emojis',
  );
  assert.equal(
    detectSpeechLanguage('I stopped safely 1.5 m before the doorway on the left.'),
    'en-US',
  );
  assert.equal(detectSpeechLanguage('A porta da esquerda parece fechada com vidro.'), 'pt-BR');
  assert.equal(detectSpeechLanguage('Ok.', 'en-US'), 'en-US');

  assert.equal(speechRec.lang, 'pt-BR', 'Default auto STT starts in pt-BR');
  speechService.startListening(() => {}, () => {}, true);
  flushSpeechTimers();
  assert.equal(speechRec.starts, 1);
  assert.equal(speechRec.lang, 'pt-BR');

  // Auto mode dynamically tracks session language when assistant replies in English.
  speechService.speak('🗺️ I stopped safely before the closed glass doorway.', 'en-US');
  assert.equal(spokenUtterances.at(-1).text, 'I stopped safely before the closed glass doorway.');
  assert.equal(spokenUtterances.at(-1).lang, 'en-US');
  spokenUtterances.at(-1).onend();
  flushSpeechTimers();
  assert.equal(speechRec.lang, 'en-US', 'Auto mode STT tracks active English session');

  // Heuristic TTS fallback when legacy backend omits `language`.
  speechService.speak('⚠️ A porta da esquerda parece fechada com vidro.');
  assert.equal(spokenUtterances.at(-1).text, 'A porta da esquerda parece fechada com vidro.');
  assert.equal(spokenUtterances.at(-1).lang, 'pt-BR');
  spokenUtterances.at(-1).onend();
  flushSpeechTimers();
  assert.equal(speechRec.lang, 'pt-BR', 'Auto mode STT returns to pt-BR after PT reply');

  // Explicit mode switch to 'en-US' persists in localStorage and restarts active STT in 'en-US'.
  speechService.setLanguageMode('en-US');
  flushSpeechTimers();
  assert.equal(speechStore.get('nara_language_mode'), 'en-US');
  assert.equal(speechRec.lang, 'en-US');
  speechService.stopListening();

  // 8. NEW: askAssistantDetailed ok: true/false, AbortSignal propagation & askAssistant string backwards-compatibility.
  assert.equal(legacyDetail.ok, true, 'Successful askAssistantDetailed returns ok: true');
  assert.equal(legacyDetail.aborted, undefined);
  assert.equal(typeof enReply, 'string', 'askAssistant remains backwards-compatible string Promise');

  const errorDetail = await timeoutChat.service.askAssistantDetailed('Atravesse a porta');
  assert.equal(errorDetail.ok, false, 'Gateway timeout returns ok: false');
  assert.equal(errorDetail.aborted, undefined, 'Timeout is not flagged as caller abort');
  assert.match(errorDetail.reply, /Tempo esgotado/i);

  const enErrorDetail = await enTimeout.service.askAssistantDetailed('Cross the doorway.');
  assert.equal(enErrorDetail.ok, false);
  assert.equal(enErrorDetail.aborted, undefined);
  assert.match(enErrorDetail.reply, /timed out/i);

  const abortChat = fixture(false, {
    gatewayImpl: (_url, _body, reqOptions) =>
      new Promise((_resolve, reject) => {
        assert.ok(reqOptions && reqOptions.signal, 'askAssistantDetailed forwards AbortSignal to gateway');
        reqOptions.signal.addEventListener(
          'abort',
          () => reject(new DOMException('Request aborted', 'AbortError')),
          { once: true },
        );
      }),
  });
  const chatAbortController = new AbortController();
  const pendingReply = abortChat.service.askAssistantDetailed(
    'Descreva o ambiente',
    'pt-BR',
    chatAbortController.signal,
  );
  chatAbortController.abort();
  const abortedDetail = await pendingReply;
  assert.equal(abortChat.requests.at(-1).signal, chatAbortController.signal);
  assert.equal(abortedDetail.ok, false, 'Aborted request returns ok: false');
  assert.equal(abortedDetail.aborted, true, 'Aborted request sets aborted: true');
  assert.equal(abortedDetail.reply, '');

  const gatewayAbortController = new AbortController();
  const pendingGatewayPost = gatewayApi.gateway(
    '/api/chat',
    { message: 'teste' },
    { signal: gatewayAbortController.signal, timeoutMs: 5000 },
  );
  gatewayAbortController.abort();
  await assert.rejects(pendingGatewayPost, (err) => {
    assert.equal(gatewayApi.isCallerAbortError(err, gatewayAbortController.signal), true);
    return true;
  });

  // 9. NEW: Bilingual langGraphMeta PT/EN support while preserving PT-BR defaults.
  assert.equal(meta.describeSafetyBridge('idle', 'en').label, 'Ready');
  assert.equal(meta.describeSafetyBridge('estop', 'en').label, 'Stop latched (E-Stop)');
  assert.equal(meta.describeSafetyBridge('collision', 'en').label, 'Obstacle veto (LiDAR)');
  assert.equal(meta.formatLangGraphNode('cross_door', 'pt'), 'Atravessar uma porta');
  assert.equal(meta.formatLangGraphNode('cross_door', 'en'), 'Cross doorway');
  assert.equal(meta.formatLangGraphNode(undefined, 'en'), 'Ready');
  assert.deepEqual(
    { ...meta.compactSafetyNavLabel('idle', { lang: 'en' }) },
    { label: 'Ready', dot: 'ok' },
  );
  assert.deepEqual(
    { ...meta.compactSafetyNavLabel('collision', { lang: 'en' }) },
    { label: 'Obstacle', dot: 'danger' },
  );
  assert.deepEqual(
    {
      ...meta.compactSafetyNavLabel('idle', {
        doorInspectionActive: true,
        doorInspectionStage: 'door_approaching_to_inspect',
        lang: 'en',
      }),
    },
    { label: 'Checking door', dot: 'verifying' },
  );
  assert.deepEqual(
    {
      ...meta.compactSafetyNavLabel('idle', {
        doorInspectionActive: true,
        doorInspectionStage: 'door_inspection_confirmed_crossing',
        lang: 'en',
      }),
    },
    { label: 'Crossing', dot: 'ok' },
  );
  assert.deepEqual(
    { ...meta.compactSafetyNavLabel('idle', { scanStale: true, lang: 'en' }) },
    { label: 'Sensors', dot: 'danger' },
  );

  // 10. NEW: Bilingual UI messages helper (PT/EN parity, useUiLanguage, and localized detection overlays).
  let mockLanguageMode = 'auto';
  const i18nSandbox = {
    exports: {},
    require(name) {
      if (name === 'zustand') {
        return { useStore: (store, selector) => selector(store.getState()) };
      }
      if (name === '../contexts/Store') {
        return { ChatStore: { getState: () => ({ languageMode: mockLanguageMode }) } };
      }
      if (name === '../Components/Dashboard/detectionOverlayModel') {
        return overlay;
      }
      throw new Error(`Unexpected require in messages.ts: ${name}`);
    },
  };
  vm.runInNewContext(transpile('frontend/src/i18n/messages.ts'), i18nSandbox);
  const i18n = i18nSandbox.exports;

  assert.equal(i18n.resolveUiLang('auto'), 'pt');
  assert.equal(i18n.resolveUiLang('pt-BR'), 'pt');
  assert.equal(i18n.resolveUiLang('en-US'), 'en');
  assert.equal(i18n.useUiLanguage().lang, 'pt');
  assert.equal(i18n.useUiLanguage().messages.releaseControl, 'Liberar controle');
  mockLanguageMode = 'en-US';
  assert.equal(i18n.useUiLanguage().lang, 'en');
  assert.equal(i18n.useUiLanguage().isEn, true);
  assert.equal(i18n.useUiLanguage().messages.releaseControl, 'Release control');
  assert.equal(i18n.useUiLanguage().messages.stop, 'Stop');
  assert.equal(i18n.useUiLanguage().messages.mapOpenMesh, 'RGB-D Mesh');

  const ptKeys = Object.keys(i18n.UI_MESSAGES.pt).sort();
  const enKeys = Object.keys(i18n.UI_MESSAGES.en).sort();
  assert.deepEqual(enKeys, ptKeys, 'UI_MESSAGES PT and EN tables must have identical keys');
  for (const key of ptKeys) {
    assert.ok(i18n.UI_MESSAGES.pt[key].trim().length > 0, `PT key ${key} must be non-empty`);
    assert.ok(i18n.UI_MESSAGES.en[key].trim().length > 0, `EN key ${key} must be non-empty`);
  }

  assert.equal(
    i18n.formatDoorBadgeLocalized(openDoor, 'open_confirmed', null, 'pt'),
    'Aberta · 1,60 m',
  );
  assert.equal(
    i18n.formatDoorBadgeLocalized(openDoor, 'open_confirmed', null, 'en'),
    'Open · 1.60 m',
  );
  assert.equal(
    i18n.formatDoorBadgeLocalized(
      openDoor,
      'open_confirmed',
      { active: true, target_id: 'portal-1', stage: 'door_inspection_confirmed_crossing' },
      'en',
    ),
    'Crossing · 1.60 m',
  );
  assert.equal(i18n.formatDoorBadgeLocalized(obliqueCandidate, 'verifying', null, 'en'), 'Verifying…');
  assert.equal(
    i18n.formatDoorBadgeLocalized(openDoor, 'closed_or_glass', null, 'en'),
    'Closed / Glass',
  );
  assert.equal(
    i18n.formatDoorBadgeLocalized(obliqueCandidate, 'needs_approach', null, 'en'),
    'Door · approach',
  );
  assert.equal(
    i18n.formatInspectionBannerTextLocalized(
      { active: true, target_id: 'jamb-1', stage: 'door_approaching_to_inspect' },
      'en',
    ),
    'Approaching to verify opening',
  );
  assert.equal(
    i18n.formatDetectionSummaryLocalized(
      {
        ready: true,
        overlay_valid: true,
        doors: [openDoor],
        door_candidates: [obliqueCandidate],
        objects: [],
      },
      true,
      'en',
    ),
    '2 doors · 1 open · 1 to approach',
  );

  // 11. NEW: useRobotControl operational snapshot equivalence (suppresses 2 Hz idle jitter, reacts on 0.5 s boundary & state changes).
  const controlSandbox = {
    exports: {},
    require(name) {
      if (name === 'react') {
        return { useCallback: (fn) => fn, useEffect: () => {}, useRef: () => ({ current: null }), useState: (v) => [v, () => {}] };
      }
      if (name === './GatewayAPI') {
        return gatewayApi;
      }
      if (name === './LLMService') {
        return { getLanguageMode: () => 'auto' };
      }
      if (name === 'zustand') return { create: () => (init) => { let s; const api = { getState: () => s, setState: (p) => { s = { ...s, ...(typeof p === 'function' ? p(s) : p) }; }, subscribe: () => () => {} }; s = init(api.setState, api.getState, api); return Object.assign((sel) => (sel ? sel(s) : s), api); } };
      if (name === '../contexts/Store') return { ROStore: { getState: () => ({ batteryData: {}, setbatteryData() {} }) } };
      if (name === '../i18n/messages') return { BATTERY_STATUS_CANONICAL: {}, resolveBatteryStatusKey: () => 'no_data' };
      throw new Error(`Unexpected require in useRobotControl.ts: ${name}`);
    },
  };
  vm.runInNewContext(transpile('frontend/src/services/useRobotControl.ts'), controlSandbox);
  const { isOperationalStateEquivalent, isSnapshotControlReleased } = controlSandbox.exports;
  assert.equal(
    isSnapshotControlReleased(
      {
        stop_latched: false,
        motion_epoch: 5,
        safety_bridge: { status: 'external_base_nav2', age_s: 99, epoch: -1, enabled: false },
        runtime_profile: { mode: 'real_chair', actuation_owner: 'base_nav2', shadow_mode: false },
      },
      -1,
    ),
    true,
    'base_nav2 without safety_bridge.enabled must stay released when !stop_latched && !shadow_mode',
  );
  assert.equal(
    isSnapshotControlReleased(
      {
        stop_latched: false,
        motion_epoch: 5,
        safety_bridge: { status: 'shadow_readonly', age_s: 0, epoch: 5, enabled: false },
        runtime_profile: { mode: 'real_chair', actuation_owner: 'base_nav2', shadow_mode: true },
      },
      -1,
    ),
    false,
    'shadow_mode must never report control released',
  );

  const baseState = {
    status: 'online',
    stop_latched: false,
    motion_epoch: 12,
    safety_reason: '',
    decision: {},
    safety_bridge: { status: 'idle', age_s: 0.04, epoch: 12, enabled: true },
    safety_scan_ages_s: { front: 0.02, rear: 0.03 },
    laser: { front: 2.501, left: 1.2, right: 1.4 },
    x: 1.0001,
    y: -0.5002,
    yaw: 0.0004,
    handle_telemetry: null,
  };
  assert.equal(isOperationalStateEquivalent(null, baseState), false);
  assert.equal(
    isOperationalStateEquivalent(baseState, {
      ...baseState,
      decision: {},
      safety_bridge: { ...baseState.safety_bridge, age_s: 0.42 },
      safety_scan_ages_s: { front: 0.12, rear: 0.19 },
      x: 1.0004,
    }),
    true,
    'Distinct empty decision {} objects, sub-second safety_bridge.age_s, and healthy LiDAR jitter must NOT trigger idle re-renders',
  );
  assert.equal(
    isOperationalStateEquivalent(
      { ...baseState, decision: { action: 'move', target: { x: 1 } } },
      { ...baseState, decision: { action: 'move', target: { x: 1 } } },
    ),
    true,
    'Structurally equal decision objects must NOT trigger idle re-renders',
  );
  assert.equal(
    isOperationalStateEquivalent(
      { ...baseState, decision: { action: 'move' } },
      { ...baseState, decision: { action: 'stop' } },
    ),
    false,
    'Changed decision object MUST trigger state update',
  );
  assert.equal(
    isOperationalStateEquivalent(baseState, {
      ...baseState,
      safety_bridge: { ...baseState.safety_bridge, age_s: 0.51 },
    }),
    false,
    'Crossing 0.5 s safety_bridge.age_s threshold MUST trigger state update',
  );
  assert.equal(
    isOperationalStateEquivalent(
      { ...baseState, safety_bridge: { ...baseState.safety_bridge, age_s: 0.62 } },
      { ...baseState, safety_bridge: { ...baseState.safety_bridge, age_s: 0.05 } },
    ),
    false,
    'Recovering below 0.5 s safety_bridge.age_s threshold MUST trigger state update',
  );
  assert.equal(
    isOperationalStateEquivalent(baseState, {
      ...baseState,
      safety_scan_ages_s: { front: 0.55, rear: 0.03 },
    }),
    false,
    'Stale LiDAR crossing 0.5 s MUST trigger state update',
  );
  assert.equal(
    isOperationalStateEquivalent(baseState, { ...baseState, stop_latched: true }),
    false,
    'stop_latched change MUST trigger state update',
  );
  assert.equal(
    isOperationalStateEquivalent(baseState, {
      ...baseState,
      handle_telemetry: { stage: 'gathering_views', multi_view_count: 2, has_conflict: false },
    }),
    false,
  );
  assert.equal(
    isOperationalStateEquivalent(
      {
        ...baseState,
        handle_telemetry: { stage: 'gathering_views', multi_view_count: 2, has_conflict: false },
      },
      {
        ...baseState,
        handle_telemetry: { stage: 'gathering_views', multi_view_count: 2, has_conflict: true },
      },
    ),
    false,
    'handle_telemetry.has_conflict flip MUST trigger state update',
  );
  assert.equal(
    isOperationalStateEquivalent(
      {
        ...baseState,
        handle_telemetry: {
          stage: 'gathering_views',
          multi_view_count: 2,
          newest_view_age_s: 3.1,
          view_diversity: { max_baseline_m: 0.25, max_parallax_deg: 11.4, max_parallax_rad: 0.2 },
        },
      },
      {
        ...baseState,
        handle_telemetry: {
          stage: 'gathering_views',
          multi_view_count: 2,
          newest_view_age_s: 3.9,
          view_diversity: { max_baseline_m: 0.25, max_parallax_deg: 11.4, max_parallax_rad: 0.2 },
        },
      },
    ),
    true,
    'Sub-second newest_view_age_s jitter with equal view_diversity stays equivalent',
  );
  assert.equal(
    isOperationalStateEquivalent(
      {
        ...baseState,
        handle_telemetry: {
          stage: 'gathering_views',
          multi_view_count: 2,
          newest_view_age_s: 3.1,
          view_diversity: { max_baseline_m: 0.25, max_parallax_deg: 11.4, max_parallax_rad: 0.2 },
        },
      },
      {
        ...baseState,
        handle_telemetry: {
          stage: 'gathering_views',
          multi_view_count: 2,
          newest_view_age_s: 4.2,
          view_diversity: { max_baseline_m: 0.25, max_parallax_deg: 11.4, max_parallax_rad: 0.2 },
        },
      },
    ),
    false,
    'newest_view_age_s crossing integer second MUST trigger state update',
  );
  assert.equal(
    isOperationalStateEquivalent(
      {
        ...baseState,
        handle_telemetry: {
          stage: 'gathering_views',
          multi_view_count: 2,
          view_diversity: { max_baseline_m: 0.25, max_parallax_deg: 11.4, max_parallax_rad: 0.2 },
        },
      },
      {
        ...baseState,
        handle_telemetry: {
          stage: 'gathering_views',
          multi_view_count: 2,
          view_diversity: { max_baseline_m: 0.34, max_parallax_deg: 11.4, max_parallax_rad: 0.2 },
        },
      },
    ),
    false,
    'view_diversity.max_baseline_m change MUST trigger state update',
  );

  // 12. NEW: Conditional ETag/304 on /api/perception/detections skips JSON parsing.
  let det304Parsed = false;
  const detHeaders = [];
  let detCall = 0;
  const detGateway = loadGatewayModule(async (_url, opts) => {
    detHeaders.push(opts.headers || {});
    detCall += 1;
    if (detCall === 1) {
      return {
        ok: true,
        status: 200,
        headers: new Map([['ETag', '"det-v7"']]),
        json: async () => ({ ready: true, overlay_valid: true, stamp_s: 42.1, doors: [], objects: [] }),
      };
    }
    return {
      ok: false,
      status: 304,
      headers: new Map([['ETag', '"det-v7"']]),
      json: async () => {
        det304Parsed = true;
        throw new Error('must not parse 304 body');
      },
    };
  });
  const det200 = await detGateway.gatewayConditional('/api/perception/detections', { timeoutMs: 2500 });
  assert.equal(det200.status, 200);
  assert.equal(det200.etag, '"det-v7"');
  const det304 = await detGateway.gatewayConditional('/api/perception/detections', {
    etag: det200.etag,
    timeoutMs: 2500,
  });
  assert.equal(det304.status, 304);
  assert.equal(det304.etag, '"det-v7"');
  assert.equal(detHeaders[1]['If-None-Match'], '"det-v7"');
  assert.equal(det304Parsed, false, '304 Not Modified on /api/perception/detections never parses JSON');

  console.log(
    'Assistant events, proactive door-inspection stages, GatewayAPI ETag/errors, 4-state detection overlay model, idle safety-bridge meta, bilingual HMI/i18n/speech, operational snapshot dedupe, and AbortSignal/ok-detail suite passed.',
  );
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
