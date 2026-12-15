#!/usr/bin/env node
'use strict';

/**
 * Automated headless Chromium Playwright E2E test suite for NARA HMI covering:
 * - Scenario A: sim default mode (safety_bridge, no shadow badge, battery "Sem dados", immediate chat)
 * - Scenario B: real_chair + NARA_CONFIRM_MOTION=1 (base_nav2 control release, real battery 25.20 V / 84%
 *               and voltage-only without fake 0%, Push-to-Talk hint, >=44px proposal card buttons,
 *               confirm approved -> green status + chat, confirm vetoed -> red role="alert" + chat,
 *               cancel -> POST /api/agent/cancel-proposal + card clears)
 * - Scenario C: real_chair + NARA_SHADOW_MODE=1 (MODO SOMBRA badge, proposal suppressed even if present,
 *               [MODO SOMBRA] read-only reply, zero UI actuation, POST /api/motion -> HTTP 409)
 * - Scenario D: English (EN) I18N parity (SHADOW MODE, Confirm movement / Cancel, Battery labels, 0 raw keys)
 *
 * Self-contained: spins up an ephemeral local Node HTTP + RFC 6455 WebSocket server on 127.0.0.1:0
 * serving the real production frontend/dist bundle (or supports --base-url <url>).
 * Never moves or touches the running Gazebo container.
 */

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const zlib = require('node:zlib');

if (!process.env.PLAYWRIGHT_BROWSERS_PATH) {
  const envCache = process.env.HOME ? path.join(process.env.HOME, '.cache', 'ms-playwright') : '';
  const realHome = (() => {
    try {
      return os.userInfo().homedir;
    } catch {
      return '';
    }
  })();
  const userCache = realHome ? path.join(realHome, '.cache', 'ms-playwright') : '';
  if ((!envCache || !fs.existsSync(envCache)) && userCache && fs.existsSync(userCache)) {
    process.env.PLAYWRIGHT_BROWSERS_PATH = userCache;
  }
}

const { chromium } = require('../frontend/node_modules/playwright');

const REPO_ROOT = path.resolve(__dirname, '..');
const DIST_DIR = path.join(REPO_ROOT, 'frontend', 'dist');
const DEFAULT_OUT = path.join(REPO_ROOT, 'data', 'eval', 'sim_6room_live_e2e.json');
const DEFAULT_SCREENSHOT_DIR =
  process.env.NARA_E2E_SCREENSHOT_DIR || path.join(os.tmpdir(), 'nara-real-chair-hmi-e2e');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ico': 'image/x-icon',
};

const GATEWAY_ROBOT = {
  id: 'nara-alfa',
  name: 'NARA · Alfa',
  description: 'Cadeira de rodas inteligente',
  namespace: 'noblenara/alfa',
  frame_map: 'noblenara/alfa/map',
  transport: 'gateway',
  bridge_url: 'ws://localhost:9090',
  video_url: 'http://localhost:8080',
  model_url: 'builtin:nara',
  model_up: 'z',
  topics: {
    cmd_vel: '/noblenara/alfa/cmd_vel',
    camera_main: '/noblenara/alfa/camera_link/image',
    camera_secondary: '/noblenara/alfa/camera_user',
    map: '/noblenara/alfa/map',
    pose: '/noblenara/alfa/odom',
    goal: '/noblenara/alfa/goal_pose',
    battery: '/noblenara/alfa/battery_status',
    pose_type: 'nav_msgs/msg/Odometry',
  },
};

function parseArgs(argv) {
  const opts = {
    baseUrl: null,
    out: DEFAULT_OUT,
    screenshotDir: DEFAULT_SCREENSHOT_DIR,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--base-url' && argv[i + 1]) {
      opts.baseUrl = argv[++i].replace(/\/+$/, '');
    } else if (arg === '--out' && argv[i + 1]) {
      opts.out = path.resolve(argv[++i]);
    } else if (arg === '--screenshot-dir' && argv[i + 1]) {
      opts.screenshotDir = path.resolve(argv[++i]);
    }
  }
  return opts;
}

/** Generate a valid solid-color PNG buffer using only Node built-in zlib. */
function makeSolidPng(width, height, r, g, b) {
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crcTable[n] = c >>> 0;
  }
  function crc32(buf) {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  }
  function chunk(type, data) {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length, 0);
    const typeBuf = Buffer.from(type, 'ascii');
    const crcBuf = Buffer.alloc(4);
    crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
    return Buffer.concat([len, typeBuf, data, crcBuf]);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const stride = 1 + width * 3;
  const raw = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const rowOff = y * stride;
    raw[rowOff] = 0; // filter none
    for (let x = 0; x < width; x++) {
      const p = rowOff + 1 + x * 3;
      const grid = x % 32 === 0 || y % 32 === 0 ? 12 : 0;
      raw[p] = Math.min(255, r + grid);
      raw[p + 1] = Math.min(255, g + grid);
      raw[p + 2] = Math.min(255, b + grid);
    }
  }
  const idat = zlib.deflateSync(raw);
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  return Buffer.concat([sig, chunk('IHDR', ihdr), chunk('IDAT', idat), chunk('IEND', Buffer.alloc(0))]);
}

const CAMERA_PNG = makeSolidPng(320, 200, 18, 48, 42);
const MAP_PNG = makeSolidPng(160, 120, 232, 242, 238);

/** Minimal RFC 6455 WebSocket text frame encoder. */
function encodeWsFrame(opcode, payloadBuf) {
  const len = payloadBuf.length;
  let header;
  if (len < 126) {
    header = Buffer.alloc(2);
    header[0] = 0x80 | opcode;
    header[1] = len;
  } else if (len < 65536) {
    header = Buffer.alloc(4);
    header[0] = 0x80 | opcode;
    header[1] = 126;
    header.writeUInt16BE(len, 2);
  } else {
    header = Buffer.alloc(10);
    header[0] = 0x80 | opcode;
    header[1] = 127;
    header.writeBigUInt64BE(BigInt(len), 2);
  }
  return Buffer.concat([header, payloadBuf]);
}

function wsSendJson(socket, obj) {
  if (!socket.destroyed && socket.writable) {
    socket.write(encodeWsFrame(0x1, Buffer.from(JSON.stringify(obj), 'utf8')));
  }
}

/** Mutable mock backend controller shared by HTTP server, WebSocket push, and Playwright routes. */
class MockGatewayState {
  constructor() {
    this.wsSockets = new Set();
    this.reset('sim');
  }

  reset(scenario) {
    this.scenario = scenario;
    this.authenticated = false;
    this.motionEpoch = 10;
    this.stopLatched = true;
    this.calls = {
      login: [],
      resume: [],
      stop: [],
      chat: [],
      confirmProposal: [],
      cancelProposal: [],
      motion: [],
      goal: [],
    };
    this.chatHandler = null;
    this.confirmHandler = null;
    this.cancelHandler = null;

    if (scenario === 'sim') {
      this.runtimeProfile = {
        mode: 'sim',
        actuation_owner: 'safety_bridge',
        confirm_motion: false,
        shadow_mode: false,
        push_to_talk_default: false,
      };
      this.battery = { voltage: null, percentage: null, status: 'Sem dados', source: null };
      this.missionProposal = null;
    } else if (scenario === 'real_confirm') {
      this.runtimeProfile = {
        mode: 'real_chair',
        actuation_owner: 'base_nav2',
        confirm_motion: true,
        shadow_mode: false,
        push_to_talk_default: true,
      };
      this.battery = {
        voltage: 25.2,
        percentage: 84.0,
        status: 'Carregada',
        source: 'ros_battery_state',
      };
      this.missionProposal = null;
    } else if (scenario === 'real_shadow') {
      this.runtimeProfile = {
        mode: 'real_chair',
        actuation_owner: 'base_nav2',
        confirm_motion: true,
        shadow_mode: true,
        push_to_talk_default: true,
      };
      this.battery = {
        voltage: 25.2,
        percentage: 84.0,
        status: 'Carregada',
        source: 'ros_battery_state',
      };
      this.missionProposal = {
        kind: 'motion_confirmation',
        proposal_id: 'deadbeef0001',
        action_type: 'move_relative',
        summary: 'Proposta suprimida em modo sombra',
        remaining_s: 20,
        language: 'pt-BR',
      };
    }
    this.broadcastTelemetry();
  }

  buildSafetyBridge() {
    if (this.runtimeProfile.shadow_mode) {
      return { age_s: 0.05, epoch: this.motionEpoch, enabled: false, status: 'shadow_readonly' };
    }
    if (this.runtimeProfile.actuation_owner === 'base_nav2') {
      return { age_s: 0.05, epoch: this.motionEpoch, enabled: false, status: 'external_base_nav2' };
    }
    return {
      age_s: 0.05,
      epoch: this.motionEpoch,
      enabled: !this.stopLatched,
      status: this.stopLatched ? 'estop' : 'ready',
    };
  }

  buildStateSnapshot() {
    return {
      status: 'ok',
      robot_codename: 'alfa',
      x: 0.0,
      y: 0.0,
      yaw: 0.0,
      laser: { front: 3.4, left: 1.9, right: 2.0 },
      stop_latched: this.stopLatched,
      motion_epoch: this.motionEpoch,
      safety_reason: this.runtimeProfile.shadow_mode
        ? 'Modo sombra (somente leitura)'
        : this.stopLatched
          ? 'Parada ativa'
          : 'Operação segura',
      safety_bridge: this.buildSafetyBridge(),
      safety_scan_ages_s: { front: 0.04, rear: 0.04 },
      active_state_node: 'IDLE',
      battery: this.battery,
      runtime_profile: this.runtimeProfile,
      mission_proposal: this.missionProposal,
    };
  }

  buildTelemetryEvent() {
    const st = this.buildStateSnapshot();
    return {
      type: 'TELEMETRY',
      payload: {
        x: st.x,
        y: st.y,
        yaw: st.yaw,
        laser: st.laser,
        stop_latched: st.stop_latched,
        motion_epoch: st.motion_epoch,
        battery: st.battery,
        runtime_profile: st.runtime_profile,
        mission_proposal: st.mission_proposal,
      },
    };
  }

  broadcastTelemetry() {
    const evt = this.buildTelemetryEvent();
    for (const sock of this.wsSockets) {
      wsSendJson(sock, evt);
    }
  }

  handleApi(method, pathname, body, headers) {
    if (pathname === '/api/login-form' && method === 'POST') {
      this.authenticated = true;
      this.calls.login.push({ at: Date.now() });
      return {
        status: 200,
        headers: { 'Set-Cookie': 'nara_session=e2e-session-token; HttpOnly; Path=/; SameSite=Lax' },
        json: { sucesso: true, username: 'gipar', tipo_usuario: 'admin' },
      };
    }
    if (pathname === '/api/login-face' && method === 'POST') {
      return { status: 200, json: { sucesso: false } };
    }
    if (pathname === '/api/session' && method === 'GET') {
      const hasCookie = String(headers.cookie || '').includes('nara_session=');
      if (this.authenticated || hasCookie) {
        return { status: 200, json: { username: 'gipar', role: 'admin' } };
      }
      return { status: 401, json: { detail: 'Não autenticado' } };
    }
    if (pathname === '/api/logout' && method === 'POST') {
      this.authenticated = false;
      return { status: 200, json: { success: true } };
    }
    if (pathname === '/api/robots' && method === 'GET') {
      return { status: 200, json: { robots: [GATEWAY_ROBOT], ai_enabled: true } };
    }
    if (pathname === '/api/state' && method === 'GET') {
      return { status: 200, json: this.buildStateSnapshot() };
    }
    if (pathname === '/api/control/resume' && method === 'POST') {
      this.calls.resume.push({ at: Date.now(), body });
      if (this.runtimeProfile.shadow_mode) {
        return {
          status: 409,
          json: { detail: '[MODO SOMBRA] Liberação de controle desativada em modo somente leitura.' },
        };
      }
      this.motionEpoch += 1;
      this.stopLatched = false;
      this.broadcastTelemetry();
      return { status: 200, json: { status: 'ready', motion_epoch: this.motionEpoch } };
    }
    if (pathname === '/api/explore/stop' && method === 'POST') {
      this.calls.stop.push({ at: Date.now() });
      this.motionEpoch += 1;
      this.stopLatched = true;
      this.missionProposal = null;
      this.broadcastTelemetry();
      return { status: 200, json: { status: 'stopped', motion_epoch: this.motionEpoch } };
    }
    if (pathname === '/api/chat' && method === 'POST') {
      this.calls.chat.push(body);
      if (typeof this.chatHandler === 'function') {
        const out = this.chatHandler(body, this);
        this.broadcastTelemetry();
        return out;
      }
      return {
        status: 200,
        json: {
          reply: 'Comando recebido em modo simulação.',
          language: 'pt-BR',
          language_mode: body?.language_mode || 'auto',
        },
      };
    }
    if (pathname === '/api/chat/events' && method === 'POST') {
      return { status: 200, json: { events: [] } };
    }
    if (pathname === '/api/agent/confirm-proposal' && method === 'POST') {
      this.calls.confirmProposal.push(body);
      if (this.runtimeProfile.shadow_mode) {
        return {
          status: 409,
          json: { detail: '[MODO SOMBRA] Confirmações de movimento estão desativadas.' },
        };
      }
      if (typeof this.confirmHandler === 'function') {
        const out = this.confirmHandler(body, this);
        this.broadcastTelemetry();
        return out;
      }
      const pid = body?.proposal_id || this.missionProposal?.proposal_id || null;
      this.missionProposal = null;
      this.broadcastTelemetry();
      return {
        status: 200,
        json: { status: 'executed', proposal_id: pid, safety_approved: true, reply: 'Movimento concluído.' },
      };
    }
    if (pathname === '/api/agent/cancel-proposal' && method === 'POST') {
      this.calls.cancelProposal.push(body);
      if (typeof this.cancelHandler === 'function') {
        const out = this.cancelHandler(body, this);
        this.broadcastTelemetry();
        return out;
      }
      const pid = body?.proposal_id || this.missionProposal?.proposal_id || null;
      this.missionProposal = null;
      this.broadcastTelemetry();
      return {
        status: 200,
        json: {
          status: 'canceled',
          proposal_id: pid,
          reply: 'Proposta cancelada. Nenhum movimento foi enviado.',
        },
      };
    }
    if (pathname === '/api/motion' && method === 'POST') {
      this.calls.motion.push(body);
      if (this.runtimeProfile.shadow_mode) {
        return {
          status: 409,
          json: { detail: '[MODO SOMBRA] Movimento manual bloqueado em modo somente leitura.' },
        };
      }
      return { status: 200, json: { status: 'ok' } };
    }
    if (pathname === '/api/navigation/goal' && method === 'POST') {
      this.calls.goal.push(body);
      if (this.runtimeProfile.shadow_mode) {
        return {
          status: 409,
          json: { detail: '[MODO SOMBRA] Metas Nav2 bloqueadas em modo somente leitura.' },
        };
      }
      return { status: 200, json: { status: 'accepted' } };
    }
    if (pathname === '/api/perception/detections' && method === 'GET') {
      return {
        status: 200,
        json: {
          ready: true,
          overlay_valid: true,
          stamp_s: Date.now() / 1000,
          doors: [],
          door_candidates: [],
          objects: [],
          door_inspection: null,
          handle_telemetry: null,
        },
      };
    }
    if (pathname === '/api/navigation' && method === 'GET') {
      return {
        status: 200,
        json: {
          active: false,
          stop_latched: this.stopLatched,
          detail: 'Mapa pronto',
          grid: { width: 160, height: 120, resolution: 0.05, origin: [-4.0, -3.0], version: 1 },
        },
      };
    }
    if (pathname === '/api/cognitive/explain' && method === 'GET') {
      const bridge = this.buildSafetyBridge();
      return {
        status: 200,
        json: {
          summary_pt: this.runtimeProfile.shadow_mode
            ? 'Modo sombra ativo (somente leitura).'
            : 'Monitoramento de segurança ativo.',
          summary_en: this.runtimeProfile.shadow_mode
            ? 'Shadow mode active (read-only).'
            : 'Safety monitoring active.',
          safety_bridge_status: bridge.status,
          safety_bridge: bridge,
          active_vetoes: [],
          active_node: 'IDLE',
          authority_boundary: {
            independent_safety_invariant: true,
            llm_can_command_velocity: false,
            llm_can_bypass_estop: false,
            statement_pt: 'Segurança opera fora do LLM/VLM.',
            statement_en: 'Safety operates outside the LLM/VLM.',
          },
        },
      };
    }
    if (pathname === '/api/door-access' && method === 'GET') {
      return { status: 200, json: { devices: [], doors: [], operations: [], can_configure: true } };
    }
    if (pathname === '/api/assistance/door-help' && method === 'GET') {
      return { status: 200, json: { request: null } };
    }
    if (pathname === '/api/research/robot-model' && method === 'GET') {
      return { status: 200, json: { links: [], joints: [] } };
    }
    if (pathname === '/api/ros/topics' && method === 'GET') {
      return { status: 200, json: { topics: [] } };
    }
    return null;
  }
}

function readRequestBody(req) {
  return new Promise((resolve) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      if (!raw) return resolve({});
      try {
        resolve(JSON.parse(raw));
      } catch {
        resolve({ raw });
      }
    });
  });
}

function startLocalServer(mockState) {
  assert(
    fs.existsSync(path.join(DIST_DIR, 'index.html')),
    `Built frontend bundle missing at ${DIST_DIR}/index.html`,
  );

  const server = http.createServer(async (req, res) => {
    const urlObj = new URL(req.url || '/', 'http://127.0.0.1');
    const pathname = urlObj.pathname;

    if (pathname === '/favicon.ico') {
      res.writeHead(204);
      res.end();
      return;
    }

    if (/^\/api\/robots\/[^/]+\/camera\/(main|secondary)$/.test(pathname)) {
      res.writeHead(200, { 'Content-Type': 'image/png', 'Cache-Control': 'no-store' });
      res.end(CAMERA_PNG);
      return;
    }
    if (pathname === '/api/navigation/map.png') {
      res.writeHead(200, { 'Content-Type': 'image/png', 'Cache-Control': 'no-store' });
      res.end(MAP_PNG);
      return;
    }

    if (pathname.startsWith('/api/')) {
      const body = req.method === 'POST' || req.method === 'PUT' ? await readRequestBody(req) : undefined;
      const handled = mockState.handleApi(req.method || 'GET', pathname, body, req.headers);
      if (handled) {
        res.writeHead(handled.status, {
          'Content-Type': 'application/json; charset=utf-8',
          'Cache-Control': 'no-store',
          ...(handled.headers || {}),
        });
        res.end(JSON.stringify(handled.json));
        return;
      }
      res.writeHead(404, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify({ detail: `Unhandled mock API route: ${req.method} ${pathname}` }));
      return;
    }

    // Serve real production frontend/dist bundle with SPA fallback.
    const cleanRel = decodeURIComponent(pathname).replace(/^\/+/, '');
    let candidate = path.resolve(DIST_DIR, cleanRel || 'index.html');
    if (!candidate.startsWith(DIST_DIR) || !fs.existsSync(candidate) || fs.statSync(candidate).isDirectory()) {
      candidate = path.join(DIST_DIR, 'index.html');
    }
    const ext = path.extname(candidate).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
    fs.createReadStream(candidate).pipe(res);
  });

  server.on('upgrade', (req, socket) => {
    const urlObj = new URL(req.url || '/', 'http://127.0.0.1');
    if (urlObj.pathname !== '/ws') {
      socket.destroy();
      return;
    }
    const key = req.headers['sec-websocket-key'];
    if (!key) {
      socket.destroy();
      return;
    }
    const accept = crypto
      .createHash('sha1')
      .update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
      .digest('base64');
    socket.write(
      [
        'HTTP/1.1 101 Switching Protocols',
        'Upgrade: websocket',
        'Connection: Upgrade',
        `Sec-WebSocket-Accept: ${accept}`,
        '',
        '',
      ].join('\r\n'),
    );
    mockState.wsSockets.add(socket);
    wsSendJson(socket, mockState.buildTelemetryEvent());

    socket.on('data', (buf) => {
      if (!buf.length) return;
      const opcode = buf[0] & 0x0f;
      if (opcode === 0x8) {
        // Close frame
        socket.end(encodeWsFrame(0x8, Buffer.alloc(0)));
      } else if (opcode === 0x9) {
        // Ping -> Pong
        socket.write(encodeWsFrame(0x0a, Buffer.alloc(0)));
      }
    });
    const cleanup = () => mockState.wsSockets.delete(socket);
    socket.on('close', cleanup);
    socket.on('error', cleanup);
  });

  return new Promise((resolve, reject) => {
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({
        server,
        baseUrl: `http://127.0.0.1:${addr.port}`,
        close: () =>
          new Promise((done) => {
            for (const sock of mockState.wsSockets) {
              try {
                sock.destroy();
              } catch {}
            }
            mockState.wsSockets.clear();
            if (typeof server.closeAllConnections === 'function') {
              server.closeAllConnections();
            }
            server.close(() => done());
          }),
      });
    });
  });
}

async function attachExternalRoutes(context, mockState) {
  await context.route('**/api/**', async (route) => {
    const req = route.request();
    const urlObj = new URL(req.url());
    const pathname = urlObj.pathname;
    if (/^\/api\/robots\/[^/]+\/camera\/(main|secondary)$/.test(pathname)) {
      return route.fulfill({ status: 200, contentType: 'image/png', body: CAMERA_PNG });
    }
    if (pathname === '/api/navigation/map.png') {
      return route.fulfill({ status: 200, contentType: 'image/png', body: MAP_PNG });
    }
    let body;
    if (req.method() === 'POST' || req.method() === 'PUT') {
      try {
        body = req.postDataJSON();
      } catch {
        body = { raw: req.postData() || '' };
      }
    }
    const handled = mockState.handleApi(req.method(), pathname, body, req.headers());
    if (handled) {
      return route.fulfill({
        status: handled.status,
        headers: handled.headers,
        contentType: 'application/json; charset=utf-8',
        body: JSON.stringify(handled.json),
      });
    }
    return route.continue();
  });
}

async function createLoggedInPage(browser, baseUrl, mockState, isExternal, languageMode = 'auto') {
  const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
  const pageErrors = [];
  const consoleErrors = [];

  try {
    if (isExternal) {
      await attachExternalRoutes(context, mockState);
    }

    // Authenticate via /api/login-form and read /api/robots to locate the gateway robot.
    const authRes = await context.request.post(`${baseUrl}/api/login-form`, {
      form: { username: 'gipar', password: process.env.NARA_HMI_PASSWORD || 'usergipar' },
    });
    assert.equal(authRes.status(), 200, 'Login request must succeed');
    const authJson = await authRes.json();
    assert.equal(authJson.sucesso, true, 'Login payload must confirm sucesso=true');

    const robotsRes = await context.request.get(`${baseUrl}/api/robots`);
    assert.equal(robotsRes.status(), 200, '/api/robots must succeed');
    const robotsJson = await robotsRes.json();
    const gatewayRobot = robotsJson.robots.find((r) => r.transport === 'gateway');
    assert(gatewayRobot, 'Registry must include a gateway robot profile');

    const page = await context.newPage();
    page.on('pageerror', (err) => pageErrors.push(err.message || String(err)));
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });

    await page.addInitScript(
      ({ robotId, lang }) => {
        localStorage.setItem('nara:last-robot', robotId);
        localStorage.setItem('nara_language_mode', lang);
      },
      { robotId: gatewayRobot.id, lang: languageMode },
    );

    await page.goto(`${baseUrl}/operacao`, { waitUntil: 'domcontentloaded' });
    await page.getByText('ROS conectado', { exact: true }).or(page.getByText('ROS connected', { exact: true })).waitFor({
      timeout: 10000,
    });

    return { context, page, pageErrors, consoleErrors, gatewayRobot };
  } catch (err) {
    await context.close().catch(() => {});
    throw err;
  }
}

function mergeEvalOutput(outPath, sectionKey, sectionData) {
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  let merged = {};
  if (fs.existsSync(outPath)) {
    try {
      const existing = JSON.parse(fs.readFileSync(outPath, 'utf8'));
      if (existing && typeof existing === 'object' && !Array.isArray(existing)) {
        merged = existing;
      }
    } catch {
      merged = {};
    }
  }
  merged[sectionKey] = sectionData;
  merged.updated_at = new Date().toISOString();
  const checks = ['gazebo_6room_live', 'playwright_real_chair_e2e']
    .filter((k) => merged[k] && typeof merged[k] === 'object')
    .map((k) => Boolean(merged[k].passed));
  merged.passed = checks.length > 0 && checks.every(Boolean);
  fs.writeFileSync(outPath, JSON.stringify(merged, null, 2) + '\n', 'utf8');
}

async function runScenarioA(browser, baseUrl, mockState, isExternal) {
  mockState.reset('sim');
  mockState.chatHandler = (body) => ({
    status: 200,
    json: {
      reply: 'Entendido em modo simulação: verificando o corredor à frente.',
      language: 'pt-BR',
      language_mode: body?.language_mode || 'auto',
    },
  });

  const { context, page, pageErrors, consoleErrors, gatewayRobot } = await createLoggedInPage(
    browser,
    baseUrl,
    mockState,
    isExternal,
    'pt-BR',
  );

  try {
    // 1. Release control on safety_bridge and verify /api/control/resume called.
    const releaseBtn = page.getByRole('button', { name: 'Liberar controle', exact: true });
    await releaseBtn.waitFor({ timeout: 10000 });
    await releaseBtn.click();
    await page.getByRole('button', { name: 'Bloquear controle', exact: true }).waitFor({ timeout: 10000 });
    assert.equal(mockState.calls.resume.length, 1, 'Scenario A must call /api/control/resume once');

    // 2. Verify Battery widget displays "Sem dados" and NEVER "0%".
    const batteryRegion = page.getByRole('region', { name: 'Bateria do robô', exact: true });
    await batteryRegion.waitFor({ timeout: 10000 });
    const batterySummaryValue = await batteryRegion.locator('.Battery-value').innerText();
    assert.equal(batterySummaryValue.trim(), 'Sem dados', 'Sim battery with null telemetry must show "Sem dados"');
    assert(!batterySummaryValue.includes('0%'), 'Battery must never show fictitious "0%"');

    await batteryRegion.locator('.Battery-summary').click();
    const batteryDetails = await batteryRegion.locator('.Battery-details').innerText();
    assert(!batteryDetails.includes('0%'), 'Expanded battery details must never show fictitious "0%"');
    await batteryRegion.locator('.Battery-summary').click();

    // 3. Open Assistant, verify NO shadow badge, send command, verify immediate reply in role="log" with NO proposal card.
    await page.getByRole('button', { name: 'Assistente', exact: true }).click();
    assert.equal(await page.locator('.chat-shadow-badge').count(), 0, 'Sim mode must not show shadow badge');

    const input = page.getByRole('textbox', { name: 'Comando para NARA', exact: true });
    await input.fill('descreva o corredor');
    await input.press('Enter');

    const chatLog = page.getByRole('log', { name: 'Histórico da conversa com NARA', exact: true });
    await page.waitForFunction(
      () => (document.querySelector('[role="log"]')?.textContent || '').includes('Entendido em modo simulação'),
      null,
      { timeout: 10000 },
    );
    const logText = await chatLog.innerText();
    assert(logText.includes('Você: descreva o corredor'), 'Chat log must include user prompt');
    assert(logText.includes('Entendido em modo simulação'), 'Chat log must include immediate assistant reply');
    assert.equal(await page.locator('.chat-proposal-card').count(), 0, 'Sim mode must not show proposal card');

    assert.deepEqual(pageErrors, [], `Scenario A pageErrors: ${pageErrors.join('; ')}`);
    assert.deepEqual(consoleErrors, [], `Scenario A consoleErrors: ${consoleErrors.join('; ')}`);

    return {
      passed: true,
      robot_id: gatewayRobot.id,
      resume_calls: mockState.calls.resume.length,
      battery_summary: batterySummaryValue.trim(),
      shadow_badge_count: 0,
      proposal_card_count: 0,
      chat_calls: mockState.calls.chat.length,
      page_errors: pageErrors,
      console_errors: consoleErrors,
    };
  } finally {
    await context.close();
  }
}

async function runScenarioB(browser, baseUrl, mockState, isExternal, screenshotDir) {
  mockState.reset('real_confirm');

  let proposalStage = 0;
  mockState.chatHandler = (body, st) => {
    proposalStage += 1;
    if (proposalStage === 1) {
      st.missionProposal = {
        kind: 'motion_confirmation',
        proposal_id: 'abc123def456',
        action_type: 'move_relative',
        summary: 'Avançar 1,0 m',
        remaining_s: 20,
        language: 'pt-BR',
      };
      return {
        status: 200,
        json: {
          reply: 'Proposta pronta: Avançar 1,0 m. Confirme para executar.',
          language: 'pt-BR',
          language_mode: body?.language_mode || 'auto',
        },
      };
    }
    if (proposalStage === 2) {
      st.missionProposal = {
        kind: 'motion_confirmation',
        proposal_id: 'def4567890ab',
        action_type: 'move_relative',
        summary: 'Recuar 0,5 m',
        remaining_s: 20,
        language: 'pt-BR',
      };
      return {
        status: 200,
        json: {
          reply: 'Proposta pronta: Recuar 0,5 m. Confirme para executar.',
          language: 'pt-BR',
          language_mode: body?.language_mode || 'auto',
        },
      };
    }
    st.missionProposal = {
      kind: 'motion_confirmation',
      proposal_id: '7890abcdef12',
      action_type: 'turn_relative',
      summary: 'Girar 90° à esquerda',
      remaining_s: 20,
      language: 'pt-BR',
    };
    return {
      status: 200,
      json: {
        reply: 'Proposta pronta: Girar 90° à esquerda. Confirme para executar.',
        language: 'pt-BR',
        language_mode: body?.language_mode || 'auto',
      },
    };
  };

  mockState.confirmHandler = (body, st) => {
    const pid = body?.proposal_id;
    st.missionProposal = null;
    if (pid === 'abc123def456') {
      return {
        status: 200,
        json: {
          status: 'executed',
          proposal_id: pid,
          safety_approved: true,
          reply: 'Movimento concluído.',
          language: 'pt-BR',
        },
      };
    }
    if (pid === 'def4567890ab') {
      return {
        status: 200,
        json: {
          status: 'executed',
          proposal_id: pid,
          safety_approved: false,
          reply: 'Ré bloqueada em LiDAR único.',
          language: 'pt-BR',
        },
      };
    }
    return { status: 409, json: { detail: 'Proposta desconhecida' } };
  };

  const { context, page, pageErrors, consoleErrors } = await createLoggedInPage(
    browser,
    baseUrl,
    mockState,
    isExternal,
    'pt-BR',
  );

  try {
    // 1. Control release on base_nav2 (safety_bridge.enabled === false, status === 'external_base_nav2').
    const releaseBtn = page.getByRole('button', { name: 'Liberar controle', exact: true });
    await releaseBtn.waitFor({ timeout: 10000 });
    await releaseBtn.click();
    await page.getByRole('button', { name: 'Bloquear controle', exact: true }).waitFor({ timeout: 10000 });
    // Wait > 700 ms to ensure subsequent /api/state poll keeps control released on base_nav2.
    await page.waitForTimeout(750);
    assert.equal(
      await page.getByRole('button', { name: 'Bloquear controle', exact: true }).count(),
      1,
      'base_nav2 control release must remain active across /api/state polls despite safety_bridge.enabled=false',
    );

    // 2. Real battery telemetry: 25.2 V / 84% -> and then voltage-only (25.2 V, percentage: null, status: "Sem dados") without fake "0%".
    const batteryRegion = page.getByRole('region', { name: 'Bateria do robô', exact: true });
    await page.waitForFunction(
      () => (document.querySelector('.Battery-value')?.textContent || '').trim() === '84%',
      null,
      { timeout: 10000 },
    );
    await batteryRegion.locator('.Battery-summary').click();
    const fullDetailsText = await batteryRegion.locator('.Battery-details').innerText();
    assert(fullDetailsText.includes('25.20 V'), `Expected 25.20 V in battery details, got: ${fullDetailsText}`);
    assert(fullDetailsText.includes('84%'), `Expected 84% in battery details, got: ${fullDetailsText}`);
    assert(fullDetailsText.includes('Carregada'), `Expected Carregada in battery details, got: ${fullDetailsText}`);

    // Switch to voltage-only with percentage=null, status="Sem dados" -> verify voltage shown and NO fake "0%".
    mockState.battery = { voltage: 25.2, percentage: null, status: 'Sem dados', source: 'ros_battery_state' };
    mockState.broadcastTelemetry();
    await page.waitForFunction(
      () => (document.querySelector('.Battery-value')?.textContent || '').trim() === 'Sem dados',
      null,
      { timeout: 10000 },
    );
    const voltageOnlySummary = (await batteryRegion.locator('.Battery-value').innerText()).trim();
    const voltageOnlyDetails = await batteryRegion.locator('.Battery-details').innerText();
    assert.equal(voltageOnlySummary, 'Sem dados', 'Voltage-only battery summary must show "Sem dados"');
    assert(voltageOnlyDetails.includes('25.20 V'), `Expected 25.20 V in voltage-only details, got: ${voltageOnlyDetails}`);
    assert(
      voltageOnlyDetails.includes('Não informada'),
      `Expected "Não informada" for null percentage, got: ${voltageOnlyDetails}`,
    );
    assert(!voltageOnlySummary.includes('0%') && !voltageOnlyDetails.includes('0%'), 'Must never display fake 0%');

    // Restore 25.2 V / 84% for clean Scenario B operation and screenshot.
    mockState.battery = { voltage: 25.2, percentage: 84.0, status: 'Carregada', source: 'ros_battery_state' };
    mockState.broadcastTelemetry();
    await page.waitForFunction(
      () => (document.querySelector('.Battery-value')?.textContent || '').trim() === '84%',
      null,
      { timeout: 10000 },
    );

    // 3. Open Assistant and verify Push-to-Talk hint is visible.
    await page.getByRole('button', { name: 'Assistente', exact: true }).click();
    const pttHint = page.locator('#chat-ptt-hint');
    await pttHint.waitFor({ state: 'visible', timeout: 10000 });
    const pttText = (await pttHint.innerText()).trim();
    assert(pttText.includes('Push-to-Talk'), `Expected Push-to-Talk hint, got: ${pttText}`);
    assert.equal(await page.locator('.chat-shadow-badge').count(), 0, 'Confirm mode must not show shadow badge');

    const input = page.getByRole('textbox', { name: 'Comando para NARA', exact: true });
    const chatLog = page.getByRole('log', { name: 'Histórico da conversa com NARA', exact: true });

    // 4. Proposal 1: "avance 1 metro" -> verify proposal card, >=44px touch targets, screenshot, confirm -> green status + chat reply.
    await input.fill('avance 1 metro');
    await input.press('Enter');

    const proposalCard = page.getByRole('region', {
      name: 'Proposta de movimento da NARA aguardando sua confirmação',
      exact: true,
    });
    await proposalCard.waitFor({ state: 'visible', timeout: 10000 });
    assert((await proposalCard.innerText()).includes('Avançar 1,0 m'), 'Proposal card must show summary "Avançar 1,0 m"');

    const confirmBtn = proposalCard.getByRole('button', { name: 'Confirmar movimento', exact: true });
    const cancelBtn = proposalCard.getByRole('button', { name: 'Cancelar', exact: true });
    const confirmBox = await confirmBtn.boundingBox();
    const cancelBox = await cancelBtn.boundingBox();
    assert(confirmBox && confirmBox.height >= 44, `Confirm button height must be >= 44px, got ${confirmBox?.height}`);
    assert(cancelBox && cancelBox.height >= 44, `Cancel button height must be >= 44px, got ${cancelBox?.height}`);

    fs.mkdirSync(screenshotDir, { recursive: true });
    const screenshotB = path.join(screenshotDir, 'e2e-scenario-b-confirm-motion.png');
    await page.screenshot({ path: screenshotB, fullPage: true });

    await confirmBtn.click();
    const greenNotice = page.locator('.chat-proposal-notice[role="status"]');
    await greenNotice.waitFor({ state: 'visible', timeout: 10000 });
    assert.equal((await greenNotice.innerText()).trim(), 'Movimento concluído.');
    assert.equal(await page.locator('.chat-proposal-notice.error[role="alert"]').count(), 0);
    assert((await chatLog.innerText()).includes('Movimento concluído.'), 'Confirmed reply must appear in chat log');
    assert.equal(await proposalCard.count(), 0, 'Proposal card must clear after confirmation');
    assert.deepEqual(mockState.calls.confirmProposal[0], { proposal_id: 'abc123def456' });

    // 5. Proposal 2: confirm returns safety_approved=false -> red role="alert" (NOT green status!) + reply appended to chat log.
    await input.fill('recue 50 centímetros');
    await input.press('Enter');
    await proposalCard.waitFor({ state: 'visible', timeout: 10000 });
    assert((await proposalCard.innerText()).includes('Recuar 0,5 m'));
    await proposalCard.getByRole('button', { name: 'Confirmar movimento', exact: true }).click();

    const redAlert = page.locator('.chat-proposal-notice.error[role="alert"]');
    await redAlert.waitFor({ state: 'visible', timeout: 10000 });
    assert.equal((await redAlert.innerText()).trim(), 'Ré bloqueada em LiDAR único.');
    assert.equal(
      await page.locator('.chat-proposal-notice[role="status"]').count(),
      0,
      'Safety refusal must NOT render a green role="status" banner',
    );
    assert(
      (await chatLog.innerText()).includes('Ré bloqueada em LiDAR único.'),
      'Safety refusal reply must be appended to chat history',
    );
    assert.deepEqual(mockState.calls.confirmProposal[1], { proposal_id: 'def4567890ab' });

    // 6. Proposal 3: click Cancelar -> POST /api/agent/cancel-proposal called and proposal card clears.
    await input.fill('vire à esquerda');
    await input.press('Enter');
    await proposalCard.waitFor({ state: 'visible', timeout: 10000 });
    assert((await proposalCard.innerText()).includes('Girar 90° à esquerda'));
    await proposalCard.getByRole('button', { name: 'Cancelar', exact: true }).click();

    await page.waitForFunction(() => document.querySelectorAll('.chat-proposal-card').length === 0, null, {
      timeout: 10000,
    });
    assert.equal(mockState.calls.cancelProposal.length, 1, 'Cancel button must call /api/agent/cancel-proposal');
    assert.deepEqual(mockState.calls.cancelProposal[0], { proposal_id: '7890abcdef12' });

    assert.deepEqual(pageErrors, [], `Scenario B pageErrors: ${pageErrors.join('; ')}`);
    assert.deepEqual(consoleErrors, [], `Scenario B consoleErrors: ${consoleErrors.join('; ')}`);

    return {
      passed: true,
      base_nav2_release_ok: true,
      battery_full_verified: '25.20 V / 84% / Carregada',
      battery_voltage_only_verified: '25.20 V / Sem dados / Não informada (0% absent)',
      push_to_talk_hint: pttText,
      confirm_button_height_px: Math.round(confirmBox.height * 10) / 10,
      cancel_button_height_px: Math.round(cancelBox.height * 10) / 10,
      confirm_approved_ok: true,
      confirm_veto_red_alert_ok: true,
      cancel_proposal_ok: true,
      confirm_calls: mockState.calls.confirmProposal.length,
      cancel_calls: mockState.calls.cancelProposal.length,
      screenshot: path.basename(screenshotB),
      page_errors: pageErrors,
      console_errors: consoleErrors,
    };
  } finally {
    await context.close();
  }
}

async function runScenarioC(browser, baseUrl, mockState, isExternal, screenshotDir) {
  mockState.reset('real_shadow');
  mockState.chatHandler = (body) => ({
    status: 200,
    json: {
      reply: '[MODO SOMBRA] Intenção registrada em auditoria: avançar 1,0 m. Nenhum comando motor foi enviado.',
      language: 'pt-BR',
      language_mode: body?.language_mode || 'auto',
    },
  });

  const { context, page, pageErrors, consoleErrors } = await createLoggedInPage(
    browser,
    baseUrl,
    mockState,
    isExternal,
    'pt-BR',
  );

  try {
    await page.getByRole('button', { name: 'Assistente', exact: true }).click();

    // 0. Top-bar safety pill must display "Modo sombra" (NOT "E-Stop") even with stop_latched=true.
    const safetyPill = page.locator('.hud-nav-trigger');
    await safetyPill.waitFor({ state: 'visible', timeout: 10000 });
    await page.waitForFunction(
      () => (document.querySelector('.hud-nav-trigger')?.textContent || '').includes('Modo sombra'),
      null,
      { timeout: 10000 },
    );
    const safetyPillText = (await safetyPill.innerText()).trim();
    const safetyPillClass = (await safetyPill.getAttribute('class')) || '';
    const safetyPillTitle = (await safetyPill.getAttribute('title')) || '';
    assert(safetyPillText.includes('Modo sombra'), `Expected "Modo sombra" in top-bar pill, got: ${safetyPillText}`);
    assert(!safetyPillText.includes('E-Stop'), `Shadow mode top-bar pill must NOT display "E-Stop", got: ${safetyPillText}`);
    assert(safetyPillClass.includes('hud-nav-warn'), `Expected hud-nav-warn class, got: ${safetyPillClass}`);
    assert(!safetyPillClass.includes('hud-nav-danger'), `Shadow mode pill must not use danger dot, got: ${safetyPillClass}`);
    assert(
      safetyPillTitle.includes('Modo sombra (somente leitura)'),
      `Expected full shadow label in pill title, got: ${safetyPillTitle}`,
    );

    // 0b. Active pressed "Assistente" button must preserve WCAG AA (>= 4.5:1) contrast even while hovered.
    const assistantBtn = page.getByRole('button', { name: 'Assistente', exact: true });
    await assistantBtn.hover();
    const assistantContrast = await assistantBtn.evaluate((el) => {
      const style = getComputedStyle(el);
      const parseRgb = (css) => {
        const m = css.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
        return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
      };
      const relLum = ([r, g, b]) => {
        const lin = [r, g, b].map((c) => {
          const s = c / 255;
          return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
        });
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
      };
      const fg = parseRgb(style.color);
      const bg = parseRgb(style.backgroundColor);
      if (!fg || !bg) return { ratio: 0, color: style.color, backgroundColor: style.backgroundColor };
      const l1 = relLum(fg);
      const l2 = relLum(bg);
      const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
      return { ratio: Math.round(ratio * 100) / 100, color: style.color, backgroundColor: style.backgroundColor };
    });
    assert(
      assistantContrast.ratio >= 4.5,
      `Active Assistente button hover contrast must be >= 4.5:1 (WCAG AA), got ${assistantContrast.ratio}:1 (${assistantContrast.color} on ${assistantContrast.backgroundColor})`,
    );

    // 1. High-contrast MODO SOMBRA badge (role="status") is visible, and chat-stop-banner is suppressed.
    const shadowBadge = page.locator('.chat-shadow-badge[role="status"]');
    await shadowBadge.waitFor({ state: 'visible', timeout: 10000 });
    const badgeText = (await shadowBadge.innerText()).trim();
    assert(badgeText.includes('MODO SOMBRA'), `Expected MODO SOMBRA in badge, got: ${badgeText}`);
    assert.equal(
      await page.locator('.chat .chat-stop-banner').count(),
      0,
      'Shadow mode must NOT render chat-stop-banner inside Chat',
    );
    assert.equal(
      await page.locator('.chat').getByRole('button', { name: 'Liberar controle', exact: true }).count(),
      0,
      'Shadow mode must NOT render "Liberar controle" button inside Chat',
    );

    // 2. Proposal card MUST NOT render even though /api/state contains a mission_proposal.
    assert.equal(
      await page.locator('.chat-proposal-card').count(),
      0,
      'Shadow mode must suppress proposal card even if state includes mission_proposal',
    );

    // 3. Send a chat command -> verify [MODO SOMBRA] read-only reply and zero UI actuation calls.
    const input = page.getByRole('textbox', { name: 'Comando para NARA', exact: true });
    await input.fill('avance 1 metro');
    await input.press('Enter');

    await page.waitForFunction(
      () => (document.querySelector('[role="log"]')?.textContent || '').includes('[MODO SOMBRA]'),
      null,
      { timeout: 10000 },
    );

    assert.equal(mockState.calls.motion.length, 0, 'No /api/motion calls may occur from UI in shadow mode');
    assert.equal(mockState.calls.goal.length, 0, 'No /api/navigation/goal calls may occur in shadow mode');
    assert.equal(mockState.calls.confirmProposal.length, 0, 'No confirm-proposal calls may occur in shadow mode');

    fs.mkdirSync(screenshotDir, { recursive: true });
    const screenshotC = path.join(screenshotDir, 'e2e-scenario-c-shadow-mode.png');
    await page.screenshot({ path: screenshotC, fullPage: true });

    // 4. Attempting POST /api/motion directly must fail closed with HTTP 409.
    let motionStatus;
    if (isExternal) {
      // External mode uses Playwright context.route so no live backend ever receives /api/motion.
      const beforeErrors = consoleErrors.length;
      motionStatus = await page.evaluate(async (epoch) => {
        const res = await fetch('/api/motion', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ linear: 0.1, angular: 0.0, motion_epoch: epoch }),
        });
        return res.status;
      }, mockState.motionEpoch);
      // Drop only the expected Chromium network log for this intentional 409 probe.
      while (consoleErrors.length > beforeErrors && /\b409\b/.test(consoleErrors[consoleErrors.length - 1])) {
        consoleErrors.pop();
      }
    } else {
      const res = await context.request.post(`${baseUrl}/api/motion`, {
        data: { linear: 0.1, angular: 0.0, motion_epoch: mockState.motionEpoch },
      });
      motionStatus = res.status();
    }
    assert.equal(motionStatus, 409, `POST /api/motion in shadow mode must return HTTP 409, got ${motionStatus}`);

    assert.deepEqual(pageErrors, [], `Scenario C pageErrors: ${pageErrors.join('; ')}`);
    assert.deepEqual(consoleErrors, [], `Scenario C consoleErrors: ${consoleErrors.join('; ')}`);

    return {
      passed: true,
      safety_pill_text: safetyPillText,
      assistant_pressed_hover_contrast: assistantContrast.ratio,
      chat_stop_banner_count: 0,
      shadow_badge_text: badgeText.split('\n')[0],
      proposal_suppressed_despite_state: true,
      shadow_chat_reply_verified: true,
      ui_actuation_calls: 0,
      motion_post_http_status: motionStatus,
      screenshot: path.basename(screenshotC),
      page_errors: pageErrors,
      console_errors: consoleErrors,
    };
  } finally {
    await context.close();
  }
}

async function runScenarioD(browser, baseUrl, mockState, isExternal) {
  mockState.reset('real_confirm');
  mockState.missionProposal = {
    kind: 'motion_confirmation',
    proposal_id: 'cafe01234567',
    action_type: 'move_relative',
    summary: 'Move forward 1.0 m',
    remaining_s: 20,
    language: 'en-US',
  };

  const { context, page, pageErrors, consoleErrors } = await createLoggedInPage(
    browser,
    baseUrl,
    mockState,
    isExternal,
    'pt-BR',
  );

  try {
    await page.getByRole('button', { name: 'Assistente', exact: true }).click();

    // Switch language to English via the Chat header EN toggle.
    await page.getByRole('button', { name: 'EN', exact: true }).click();
    await page.waitForFunction(() => document.documentElement.lang === 'en', null, { timeout: 10000 });

    // 1. Verify English proposal card ("Confirm movement" / "Cancel") and Push-to-Talk label.
    const proposalCard = page.getByRole('region', {
      name: 'NARA movement proposal awaiting your confirmation',
      exact: true,
    });
    await proposalCard.waitFor({ state: 'visible', timeout: 10000 });
    const confirmEn = proposalCard.getByRole('button', { name: 'Confirm movement', exact: true });
    const cancelEn = proposalCard.getByRole('button', { name: 'Cancel', exact: true });
    await confirmEn.waitFor({ state: 'visible', timeout: 10000 });
    await cancelEn.waitFor({ state: 'visible', timeout: 10000 });
    const confirmBox = await confirmEn.boundingBox();
    const cancelBox = await cancelEn.boundingBox();
    assert(confirmBox && confirmBox.height >= 44, `EN Confirm button height < 44px: ${confirmBox?.height}`);
    assert(cancelBox && cancelBox.height >= 44, `EN Cancel button height < 44px: ${cancelBox?.height}`);

    const pttEn = (await page.locator('#chat-ptt-hint').innerText()).trim();
    assert.equal(pttEn, 'Push-to-Talk active (physical chair)');

    // 2. Verify English Battery labels (full reading + voltage-only).
    const batteryRegion = page.getByRole('region', { name: 'Robot battery', exact: true });
    await batteryRegion.waitFor({ state: 'visible', timeout: 10000 });
    assert.equal((await batteryRegion.locator('.Battery-label').innerText()).trim(), 'Battery');
    await batteryRegion.locator('.Battery-summary').click();
    const batFullEn = await batteryRegion.locator('.Battery-details').innerText();
    assert(batFullEn.includes('Charged'), `Expected Charged in EN battery, got: ${batFullEn}`);
    assert(batFullEn.includes('Voltage') && batFullEn.includes('25.20 V'), `Expected Voltage 25.20 V, got: ${batFullEn}`);
    assert(batFullEn.includes('Charge') && batFullEn.includes('84%'), `Expected Charge 84%, got: ${batFullEn}`);

    mockState.battery = { voltage: 25.2, percentage: null, status: 'Sem dados', source: 'ros_battery_state' };
    mockState.broadcastTelemetry();
    await page.waitForFunction(
      () => (document.querySelector('.Battery-value')?.textContent || '').trim() === 'No data',
      null,
      { timeout: 10000 },
    );
    const batNoPctEn = await batteryRegion.locator('.Battery-details').innerText();
    assert(batNoPctEn.includes('Not reported'), `Expected "Not reported" in EN battery, got: ${batNoPctEn}`);
    assert(!batNoPctEn.includes('0%'), 'EN battery must never show fictitious 0%');

    // 2b. Before shadow_mode=true (with stop_latched=true), non-shadow E-Stop pill and chat-stop-banner remain active.
    assert.equal(
      await page.locator('.chat .chat-stop-banner').count(),
      1,
      'Non-shadow stop_latched=true must still render chat-stop-banner',
    );
    const pillBeforeShadow = (await page.locator('.hud-nav-trigger').innerText()).trim();
    assert(pillBeforeShadow.includes('E-Stop'), `Non-shadow stop_latched=true must still display E-Stop, got: ${pillBeforeShadow}`);

    // 3. Switch runtime_profile to shadow_mode=true and verify SHADOW MODE badge, top-bar pill, and suppressed stop banner in English.
    mockState.runtimeProfile = { ...mockState.runtimeProfile, shadow_mode: true };
    mockState.broadcastTelemetry();
    const shadowBadgeEn = page.locator('.chat-shadow-badge[role="status"]');
    await shadowBadgeEn.waitFor({ state: 'visible', timeout: 10000 });
    const shadowTextEn = (await shadowBadgeEn.innerText()).trim();
    assert(shadowTextEn.includes('SHADOW MODE'), `Expected SHADOW MODE in EN badge, got: ${shadowTextEn}`);
    assert.equal(await proposalCard.count(), 0, 'EN shadow mode must hide proposal card');
    assert.equal(await page.locator('.chat .chat-stop-banner').count(), 0, 'EN shadow mode must suppress chat-stop-banner');
    await page.waitForFunction(
      () => (document.querySelector('.hud-nav-trigger')?.textContent || '').includes('Shadow mode'),
      null,
      { timeout: 10000 },
    );
    const pillAfterShadowEn = (await page.locator('.hud-nav-trigger').innerText()).trim();
    assert(!pillAfterShadowEn.includes('E-Stop'), `EN shadow mode top-bar pill must NOT display E-Stop, got: ${pillAfterShadowEn}`);

    // 4. Verify zero leaked raw i18n keys anywhere in rendered body text.
    const bodyText = await page.evaluate(() => document.body.innerText);
    const forbiddenRawKeys = [
      'shadowModeBadge',
      'shadowModeHint',
      'proposalConfirmBtn',
      'proposalCancelBtn',
      'proposalTitle',
      'batteryVoltage',
      'batteryCharge',
      'batteryNoData',
      'pushToTalkActive',
      'releaseControl',
    ];
    const leakedKeys = forbiddenRawKeys.filter((k) => bodyText.includes(k));
    assert.deepEqual(leakedKeys, [], `Leaked raw i18n keys in DOM: ${leakedKeys.join(', ')}`);

    assert.deepEqual(pageErrors, [], `Scenario D pageErrors: ${pageErrors.join('; ')}`);
    assert.deepEqual(consoleErrors, [], `Scenario D consoleErrors: ${consoleErrors.join('; ')}`);

    return {
      passed: true,
      document_lang: 'en',
      shadow_badge_en: shadowTextEn.split('\n')[0],
      proposal_buttons_en: ['Confirm movement', 'Cancel'],
      battery_labels_en: ['Battery', 'Voltage', 'Charge', 'Charged', 'No data', 'Not reported'],
      leaked_raw_keys: leakedKeys,
      page_errors: pageErrors,
      console_errors: consoleErrors,
    };
  } finally {
    await context.close();
  }
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const startedAt = Date.now();
  const mockState = new MockGatewayState();
  const isExternal = Boolean(opts.baseUrl);
  let localServer = null;
  let browser = null;
  let baseUrl = opts.baseUrl;

  try {
    if (!isExternal) {
      localServer = await startLocalServer(mockState);
      baseUrl = localServer.baseUrl;
    }

    browser = await chromium.launch({
      headless: true,
      args: ['--no-sandbox', '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
    });

    const scenarioA = await runScenarioA(browser, baseUrl, mockState, isExternal);
    const scenarioB = await runScenarioB(browser, baseUrl, mockState, isExternal, opts.screenshotDir);
    const scenarioC = await runScenarioC(browser, baseUrl, mockState, isExternal, opts.screenshotDir);
    const scenarioD = await runScenarioD(browser, baseUrl, mockState, isExternal);

    const allPassed = scenarioA.passed && scenarioB.passed && scenarioC.passed && scenarioD.passed;
    const totalPageErrors =
      scenarioA.page_errors.length +
      scenarioB.page_errors.length +
      scenarioC.page_errors.length +
      scenarioD.page_errors.length;
    const totalConsoleErrors =
      scenarioA.console_errors.length +
      scenarioB.console_errors.length +
      scenarioC.console_errors.length +
      scenarioD.console_errors.length;

    const summary = {
      passed: allPassed && totalPageErrors === 0 && totalConsoleErrors === 0,
      checked_at: new Date().toISOString(),
      elapsed_s: Math.round((Date.now() - startedAt) / 10) / 100,
      server_mode: isExternal ? 'external_base_url' : 'ephemeral_local_dist_server',
      dist_bundle: 'frontend/dist',
      total_page_errors: totalPageErrors,
      total_console_errors: totalConsoleErrors,
      scenarios: {
        A_sim_default: scenarioA,
        B_real_chair_confirm_motion: scenarioB,
        C_real_chair_shadow_mode: scenarioC,
        D_english_i18n_parity: scenarioD,
      },
    };

    mergeEvalOutput(opts.out, 'playwright_real_chair_e2e', summary);
    console.log(
      `REAL_CHAIR_HMI_E2E_OK scenarios=4/4 page_errors=${totalPageErrors} console_errors=${totalConsoleErrors} elapsed=${summary.elapsed_s}s`,
    );
  } finally {
    if (browser) {
      try {
        await browser.close();
      } catch (closeErr) {
        console.error('Warning: failed to close browser:', closeErr);
      }
    }
    if (localServer) {
      try {
        await localServer.close();
      } catch (closeErr) {
        console.error('Warning: failed to close local server:', closeErr);
      }
    }
  }
}

main().catch((err) => {
  console.error('REAL_CHAIR_HMI_E2E_FAILED:', err && err.stack ? err.stack : err);
  process.exit(1);
});
