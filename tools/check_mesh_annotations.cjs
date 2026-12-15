// Exercise the built operation view with a frozen API response and no robot.
const { chromium } = require('./playwright.cjs');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

async function main() {
  const [origin, fixture] = process.argv.slice(2);
  if (!origin || !fixture) throw new Error('Usage: node tools/check_mesh_annotations.cjs LOCAL_ORIGIN MESH_VIEW_JSON');
  const dir = path.dirname(fixture);
  const view = JSON.parse(fs.readFileSync(fixture));
  const profile = {
    id: 'fixture', name: 'NARA · Alfa', transport: 'gateway', namespace: 'noblenara/alfa',
    frame_map: 'map', bridge_url: '', video_url: '', model_url: '', model_up: 'z',
    topics: { cmd_vel: '', camera_main: '', camera_secondary: '', map: '', pose: '', goal: '', battery: '', pose_type: 'nav_msgs/msg/Odometry' }
  };
  const browser = await chromium.launch({ headless: true, args: ['--no-sandbox', '--enable-unsafe-swiftshader'] });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    page.setDefaultTimeout(10000);
    const errors = [];
    let empty = false, requests = 0, mixedRequests = 0;
    page.on('pageerror', error => errors.push(error.message));
    await page.routeWebSocket('**/*', socket => socket.close());
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.origin !== origin || route.request().method() !== 'GET') return route.abort();
      switch (url.pathname) {
        case '/api/session': return route.fulfill({ json: { role: 'user', username: 'fixture' } });
        case '/api/robots': return route.fulfill({ json: { ai_enabled: false, robots: [profile] } });
        case '/api/mapping/surface.json':
          assert.equal(url.searchParams.get('annotations'), 'true');
          requests++;
          return route.fulfill({ json: empty
            ? { ...view, map_id: 'new-session', vertices: [], colors: [], triangles: [], annotations: [] }
            : view });
        case '/api/mapping': mixedRequests++; return route.fulfill({ json: {} });
        case '/api/state': return route.fulfill({ json: { status: 'online', stop_latched: true, x: 0, y: 0, yaw: 0 } });
        case '/api/navigation': return route.fulfill({ json: { status: 'idle', active: false } });
      }
      return url.pathname.startsWith('/api/') || url.pathname.startsWith('/camera/')
        ? route.fulfill({ status: 404 }) : route.continue();
    });
    await page.addInitScript(() => localStorage.setItem('nara:last-robot', 'fixture'));
    await page.goto(origin + '/operacao');
    await page.getByRole('button', { name: 'Malha RGB-D', exact: true }).click();
    await page.getByText('5 marcos observados', { exact: false }).waitFor();
    const toggle = page.getByRole('checkbox', { name: 'Mostrar hipóteses (1)' });
    await toggle.waitFor();
    assert.equal(await toggle.isChecked(), false);
    const canvas = page.locator('.surface-canvas');
    await canvas.focus();
    await canvas.press('ArrowRight');
    await canvas.press('ArrowRight');
    assert.match(await page.locator('.surface-inspection').innerText(), /mesa.*várias vistas/i);
    await toggle.check();
    await canvas.focus();
    for (let i = 0; i < view.annotations.length; i++) {
      if (/hipótese visual/i.test(await page.locator('.surface-inspection').innerText())) break;
      await canvas.press('ArrowRight');
    }
    assert.match(await page.locator('.surface-inspection').innerText(), /cadeira.*hipótese visual/i);
    await page.screenshot({ path: dir + '/mesh-current-desktop.png' });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: dir + '/mesh-current-mobile.png' });
    const bounds = await page.getByRole('dialog').boundingBox();
    assert(bounds.x >= 0 && bounds.width <= 390 && bounds.height <= 844, JSON.stringify(bounds));
    empty = true;
    await page.getByText('Aguardando superfícies RGB-D observadas…', { exact: true }).waitFor();
    await toggle.waitFor({ state: 'hidden' });
    assert.match(await page.locator('.surface-inspection').innerText(), /Aponte/);
    await page.getByRole('button', { name: 'Fechar', exact: true }).click();
    await page.getByRole('dialog').waitFor({ state: 'hidden' });
    assert.deepEqual(errors, []);
    assert.equal(mixedRequests, 0);
    const result = {
      ok: true, faces: view.triangles.length, patches: view.patches, requests, mixedRequests,
      annotations: view.annotations.map(a => ({ label: a.label || a.name, kind: a.kind })),
      resetVersionReused: true, desktop: true, mobile: true,
      evidence: 'Archived Gazebo mesh and observations through the backend response. Browser transport intercepted.'
    };
    fs.writeFileSync(dir + '/mesh-browser.json', JSON.stringify(result, null, 2) + '\n');
    console.log(JSON.stringify(result));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
