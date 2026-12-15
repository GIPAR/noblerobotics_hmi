// Exercise the actual HMI component; no motion requests are permitted.
const {chromium}=require('../frontend/node_modules/playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 try {
  const context=await browser.newContext({viewport:{width:1400,height:900}});
  const base=process.env.NARA_TEST_URL||'http://localhost:8000';
  const login=await context.request.post(base+'/api/login-form',{form:{username:'gipar',password:process.env.NARA_HMI_PASSWORD||'usergipar'}});
  assert((await login.json()).sucesso);
  const registry=await (await context.request.get(base+'/api/robots')).json();
  const profile=registry.robots.find(r=>r.transport==='gateway');
  const page=await context.newPage();let annotated=0,ready=true;
  await page.route('**/api/perception/detections',route=>route.fulfill({json:{ready,age_s:.2,stamp_s:1,
   overlay_valid:true,image_size:[640,480],doors:[{width_m:1.2,bbox:[.2,.1,.4,.8],frame_outline:[[.19,.8],[.19,.1],[.41,.1],[.41,.8]]}],objects:[]}}));
  await page.route('**/api/perception/annotated.jpg*',route=>{annotated++;return route.fulfill({status:409,body:''});});
  await page.route('**/api/motion',route=>route.abort());
  await page.addInitScript(id=>localStorage.setItem('nara:last-robot',id),profile.id);
  await page.goto(base+'/operacao');
  await page.getByRole('button',{name:'Ocultar detecções'}).waitFor();
  await page.waitForTimeout(1200);
  assert.equal(annotated,0,'Detection mode must not replace live video with JPEG snapshots');
  const image=page.locator('img[alt="ZED · frontal"]');
  assert.match(await image.getAttribute('src'),/\/camera\/main/);
  const src=await image.getAttribute('src');
  assert.equal(await page.locator('.detection-overlay polyline').count(),1);
  assert.equal(await page.locator('.detection-overlay rect').count(),0,'No green opening rectangle');
  ready=false;await page.waitForTimeout(700);
  assert.equal(await page.locator('.detection-overlay polyline').count(),0,'Stale annotations must disappear');
  assert.equal(await image.getAttribute('src'),src,'Detector outage must not reconnect video');
  await page.getByRole('button',{name:'Ocultar detecções'}).click();
  assert.equal(await image.getAttribute('src'),src,'Toggle annotations without restarting video');
  console.log('LIVE_DETECTION_CAMERA_OK');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
