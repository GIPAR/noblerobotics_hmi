// Shipped HMI; recorded real arrival rendered through intercepted transport.
// No robot/device actuation and no model call is allowed in this browser probe.
const {chromium}=require('./playwright.cjs');
const assert=require('node:assert/strict'),fs=require('node:fs');
(async()=>{
 const folder='nara-sim/evidence/handle-navigation-20261114';
 const arrival=JSON.parse(fs.readFileSync(folder+'/attempt-11/arrival.json','utf8'));
 assert.equal(arrival.arrival.stage,'at_handle');assert.equal(arrival.arrival.invalidated,false);
 const text='Cheguei à posição de aproximação do puxador, confirmada pelo Nav2 e pela localização atual. A cadeira permanece parada. Ainda falta confirmar o alcance e a pegada pelos sensores; não autorizei deslocamento segurando a porta.';
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 try{
  const context=await browser.newContext({viewport:{width:1400,height:950}}),base='http://localhost:8000';
  const login=await context.request.post(base+'/api/login-form',{form:{username:'gipar',password:process.env.NARA_HMI_PASSWORD||'usergipar'}});
  assert((await login.json()).sucesso);
  const registry=await(await context.request.get(base+'/api/robots')).json(),id=registry.robots.find(r=>r.transport==='gateway').id;
  const page=await context.newPage(),errors=[],motions=[];let ready=false,conversation=null,eventPolls=0;
  page.on('pageerror',e=>errors.push(String(e)));
  for(const path of ['motion','control/resume','navigation/goal','explore/start','explore/stop','simulation/reset']){
   await page.route('**/api/'+path,r=>{motions.push(path);return r.abort()});
  }
  await page.route('**/api/door-access/**',r=>r.abort());
  await page.route('**/api/chat',r=>{
   const req=r.request().postDataJSON();conversation=req.conversation_id;ready=true;
   return r.fulfill({json:{reply:'Enviei a aproximação; aguarde a chegada.'}});
  });
  await page.route('**/api/chat/events',r=>{
   eventPolls++;const req=r.request().postDataJSON();
   if(ready)assert.equal(req.conversation_id,conversation);
   return r.fulfill({json:{events:ready?[{id:'recorded-arrival:at_handle',text,stage:'at_handle',
    navigation_token:arrival.arrival.navigation_token,motion_epoch:arrival.map_scene.epoch}]:[]}});
  });
  await page.addInitScript(id=>localStorage.setItem('nara:last-robot',id),id);
  await page.goto(base+'/operacao');await page.getByRole('button',{name:'Assistente',exact:true}).click();
  await page.getByLabel('Comando para NARA').fill('Aproxime do puxador.');await page.getByLabel('Comando para NARA').press('Enter');
  const history=page.getByRole('log',{name:'Histórico da conversa com NARA',exact:true});
  await page.waitForFunction(()=>(document.querySelector('[aria-label="Histórico da conversa com NARA"]')?.textContent||'').includes('Cheguei à posição'),{timeout:12000});
  let content=await history.innerText();assert(content.includes('Enviei a aproximação'));assert(content.includes('Ainda falta confirmar'));
  assert.equal(content.split(text).length-1,1);
  await page.getByRole('button',{name:'Assistente',exact:true}).click();await page.getByRole('button',{name:'Assistente',exact:true}).click();
  await page.waitForTimeout(1300);content=await history.innerText();assert.equal(content.split(text).length-1,1);
  await page.screenshot({path:folder+'/arrival-notice-desktop.png'});
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:folder+'/arrival-notice-mobile.png'});
  assert.deepEqual(motions,[]);assert.deepEqual(errors,[]);
  fs.writeFileSync(folder+'/arrival-notice-ui.json',JSON.stringify({ok:true,eventPolls,motions,errors,
   scope:'Actual shipped HMI with recorded arrival and intercepted chat/events; no real motion or inference',
   oneNoticeAfterRemount:true},null,2));console.log('ASSISTANCE_NOTICE_UI_OK');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
