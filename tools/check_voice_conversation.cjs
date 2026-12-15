const {chromium}=require('./playwright.cjs');
const assert=require('node:assert/strict');
const fs=require('node:fs');
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 try {
  const context=await browser.newContext({viewport:{width:1400,height:900}});
  const base='http://localhost:8000';
  const login=await context.request.post(base+'/api/login-form',{form:{username:'gipar',password:process.env.NARA_HMI_PASSWORD||'usergipar'}});
  assert((await login.json()).sucesso);
  const robots=await(await context.request.get(base+'/api/robots')).json();
  const robot=robots.robots.find(r=>r.transport==='gateway');const page=await context.newPage();const requests=[];
  await page.route('**/api/chat',route=>{requests.push(route.request().postDataJSON());return route.fulfill({json:{reply:requests.length===1?'Qual porta: esquerda ou direita?':'Vou verificar a porta da direita.'}});});
  for(const path of ['motion','control/release','navigation/goal','explore/start'])await page.route('**/api/'+path,route=>route.abort());
  await page.addInitScript(id=>{
   localStorage.setItem('nara:last-robot',id);
   window.SpeechRecognition=class {constructor(){window.testRecognition=this;}start(){window.testVoiceStarts=(window.testVoiceStarts||0)+1;}stop(){this.onend?.();}};
   Object.defineProperty(window,'speechSynthesis',{value:{cancel(){},speak(u){setTimeout(()=>u.onend?.(),20);}}});
  },robot.id);
  await page.goto(base+'/operacao');await page.getByRole('button',{name:'Assistente',exact:true}).click();
  await page.getByRole('button',{name:'Iniciar conversa por voz'}).click();await page.waitForTimeout(350);
  await page.evaluate(()=>window.testRecognition.onresult({results:[{0:{transcript:'atravesse a porta'},isFinal:true}]}));
  await page.getByLabel('Histórico da conversa com NARA').filter({hasText:''}).waitFor();await page.waitForTimeout(500);
  await page.evaluate(()=>window.testRecognition.onresult({results:[{0:{transcript:'a da direita'},isFinal:true}]}));await page.waitForTimeout(400);
  assert.equal(requests.length,2);assert.equal(requests[0].conversation_id,requests[1].conversation_id);
  assert.equal(await page.getByRole('button',{name:'Encerrar conversa por voz'}).getAttribute('aria-pressed'),'true');
  const dir='nara-sim/evidence/door-regression-20261113';fs.mkdirSync(dir,{recursive:true});
  await page.screenshot({path:dir+'/voice-desktop.png'});
  await page.getByRole('button',{name:'Encerrar conversa por voz'}).click();
  const old=await page.evaluate(()=>window.testVoiceStarts);await page.waitForTimeout(500);assert.equal(await page.evaluate(()=>window.testVoiceStarts),old);
  await page.reload();await page.getByRole('button',{name:'Assistente',exact:true}).click();
  await page.getByLabel('Comando para NARA').fill('Quais sensores você tem?');await page.getByLabel('Comando para NARA').press('Enter');await page.waitForTimeout(400);
  assert.equal(requests[2].conversation_id,requests[0].conversation_id);
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:dir+'/voice-mobile.png'});
  fs.writeFileSync(dir+'/voice-browser.json',JSON.stringify({ok:true,messages:requests.map(r=>r.message),sameConversationAcrossReload:true,realMicrophoneTested:false},null,2));
  console.log('VOICE_BROWSER_OK: two voice turns, explicit stop and conversation ID survives reload. Synthetic speech only; no motion.');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
