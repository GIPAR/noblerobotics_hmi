const {chromium}=require('../frontend/node_modules/playwright');
const fs=require('fs'),path=require('path');
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1000}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
  const response=await page.request.post('http://localhost:8000/api/login-form',{form:{username:'gipar',password:process.env.NARA_HMI_PASSWORD||'usergipar'}});
  if(!(await response.json()).sucesso)throw Error('Local login failed');
  await page.goto('http://localhost:8000/robos');
  const frame=page.frameLocator('iframe');await frame.locator('body').waitFor();
  await page.waitForFunction(()=>!!document.querySelector('iframe')?.contentDocument?.body);
  // Exercise the same authenticated postMessage bridge as the 3D selection.
  await page.waitForTimeout(2000);
  await page.locator('iframe').evaluate(async element=>{
    const profiles=await (await fetch('/api/robots')).json();
    const robot=profiles.robots.find(r=>r.transport==='gateway');
    if(!robot)throw Error('Gateway profile missing');
    element.contentWindow.eval(`parent.postMessage(${JSON.stringify({channel:'nara-selection-v1',action:'choose',payload:{id:robot.id}})},location.origin)`);
  });
  await page.getByRole('button',{name:'Assistente',exact:true}).click();
  const input=page.getByRole('textbox',{name:'Comando para NARA'});
  const answerPromise=page.waitForResponse(r=>r.url().endsWith('/api/chat')&&r.request().method()==='POST',{timeout:60000});
  await input.fill('Quais sensores você tem?');await input.press('Enter');
  const answer=await answerPromise;if(!answer.ok())throw Error('Chat HTTP failed');
  const payload=await answer.json();
  if(!/lidar/i.test(payload.reply)||!/zed|câmera|camera/i.test(payload.reply))throw Error('Missing sensor answer');
  await page.waitForFunction(text=>(document.querySelector('.chat-box-output')?.textContent||'').includes(text),payload.reply,{timeout:5000});
  const reply=await page.locator('.chat-box-output').innerText();
  await page.waitForFunction(()=>[...document.querySelectorAll('.Dashboard-main img,.Dashboard-side-container img')].filter(i=>i.naturalWidth>100).length>=2,{},{timeout:20000});
  await page.screenshot({path:path.resolve('nara-sim/evidence/cognitive-hmi.png')});
  const graphLink=page.getByRole('link',{name:'LangGraph'});if(await graphLink.getAttribute('target')!=='_blank')throw Error('Graph must preserve current operation page');
  if(errors.length)throw Error(errors.join('\n'));
  const record={passed:true,login:true,selected_gateway:true,chat_reply:reply,graph_link:true,page_errors:errors,checked_at:Date.now()};
  fs.writeFileSync('nara-sim/evidence/cognitive-ui.json',JSON.stringify(record,null,2));console.log('HMI_COGNITIVE_OK');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
