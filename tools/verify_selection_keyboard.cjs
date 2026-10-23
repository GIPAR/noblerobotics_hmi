/** Keyboard uses page-level input, never a preliminary click on the selection iframe. */
const {chromium}=require('./playwright.cjs');
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const url=process.env.NARA_HMI_URL||'http://127.0.0.1:8000';
const out=path.resolve(__dirname,'../.impeccable/review/keyboard');

(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox','--ozone-platform=x11','--use-gl=angle','--use-angle=gl','--enable-gpu']});
 try{
  const context=await browser.newContext({viewport:{width:1870,height:940},reducedMotion:'reduce'});
  const response=await context.request.post(url+'/api/login-form',{form:{username:'gipar',password:process.env.NARA_HMI_PASSWORD||'usergipar'}});
  assert.equal(response.status(),200);
  const page=await context.newPage(),errors=[],checks=[];
  page.on('pageerror',error=>errors.push(error.message));
  // Operation/return tests connect to an isolated WebSocket; no robot commands reach ROS.
  await page.routeWebSocket('**/ws*',socket=>socket.onMessage(()=>{}));
  await page.route('**/api/control/**',route=>route.fulfill({json:{success:true}}));
  async function scene(){
   const element=await page.locator('iframe[title="Seleção 3D de robôs"]').elementHandle();
   const frame=await element.contentFrame();
   await frame.waitForFunction(()=>window.SelectionPrototype?.getState().items.some(item=>item.id));
   return frame;
  }
  const target=frame=>frame.evaluate(()=>window.SelectionPrototype.getState().target);
  async function step(frame,key,delta){
   const previous=await target(frame);await page.keyboard.press(key);
   assert.equal(await target(frame),previous+delta,`${key} without a preliminary click`);
  }
  await page.goto(url+'/robos');let frame=await scene();
  assert(await frame.evaluate(()=>document.hasFocus()),'selection owns focus on arrival');
  await step(frame,'ArrowRight',1);await step(frame,'ArrowLeft',-1);
  await step(frame,'d',1);await step(frame,'a',-1);
  await step(frame,'Shift+D',1);await step(frame,'Shift+A',-1);
  await step(frame,'Control+ArrowRight',0);
  checks.push('Arrival: arrows and A/D, including uppercase, without any click; browser shortcuts are respected');

  await step(frame,'ArrowRight',1);await page.keyboard.press('Enter');
  await frame.getByRole('dialog').waitFor();
  await page.keyboard.press('Tab');assert(await frame.evaluate(()=>document.getElementById('form').contains(document.activeElement)));
  await frame.getByLabel('Nome',{exact:true}).focus();const previous=await target(frame);
  await page.keyboard.type('Nara a d A D');await page.keyboard.press('ArrowLeft');await page.keyboard.press('ArrowRight');
  assert.equal(await target(frame),previous);assert.equal(await frame.getByLabel('Nome',{exact:true}).inputValue(),'Nara a d A D');
  const other=await context.newPage();await other.goto('about:blank');await page.bringToFront();
  assert.equal(await frame.evaluate(()=>document.activeElement.id),'robotName','tab return does not steal form focus');
  await page.keyboard.press('Escape');await frame.getByRole('dialog').waitFor({state:'hidden'});
  await step(frame,'ArrowLeft',-1);
  checks.push('Enter opens +; form typing and arrows do not move carousel; tab return preserves input; Escape restores navigation');

  await other.bringToFront();await page.bringToFront();await step(frame,'ArrowRight',1);await step(frame,'ArrowLeft',-1);
  checks.push('Returning from a different browser tab restores keyboard without a click');
  await page.keyboard.press('Enter');await page.getByRole('button',{name:'Trocar robô',exact:true}).waitFor();
  await page.getByRole('button',{name:'Trocar robô',exact:true}).click();frame=await scene();
  await step(frame,'ArrowRight',1);await step(frame,'ArrowLeft',-1);
  assert.equal(await page.locator('.Intro').count(),0);
  checks.push('Operation → selection: keyboard works immediately, without login or intro replay');
  await page.reload();frame=await scene();await step(frame,'d',1);await step(frame,'a',-1);
  checks.push('Reload restores keyboard automatically');
  await frame.waitForFunction(()=>window.SelectionPrototype.getState().items.filter(item=>!item.add).every(item=>item.ready));
  fs.mkdirSync(out,{recursive:true});
  await page.screenshot({path:out+'/desktop.png',fullPage:true,animations:'disabled'});
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:out+'/mobile.png',fullPage:true,animations:'disabled'});
  assert.deepEqual(errors,[]);
  fs.writeFileSync(out+'/evidence.json',JSON.stringify({passed:true,checks,errors,robot_commands:'isolated test connection; none delivered to ROS'},null,2));
  console.log(JSON.stringify({passed:true,checks,errors},null,2));
 }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
