// Browser interactions with actuator requests intercepted: no robot movement.
const {chromium}=require('../../tools/playwright.cjs');
const assert=require('node:assert/strict');
const fs=require('node:fs');
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1440,height:1000}});
 const calls=[],errors=[];let running=true;
 page.on('pageerror',e=>errors.push(e.message));
 await page.addInitScript(()=>{localStorage.setItem('nara:hmi-session',JSON.stringify({Login:true,Intro:false,isAdmin:true}));sessionStorage.setItem('nara:operation-entered','1');});
 await page.route('**/api/**',async route=>{
   const req=route.request();const path=new URL(req.url()).pathname;
   if(req.method()==='POST'){calls.push({path,body:req.postDataJSON()});return route.fulfill({json:{status:'ready'}});}
   if(path==='/api/orchestration')return route.fulfill({json:{graphs:[{name:'commands',topology:{nodes:[{id:'motion_executor'}],edges:[]},nodes:{motion_executor:{status:running?'running':'completed',duration_s:running?null:2,detail:{}}}}],events:[]}});
   return route.continue();
 });
 await page.goto('http://127.0.0.1:8000',{waitUntil:'domcontentloaded'});
 assert.equal(await page.getByRole('checkbox',{name:'Referência Gazebo (depuração)'}).isChecked(),false);
 assert.equal(await page.getByRole('checkbox',{name:'RGB-D observado'}).isChecked(),true);
 await page.getByRole('button',{name:'Controle WASD',exact:true}).click();
 await page.locator('.Joystick-base').waitFor();
 await page.waitForTimeout(700);
 const stops=()=>calls.filter(c=>c.path==='/api/explore/stop').length;
 let before=stops();await page.evaluate(()=>window.dispatchEvent(new Event('blur')));await page.waitForTimeout(200);assert.equal(stops(),before,'idle blur must not cancel mission');
 await page.locator('body').click({position:{x:5,y:120}});
 const moving=calls.length;await page.keyboard.down('w');await page.waitForTimeout(350);await page.keyboard.up('w');await page.waitForTimeout(350);
 assert(calls.slice(moving).some(c=>c.path==='/api/motion'&&c.body.linear>0),'W must command forward: '+JSON.stringify(calls.slice(moving)));
 assert(calls.slice(moving).some(c=>c.path==='/api/motion'&&c.body.linear===0),'release must command zero');
 const map=page.locator('.research-map');
 for(const [key,field,sign] of [['w','linear',1],['s','linear',-1],['a','angular',1],['d','angular',-1]]){
   await map.focus();const start=calls.length;
   await page.keyboard.down(key);await page.waitForTimeout(250);await page.keyboard.up(key);await page.waitForTimeout(250);
   assert(calls.slice(start).some(c=>c.path==='/api/motion'&&c.body[field]*sign>0),`${key} on focused map must control robot`);
   assert(calls.slice(start).some(c=>c.path==='/api/motion'&&c.body.linear===0&&c.body.angular===0),`${key} release must stop robot`);
 }
 await map.focus();before=stops();await page.keyboard.down('Space');await page.waitForTimeout(250);await page.keyboard.up('Space');assert(stops()>before,'space on focused map must stop');
 const input=page.locator('.chat-box-input');await input.fill('');const index=calls.length;await input.pressSequentially('wasd');await page.waitForTimeout(250);
 assert(!calls.slice(index).some(c=>c.path==='/api/motion'&&(c.body.linear||c.body.angular)),'typing must not drive');
 await page.locator('body').click({position:{x:5,y:120}});await page.keyboard.down('w');await page.waitForTimeout(200);before=stops();await page.evaluate(()=>window.dispatchEvent(new Event('blur')));await page.keyboard.up('w');await page.waitForTimeout(250);assert(stops()>before,'active blur must stop');
 await page.getByRole('button',{name:'Desativar WASD',exact:true}).click();
 await map.focus();const disabledIndex=calls.length;await page.keyboard.press('w');await page.waitForTimeout(250);
 assert(!calls.slice(disabledIndex).some(c=>c.path==='/api/motion'&&(c.body.linear||c.body.angular)),'disabled teleop must not drive');
 await page.getByRole('button',{name:'LangGraph',exact:true}).click();
 await page.locator('.graph-node.active-now').waitFor();running=false;
 await page.waitForFunction(()=>document.querySelectorAll('.graph-node.active-now').length===0);
 await page.getByRole('button',{name:'Voltar à operação',exact:true}).click();await page.getByRole('button',{name:'LangGraph',exact:true}).waitFor();
 assert.equal(errors.length,0);
 const result={sensorMapDefault:true,mapFocusedWasdControlsRobot:true,mapFocusedSpaceStops:true,disabledTeleopSafe:true,keyboardForward:true,keyReleaseZero:true,typingSafe:true,idleBlurSafe:true,activeBlurStops:true,graphRunningThenCompleted:true,errors};
 fs.writeFileSync('docs/unified/evidence/controls-graph.json',JSON.stringify(result,null,2));console.log(result);
 await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});
