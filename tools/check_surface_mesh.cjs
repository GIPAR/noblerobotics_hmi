const {chromium}=require('./playwright.cjs');const assert=require('node:assert/strict');const fs=require('node:fs');
(async()=>{const browser=await chromium.launch({headless:true,args:['--no-sandbox']});try{
 const context=await browser.newContext({viewport:{width:1400,height:900}}),base='http://localhost:8000';
 const login=await context.request.post(base+'/api/login-form',{form:{username:'gipar',password:process.env.NARA_HMI_PASSWORD||'usergipar'}});assert((await login.json()).sucesso);
 const registry=await(await context.request.get(base+'/api/robots')).json();const id=registry.robots.find(r=>r.transport==='gateway').id;const page=await context.newPage();let stop=0;const errors=[];
 page.on('pageerror',e=>errors.push(String(e)));await page.route('**/api/explore/stop',r=>{stop++;return r.fulfill({json:{status:'stopped'}})});
 for(const path of ['motion','control/release','navigation/goal','explore/start'])await page.route('**/api/'+path,r=>r.abort());
 await page.addInitScript(id=>localStorage.setItem('nara:last-robot',id),id);await page.goto(base+'/operacao');
 await page.getByRole('button',{name:'Malha RGB-D',exact:true}).click();await page.locator('dialog canvas').waitFor();await page.waitForTimeout(1500);
 const status=await page.locator('dialog [role=status]').innerText();assert.match(status,/faces/);await page.getByRole('button',{name:'Enquadrar',exact:true}).click();
 const dir='nara-sim/evidence/door-lab-20261113';await page.screenshot({path:dir+'/mesh-desktop.png'});
 await page.getByRole('button',{name:'Parar cadeira',exact:true}).click();assert.equal(stop,1);
 await page.setViewportSize({width:390,height:844});await page.waitForTimeout(200);await page.screenshot({path:dir+'/mesh-mobile.png'});
 const bounds=await page.locator('dialog').boundingBox();assert(bounds.width<=390&&bounds.x>=0);
 await page.getByRole('button',{name:'Fechar',exact:true}).click();assert.equal(await page.locator('dialog').count(),0);assert.deepEqual(errors,[]);
 fs.writeFileSync(dir+'/mesh-browser.json',JSON.stringify({ok:true,status,stopRequestIntercepted:true,errors},null,2));console.log('SURFACE_MESH_BROWSER_OK: live geometry, desktop/mobile, frame, stop and disposal. No robot motion.');
}finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1});
