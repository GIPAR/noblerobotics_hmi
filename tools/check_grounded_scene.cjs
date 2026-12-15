// Actual captured sensor/semantic fixtures rendered by the incumbent HMI.
// All movement/stop requests are intercepted; this does not move a robot.
const {chromium}=require('./playwright.cjs');const assert=require('node:assert/strict');const fs=require('node:fs');
(async()=>{const browser=await chromium.launch({headless:true,args:['--no-sandbox']});try{
 const dir='nara-sim/evidence/object-grounding-20261114/visualization';
 const surface=JSON.parse(fs.readFileSync(dir+'/surface.json')),mapping=JSON.parse(fs.readFileSync(dir+'/replay.json'));
 const objects=JSON.parse(fs.readFileSync(dir+'/projected.json'));
 const annotations=[
  ...mapping.semantic_memory.regions.filter(r=>!r.legacy&&r.keyframe_ids?.length).map(r=>({...r,kind:'room'})),
  ...mapping.objects.filter(o=>['multi_view_supported','human_confirmed'].includes(o.semantic_status))
   .map(o=>({id:o.id,label:o.label,x:o.x,y:o.y,z:o.z,views:o.independent_evidence_ids?.length,
    kind:o.semantic_status==='human_confirmed'?'reviewed':'supported'}))
 ];
 const context=await browser.newContext({viewport:{width:1440,height:1000}}),base='http://localhost:8000';
 const login=await context.request.post(base+'/api/login-form',{form:{username:'gipar',password:process.env.NARA_HMI_PASSWORD||'usergipar'}});assert((await login.json()).sucesso);
 const registry=await(await context.request.get(base+'/api/robots')).json(),id=registry.robots.find(r=>r.transport==='gateway').id;
 const page=await context.newPage(),errors=[];let cleared=false;
 page.on('pageerror',e=>errors.push(String(e)));
 await page.route('**/api/mapping/surface.json?annotations=true',r=>r.fulfill({json:cleared?
  {...surface,map_id:'new-session',vertices:[],colors:[],triangles:[],annotations:[]}:
  {...surface,map_id:mapping.persistence?.map_id,annotations}}));
 await page.route('**/api/perception/detections',r=>r.fulfill({json:{ready:true,overlay_valid:true,age_s:.1,image_size:[640,480],doors:[],objects}}));
 await page.route('**/camera/main*',r=>r.fulfill({contentType:'image/jpeg',body:fs.readFileSync('nara-sim/evidence/table-navigation-20261113/view-2.jpg')}));
 for(const path of ['motion','control/resume','navigation/goal','explore/start','explore/stop'])await page.route('**/api/'+path,r=>r.abort());
 await page.addInitScript(id=>localStorage.setItem('nara:last-robot',id),id);await page.goto(base+'/operacao');
 await page.getByRole('button',{name:'Ocultar detecções'}).waitFor();await page.waitForTimeout(1000);
 assert.equal(await page.locator('.detection-overlay rect').count(),5);
 await page.screenshot({path:dir+'/camera-hmi.png'});
 await page.getByRole('button',{name:'Malha RGB-D',exact:true}).click();await page.locator('dialog canvas').waitFor();
 await page.waitForFunction(()=>document.querySelector('dialog [role=status]')?.textContent?.includes('6 marcos observados'));
 const canvas=page.locator('.surface-canvas');await canvas.focus();await canvas.press('ArrowRight');await canvas.press('ArrowRight');
 assert.match(await page.locator('.surface-inspection').innerText(),/mesa/);
 await page.screenshot({path:dir+'/semantic-mesh-desktop.png'});
 await page.setViewportSize({width:390,height:844});await page.waitForTimeout(300);await page.screenshot({path:dir+'/semantic-mesh-mobile.png'});
 const bounds=await page.locator('dialog').boundingBox();assert(bounds.x>=0&&bounds.width<=390&&bounds.height<=844);
 cleared=true;await page.waitForTimeout(3300);
 assert.match(await page.locator('dialog [role=status]').innerText(),/Aguardando/);
 assert.match(await page.locator('.surface-inspection').innerText(),/Aponte/);
 await page.getByRole('button',{name:'Fechar',exact:true}).click();assert.equal(await page.locator('dialog').count(),0);assert.deepEqual(errors,[]);
 fs.writeFileSync(dir+'/browser.json',JSON.stringify({ok:true,objects:5,markers:6,keyboard:true,resetSameMeshVersion:true,errors,scope:'sensor fixtures in browser; no robot movement'},null,2));
 console.log('GROUNDED_SCENE_BROWSER_OK');
}finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1});
