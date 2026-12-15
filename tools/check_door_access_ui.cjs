// Real HMI component; all access/stop requests intercepted, NO device actuation.
const {chromium}=require('./playwright.cjs');const assert=require('node:assert/strict');const fs=require('node:fs');
(async()=>{const browser=await chromium.launch({headless:true,args:['--no-sandbox']});try{
 const context=await browser.newContext({viewport:{width:1400,height:950}});
 const base=process.env.NARA_ACCESS_UI_BASE||'http://localhost:8000';
 const isolated=process.env.NARA_ACCESS_UI_FIXTURE==='1';
 let id='nara-alfa';
 if(isolated){
  const profile={id,name:'NARA',description:'',namespace:'noblenara/alfa',frame_map:'map',transport:'gateway',
   bridge_url:'ws://localhost:9090',video_url:'http://localhost:8080',model_url:'builtin:nara',model_up:'z',
   topics:{cmd_vel:'/test/cmd_vel',camera_main:'/test/camera',camera_secondary:'',map:'/test/map',pose:'/test/odom',goal:'/test/goal',battery:'/test/battery'}};
  await context.route('**/api/**',route=>{
   const path=new URL(route.request().url()).pathname;
   if(path==='/api/session')return route.fulfill({json:{username:'fixture-admin',role:'admin'}});
   if(path==='/api/robots')return route.fulfill({json:{robots:[profile],ai_enabled:true}});
   return route.fulfill({json:{}});
  });
 }else{
  const login=await context.request.post(base+'/api/login-form',{form:{username:'gipar',password:process.env.NARA_HMI_PASSWORD||'usergipar'}});assert((await login.json()).sucesso);
  const registry=await(await context.request.get(base+'/api/robots')).json();id=registry.robots.find(r=>r.transport==='gateway').id;
 }
 const page=await context.newPage();let stopped=0,configured=false,bound=false,opened=false;const errors=[],requests=[];
 page.on('pageerror',e=>errors.push(String(e)));
 await page.route('**/api/explore/stop',r=>{stopped++;return r.fulfill({json:{status:'stopped'}})});
 for(const path of ['motion','control/resume','navigation/goal','explore/start'])await page.route('**/api/'+path,r=>r.abort());
 await page.route('**/api/chat',r=>{requests.push({path:'chat'});return r.abort()});
 await page.route('**/api/door-access**',r=>{
  const path=new URL(r.request().url()).pathname;
  if(r.request().method()==='GET')return r.fulfill({json:{can_configure:true,devices:[{id:'test-door',name:'Porta de teste',password_configured:configured}],
   doors:[{id:'portal-1',source:'portal',device_id:bound?'test-door':null,distance_m:2.4,bearing_deg:-22}],operations:opened?[{id:'test-op',state:'opening',device_id:'test-door',detail:'Abertura solicitada; aguardando o mecanismo.'}]:[]}});
  const body=r.request().postDataJSON();requests.push({path,hasPassword:typeof body.password==='string'});
  if(path.endsWith('/password')){configured=true;assert.equal(body.password,'ui-only-new-pin');}
  else if(path.endsWith('/bind-portal')){bound=true;assert.deepEqual(body,{device_id:'test-door',portal_id:'portal-1'});}
  else if(path.endsWith('/open')){opened=true;assert.equal(body.observation_id,'portal-1');assert.equal(body.password,'ui-only-authorize-pin');}
  else if(path.endsWith('/cancel'))opened=false;
  return r.fulfill({status:path.endsWith('/open')?202:200,json:{status:'ok'}});
 });
 await page.addInitScript(id=>localStorage.setItem('nara:last-robot',id),id);await page.goto(base+'/operacao');
 await page.getByRole('button',{name:'Assistente',exact:true}).click();await page.getByRole('button',{name:'Autorizar porta',exact:true}).click();
 await page.locator('dialog.door-access-dialog').waitFor();assert.equal(stopped,1);
 const selection=page.getByLabel('Porta observada pela câmera');assert.equal(await selection.inputValue(),'');
 await selection.selectOption('portal-1');assert.match(await page.locator('#access-door option:checked').innerText(),/Batente à direita/);
 await page.getByRole('button',{name:'Vincular este dispositivo à porta'}).click();
 await page.locator('summary').filter({hasText:'Definir senha'}).click();await page.getByLabel('Nova senha',{exact:true}).fill('ui-only-new-pin');await page.getByRole('button',{name:'Salvar senha',exact:true}).click();
 await page.getByLabel('Senha de acesso',{exact:true}).fill('ui-only-authorize-pin');await page.getByRole('button',{name:'Autorizar abertura',exact:true}).click();
 await page.getByRole('button',{name:'Cancelar abertura'}).waitFor();assert.equal(await page.getByLabel('Senha de acesso',{exact:true}).inputValue(),'');
 const history=await page.getByRole('log',{name:'Histórico da conversa com NARA',exact:true}).innerText();assert(!history.includes('ui-only'));
 const dir=process.env.NARA_ACCESS_UI_EVIDENCE||'nara-sim/evidence/door-access-20261113';fs.mkdirSync(dir,{recursive:true});await page.screenshot({path:dir+'/access-desktop.png'});
 await page.setViewportSize({width:390,height:844});await page.waitForTimeout(200);await page.screenshot({path:dir+'/access-mobile.png'});
 const box=await page.locator('dialog.door-access-dialog').boundingBox();assert(box.x>=0&&box.width<=390);
 await page.getByRole('button',{name:'Cancelar abertura'}).click();await page.getByRole('button',{name:'Fechar',exact:true}).click();
 assert.equal(await page.locator('dialog.door-access-dialog').count(),0);assert(!requests.some(r=>r.path==='chat'));assert.deepEqual(errors,[]);
 fs.writeFileSync(dir+'/browser.json',JSON.stringify({ok:true,stopIntercepted:stopped,requests,errors,passwordsAbsentFromChat:true,scope:'intercepted access/stop; no real device or robot command'},null,2));console.log('DOOR_ACCESS_UI_OK');
}finally{await browser.close()}})().catch(e=>{console.error(e);process.exitCode=1});
