// Browser regression: control requests are intercepted, so these checks never move NARA.
const {chromium,expect:unused}=require('../frontend/node_modules/playwright');
const assert=require('node:assert/strict'),fs=require('node:fs');
const base='http://localhost:8000';
const wait=async(page,fn)=>page.waitForFunction(fn,null,{timeout:10000});
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 try{
  const context=await browser.newContext({viewport:{width:1440,height:1000}}),page=await context.newPage(),errors=[];
  context.on('page',p=>p.on('pageerror',e=>errors.push(e.message)));page.on('pageerror',e=>errors.push(e.message));
  const auth=await context.request.post(base+'/api/login-form',{form:{username:'gipar',password:process.env.NARA_HMI_PASSWORD||'usergipar'}});
  assert((await auth.json()).sucesso);
  const registry=await (await context.request.get(base+'/api/robots')).json(),profile=registry.robots.find(r=>r.transport==='gateway');
  let state=await (await context.request.get(base+'/api/state')).json();
  let epoch=20,released=false,resumeRequests=0,mode='success',finishResume;
  await context.route('**/api/state',route=>route.fulfill({json:{...state,motion_epoch:epoch,stop_latched:!released,
   safety_bridge:{age_s:.05,epoch,enabled:released,status:released?'ready':'estop'}}}));
  await context.route('**/api/control/resume',async route=>{
   resumeRequests++;const pendingEpoch=++epoch;
   if(mode==='failure')return route.fulfill({status:409,json:{detail:'LiDAR sem dados recentes; aguarde os sensores.'}});
   if(mode==='delayed')await new Promise(resolve=>finishResume=resolve);
   else {await new Promise(resolve=>setTimeout(resolve,400));released=true;}
   await route.fulfill({json:{status:'ready',motion_epoch:pendingEpoch}});
  });
  await context.route('**/api/explore/stop',route=>{epoch++;released=false;return route.fulfill({json:{status:'stopped'}});});
  const requestedMotions=[];
  const chatRequests=[];
  await context.route('**/api/chat',route=>{
   chatRequests.push(route.request().postDataJSON());
   return route.fulfill({json:{reply:chatRequests.length===1?'Qual porta? À esquerda ou à direita?':'Pedido registrado: atravessar o vão da esquerda.'}});
  });
  await context.route('**/api/motion',route=>{requestedMotions.push(route.request().postDataJSON());return route.fulfill({json:{status:'accepted'}});});
  await page.addInitScript(id=>localStorage.setItem('nara:last-robot',id),profile.id);
  await page.goto(base+'/operacao');
  await page.getByRole('button',{name:'Assistente',exact:true}).click();
  const input=page.getByRole('textbox',{name:'Comando para NARA',exact:true});
  await input.fill('atravesse a porta');await input.press('Enter');
  const history=page.getByRole('log',{name:'Histórico da conversa com NARA',exact:true});
  await wait(page,()=>(document.querySelector('[aria-label="Histórico da conversa com NARA"]')?.textContent||'').includes('Qual porta?'));
  await input.fill('a esquerda');await input.press('Enter');
  await wait(page,()=>(document.querySelector('[aria-label="Histórico da conversa com NARA"]')?.textContent||'').includes('Pedido registrado'));
  assert.equal(chatRequests.length,2);
  assert.match(chatRequests[0].conversation_id,/^[a-zA-Z0-9_-]{16,64}$/);
  assert.equal(chatRequests[0].conversation_id,chatRequests[1].conversation_id);
  assert((await history.innerText()).includes('Você: atravesse a porta'));
  assert((await history.innerText()).includes('Você: a esquerda'));
  await page.getByRole('button',{name:'Assistente',exact:true}).click();
  await page.getByRole('button',{name:'Assistente',exact:true}).click();
  assert((await history.innerText()).includes('Qual porta?'),'Closing the panel must retain the conversation');
  await page.screenshot({path:'nara-sim/evidence/dialogue-history-desktop.png',fullPage:true});
  await page.getByRole('button',{name:'Assistente',exact:true}).click();
  await page.getByRole('button',{name:'Liberar controle',exact:true}).waitFor();
  await wait(page,()=>!document.querySelector('button[aria-busy]')?.disabled);
  await page.getByRole('button',{name:'Liberar controle',exact:true}).click();
  const pending=page.getByRole('button',{name:'Aguardando confirmação…',exact:true});assert(await pending.isDisabled());
  await page.getByRole('button',{name:'Bloquear controle',exact:true}).waitFor();assert.equal(resumeRequests,1);
  await page.getByRole('button',{name:'Controle WASD',exact:true}).click();
  await page.getByRole('button',{name:'Desativar WASD',exact:true}).waitFor();assert.equal(resumeRequests,1,'Already released must not replace the control epoch');
  const reverse=page.getByRole('button',{name:'Recuar devagar — segure',exact:true});
  await reverse.focus();await page.keyboard.down('Enter');await page.keyboard.down('w');
  await page.waitForTimeout(350);await page.keyboard.up('Enter');await page.waitForTimeout(250);await page.keyboard.up('w');
  assert(requestedMotions.some(m=>m.linear===-.08&&m.angular===0),'Hold button must command slow straight reverse');
  assert(requestedMotions.every(m=>m.angular===0&&[0,-.08].includes(m.linear)),'Hold button must not request rotation or a fast reverse');
  assert.equal(requestedMotions.at(-1).linear,0,'Releasing the button must stop reverse');
  await page.getByRole('button',{name:'Parar',exact:true}).click();
  await page.getByRole('button',{name:'Liberar controle',exact:true}).waitFor();
  mode='failure';await page.getByRole('button',{name:'Liberar controle',exact:true}).click();
  await page.getByRole('alert').filter({hasText:'LiDAR sem dados'}).waitFor();
  mode='delayed';await page.getByRole('button',{name:'Liberar controle',exact:true}).click();
  await page.getByRole('button',{name:'Aguardando confirmação…',exact:true}).waitFor();
  await page.getByRole('button',{name:'Parar',exact:true}).click();
  await page.getByRole('button',{name:'Liberar controle',exact:true}).waitFor();
  finishResume();await page.waitForTimeout(700);
  assert.equal(await page.getByRole('button',{name:'Bloquear controle',exact:true}).count(),0,'Late acknowledgement must not override stop');
  const popupPromise=context.waitForEvent('page');await page.getByRole('link',{name:'LangGraph',exact:true}).click();const graph=await popupPromise;
  await graph.getByRole('heading',{name:'Como a NARA funciona'}).waitFor();
  await wait(graph,()=>document.querySelectorAll('.graph-state').length>5);
  assert.equal(await graph.locator('iframe').count(),0,'Graph must not render robot selection');
  await graph.screenshot({path:'nara-sim/evidence/langgraph-desktop.png',fullPage:true});
  await graph.setViewportSize({width:390,height:844});
  await graph.screenshot({path:'nara-sim/evidence/langgraph-mobile.png',fullPage:true});
  assert(await graph.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Graph mobile overflow');
  const snapshot=await (await context.request.get(base+'/api/orchestration')).json();
  const commands=snapshot.graphs.find(g=>g.name==='commands'),id=commands.topology.nodes.find(n=>!n.id.startsWith('__')).id;
  let status='running',failGraph=false;
  await graph.route('**/api/orchestration',route=>{
   if(failGraph)return route.fulfill({status:503,json:{detail:'Teste de reconexão'}});
   const event={sequence:100000,graph:'commands',node:id,status,time_s:Date.now()/1000,duration_s:status==='running'?null:.01,detail:{}};
   return route.fulfill({json:{graphs:[{...commands,nodes:{[id]:event}}],events:[event]}});
  });
  await graph.locator('.graph-state.active-now').waitFor();
  status='completed';await graph.locator('.graph-state.just-completed').waitFor();
  failGraph=true;await graph.getByRole('alert').waitFor();assert.equal(await graph.locator('.active-now').count(),0);
  await graph.getByRole('button',{name:'Voltar à operação'}).click();
  await graph.getByRole('button',{name:'Assistente',exact:true}).waitFor();
  assert.equal(await graph.locator('iframe').count(),0,'Return must restore authorized robot without intro');
  assert.deepEqual(errors,[]);
  const record={passed:true,control_requests_mocked:true,resume_pending:true,resume_failure:true,stop_wins_over_late_ack:true,
   no_redundant_resume:true,hold_reverse_and_release:true,graph_real_topology:true,graph_return:true,graph_running_completed_and_stale:true,mobile_no_overflow:true,
   chat_requests_mocked:true,conversation_id_stable:true,visible_history_retained:true,page_errors:errors,checked_at:new Date().toISOString()};
  fs.writeFileSync('nara-sim/evidence/hmi-controls.json',JSON.stringify(record,null,2));console.log('HMI_CONTROLS_OK');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
