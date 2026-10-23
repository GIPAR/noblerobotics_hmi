// One batched browser inspection plus a real reset through its visible button.
const {chromium}=require('../../tools/playwright.cjs');
const fs=require('node:fs');const path=require('node:path');
(async()=>{
 const out=path.resolve(__dirname,'../../docs/evidence/reset-v5');
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const errors=[];let result={errors};
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1000}});
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto('http://localhost:8000',{waitUntil:'domcontentloaded'});
  await page.waitForSelector('.research-workspace');
 await page.waitForFunction(()=>document.getElementById('operation-state').textContent!=='Conectando');
  const cycleOnly=process.argv.includes('--cycle-only');
  if(cycleOnly){
   await page.request.post('http://localhost:8000/api/explore/start');
   const until=Date.now()+60000;
   while(Date.now()<until){
    const s=await(await page.request.get('http://localhost:8000/api/state')).json();
    const m=await(await page.request.get('http://localhost:8000/api/mapping')).json();
    if(Math.hypot(s.x,s.y)>1.5&&m.semantic_memory.keyframe_count>0)break;
    await page.waitForTimeout(500);
   }
   result.desktop={overflow:await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)};
   await page.setViewportSize({width:390,height:844});
   result.mobile={overflow:await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)};
   await page.setViewportSize({width:1440,height:1000});
  }else{
  result.desktop={overflow:await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)};
  await page.screenshot({path:path.join(out,'interface-desktop.png'),fullPage:true});
  await page.getByRole('tab',{name:'Observações',exact:true}).click();
  await page.waitForFunction(()=>document.querySelector('#keyframe-history button'));
  await page.locator('#keyframe-history button').first().evaluate(b=>b.click());
  await page.waitForFunction(()=>document.getElementById('keyframe-photo').naturalWidth>0);
  result.photo_loaded=true;
  await page.screenshot({path:path.join(out,'interface-observations.png'),fullPage:true});
  await page.getByRole('tab',{name:'Ajustes',exact:true}).click();
  await page.screenshot({path:path.join(out,'interface-settings.png'),fullPage:true});
  await page.getByRole('tab',{name:'Conversar',exact:true}).click();
  await page.setViewportSize({width:390,height:844});
  result.mobile={overflow:await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)};
  await page.screenshot({path:path.join(out,'interface-mobile.png'),fullPage:true});
  await page.getByRole('tab',{name:'Observações',exact:true}).click();
  await page.screenshot({path:path.join(out,'interface-mobile-observations.png'),fullPage:true});
  await page.setViewportSize({width:1440,height:1000});
  await page.getByRole('tab',{name:'Conversar',exact:true}).click();
  }
  result.before=await(await page.request.get('http://localhost:8000/api/state')).json();
  // Ensure an inference is active at reset where possible; old results must be discarded.
  await page.request.post('http://localhost:8000/api/mapping/observe',{data:{model:'qwen3.5:2b'}});
  const started=Date.now();
  const accepted=page.waitForResponse(r=>r.url().endsWith('/api/simulation/reset')&&r.request().method()==='POST');
  await page.locator('#reset-simulation').click();
  result.accepted_http=(await accepted).status();
  await page.waitForFunction(()=>document.getElementById('reset-simulation').disabled);
  result.duplicate_http=(await page.request.post('http://localhost:8000/api/simulation/reset')).status();
  result.manual_http=(await page.request.post('http://localhost:8000/api/motion',{data:{linear:.1,angular:0}})).status();
  await page.screenshot({path:path.join(out,'reset-progress.png'),fullPage:true});
  const deadline=Date.now()+45000;
  while(Date.now()<deadline){
   const state=await(await page.request.get('http://localhost:8000/api/simulation/reset')).json();
   if(!state.active&&['done','failed'].includes(state.status))break;
   await page.waitForTimeout(150);
  }
  result.reset_duration_ms=Date.now()-started;
  result.reset=await(await page.request.get('http://localhost:8000/api/simulation/reset')).json();
  result.after=await(await page.request.get('http://localhost:8000/api/state')).json();
  result.navigation=await(await page.request.get('http://localhost:8000/api/navigation')).json();
  result.mapping=await(await page.request.get('http://localhost:8000/api/mapping')).json();
  await page.waitForTimeout(1600);
  await page.screenshot({path:path.join(out,'reset-complete.png'),fullPage:true});
  fs.writeFileSync(path.join(out,'browser.json'),JSON.stringify(result,null,2));
  console.log(JSON.stringify({errors,desktop:result.desktop,mobile:result.mobile,reset:result.reset,
    pose:[result.after.x,result.after.y],photos:result.mapping.semantic_memory.keyframe_count,
    duplicate_http:result.duplicate_http,manual_http:result.manual_http}));
  if(errors.length||result.desktop.overflow||result.mobile.overflow||result.reset.status!=='done'||result.accepted_http!==202||
     Math.hypot(result.after.x,result.after.y)>.15||!result.after.stop_latched||result.navigation.active||
     result.duplicate_http!==409||result.manual_http!==409)process.exitCode=1;
 }catch(error){fs.writeFileSync(path.join(out,'browser-error.json'),JSON.stringify({message:error.message,errors},null,2));throw error;}
 finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
