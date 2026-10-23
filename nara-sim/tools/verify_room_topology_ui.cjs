const {chromium}=require('../../tools/playwright.cjs');
const fs=require('node:fs'),path=require('node:path');
(async()=>{
 const out=path.resolve(__dirname,'../../docs/evidence/semantic-v7');
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});const result={errors:[],motion_requests:[]};
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1000}});
  page.on('pageerror',e=>result.errors.push(e.message));
  page.on('request',r=>{if(r.method()==='POST'&&r.url().includes('/api/motion'))result.motion_requests.push(r.url());});
  await page.goto('http://localhost:8000',{waitUntil:'domcontentloaded'});await page.waitForSelector('.research-workspace');
  await page.waitForFunction(()=>(()=>{let found=false;scene.traverse(o=>{if(o.userData.placeId)found=true;});return found;})());
  result.markers=await page.evaluate(()=>{const counts={provisional:0,consolidated:0,objects:0,doors:0};scene.traverse(o=>{if(o.geometry?.type==='SphereGeometry'){if(o.userData.provisional)counts.provisional++;if(o.userData.consolidated)counts.consolidated++;if(o.userData.objectId)counts.objects++;if(o.userData.doorId)counts.doors++;}});return counts;});
  result.desktop={overflow:await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)};
  const canvas=page.locator('#three-container canvas').first();await canvas.focus();
  const before=await page.evaluate(()=>camera.position.toArray());await page.keyboard.press('w');await page.keyboard.press('d');
  const after=await page.evaluate(()=>camera.position.toArray());result.keyboard_camera_moved=before.some((n,i)=>Math.abs(n-after[i])>.01);
  await page.locator('#chat-input').fill('w');const chatBefore=await page.evaluate(()=>camera.position.toArray());
  await page.locator('#chat-input').press('a');const chatAfter=await page.evaluate(()=>camera.position.toArray());result.chat_does_not_pan=chatBefore.every((n,i)=>Math.abs(n-chatAfter[i])<.001);
  const marker=await page.evaluate(()=>{
   let ball;scene.traverse(o=>{if(!ball&&o.userData.placeId&&o.geometry?.type==='SphereGeometry')ball=o;});
   if(!ball)return null;const point=ball.getWorldPosition(new THREE.Vector3());setCameraView('orbit');controls.target.copy(point);camera.position.copy(point).add(new THREE.Vector3(4,4,5));controls.update();
   point.project(camera);const b=renderer.domElement.getBoundingClientRect();return {x:b.left+(point.x+1)*b.width/2,y:b.top+(1-point.y)*b.height/2};
  });
  await page.waitForTimeout(300);const screen=await page.evaluate(()=>{let ball;scene.traverse(o=>{if(!ball&&o.userData.placeId&&o.geometry?.type==='SphereGeometry')ball=o;});const p=ball.getWorldPosition(new THREE.Vector3()).project(camera),b=renderer.domElement.getBoundingClientRect();return {x:b.left+(p.x+1)*b.width/2,y:b.top+(1-p.y)*b.height/2};});await page.mouse.move(screen.x,screen.y);await page.waitForTimeout(300);result.hover_description=await page.locator('.research-place-tooltip').isVisible();
  result.labels=await page.evaluate(()=>{const counts={place:0,door:0,object:0,total:0};scene.traverse(o=>{if(o.naraLabel&&o.visible){counts[o.naraLabel.kind]++;counts.total++;}});return counts;});
  await page.screenshot({path:path.join(out,'interface-desktop.png'),fullPage:true});
  await page.getByRole('tab',{name:'Ajustes',exact:true}).click();await page.locator('#fit-map').click();await page.waitForTimeout(350);
  result.overview_labels=await page.evaluate(()=>{const counts={place:0,door:0,object:0,total:0};scene.traverse(o=>{if(o.naraLabel&&o.visible){counts[o.naraLabel.kind]++;counts.total++;}});return counts;});
  await page.screenshot({path:path.join(out,'interface-overview.png'),fullPage:true});

  await page.getByRole('tab',{name:'Observações',exact:true}).click();
  await page.locator('#keyframe-history').evaluate(el=>el.parentElement.open=true);await page.locator('#keyframe-history button').first().click();await page.waitForFunction(()=>document.getElementById('keyframe-photo').naturalWidth>0);result.photo_loaded=true;
  await page.screenshot({path:path.join(out,'interface-observations.png'),fullPage:true});
  await page.getByRole('tab',{name:'Ajustes',exact:true}).click();result.save_available=await page.locator('#save-research-map').isVisible();
  await page.screenshot({path:path.join(out,'interface-settings.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});result.mobile={overflow:await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)};
  await page.screenshot({path:path.join(out,'interface-mobile.png'),fullPage:true});
  fs.writeFileSync(path.join(out,'browser.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
  if(result.errors.length||result.desktop.overflow||result.mobile.overflow||!result.keyboard_camera_moved||!result.chat_does_not_pan||!result.hover_description||result.motion_requests.length||result.labels.total>15||result.overview_labels.total>15||result.labels.object>5)process.exitCode=1;
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
