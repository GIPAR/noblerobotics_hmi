// Read-only browser pass: no robot mission/stop is sent by this script.
const {chromium}=require('../../tools/playwright.cjs');
const fs=require('node:fs');const path=require('node:path');
(async()=>{
 const out=path.resolve(__dirname,'../../docs/evidence/exploration-v4');fs.mkdirSync(out,{recursive:true});
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1000}});const errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  await page.goto('http://localhost:8000',{waitUntil:'domcontentloaded'});
  await page.waitForFunction(()=>document.querySelector('#keyframe-history button'));
  await page.locator('#fit-map').click();
  const desktop={overflow:await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)};
  await page.screenshot({path:path.join(out,'interface-desktop.png'),fullPage:true});
  const memory=page.locator('details').filter({has:page.locator('#memory-title')}).first();
  await memory.evaluate(el=>el.open=true);
  await page.locator('#keyframe-history button').first().evaluate(el=>el.click());
  await page.waitForFunction(()=>document.getElementById('keyframe-photo').naturalWidth>0);
  await memory.screenshot({path:path.join(out,'semantic-memory.png')});
  await page.locator('#keyframe-photo').screenshot({path:path.join(out,'camera-keyframe.png')});
  await memory.evaluate(el=>el.open=false);
  await page.setViewportSize({width:390,height:844});await page.waitForTimeout(500);
  const mobile={overflow:await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)};
  await page.screenshot({path:path.join(out,'interface-mobile.png'),fullPage:true});
  const m=await(await page.request.get('http://localhost:8000/api/mapping')).json();
  const s=await(await page.request.get('http://localhost:8000/api/state')).json();
  const result={errors,desktop,mobile,keyframes:m.semantic_memory.keyframe_count,
    room_hypotheses:m.semantic_memory.regions.length,exploration:s.exploration,
    image_loaded:await page.locator('#keyframe-photo').evaluate(el=>el.naturalWidth>0)};
  fs.writeFileSync(path.join(out,'browser.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
  if(errors.length||desktop.overflow||mobile.overflow)process.exitCode=1;
 }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exit(1)});
