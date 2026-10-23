/** Reproduce the reported defects using only the actual registered NARA, on native GPU. */
const {chromium}=require('./playwright.cjs');
const fs=require('fs'),path=require('path'),crypto=require('crypto'),assert=require('assert');
const url='http://127.0.0.1:8000',out=path.resolve(__dirname,'../.impeccable/review/full-panorama');fs.mkdirSync(out,{recursive:true});
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox','--ozone-platform=x11','--use-gl=angle','--use-angle=gl','--enable-gpu']});
 try{
 const context=await browser.newContext({viewport:{width:1920,height:1080},reducedMotion:'reduce'}),page=await context.newPage(),errors=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error'||m.text().includes('sem reflexo'))errors.push(m.text())});
 // Read-only diagnostic access plus an A/B visibility toggle in this test's response.
 // No debug API, fake profiles or simulator commands are added to the product.
 await page.route('**/assets/selection/prototype.js*',async route=>{const r=await route.fetch();const js=(await r.text()).replace('window.SelectionPrototype={','window.__renderDebug={scene,renderer,camera}; window.SelectionPrototype={');await route.fulfill({response:r,body:js});});
 const login=await context.request.post(url+'/api/login-form',{form:{username:'gipar',password:process.env.NARA_HMI_PASSWORD||'usergipar'}});assert.equal(login.status(),200);
 await page.goto(url+'/robos');await page.locator('iframe[title="Seleção 3D de robôs"]').waitFor();
 const handle=await page.locator('iframe[title="Seleção 3D de robôs"]').elementHandle();
 const frame=await handle.contentFrame();assert(frame);
 await frame.waitForFunction(()=>window.SelectionPrototype?.getState().items.some(i=>!i.add)&&window.SelectionPrototype.getState().items.filter(i=>!i.add).every(i=>i.ready),undefined,{timeout:45000});
 assert(new URL(frame.url()).searchParams.get('v'),'iframe must be content-versioned');
 const info=await frame.evaluate(async()=>{
  const d=window.__renderDebug,r=d.scene.children.find(c=>c.isReflector),gl=d.renderer.getContext(),ext=gl.getExtension('WEBGL_debug_renderer_info');
  const imageUrl=getComputedStyle(document.getElementById('bg')).backgroundImage.match(/url\("?([^"\)]+)/)[1];
  const image=new Image();image.src=imageUrl;await image.decode();
  return {state:window.SelectionPrototype.getState(),image:{url:imageUrl,width:image.naturalWidth,height:image.naturalHeight},reflection:{active:!!r,rgba:r?.getRenderTarget().texture.format===THREE.RGBAFormat,alpha:r?.material.fragmentShader.includes('base.a*0.50')},gpu:ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER),glError:gl.getError(),assets:[...document.querySelectorAll('script[src],link[rel=stylesheet]')].map(n=>n.src||n.href)};
 });
 assert.equal(info.image.width,16366);assert.equal(info.image.height,3736);assert(info.reflection.active&&info.reflection.rgba&&info.reflection.alpha);assert.equal(info.glError,0);
 assert(info.assets.every(asset=>new URL(asset).searchParams.get('v')),'all iframe CSS/scripts must be versioned');
 const assetFolder=path.resolve(__dirname,'../frontend/public/assets/selection');
 const asset=fs.readFileSync(path.join(assetFolder,'lab_panorama.jpg')),provenance=JSON.parse(fs.readFileSync(path.join(assetFolder,'lab_panorama.jpg.json'),'utf8'));
 const content=await (await context.request.get(info.image.url)).body();
 assert(content.equals(asset),'HTTP must serve the metadata-cleaned repository JPEG');
 info.image.bytes=content.length;info.image.sha256=crypto.createHash('sha256').update(content).digest('hex');
 assert.equal(info.image.bytes,provenance.asset_bytes);assert.equal(info.image.sha256,provenance.asset_sha256);
 assert.equal(info.image.width,provenance.width);assert.equal(info.image.height,provenance.height);
 assert.equal(provenance.metadata_cleaned,true);assert.equal(provenance.generated,false);assert.equal(provenance.metadata_cleaned_on,'2026-10-16');
 assert.equal(path.basename(provenance.origin),provenance.origin);assert.match(provenance.source_sha256,/^[a-f0-9]{64}$/);assert.notEqual(provenance.source_sha256,provenance.asset_sha256);
 assert.equal(new URL(info.image.url).searchParams.get('v'),provenance.asset_sha256.slice(0,16));
 info.image.sourceSha256=provenance.source_sha256;info.image.metadataCleaned=provenance.metadata_cleaned;
 await page.screenshot({path:out+'/desktop.png',fullPage:true,animations:'disabled'});
 await frame.evaluate(()=>{window.__renderDebug.scene.children.find(c=>c.isReflector).visible=false});
 await frame.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
 await page.screenshot({path:out+'/without-reflection.png',fullPage:true,animations:'disabled'});
 await frame.evaluate(()=>{window.__renderDebug.scene.children.find(c=>c.isReflector).visible=true});
 await frame.locator('#next').click();await frame.waitForFunction(()=>Math.abs(window.SelectionPrototype.getState().pos-1)<.005);
 const position=await frame.locator('#bg').evaluate(n=>n.style.backgroundPosition);assert(Math.abs(parseFloat(position)-90)<.1,'real robot plus + must have a different settled panorama');
 await page.screenshot({path:out+'/plus-desktop.png',fullPage:true,animations:'disabled'});info.settledPlusBackground=position;
 await frame.locator('#name').click();await frame.getByRole('dialog').waitFor();await frame.getByRole('button',{name:'Cancelar',exact:true}).click();
 await frame.locator('#prev').click();await frame.waitForFunction(()=>Math.abs(window.SelectionPrototype.getState().pos)<.005);
 await page.setViewportSize({width:1870,height:940});await page.screenshot({path:out+'/user-1870.png',fullPage:true,animations:'disabled'});
 await page.setViewportSize({width:390,height:844});await page.screenshot({path:out+'/mobile.png',fullPage:true,animations:'disabled'});
 assert.deepEqual(errors,[]);info.errors=errors;info.passed=true;
 fs.writeFileSync(out+'/evidence.json',JSON.stringify(info,null,2));
 console.log(JSON.stringify({passed:true,image:info.image,reflection:info.reflection,gpu:info.gpu,profiles:info.state.items.map(i=>i.id||'+'),settledPlusBackground:position},null,2));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
