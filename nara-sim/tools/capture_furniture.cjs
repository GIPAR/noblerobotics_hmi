const {chromium}=require('../../tools/playwright.cjs');
const path=require('node:path');
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1440,height:1100}});
 await page.goto('http://localhost:8000',{waitUntil:'domcontentloaded'});
 await page.locator('#show-reference').waitFor();
 await page.locator('#show-reference').check();await page.locator('#show-cloud').uncheck();await page.locator('#show-slam').uncheck();
 await page.waitForTimeout(1500);
 await page.evaluate(()=>{setCameraView('orbit');controls.target.set(-2,.55,-6.8);camera.position.set(-.8,3.1,-3.4);controls.update();});
 await page.waitForTimeout(500);
 await page.locator('#three-container').screenshot({path:path.resolve(__dirname,'../../docs/evidence/navigation/chairs-closeup.png')});
 await browser.close();
})().catch(error=>{console.error(error);process.exit(1);});
