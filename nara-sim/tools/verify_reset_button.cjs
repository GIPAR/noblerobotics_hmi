const {chromium}=require('../../tools/playwright.cjs');
const fs=require('fs');
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const page=await browser.newPage({viewport:{width:1440,height:1000}});
 await page.addInitScript(()=>{localStorage.setItem('nara:hmi-session',JSON.stringify({Login:true,Intro:false,isAdmin:true}));sessionStorage.setItem('nara:operation-entered','1');});
 await page.goto('http://localhost:8000',{waitUntil:'domcontentloaded'});
 const get=async path=>(await page.request.get('http://localhost:8000'+path)).json();
 const before={state:await get('/api/state'),mapping:await get('/api/mapping')};
 await page.getByRole('button',{name:'Resetar no corredor',exact:true}).click();
 let after;
 for(let i=0;i<60;i++){
   await page.waitForTimeout(1000);after=await get('/api/state');
   if(!after.reset.active && ['done','failed'].includes(after.reset.status))break;
 }
 await page.waitForTimeout(2500);
 const mapping=await get('/api/mapping'),nav=await get('/api/navigation');
 const result={before:{pose:[before.state.x,before.state.y,before.state.yaw],map_id:before.mapping.persistence.map_id},
   after:{pose:[after.x,after.y,after.yaw],reset:after.reset,map_id:mapping.persistence.map_id,map_to_odom:nav.map_to_odom,stopped:after.stop_latched},
   ui:await page.locator('.mission-bar').innerText()};
 fs.writeFileSync('docs/unified/evidence/reset-button.json',JSON.stringify(result,null,2));console.log(result);
 await browser.close();
 if(after.reset.status!=='done'||Math.hypot(after.x,after.y)>.15||Math.abs(after.yaw)>.1||before.mapping.persistence.map_id===mapping.persistence.map_id||!after.stop_latched)process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
