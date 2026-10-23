const fs=require('node:fs');const path=require('node:path');
const {chromium}=require('../../tools/playwright.cjs');
(async()=>{
 const docs=path.resolve(__dirname,'../../docs');
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 const page=await browser.newPage();
 await page.goto('file://'+path.join(docs,'relatorio-nara-mapeamento-3d-v2.html'),{waitUntil:'load'});
 await page.evaluate(()=>Promise.all([...document.images].map(image=>image.decode().catch(()=>{}))));
 const missing=await page.evaluate(()=>[...document.images].filter(image=>!image.naturalWidth).map(image=>image.src));
 if(missing.length)throw Error('Figuras indisponíveis: '+missing.join(', '));
 await page.pdf({path:path.join(docs,'relatorio-nara-mapeamento-3d-v2.pdf'),printBackground:true,preferCSSPageSize:true,displayHeaderFooter:true,headerTemplate:'<div></div>',footerTemplate:'<div style="width:100%;font:9px Arial;color:#64748b;padding:0 17mm;display:flex;justify-content:space-between"><span>NARA · PIBIC · SLAM / Nav2 / RGB-D · Versão 2</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>'});
 await browser.close();console.log('PDF completo da versão 2 criado');
})().catch(error=>{console.error(error);process.exit(1);});
