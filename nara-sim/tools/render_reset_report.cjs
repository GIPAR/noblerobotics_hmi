const path=require('node:path');const {execFileSync}=require('node:child_process');
const {chromium}=require('../../tools/playwright.cjs');
(async()=>{
 const docs=path.resolve(__dirname,'../../docs');const current=path.join(docs,'relatorio-nara-reset-v5-capitulo.pdf');
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 try{
  const page=await browser.newPage();await page.goto('file://'+path.join(docs,'relatorio-nara-mapeamento-3d-v5.html'),{waitUntil:'load'});
  await page.evaluate(()=>Promise.all([...document.images].map(img=>img.decode())));
  await page.pdf({path:current,printBackground:true,preferCSSPageSize:true,displayHeaderFooter:true,
   headerTemplate:'<div></div>',footerTemplate:'<div style="width:100%;font:9px Arial;color:#64748b;padding:0 17mm;display:flex;justify-content:space-between"><span>NARA · PIBIC · exploração e reset · v5</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>'});
 }finally{await browser.close();}
 execFileSync('pdfunite',[current,path.join(docs,'relatorio-nara-mapeamento-3d-v4.pdf'),path.join(docs,'relatorio-nara-mapeamento-3d-v5.pdf')]);
 console.log('PDF v5 completo: capítulo atual e histórico v4/v3.');
})().catch(error=>{console.error(error);process.exit(1)});
