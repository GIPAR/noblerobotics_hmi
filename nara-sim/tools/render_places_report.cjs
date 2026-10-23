const path=require('node:path'),{execFileSync}=require('node:child_process');
const {chromium}=require('../../tools/playwright.cjs');
(async()=>{
 const docs=path.resolve(__dirname,'../../docs'),chapter=path.join(docs,'relatorio-nara-lugares-v6-capitulo.pdf');
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 try{
  const page=await browser.newPage();await page.goto('file://'+path.join(docs,'relatorio-nara-mapeamento-3d-v6.html'));
  await page.evaluate(()=>Promise.all([...document.images].map(i=>i.decode())));
  await page.pdf({path:chapter,printBackground:true,preferCSSPageSize:true,displayHeaderFooter:true,
   headerTemplate:'<div></div>',footerTemplate:'<div style="font:9px Arial;color:#64748b;width:100%;padding:0 17mm;display:flex;justify-content:space-between"><span>NARA · PIBIC · memória espacial · v6</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>'});
 }finally{await browser.close();}
 execFileSync('pdfunite',[chapter,path.join(docs,'relatorio-nara-mapeamento-3d-v5.pdf'),path.join(docs,'relatorio-nara-mapeamento-3d-v6.pdf')]);
 console.log('PDF completo v6 gerado, com histórico preservado.');
})().catch(e=>{console.error(e);process.exit(1)});
