const path=require('node:path');
const {chromium}=require('../../tools/playwright.cjs');
(async()=>{
 const docs=path.resolve(__dirname,'../../docs');
 const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
 try {
  const page=await browser.newPage();
  await page.goto('file://'+path.join(docs,'relatorio-nara-mapeamento-3d-v3.html'),{waitUntil:'load'});
  await page.evaluate(()=>Promise.all([...document.images].map(image=>image.decode().catch(()=>{}))));
  const missing=await page.evaluate(()=>[...document.images].filter(image=>!image.naturalWidth).map(image=>image.src));
  if(missing.length)throw Error('Figuras indisponíveis: '+missing.join(', '));
  await page.pdf({path:path.join(docs,'relatorio-nara-mapeamento-3d-v3.pdf'),printBackground:true,preferCSSPageSize:true,displayHeaderFooter:true,headerTemplate:'<div></div>',footerTemplate:'<div style="width:100%;font:9px Arial;color:#64748b;padding:0 17mm;display:flex;justify-content:space-between"><span>NARA · PIBIC · RGB-D / VLM / LangGraph · v3</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>'});
  console.log('PDF v3 criado, com todas as figuras carregadas.');
 } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exit(1)});
