/** Build a standalone research/code report from its versioned Markdown sources. */
const fs=require('node:fs'),path=require('node:path');
const {createRequire}=require('node:module');
const {pathToFileURL}=require('node:url');
const root=path.resolve(__dirname,'..'),folder=path.join(root,'docs/revisao-2026-10-16');
const frontendRequire=createRequire(path.join(root,'frontend/package.json'));
const MarkdownIt=frontendRequire('markdown-it'),{chromium}=require('./playwright.cjs');
const escape=value=>String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const md=new MarkdownIt({html:false,linkify:true,typographer:false});
const fence=md.renderer.rules.fence;
md.renderer.rules.fence=(tokens,index,options,environment,renderer)=>tokens[index].info.trim()==='mermaid'
 ?`<pre class="mermaid">${escape(tokens[index].content)}</pre>`
 :fence(tokens,index,options,environment,renderer);
const documents=['RELATORIO.md','CODIGO.md','PESQUISA-VLM.md','COMMIT-AUDITORIA.md'];
const parts=documents.map((file,index)=>`<section class="chapter" id="chapter-${index}"><p class="source">Fonte: ${escape(file)}</p>${md.render(fs.readFileSync(path.join(folder,file),'utf8'))}</section>`).join('\n');
const diagramScript=pathToFileURL(path.join(root,'frontend/node_modules/mermaid/dist/mermaid.min.js')).href;
const output=path.join(folder,'relatorio.html');
const html=`<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>NARA: código, arquitetura e pesquisa da IC</title><style>
@page{size:A4;margin:17mm}*{box-sizing:border-box}body{margin:0;font:11px/1.55 Arial,sans-serif;color:#172e29;background:#fff}h1{font-size:25px;line-height:1.2}h2{font-size:18px;line-height:1.3;margin-top:26px}h3{font-size:14px;margin-top:20px}h1,h2,h3{break-after:avoid}p,li{overflow-wrap:anywhere}a{color:#11604e;text-underline-offset:2px}p{margin:8px 0}li{margin:4px 0}table{width:100%;border-collapse:collapse;font-size:9px;margin:12px 0;table-layout:fixed}th,td{border:1px solid #a8c3b9;padding:6px;vertical-align:top;overflow-wrap:anywhere}th{background:#edf5f1}thead{display:table-header-group}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:9px;padding:10px;background:#f2f5f4;border:1px solid #cad8d2}code{font-family:monospace;font-size:.94em;overflow-wrap:anywhere}.cover{min-height:245mm;display:flex;flex-direction:column;justify-content:center;break-after:page}.cover h1{font-size:34px}.chapter{break-before:page}.source{font-size:9px;color:#48655b}.mermaid{padding:0;background:white;border:0;break-inside:avoid}.mermaid svg{width:100%;height:auto;max-height:225mm}blockquote{margin-inline:0;padding-inline-start:12px;border-inline-start:2px solid #84aa98}.toc a{display:block;margin:6px 0}
</style></head><body><section class="cover"><p>GIPAR · PIBIC · AULO-LLM · 16/10/2026</p><h1>NARA: código, arquitetura e direção da pesquisa</h1><p>Estado implementado, primeiro marco de versionamento, explicação dos fluxos e revisão dirigida sobre LLMs/VLMs.</p><p>Fontes e propostas estão separadas de resultados ainda não demonstrados. Esta revisão não iniciou a simulação nem executou inferência.</p><nav class="toc">${documents.map((file,index)=>`<a href="#chapter-${index}">${escape(file)}</a>`).join('')}</nav></section>${parts}<script src="${diagramScript}"></script></body></html>`;
fs.writeFileSync(output,html);
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--no-sandbox','--allow-file-access-from-files']});
 try{
  const context=await browser.newContext(),page=await context.newPage();
  const external=[];await page.route(/^https?:\/\//,route=>{external.push(route.request().url());return route.abort();});
  await page.goto(pathToFileURL(output).href,{waitUntil:'load'});
  const count=await page.evaluate(async()=>{
   mermaid.initialize({startOnLoad:false,securityLevel:'strict',theme:'neutral',flowchart:{htmlLabels:false,useMaxWidth:true},themeVariables:{fontFamily:'Arial',fontSize:'14px'}});
   await mermaid.run({querySelector:'.mermaid'});
   return document.querySelectorAll('.mermaid svg').length;
  });
  if(external.length)throw new Error('Unexpected external report resource request');
  await page.evaluate(()=>document.querySelectorAll('script').forEach(node=>node.remove()));
  fs.writeFileSync(output,await page.content());
  await page.pdf({path:path.join(folder,'relatorio.pdf'),format:'A4',printBackground:true,displayHeaderFooter:true,
   headerTemplate:'<span></span>',footerTemplate:'<div style="width:100%;text-align:center;font:9px Arial;color:#48655b">NARA · revisão de código e pesquisa · <span class="pageNumber"></span>/<span class="totalPages"></span></div>'});
  console.log(`Relatório HTML/PDF gerado localmente; ${count} diagramas SVG incorporados; sem recursos de rede.`);
 }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
