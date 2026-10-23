const fs=require('node:fs');const path=require('node:path');
const {chromium}=require('../../tools/playwright.cjs');
(async()=>{
  const docs=path.resolve(__dirname,'../../docs');
  const e=JSON.parse(fs.readFileSync(path.join(docs,'evidence/integration.json'),'utf8'));
  const b=JSON.parse(fs.readFileSync(path.join(docs,'evidence/browser.json'),'utf8'));
  const rows=e.models.map(m=>`<tr><td>${m.model}</td><td>${m.latency_s??'—'} s</td><td>${m.proposals??'—'}</td><td>${m.objects_added??0}</td><td>${m.model.startsWith('moondream')?'Rótulos incompatíveis com a cena; aceitação geométrica não certifica semântica.':'Propostas rejeitadas pelos critérios geométricos.'}</td></tr>`).join('');
  const result=`<table><tr><th>Modelo</th><th>Tempo total</th><th>Propostas</th><th>Aceitas geometricamente</th><th>Interpretação</th></tr>${rows}</table><p>Ensaio de movimento: ${e.motion.distance_odom_m.toFixed(3)} m segundo a odometria; bloqueio de movimento travado: HTTP ${e.motion.latched_motion_http}. Mapa ao final: ${e.map.voxel_count.toLocaleString('pt-BR')} voxels, ${e.map.frames} fusões; voxel de ${e.map.voxel_m} m. Navegador: ${b.errors.length} erros JavaScript; rolagem horizontal desktop=${b.desktop.overflow}, celular=${b.mobile.overflow}.</p>`;
  const source=path.join(docs,'relatorio-nara-mapeamento-3d.html');
  const rendered=fs.readFileSync(source,'utf8').replace('{{MEASURED_RESULTS}}',result);
  const temp=path.join(docs,'relatorio-nara-mapeamento-3d.rendered.html');fs.writeFileSync(temp,rendered);
  const browser=await chromium.launch({headless:true,args:['--no-sandbox']});const page=await browser.newPage();
  await page.goto('file://'+temp,{waitUntil:'load'});
  await page.evaluate(()=>Promise.all([...document.images].map(i=>i.decode().catch(()=>{}))));
  const missing=await page.evaluate(()=>[...document.images].filter(i=>!i.naturalWidth).map(i=>i.src));if(missing.length)throw Error('Figuras indisponíveis: '+missing.join(', '));
  await page.pdf({path:path.join(docs,'relatorio-nara-mapeamento-3d.pdf'),printBackground:true,preferCSSPageSize:true,displayHeaderFooter:true,
    headerTemplate:'<div></div>',footerTemplate:'<div style="width:100%;font:9px Arial;color:#64748b;padding:0 17mm;display:flex;justify-content:space-between"><span>NARA · Relatório técnico PIBIC · 26/09/2026</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>'});
  await browser.close();console.log('PDF criado em '+path.join(docs,'relatorio-nara-mapeamento-3d.pdf'));
})().catch(e=>{console.error(e);process.exit(1)});
