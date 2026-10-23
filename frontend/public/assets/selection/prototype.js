(function(){
"use strict";
const DEMOS = []; // Demo assets are not registered robots.
/* Servindo por http (python -m http.server), liste aqui e os demos somem:
   const MODELOS=[{nome:'Meu robô',url:'models/robo/robo.urdf'}]  (URDF/GLB/DAE/OBJ/STL) */
const MODELOS=[];

const say=t=>{document.getElementById('status').textContent=t;};
addEventListener('error',e=>say('Erro: '+e.message));

const TOP=.22, R=16, STEP=.295, BG=0xeef1f5;
const lin=c=>new THREE.Color(c).convertSRGBToLinear();
const M=(c,o)=>new THREE.MeshStandardMaterial(Object.assign({color:lin(c),roughness:.4,metalness:.2},o||{}));
const gray=()=>{const m=M(0xc3cad4,{roughness:.42,metalness:.2});m.userData.def=true;return m;};

/* ---------- renderer / cena ---------- */
const canvas=document.getElementById('c');
const renderer=new THREE.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:'high-performance'});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.outputEncoding=THREE.sRGBEncoding;
renderer.toneMapping=THREE.ACESFilmicToneMapping; renderer.toneMappingExposure=1.05;
renderer.shadowMap.enabled=true; renderer.shadowMap.type=THREE.PCFSoftShadowMap;
const scene=new THREE.Scene();
/* fundo agora é a foto do laboratório (#bg); canvas transparente */
renderer.setClearColor(0x000000,0);
 // r128: fog é misturado após o encoding, então vai em sRGB direto
const camera=new THREE.PerspectiveCamera(30,1,1,220);

// ambiente de estúdio: softboxes para reflexos limpos na pintura e no metal
const es=new THREE.Scene(); es.background=new THREE.Color(0x7c8796);
[[16,12,0,11,-2,6],[2.2,9,-9,4.5,0,9],[2.2,9,9,4.5,0,9],[18,3.5,0,3.2,-10,4],[12,2,0,.8,10,2.2]].forEach(([w,h,x,y,z,i])=>{
  const m=new THREE.Mesh(new THREE.PlaneGeometry(w,h),new THREE.MeshBasicMaterial({color:new THREE.Color(i,i,i),side:THREE.DoubleSide}));
  m.position.set(x,y,z); m.lookAt(0,1,0); es.add(m);
});
const pm=new THREE.PMREMGenerator(renderer);
scene.environment=pm.fromScene(es,.03).texture; pm.dispose();

const key=new THREE.DirectionalLight(0xffffff,.8);
key.position.set(5,14,8); key.castShadow=true;
key.shadow.mapSize.set(2048,2048);
Object.assign(key.shadow.camera,{left:-15,right:15,top:11,bottom:-11,near:2,far:40});
key.shadow.bias=-.0003; key.shadow.normalBias=.03; key.shadow.radius=5;
scene.add(key);

// piso: espelho + véu branco (reflexo sutil) + sombras
const FLOOR=new THREE.PlaneGeometry(240,240);
try{
  const mirror=new THREE.Reflector(FLOOR,{clipBias:.003,textureWidth:1600,textureHeight:1000});
  mirror.rotation.x=-Math.PI/2; mirror.material.toneMapped=false;
  const fs=mirror.material.fragmentShader, fs2=fs.replace(/(blendOverlay\(\s*base\.rgb,\s*color\s*\)\s*),\s*1\.0\s*\)/,'$1, base.a*0.50 )');
  if(fs2===fs||!mirror.getRenderTarget)throw new Error('Reflector incompatível');
  mirror.material.fragmentShader=fs2; mirror.material.transparent=true; mirror.material.depthWrite=false;
  mirror.getRenderTarget().texture.format=THREE.RGBAFormat;   // r128 cria o alvo sem canal alfa
  scene.add(mirror);
}catch(e){console.warn('sem reflexo',e);}
const flat=(mat,y,order)=>{const m=new THREE.Mesh(FLOOR,mat);m.rotation.x=-Math.PI/2;m.position.y=y;m.renderOrder=order;scene.add(m);return m;};
const po={polygonOffset:true,polygonOffsetFactor:-2,polygonOffsetUnits:-2};
const fade=(()=>{const c=document.createElement('canvas');c.width=c.height=256;const x=c.getContext('2d');
  const g=x.createRadialGradient(128,128,0,128,128,128);g.addColorStop(0,'#cccccc');g.addColorStop(.1,'#cccccc');g.addColorStop(.26,'#ffffff');
  x.fillStyle=g;x.fillRect(0,0,256,256);return new THREE.CanvasTexture(c);})();
flat(new THREE.MeshBasicMaterial(Object.assign({color:lin(0xf6f8fb),transparent:true,alphaMap:fade,depthWrite:false,toneMapped:false},po)),.002,1).visible=false; // véu branco removido: a foto aparece no piso
const shadowPlane=flat(new THREE.ShadowMaterial(Object.assign({opacity:.4,depthWrite:false},po)),.004,2);
shadowPlane.receiveShadow=true;
// trilho circular no chão (as plataformas ficam sobre ele)
const track=new THREE.Mesh(new THREE.RingGeometry(R-.025,R+.025,180),new THREE.MeshBasicMaterial(Object.assign({color:lin(0xc3cad4),transparent:true,opacity:.9,depthWrite:false,toneMapped:false},po)));
track.rotation.x=-Math.PI/2; track.position.set(0,.006,-R); track.renderOrder=2; scene.add(track);

const blob=(()=>{const c=document.createElement('canvas');c.width=c.height=128;const x=c.getContext('2d');
  const g=x.createRadialGradient(64,64,10,64,64,64);g.addColorStop(0,'rgba(0,0,0,.34)');g.addColorStop(.6,'rgba(0,0,0,.12)');g.addColorStop(1,'rgba(0,0,0,0)');
  x.fillStyle=g;x.fillRect(0,0,128,128);const t=new THREE.CanvasTexture(c);t.encoding=THREE.sRGBEncoding;return t;})();

/* ---------- itens ---------- */
const items=[]; let target=0,pos=0;
const DIM=lin(0xc3cad4), ACC=lin(0xff5a1f);
const maxAniso=renderer.capabilities.getMaxAnisotropy();

function enhance(root){ // acabamento PBR por nome de material
  root.traverse(o=>{
    if(!o.isMesh)return;
    o.castShadow=o.receiveShadow=true;
    const arr=[].concat(o.material), out=arr.map(m=>{
      if(m.map){m.map.encoding=THREE.sRGBEncoding;m.map.anisotropy=maxAniso;}
      if(m.userData.urdfMaterial)return m; // Preserve authoritative robot material.
      const n=(m.name||'').toLowerCase();
      if(/body|paint|carro/.test(n)&&m.isMeshStandardMaterial){
        const p=new THREE.MeshPhysicalMaterial({color:m.color.clone(),metalness:.35,roughness:.32,envMapIntensity:.6,clearcoat:1,clearcoatRoughness:.04});
        p.name=m.name;return p;}
      if(/glass|window|vidro/.test(n)){m.color.set(0x0a1118);m.metalness=.9;m.roughness=.06;m.transparent=true;m.opacity=.72;m.depthWrite=false;}
      else if(/tire|tyre|rubber|pneu/.test(n)){m.roughness=.9;m.metalness=0;}
      else if(/disk|rim|wheel|chrome|roda/.test(n)){m.metalness=.95;m.roughness=.22;m.color.setScalar(.8);}
      return m;});
    o.material=Array.isArray(o.material)?out:out[0];
  });
}
const glowTex=(()=>{const c=document.createElement('canvas');c.width=c.height=128;const x=c.getContext('2d');
  const g=x.createRadialGradient(64,64,0,64,64,64);g.addColorStop(0,'rgba(255,90,31,.6)');g.addColorStop(.5,'rgba(255,90,31,.16)');g.addColorStop(1,'rgba(255,90,31,0)');
  x.fillStyle=g;x.fillRect(0,0,128,128);const t=new THREE.CanvasTexture(c);t.encoding=THREE.sRGBEncoding;return t;})();
function platform(){
  const g=new THREE.Group();
  const base=new THREE.Mesh(new THREE.CylinderGeometry(2.05,2.1,.07,96),M(0x1b2330,{roughness:.45,metalness:.6})); base.position.y=.035;
  const disc=new THREE.Mesh(new THREE.CylinderGeometry(1.95,2,TOP-.07,96),M(0xfafbfc,{roughness:.22,metalness:0})); disc.position.y=.07+(TOP-.07)/2;
  const ring=new THREE.Mesh(new THREE.TorusGeometry(1.75,.028,12,160),new THREE.MeshBasicMaterial({color:DIM.clone(),toneMapped:false}));
  ring.rotation.x=Math.PI/2; ring.position.y=TOP+.003;
  [base,disc].forEach(m=>{m.castShadow=true;m.receiveShadow=true;});
  const ring2=new THREE.Mesh(new THREE.TorusGeometry(1.9,.012,8,160),new THREE.MeshBasicMaterial({color:DIM.clone(),toneMapped:false}));
  ring2.rotation.x=Math.PI/2; ring2.position.y=TOP+.003;
  const glow=new THREE.Mesh(new THREE.PlaneGeometry(8.5,8.5),new THREE.MeshBasicMaterial({map:glowTex,transparent:true,opacity:0,depthWrite:false,toneMapped:false,polygonOffset:true,polygonOffsetFactor:-3,polygonOffsetUnits:-3}));
  glow.rotation.x=-Math.PI/2; glow.position.y=.012; glow.renderOrder=2;
  g.add(base,disc,ring,ring2,glow); return {g,ring,ring2,glow};
}
function addItem(name,obj,select){
  const {g,ring,ring2,glow}=platform();
  const fp=obj.userData.fp||2.6;
  const sh=new THREE.Mesh(new THREE.PlaneGeometry(fp*1.25,fp*1.25),new THREE.MeshBasicMaterial({map:blob,transparent:true,depthWrite:false,opacity:.85,toneMapped:false}));
  sh.rotation.x=-Math.PI/2; sh.position.y=TOP+.004; sh.renderOrder=3;
  obj.position.y=TOP; enhance(obj);
  g.add(sh,obj); scene.add(g);
  const rec={name,g,obj,ring,ring2,glow}, at=items.findIndex(i=>i.add);   // modelos entram antes da plataforma "+"
  if(at<0)items.push(rec); else items.splice(at,0,rec);
  if(select)goTo(items.indexOf(rec)); else ui(); return rec;
}
const PLUS_DIM=lin(0x9aa5b4);
function makeAddSlot(){
  const {g,ring,ring2,glow}=platform();
  const mat=M(0x9aa5b4,{roughness:.35,metalness:.1}), plus=new THREE.Group();
  [[1.5,.3,.3],[.3,1.5,.3]].forEach(s=>{const m=new THREE.Mesh(new THREE.BoxGeometry(...s),mat);m.castShadow=true;plus.add(m);});
  plus.position.y=TOP+1.15; g.add(plus); scene.add(g);
  items.push({name:'Adicionar modelo',g,obj:plus,ring,ring2,glow,add:true,mat});
}
const openPicker=()=>openForm();
/* ---------- carregamento de modelos ---------- */
function crease(geo,ang){ // normais suaves só onde a aresta é suave (ângulo < ang)
  const g=geo.index?geo.toNonIndexed():geo, p=g.attributes.position.array, n=p.length/9;
  const key=i=>Math.round(p[i]*1e4)+','+Math.round(p[i+1]*1e4)+','+Math.round(p[i+2]*1e4);
  const fn=new Float32Array(n*3), map=new Map(), a=new THREE.Vector3(), b=new THREE.Vector3(), c=new THREE.Vector3();
  for(let f=0;f<n;f++){
    a.fromArray(p,f*9); b.fromArray(p,f*9+3); c.fromArray(p,f*9+6); b.sub(a); c.sub(a); b.cross(c); b.toArray(fn,f*3);
    for(let k=0;k<3;k++){const kk=key(f*9+k*3);let l=map.get(kk);if(!l)map.set(kk,l=[]);l.push(f);}
  }
  const out=new Float32Array(n*9), cs=Math.cos(ang), t=new THREE.Vector3(), s=new THREE.Vector3(), m=new THREE.Vector3();
  for(let f=0;f<n;f++){
    t.fromArray(fn,f*3); const tl=t.length()||1;
    for(let k=0;k<3;k++){
      m.set(0,0,0);
      for(const q of map.get(key(f*9+k*3))){s.fromArray(fn,q*3);const sl=s.length()||1;if(t.dot(s)/(tl*sl)>=cs)m.add(s);}
      m.normalize().toArray(out,f*9+k*3);
    }
  }
  g.setAttribute('normal',new THREE.BufferAttribute(out,3)); return g;
}
function loadUrl(ext,url,mgr){
  return new Promise((ok,er)=>{
    if(ext==='glb'||ext==='gltf')new THREE.GLTFLoader(mgr).load(url,g=>ok(g.scene),undefined,er);
    else if(ext==='dae')new THREE.ColladaLoader(mgr).load(url,c=>ok(c.scene),undefined,er);
    else if(ext==='obj')new THREE.OBJLoader(mgr).load(url,o=>ok(prepOBJ(o)),undefined,er);
    else new THREE.STLLoader(mgr).load(url,geo=>ok(new THREE.Mesh(crease(geo,.6),gray())),undefined,er);
  });
}
const prepOBJ=o=>{o.traverse(m=>{if(m.isMesh){m.geometry=crease(m.geometry,.6);m.material=gray();}});return o;};
async function loadFile(ext,f,mgr){ // interpreta os bytes direto: não depende de fetch/XHR (CSP do artefato bloqueia blob:)
  if(ext==='stl')return new THREE.Mesh(crease(new THREE.STLLoader().parse(await f.arrayBuffer()),.6),gray());
  if(ext==='obj')return prepOBJ(new THREE.OBJLoader().parse(await f.text()));
  if(ext==='dae')return new THREE.ColladaLoader(mgr).parse(await f.text(),'').scene;
  const data=ext==='gltf'?await f.text():await f.arrayBuffer();
  return new Promise((ok,er)=>new THREE.GLTFLoader(mgr).parse(data,'',g=>ok(g.scene),er));
}
const loadMesh=(ext,src,mgr)=>typeof src==='string'?loadUrl(ext,src,mgr):loadFile(ext,src,mgr);
const zup=o=>{const w=new THREE.Group();w.add(o);w.rotation.x=-Math.PI/2;return w;}; // Z-up (robótica) -> Y-up
function fit(root){
  const box=new THREE.Box3().setFromObject(root), s=box.getSize(new THREE.Vector3());
  const k=Math.min(2.4/s.y,3.5/Math.max(s.x,s.z));
  root.scale.multiplyScalar(k);
  box.setFromObject(root); const c=box.getCenter(new THREE.Vector3()), z=box.getSize(new THREE.Vector3());
  root.position.set(root.position.x-c.x,root.position.y-box.min.y,root.position.z-c.z);
  const pivot=new THREE.Group(); pivot.add(root); pivot.userData.fp=Math.max(z.x,z.z); return pivot;
}

async function buildURDF(txt,getMesh){
  const robot=new DOMParser().parseFromString(txt,'text/xml').getElementsByTagName('robot')[0];
  if(!robot)throw new Error('URDF inválido');
  const kids=[...robot.children], named={};
  kids.filter(k=>k.tagName==='material').forEach(m=>{const c=m.getElementsByTagName('color')[0];if(c)named[m.getAttribute('name')]=c.getAttribute('rgba');});
  const vec=(el,a,d)=>((el&&el.getAttribute(a))||d).trim().split(/\s+/).map(Number);
  const pose=(g,o)=>{const p=vec(o,'xyz','0 0 0'),r=vec(o,'rpy','0 0 0');g.position.set(p[0],p[1],p[2]);g.rotation.set(r[0],r[1],r[2],'ZYX');};
  const L={};
  for(const l of kids.filter(k=>k.tagName==='link')){
    const g=new THREE.Group(); L[l.getAttribute('name')]=g;
    for(const v of [...l.children].filter(k=>k.tagName==='visual')){
      const sh=(v.getElementsByTagName('geometry')[0]||{}).firstElementChild; if(!sh)continue;
      const holder=new THREE.Group(); pose(holder,[...v.children].find(k=>k.tagName==='origin'));
      const mt=v.getElementsByTagName('material')[0]; let rgba=null;
      if(mt){const c=mt.getElementsByTagName('color')[0];rgba=c?c.getAttribute('rgba'):named[mt.getAttribute('name')];}
      let o, t=sh.tagName;
      if(t==='mesh'){o=(await getMesh(sh.getAttribute('filename'))).clone(); const s=vec(sh,'scale','1 1 1'); o.scale.set(s[0],s[1],s[2]);}
      else if(t==='box'){const s=vec(sh,'size','1 1 1');o=new THREE.Mesh(new THREE.BoxGeometry(s[0],s[1],s[2]),gray());}
      else if(t==='cylinder'){const r=+sh.getAttribute('radius'),h=+sh.getAttribute('length');const gm=new THREE.CylinderGeometry(r,r,h,48);gm.rotateX(Math.PI/2);o=new THREE.Mesh(gm,gray());}
      else if(t==='sphere'){o=new THREE.Mesh(new THREE.SphereGeometry(+sh.getAttribute('radius'),48,32),gray());}
      else continue;
      if(rgba){const q=rgba.trim().split(/\s+/).map(Number);const col=new THREE.Color(q[0],q[1],q[2]).convertSRGBToLinear();
        o.traverse(m=>{if(m.isMesh&&m.material.userData.def){m.material=gray();m.material.color.copy(col);}});}
      holder.add(o); g.add(holder);
    }
  }
  const child=new Set();
  for(const j of kids.filter(k=>k.tagName==='joint')){
    const p=j.getElementsByTagName('parent')[0].getAttribute('link'), c=j.getElementsByTagName('child')[0].getAttribute('link');
    if(!L[p]||!L[c])continue;
    pose(L[c],[...j.children].find(k=>k.tagName==='origin')); L[p].add(L[c]); child.add(c); // juntas na posição zero
  }
  const root=new THREE.Group();
  Object.keys(L).filter(n=>!child.has(n)).forEach(n=>root.add(L[n]));
  return root;
}

async function addFiles(files,opt){
  opt=opt||{}; files=[...files]; const map={}, fm={}, cache={};
  files.forEach(f=>{map[f.name.toLowerCase()]=URL.createObjectURL(f);fm[f.name.toLowerCase()]=f;}); // blob só para texturas
  const base=u=>decodeURIComponent(u.split('?')[0].split('/').pop()).toLowerCase();
  const mgr=new THREE.LoadingManager(); mgr.setURLModifier(u=>map[base(u)]||u);
  const ext=n=>n.split('.').pop().toLowerCase();
  const getMesh=async fn=>{const b=base(fn);if(!fm[b])throw new Error('malha ausente: '+b);return cache[b]||(cache[b]=await loadMesh(ext(b),fm[b],mgr));};
  const urdfs=files.filter(f=>/\.urdf$/i.test(f.name));
  const meshes=files.filter(f=>/\.(glb|gltf|dae|obj|stl)$/i.test(f.name));
  if(!urdfs.length&&!meshes.length)return {ok:false,error:'Nenhuma malha encontrada. Inclua um .urdf, .glb, .gltf, .dae, .obj ou .stl.'};
  const label=f=>opt.name||f.name.replace(/\.[^.]+$/,''), names=[], models=[];
  try{
    if(urdfs.length){
      for(const f of urdfs){const nm=label(f);const model=zup(await buildURDF(await f.text(),getMesh)); models.push(model); if(!opt.prepare)addItem(nm,fit(model),opt.select!==false);names.push(nm);}
    }else{
      for(const f of meshes){
        const e=ext(f.name), o=await getMesh(f.name), nm=label(f);
        const model=e==='stl'||e==='obj'?zup(o.clone()):o; models.push(model); if(!opt.prepare)addItem(nm,fit(model),opt.select!==false);names.push(nm);
      }
    }
    return {ok:true,names,models};
  }catch(e){console.error(e);return {ok:false,error:'Falha ao carregar: '+(e&&e.message?e.message:'arquivo ilegível ou formato não suportado')};}
}
async function walk(en,out){
  if(en.isFile)out.push(await new Promise(r=>en.file(r)));
  else{const rd=en.createReader();let b;do{b=await new Promise(r=>rd.readEntries(r));for(const e of b)await walk(e,out);}while(b.length);}
}
/* ---------- formulário "Adicionar modelo" ---------- */
const modal=document.getElementById('modal'), form=document.getElementById('form'), fmodel=document.getElementById('fmodel');
const dropEl=document.getElementById('drop'), t1=document.getElementById('dropT1'), t2=document.getElementById('dropT2');
const ferr=document.getElementById('ferr'), fsub=document.getElementById('fsubmit');
let formFiles=[], busy=false, lastFocus=null;
const modalOpen=()=>!modal.hidden;
function analyse(files){
  const main=files.find(f=>/\.urdf$/i.test(f.name))||files.find(f=>/\.(glb|gltf|dae|obj|stl)$/i.test(f.name));
  return main?{main,kind:main.name.split('.').pop().toUpperCase(),extra:files.length-1}:null;
}
function renderForm(){
  const a=analyse(formFiles);
  dropEl.classList.toggle('has',!!a);
  if(a){
    t1.textContent=a.main.name;
    t2.textContent=a.kind+(a.extra?' · +'+a.extra+(a.extra>1?' arquivos de apoio':' arquivo de apoio'):'')+' · clique para trocar';
  }else{t1.textContent='Escolher arquivos';t2.textContent='ou arraste aqui · .urdf .glb .gltf .dae .obj .stl';}
  if(!busy&&!a&&formFiles.length)ferr.textContent='Nenhuma malha encontrada. Inclua um .urdf, .glb, .gltf, .dae, .obj ou .stl.';
  fsub.disabled=busy||(!a&&formFiles.length>0); window.NaraSelection.fileState(a);
}
function setFiles(files){formFiles=[...files];renderForm();}
function openForm(files){
  if(!window.NaraSelection.isAdmin())return;
  if(!modalOpen()){lastFocus=document.activeElement;window.NaraSelection.resetForm();modal.hidden=false;document.getElementById('ui').inert=true;}
  setFiles(files||[]); form.focus();
}
function closeForm(){
  if(busy)return;
  modal.hidden=true; document.getElementById('ui').inert=false; fmodel.value=''; formFiles=[];
  if(lastFocus&&lastFocus.focus)lastFocus.focus();
}
fmodel.addEventListener('change',()=>setFiles(fmodel.files));
document.getElementById('fclose').onclick=closeForm;
document.getElementById('fcancel').onclick=closeForm;
modal.addEventListener('pointerdown',e=>{if(e.target===modal)closeForm();});
form.addEventListener('submit',async e=>{
  e.preventDefault();
  if(busy||(!analyse(formFiles)&&formFiles.length)||!form.reportValidity())return;
  busy=true; fsub.textContent='Carregando…'; fsub.disabled=true; ferr.textContent='';
  const files=formFiles, r=await window.NaraSelection.register(files,addFiles);
  busy=false; fsub.textContent='Adicionar';
  if(r.ok){closeForm();}
  else{ferr.textContent=r.error; renderForm();}
});
['dragenter','dragover'].forEach(ev=>dropEl.addEventListener(ev,()=>dropEl.classList.add('over')));
['dragleave','drop'].forEach(ev=>dropEl.addEventListener(ev,()=>dropEl.classList.remove('over')));
// arrastar arquivos/pastas para a página abre o formulário já preenchido
addEventListener('dragover',e=>{e.preventDefault();if(window.NaraSelection.isAdmin()&&!modalOpen())document.body.classList.add('drop');});
addEventListener('dragleave',e=>{if(!e.relatedTarget)document.body.classList.remove('drop');});
addEventListener('drop',async e=>{
  e.preventDefault();document.body.classList.remove('drop'); if(!window.NaraSelection.isAdmin())return;
  const ents=[...e.dataTransfer.items].map(i=>i.webkitGetAsEntry&&i.webkitGetAsEntry()).filter(Boolean), out=[];
  for(const en of ents)await walk(en,out);
  if(out.length)openForm(out);
});

/* ---------- navegação ---------- */
const nameEl=document.getElementById('name'), dotsEl=document.getElementById('dots');
const hintEl=document.getElementById('hint'), idxEl=document.getElementById('idx'), pad=v=>String(v).padStart(2,'0');
function ui(){
  const n=items.length, k=n?((target%n)+n)%n:0, add=n&&items[k].add;
  nameEl.textContent=n?items[k].name:'';
  idxEl.textContent=!n?'':add?'NOVO':pad(k+1)+' / '+pad(items.filter(i=>!i.add).length);
  hintEl.textContent=add?'Enter ou clique para adicionar um modelo':'setas, arraste ou clique nos lados · Enter para controlar';
  document.getElementById('name').disabled=!n; window.NaraSelection.selectionChanged(n?items[k]:null);
  dotsEl.replaceChildren(...items.map((it,i)=>{const s=document.createElement('span');s.className=(i===k?'on ':'')+(it.add?'add':'');return s;}));
}
function go(s){if(items.length){target+=s;ui();}}
function goTo(idx){const n=items.length;let d=(((idx-target)%n)+n)%n;if(d>n/2)d-=n;target+=d;ui();}
document.getElementById('prev').onclick=()=>go(-1);
document.getElementById('next').onclick=()=>go(1);
addEventListener('keydown',e=>{
  if(e.defaultPrevented||e.isComposing)return;
  if(modalOpen()){if(e.key==='Escape'){e.preventDefault();closeForm();}else window.NaraSelection.trapFocus(e);return;}
  if(e.ctrlKey||e.metaKey||e.altKey||e.target?.closest?.('input,textarea,select,[contenteditable]'))return;
  const key=e.key.toLowerCase();
  if(key==='arrowright'||key==='d'){e.preventDefault();go(1);}
  else if(key==='arrowleft'||key==='a'){e.preventDefault();go(-1);}
  else if((key==='enter'||key===' ')&&e.target===document.body){e.preventDefault();if(!e.repeat)activate();}
});
let lock=0;
addEventListener('wheel',e=>{if(modalOpen())return;const t=performance.now();if(t-lock>250){go(Math.sign(e.deltaY||e.deltaX));lock=t;}},{passive:true});

let dx0=0,dy0=0;
const ray=new THREE.Raycaster(), mouse=new THREE.Vector2();
canvas.addEventListener('pointerdown',e=>{dx0=e.clientX;dy0=e.clientY;canvas.setPointerCapture(e.pointerId);canvas.style.cursor='grabbing';});
canvas.addEventListener('pointerup',e=>{
  canvas.style.cursor='grab';
  const dx=e.clientX-dx0, dy=e.clientY-dy0;
  if(Math.abs(dx)>50&&Math.abs(dx)>Math.abs(dy)){go(dx>0?-1:1);return;}
  if(Math.hypot(dx,dy)<8&&items.length){
    mouse.set(e.clientX/innerWidth*2-1,-(e.clientY/innerHeight)*2+1);
    ray.setFromCamera(mouse,camera);
    const hit=ray.intersectObjects(items.map(i=>i.g),true)[0];
    if(hit){const k=items.findIndex(i=>{let o=hit.object;while(o){if(o===i.g)return true;o=o.parent;}return false;});if(k>=0){const n=items.length;if(k===((target%n)+n)%n)activate();else goTo(k);}}
  }
});

const cam={y:2,z:14}; let cx=0,cy=0,px=0,py=0;
addEventListener('pointermove',e=>{if(e.pointerType==='mouse'){px=e.clientX/innerWidth*2-1;py=-(e.clientY/innerHeight*2-1);}});
function resize(){
  const w=innerWidth,h=innerHeight,a=w/h;
  renderer.setSize(w,h,false);
  camera.aspect=a;
  const t=Math.tan(THREE.MathUtils.degToRad(camera.fov/2));
  const dist=Math.min(Math.max((a<1?4.6:6.6)/(t*a),12.5),44);
  cam.y=dist*.1+.15; cam.z=dist;   // câmera baixa
  camera.position.set(cx,cam.y+cy,cam.z); camera.lookAt(0,1.05,0);
  camera.updateProjectionMatrix();
}
addEventListener('resize',resize); resize();

/* ---------- persisted robot profiles ---------- */
function activate(){
  const n=items.length;if(!n)return;
  const item=items[((target%n)+n)%n];
  if(item.add)openPicker();else window.NaraSelection.choose(item.id);
}
document.getElementById('name').onclick=activate;
async function addProfile(profile,select){
  const rec=addItem(profile.name,new THREE.Group(),select);rec.id=profile.id;
  ui();
  try{
    let root;
    if(profile.model_url==='builtin:nara'){
      const data=await window.NaraSelection.rpc('builtin');
      root=new THREE.Group();const links=new Map(data.links.map(l=>[l.name,new THREE.Group()]));
      data.joints.forEach(j=>{const p=links.get(j.parent),c=links.get(j.child);if(p&&c){c.position.fromArray(j.xyz);c.rotation.set(...j.rpy,'ZYX');p.add(c);}});
      for(const link of links.values())if(!link.parent)root.add(link);
      await Promise.all(data.links.flatMap(l=>l.visuals.map(async v=>{
        const geometry=await new Promise((ok,er)=>new THREE.STLLoader().load(v.url,ok,undefined,er));
        const material=M(0xb3b3b3,{metalness:.22,roughness:.6,envMapIntensity:.45});
        const rgba=v.rgba||[.7,.7,.7,1];material.color.setRGB(...rgba.slice(0,3)).convertSRGBToLinear();
        material.opacity=rgba[3];material.transparent=rgba[3]<1;material.userData.urdfMaterial=true;
        material.name=l.name;const mesh=new THREE.Mesh(geometry,material);mesh.scale.fromArray(v.scale);mesh.position.fromArray(v.xyz);mesh.rotation.set(...v.rpy,'ZYX');links.get(l.name).add(mesh);
      })));
    }else{
      const ext=new URL(profile.model_url,location.href).pathname.split('.').pop().toLowerCase();
      root=await loadMesh(ext,profile.model_url,THREE.DefaultLoadingManager);
    }
    const model=fit(profile.model_up==='z'?zup(root):root);enhance(model);model.position.y=TOP;
    rec.g.remove(rec.obj);rec.obj=model;rec.g.add(model);rec.ready=true;ui();
  }catch(e){rec.error='Não foi possível abrir o modelo de '+profile.name+'.';console.error(e);ui();}
  return rec;
}
window.SelectionPrototype={
  async initialize(data){
    if(data.isAdmin)makeAddSlot();
    await Promise.all(data.robots.map(profile=>addProfile(profile,false)));
    ui();
  },
  addProfile,go,goTo,
  getState:()=>({target,pos,items:items.map(it=>({id:it.id,name:it.name,add:!!it.add,ready:!!it.ready,position:it.g.position.toArray()})),camera:{fov:camera.fov,position:camera.position.toArray()},platform:{radius:2.05,height:TOP,trackRadius:R,step:STEP}})
};
window.NaraSelection.ready();

const bgEl=document.getElementById('bg'); let bgX=50;
const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
let last=performance.now();
(function loop(now){
  const dt=Math.min((now-last)/1000,.05); last=now;
  pos+=(target-pos)*(1-Math.exp(-dt*(still?20:5.5)));
  const n=items.length;
  if(n){ const px_=n===2?50+20*(1-Math.cos(Math.PI*pos)):50+40*Math.sin(2*Math.PI*((((pos%n)+n)%n)/n)); if(Math.abs(px_-bgX)>.02){bgX=px_;bgEl.style.backgroundPosition=bgX.toFixed(2)+'% 100%';} }
  items.forEach((it,i)=>{
    let d=(((i-pos)%n)+n)%n; if(d>n/2)d-=n;
    const a=Math.abs(d), th=d*STEP, f=Math.max(0,1-a);
    it.g.position.set(R*Math.sin(th),0,R*(Math.cos(th)-1));
    let k=1-Math.min(a,1)*.1;
    if(n<5&&a>1)k*=Math.min(1,Math.max(0,(n/2-a)/.5)); // evita "pulo" ao dar a volta quando há poucos itens
    it.g.visible=k>.01; it.g.scale.setScalar(Math.max(k,.001));
    it.ring.material.color.lerpColors(DIM,ACC,f);
    it.ring2.material.color.lerpColors(DIM,ACC,f*.7);
    it.glow.material.opacity=f*.95;
    if(it.add)it.mat.color.lerpColors(PLUS_DIM,ACC,f);
    if(!still)it.obj.rotation.y+=dt*(.25+f*.45);
  });
  if(!still){const q=Math.min(1,dt*3);cx+=(px*.9-cx)*q;cy+=(py*.35-cy)*q;}
  camera.position.set(cx,cam.y+cy,cam.z); camera.lookAt(0,1.05,0);
  renderer.render(scene,camera);
  requestAnimationFrame(loop);
})(last);
})();
