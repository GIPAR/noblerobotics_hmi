"""Import the user's complete selection prototype without its embedded demo assets.

Platforms, panorama, camera, lighting, carousel and upload dialog come from the
approved HTML. Integration only replaces demo initialization/registration.
"""
from pathlib import Path
import json
import hashlib
import re
import sys
from panorama_asset import panorama_provenance, strip_private_metadata

ROOT = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'Downloads/Menu_de_seleção_3D.html'
html = source.read_text()
folder = ROOT / 'frontend/public/assets/selection'
folder.mkdir(parents=True, exist_ok=True)
css = re.search(r'<style>(.*?)</style>', html, re.S).group(1)
script = re.search(r'<script>\s*(.*?)</script>', html, re.S).group(1)
script = re.sub(r'const DEMOS\s*=.*?;\n', 'const DEMOS = []; // Demo assets are not registered robots.\n', script, count=1)
# Preserve the full-resolution photograph's image data. The embedded JPEG is
# only a small preview. Strip private metadata without decoding/re-encoding.
panorama_source = Path(sys.argv[2]) if len(sys.argv) > 2 else source.parent/'IMG_5593.jpeg'
if not panorama_source.is_file():
    raise FileNotFoundError(f'Full-resolution panorama missing: {panorama_source}')
panorama_original = panorama_source.read_bytes()
panorama_bytes = strip_private_metadata(panorama_original)
panorama_sha = hashlib.sha256(panorama_bytes).hexdigest()
provenance = panorama_provenance(panorama_source, panorama_original, panorama_bytes)
(folder/'lab_panorama.jpg').write_bytes(panorama_bytes)
(folder/'lab_panorama.jpg.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+'\n')
css = re.sub(r',url\(data:image/jpeg;base64,[A-Za-z0-9+/=]+\) 50% 100%/auto 118% no-repeat', '', css)
css = css.replace('url(lab_panorama.jpg)', f'url(lab_panorama.jpg?v={panorama_sha[:16]})')
# Make the reflected model readable against the photograph while keeping the
# transparent floor and the original planar-reflection geometry.
script = script.replace('base.a*0.26', 'base.a*0.50')
# The source's sine returns the same background for both settled platforms when
# there is one registered robot plus +. Keep a distinct, continuous photo position.
script = script.replace('50+40*Math.sin(2*Math.PI*((((pos%n)+n)%n)/n))',
    'n===2?50+20*(1-Math.cos(Math.PI*pos)):50+40*Math.sin(2*Math.PI*((((pos%n)+n)%n)/n))')
script = script.replace("const n=(m.name||'').toLowerCase();", "if(m.userData.urdfMaterial)return m; // Preserve authoritative robot material.\n      const n=(m.name||'').toLowerCase();")
script = script.replace('{ const px_=', 'if(n){ const px_=', 1)
script = script.replace('if(select)goTo(items.indexOf(rec)); else ui();', 'if(select)goTo(items.indexOf(rec)); else ui(); return rec;')
# Reuse every original importer, including URDF + support meshes. Prepare a model
# for persistent GLB export instead of creating an anonymous, temporary platform.
script = script.replace('const label=f=>opt.name||f.name.replace(/\\.[^.]+$/,\'\'), names=[];', 'const label=f=>opt.name||f.name.replace(/\\.[^.]+$/,\'\'), names=[], models=[];')
script = script.replace('addItem(nm,fit(zup(await buildURDF(await f.text(),getMesh))),opt.select!==false);names.push(nm);', 'const model=zup(await buildURDF(await f.text(),getMesh)); models.push(model); if(!opt.prepare)addItem(nm,fit(model),opt.select!==false);names.push(nm);')
script = script.replace('addItem(nm,fit(e===\'stl\'||e===\'obj\'?zup(o.clone()):o),opt.select!==false);names.push(nm);', "const model=e==='stl'||e==='obj'?zup(o.clone()):o; models.push(model); if(!opt.prepare)addItem(nm,fit(model),opt.select!==false);names.push(nm);")
script = script.replace('return {ok:true,names};', 'return {ok:true,names,models};')
script = script.replace('if(!modalOpen()){lastFocus=document.activeElement;modal.hidden=false;}', "if(!window.NaraSelection.isAdmin())return;\n  if(!modalOpen()){lastFocus=document.activeElement;window.NaraSelection.resetForm();modal.hidden=false;document.getElementById('ui').inert=true;}")
script = script.replace("modal.hidden=true; fmodel.value=''; formFiles=[];", "modal.hidden=true; document.getElementById('ui').inert=false; fmodel.value=''; formFiles=[];")
script = script.replace("if(!busy)ferr.textContent=(!a&&formFiles.length)?'Nenhuma malha encontrada. Inclua um .urdf, .glb, .gltf, .dae, .obj ou .stl.':'';", "if(!busy&&!a&&formFiles.length)ferr.textContent='Nenhuma malha encontrada. Inclua um .urdf, .glb, .gltf, .dae, .obj ou .stl.';")
script = script.replace('fsub.disabled=!a||busy;', "fsub.disabled=busy||(!a&&formFiles.length>0); window.NaraSelection.fileState(a);")
script = script.replace('if(busy||!analyse(formFiles))return;', 'if(busy||(!analyse(formFiles)&&formFiles.length)||!form.reportValidity())return;')
script = script.replace('const files=formFiles, r=await addFiles(files,{select:true});', 'const files=formFiles, r=await window.NaraSelection.register(files,addFiles);')
script = script.replace("if(r.ok){closeForm(); window.dispatchEvent(new CustomEvent('model-added',{detail:{names:r.names,files}}));}", 'if(r.ok){closeForm();}')
script = script.replace("addEventListener('dragover',e=>{e.preventDefault();if(!modalOpen())document.body.classList.add('drop');});", "addEventListener('dragover',e=>{e.preventDefault();if(window.NaraSelection.isAdmin()&&!modalOpen())document.body.classList.add('drop');});")
script = script.replace("e.preventDefault();document.body.classList.remove('drop');\n  const ents=", "e.preventDefault();document.body.classList.remove('drop'); if(!window.NaraSelection.isAdmin())return;\n  const ents=")
script = script.replace("hintEl.textContent=add?'Enter ou clique para adicionar um modelo':'setas, arraste ou clique nos lados';", "hintEl.textContent=add?'Enter ou clique para adicionar um modelo':'setas, arraste ou clique nos lados · Enter para controlar';\n  document.getElementById('name').disabled=!n; window.NaraSelection.selectionChanged(n?items[k]:null);")
keyboard_start = script.index("addEventListener('keydown',e=>{")
keyboard_end = script.index('});', keyboard_start) + 3
script = script[:keyboard_start] + """addEventListener('keydown',e=>{
  if(e.defaultPrevented||e.isComposing)return;
  if(modalOpen()){if(e.key==='Escape'){e.preventDefault();closeForm();}else window.NaraSelection.trapFocus(e);return;}
  if(e.ctrlKey||e.metaKey||e.altKey||e.target?.closest?.('input,textarea,select,[contenteditable]'))return;
  const key=e.key.toLowerCase();
  if(key==='arrowright'||key==='d'){e.preventDefault();go(1);}
  else if(key==='arrowleft'||key==='a'){e.preventDefault();go(-1);}
  else if((key==='enter'||key===' ')&&e.target===document.body){e.preventDefault();if(!e.repeat)activate();}
});""" + script[keyboard_end:]
script = script.replace("if(items[k].add&&k===((target%n)+n)%n)openPicker();else goTo(k);", "if(k===((target%n)+n)%n)activate();else goTo(k);")
# Keep the complete original carousel loop, replace its demo-only startup.
start = script.index('/* ---------- início ---------- */')
end = script.index('const bgEl=', start)
script = script[:start] + '''/* ---------- persisted robot profiles ---------- */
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

''' + script[end:]
(folder/'prototype.css').write_text(css.strip()+'\n')
(folder/'prototype.js').write_text(script+'\n')
# Keep original page markup and modal. Integration appends ROS fields exactly at
# the placeholder the author included for future configuration.
html = re.sub(r'<link rel="stylesheet" href="https://fonts.googleapis.com[^>]+>', '<link rel="stylesheet" href="vendor/rajdhani.css">', html)
html = re.sub(r'<style>.*?</style>', '<link rel="stylesheet" href="prototype.css">\n<link rel="stylesheet" href="integration.css">', html, count=1, flags=re.S)
html = re.sub(r'<div id="credits">.*?</div>', '<button id="logout" type="button">Sair</button>', html, count=1, flags=re.S)
html = html.replace('<div id="mid"><div id="idx"></div><div id="name"></div><div id="dots">', '<div id="mid" aria-live="polite"><div id="idx"></div><button id="name" type="button"></button><div id="dots" aria-hidden="true">')
html = html.replace(' tabindex="-1" novalidate', ' tabindex="-1"')
html = html.replace('<input id="fmodel" type="file" multiple>', '<input id="fmodel" type="file" multiple accept=".urdf,.glb,.gltf,.dae,.obj,.stl,.bin,.png,.jpg,.jpeg,.webp" aria-label="Modelo 3D">')
html = html.replace('    <!-- campos futuros (tópicos ROS2 etc.) entram aqui, como novos <div class="field"> -->', '    <div id="robot-fields"></div>')
html = re.sub(r'<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/[^>]+/([^/]+)"></script>', r'<script src="vendor/\1"></script>', html)
html = re.sub(r'<script>\s*.*?</script>', '<script src="vendor/GLTFExporter.js"></script>\n<script src="integration.js"></script>\n<script src="prototype.js"></script>', html, count=1, flags=re.S)
html = html.replace('<body>', '<body tabindex="-1">\n<!-- THESIS: Use the complete user-approved panorama selection, with registered robots.\nOWN-WORLD: Rajdhani, orange rings, cylindrical platforms and the GIPAR photograph.\nSTORY: Select a robot; administrators register through the in-scene plus platform.\nFIRST VIEWPORT: Authored full-screen panorama and carousel, native bottom controls.\nFORM: Assigned HTML, seed approved-menu-panorama-20261007; source camera and lighting.\nFINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance\n-->')
(folder/'index.html').write_text(html)
(folder/'SOURCE.md').write_text(f'''# Approved source

Imported from `{source.name}`. SHA-256: `{hashlib.sha256(source.read_bytes()).hexdigest()}`.

The original file is untouched. Its CSS, panorama treatment, 30-degree camera,
studio lighting, planar reflection, platform geometry, model importers,
fitting and circular carousel are reused with Three.js r128. The panorama follows the carousel; a two-platform case receives a distinct
settled background position. The photo is wide (16366 × 3736), not a full
360-degree equirectangular environment or a reconstructed room.

`lab_panorama.jpg` preserves the image data and decoded pixels from
`{panorama_source.name}`. Private APP1 (EXIF/XMP), APP13 (IPTC) and COM metadata
was removed on 2026-10-16 without re-encoding or changing quantization, color,
ICC profiles, entropy-coded scans or resolution.
Source: {len(panorama_original):,} bytes, SHA-256 `{provenance['source_sha256']}`.
Distributed asset: {len(panorama_bytes):,} bytes, SHA-256 `{panorama_sha}`.
The HTML's 465 KB embedded preview is not used. The user-supplied original is
untouched; no resizing or AI-generated substitution occurs.
`lab_panorama.jpg.json` records separate source/asset hashes and metadata cleanup.
`tools/panorama_asset.py` repeats the cleanup whenever the prototype is imported.
The transparent planar reflection
uses alpha × 0.50 to keep the silver NARA visible against the photographed floor.

NARA colors come from URDF materials and bypass generic wheel enhancement.
The embedded demo models are omitted; actual registry profiles supply the platforms.

Integration adaptations: role-gated + slot; persistent registration with ROS
fields in the author's placeholder; activation of a selected robot; local
Three.js/font assets; focus trap; parent integration; an empty-carousel guard; cache-versioned assets.
`tools/build_selection_revision.py` versions the iframe and all its local CSS/scripts
before every frontend build; the panorama URL also includes its content hash.

Regenerate base files with `python3 tools/import_selection_prototype.py`.
`integration.js` and `integration.css` are maintained separately.
Third-party Three.js license: `vendor/LICENSE`; Rajdhani: `vendor/Rajdhani-OFL.txt`.
''')
print('Imported approved panorama HTML, using the full-resolution photograph and readable reflection.')
