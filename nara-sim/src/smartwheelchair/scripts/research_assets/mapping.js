/* Extensão de pesquisa reutilizável: apenas APIs HTTP, sem estilo da HMI definitiva. */
(() => {
  const style = document.createElement('link');
  style.rel = 'stylesheet'; style.href = '/research-assets/mapping.css'; document.head.append(style);
  const toolbar = document.createElement('section');
  toolbar.className = 'research-toolbar'; toolbar.setAttribute('aria-label','Mapeamento RGB-D');
  toolbar.innerHTML = `
    <div class="research-title"><strong>Exploração da NARA</strong><span>Inicie um percurso para observar o ambiente e registrar objetos.</span></div>
    <label><input id="show-cloud" type="checkbox" checked> Nuvem RGB-D</label>
    <label><input id="hide-floor" type="checkbox" checked> Destacar móveis</label>
    <label><input id="show-slam" type="checkbox" checked> Mapa SLAM</label>
    <label><input id="show-reference" type="checkbox"> Referência do campus</label>
    <label for="vision-model">Modelo visual <select id="vision-model"><option value="">Carregando…</option></select></label>
    <label><input id="auto-vision" type="checkbox"> Observar enquanto navega</label>
    <button id="observe-scene" class="primary" disabled>Analisar cena</button>
    <button id="fit-map">Enquadrar mapa</button>
    <a href="/api/mapping/export.ply">Exportar PLY</a>
    <a href="/api/mapping/graph.json">Exportar marcos</a>
    <a href="/api/mapping/keyframe.npz">Salvar captura RGB-D</a>
    <button id="save-research-map">Salvar lugares e mapa</button>
    <button id="resume-control">Liberar controle</button>
    <div class="research-status"><span id="mapping-status" role="status" aria-live="polite">Aguardando sensores…</span><span id="mapping-stats">0 voxels · 0 marcos</span></div>
    <span id="exploration-status" role="status">Exploração ainda não iniciada.</span>`;
  document.querySelector('body>header').after(toolbar);
  const navPanel=document.createElement('details');navPanel.className='research-navigation';
  navPanel.innerHTML=`<summary>Navegação automática · Nav2</summary>
    <form id="nav-goal-form"><label>X (m)<input id="nav-x" type="number" step="0.1" value="1.3" required></label>
      <label>Y (m)<input id="nav-y" type="number" step="0.1" value="0" required></label>
      <label>Direção (°)<input id="nav-yaw" type="number" min="-180" max="180" value="0" required></label>
      <button id="nav-send" class="primary" disabled>Navegar até destino</button>
      <button id="nav-cancel" type="button">Cancelar e parar</button></form>
    <a href="/api/navigation/export.zip">Salvar mapa SLAM</a>
    <p id="nav-status" role="status" aria-live="polite">Aguardando mapa e servidor de navegação…</p>
    <small>Dê dois cliques no mapa para escolher um destino, ou informe as coordenadas. A área deve estar observada e livre para a cadeira.</small>`;
  toolbar.after(navPanel);
  const visionPanel=document.createElement('details');visionPanel.className='research-navigation';
  visionPanel.innerHTML='<summary>Visão frontal e decisões</summary><div class="research-visual-evidence"><div><p id="vision-description">Pergunte “o que você está vendo?” no chat para analisar a câmera frontal.</p><img id="vision-evidence" alt="Imagem enviada ao modelo visual no chat" hidden></div><figure id="grounding-evidence" hidden><canvas id="grounding-canvas" width="480" height="360" role="img" aria-label="Captura com regiões propostas pelo VLM"></canvas><figcaption id="grounding-caption"></figcaption></figure></div><p id="safety-explanation" role="status"></p><details><summary>Instrução gerada pelo LLM</summary><pre id="llm-decision" style="white-space:pre-wrap;overflow-wrap:anywhere">Nenhum comando interpretado nesta sessão.</pre></details>';
  navPanel.after(visionPanel);
  const memoryPanel=document.createElement('details');memoryPanel.className='research-navigation research-memory';
  memoryPanel.innerHTML='<summary id="memory-title">Cômodos e capturas observadas</summary><p>As fotos são associadas à posição da captura e às regiões do mapa observado. Pontos amarelos de investigação são consolidados após a síntese multivista. Portas exigem evidência visual e profundidade; acessibilidade permanece desconhecida.</p><div id="room-hypotheses"></div><details><summary>Fotos e posições das capturas</summary><div id="keyframe-history"></div></details><figure id="keyframe-preview" hidden><img id="keyframe-photo" alt="Imagem da captura selecionada" style="width:240px;max-width:100%"><figcaption id="keyframe-caption"></figcaption></figure>';
  visionPanel.after(memoryPanel);
  const proposalPanel=document.createElement('div');proposalPanel.hidden=true;
  proposalPanel.innerHTML='<p id="proposal-description"></p><button id="approve-proposal" class="primary" type="button">Confirmar destino sugerido</button>';
  navPanel.append(proposalPanel);
  let proposed=null;
  document.getElementById('approve-proposal').onclick=async()=>{
    if(!proposed)return;
    try{await api('/api/navigation/proposals/'+proposed.id+'/approve',{method:'POST'});message('Destino confirmado; Nav2 está planejando a trajetória.');}
    catch(error){message(error.message,true);}
  };
  const drawer=document.createElement('details'); drawer.className='research-objects';
  drawer.innerHTML='<summary>Marcos semânticos observados</summary><p>Os rótulos são propostas do VLM. Acessibilidade ainda não verificada.</p><div id="observed-objects"></div>';
  document.getElementById('three-container').append(drawer);
  // Um único lugar para operar; detalhes de pesquisa ficam nas abas laterais.
  const main=document.querySelector('main'),mapViewport=document.getElementById('three-container');
  const cameraDock=mapViewport.nextElementSibling;
  const oldBottom=main.lastElementChild,chatDock=oldBottom.children[0],graphDock=oldBottom.children[1];
  cameraDock.classList.add('research-camera');chatDock.classList.add('research-chat');
  const actionBar=document.createElement('div');actionBar.className='research-actions';
  const exploreButton=document.getElementById('btn-explore');actionBar.append(exploreButton);
  actionBar.insertAdjacentHTML('beforeend','<button id="reset-simulation" type="button" title="Volta ao corredor, inicia um novo mapa e arquiva as observações atuais"><i class="fa-solid fa-rotate-left" aria-hidden="true"></i> Resetar no corredor</button>');
  toolbar.querySelector('.research-title').after(actionBar);
  const operationLabel=document.createElement('span');operationLabel.id='operation-state';operationLabel.textContent='Conectando';toolbar.querySelector('.research-title').prepend(operationLabel);
  const notice=document.createElement('p');notice.id='operation-notice';notice.setAttribute('role','status');notice.hidden=true;toolbar.append(notice);
  const side=document.createElement('aside');side.className='research-sidebar';side.setAttribute('aria-label','Câmera e supervisão');
  const tabs=document.createElement('div');tabs.className='research-tabs';tabs.setAttribute('role','tablist');tabs.setAttribute('aria-label','Painéis de supervisão');
  const panes={};
  for(const [id,label] of [['chat','Conversar'],['observations','Observações'],['settings','Ajustes']]){
    const button=document.createElement('button');button.type='button';button.id='tab-'+id;button.textContent=label;button.setAttribute('role','tab');button.setAttribute('aria-controls','pane-'+id);
    const pane=document.createElement('section');pane.className='research-pane';pane.id='pane-'+id;pane.setAttribute('role','tabpanel');pane.setAttribute('aria-labelledby',button.id);panes[id]=pane;
    button.onclick=()=>activateTab(id);tabs.append(button);
  }
  function activateTab(id){
    for(const [key,pane] of Object.entries(panes)){
      pane.hidden=key!==id;const button=document.getElementById('tab-'+key);
      button.setAttribute('aria-selected',String(key===id));button.tabIndex=key===id?0:-1;
    }
  }
  tabs.addEventListener('keydown',event=>{
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;
    event.preventDefault();const buttons=[...tabs.children];let index=buttons.indexOf(document.activeElement);
    index=event.key==='Home'?0:event.key==='End'?buttons.length-1:(index+(event.key==='ArrowRight'?1:-1)+buttons.length)%buttons.length;
    buttons[index].click();buttons[index].focus();
  });
  side.append(cameraDock,tabs,...Object.values(panes));
  panes.chat.append(chatDock);
  const chatHeader=chatDock.firstElementChild;chatHeader.lastElementChild.remove();
  chatHeader.firstElementChild.innerHTML='<i class="fa-solid fa-comments text-cyan-400" aria-hidden="true"></i> Conversar com a NARA';
  const welcome=chatDock.querySelector('#chat-box>div');
  welcome.replaceChildren();const welcomeTitle=document.createElement('strong');welcomeTitle.textContent='NARA';welcome.append(welcomeTitle,document.createTextNode(' Peça uma observação ou consulte os objetos registrados. Para começar a mapear, use Explorar.'));
  chatDock.querySelector('#chat-input').placeholder='Ex.: quais objetos você já observou?';
  chatDock.querySelector('#chat-input').setAttribute('aria-label','Mensagem para a NARA');
  const quick=chatDock.querySelector('div.overflow-x-auto');
  for(const button of [...quick.children]){
    const handler=button.getAttribute('onclick')||'';
    if(handler.includes('explore')||handler.includes("('pare')")){button.remove();continue;}
    const labels=[['frente','arrow-up','Frente'],['esquerda','rotate-left','Esquerda'],['direita','rotate-right','Direita'],['trás','arrow-down','Ré'],['vendo','eye','Analisar câmera']];
    const label=labels.find(([word])=>handler.includes(word));
    if(label)button.innerHTML=`<i class="fa-solid fa-${label[1]}" aria-hidden="true"></i> ${label[2]}`;
  }
  const manual=document.createElement('details');manual.className='research-manual';manual.innerHTML='<summary>Comandos manuais</summary><p>Pause a exploração e libere o controle antes de mover.</p>';
  quick.before(manual);manual.append(quick);
  const observationActions=document.createElement('div');observationActions.className='observation-actions';observationActions.append(document.getElementById('observe-scene'));
  panes.observations.append(observationActions,memoryPanel,drawer,visionPanel);memoryPanel.open=true;
  const hypotheses=document.createElement('details');
  hypotheses.innerHTML='<summary>Hipóteses por região</summary>';
  const roomList=memoryPanel.querySelector('#room-hypotheses');roomList.before(hypotheses);hypotheses.append(roomList);
  const capturePreview=memoryPanel.querySelector('#keyframe-preview');
  memoryPanel.querySelector('p').after(capturePreview);
  visionPanel.querySelector('summary').textContent='Análise da câmera e instrução';
  memoryPanel.querySelector('p').textContent='A NARA reúne vistas distintas e resume os lugares automaticamente. Os nomes são hipóteses; acessibilidade exige medidas. Passe o mouse nos marcadores amarelos para ler a descrição.';
  const settingsControls=document.createElement('div');settingsControls.className='research-settings';settingsControls.innerHTML='<h2>Visualização e percepção</h2>';
  for(const child of [...toolbar.children]){
    if(child.matches('label,button,a'))settingsControls.append(child);
  }
  const resetHelp=document.createElement('p');resetHelp.className='reset-help';resetHelp.textContent='Resetar volta ao corredor e inicia um novo mapa. As observações anteriores ficam arquivadas.';
  settingsControls.append(resetHelp);
  const graphDetails=document.createElement('details');graphDetails.className='research-navigation';graphDetails.innerHTML='<summary>Orquestração e eventos</summary>';graphDetails.append(graphDock);
  panes.settings.append(settingsControls,navPanel,graphDetails);
  const mapTools=document.createElement('div');mapTools.className='research-map-tools';mapTools.append(settingsControls.querySelector('#fit-map'));
  mapViewport.append(mapTools);
  const mapHelp=document.createElement('p');mapHelp.className='research-map-keyboard-help';mapHelp.textContent='Clique no mapa: WASD ou setas movem a vista · Q/E altura · arraste para orbitar · scroll aproxima';mapViewport.append(mapHelp);
  const footer=toolbar.querySelector('.research-status');footer.classList.add('research-map-status');mapViewport.append(footer);
  main.className='research-workspace';main.replaceChildren(mapViewport,side);
  mapViewport.children[1].classList.add('research-map-hud');
  const headerStatus=document.querySelector('body>header>div:last-child');
  headerStatus.querySelectorAll('div').forEach(el=>el.remove());
  headerStatus.insertAdjacentHTML('afterbegin','<span id="connection-status">Conectando à simulação</span>');
  activateTab('chat');
  requestAnimationFrame(()=>{if(typeof onResize==='function')onResize();});
  let resetBusy=false,lastResetGeneration=0,shownReset=false;
  document.getElementById('reset-simulation').onclick=async()=>{
    if(resetBusy)return;resetBusy=true;exploreButton.disabled=true;
    const button=document.getElementById('reset-simulation');button.disabled=true;button.textContent='Resetando…';
    notice.hidden=false;notice.textContent='Parando a missão e voltando ao corredor…';notice.dataset.error='false';
    try{await api('/api/simulation/reset',{method:'POST'});}
    catch(error){resetBusy=false;button.disabled=false;button.textContent='Resetar no corredor';message(error.message,true);}
  };
  const status=document.getElementById('mapping-status'),stats=document.getElementById('mapping-stats');
  const analyze=document.getElementById('observe-scene'),models=document.getElementById('vision-model');
  let lastAuto=0,lastAutoPose=null;
  let lastObservation=null;
  let memorySignature='';
  function showCapture(id,caption){
    activateTab('observations');
    memoryPanel.open=true;
    document.getElementById('keyframe-photo').src='/api/mapping/keyframes/'+id+'/image';
    document.getElementById('keyframe-caption').textContent=caption;
    document.getElementById('keyframe-preview').hidden=false;
  }
  function renderMemory(memory){
    if(!memory)return;
    const signature=JSON.stringify([memory.keyframe_count,memory.regions,memory.portals]);
    if(signature===memorySignature)return;memorySignature=signature;
    document.getElementById('memory-title').textContent=`Cômodos e capturas observadas · ${memory.keyframe_count} imagens · ${memory.regions.length} regiões · ${(memory.portals||[]).length} portas localizadas`;
    const rooms=document.getElementById('room-hypotheses');rooms.replaceChildren();
    if(!memory.regions.length){const p=document.createElement('p');p.textContent='A exploração ou Analisar cena registra as primeiras observações.';rooms.append(p);}
    for(const room of memory.regions.slice(-20)){
      const line=document.createElement('p');
      const supported=['multi_view_hypothesis','llm_multi_view_hypothesis'].includes(room.status);
      line.textContent=`${room.name||room.room_type.replaceAll('_',' ')} · ${room.independent_views} vistas distintas · ${supported?'hipótese com suporte multivista':'em investigação'} · (${room.x.toFixed(2)}, ${room.y.toFixed(2)}) m. ${room.description||''}`;
      rooms.append(line);
    }
    if(hasScene){
      disposeGroup(placeGroup);disposeGroup(doorGroup);
      for(const room of memory.regions.slice(-100)){
        if(!room.keyframe_ids.length)continue;
        const consolidated=room.summary_evidence_ids?.length>=2&&room.exploration_action==='allow_exit'&&['multi_view_hypothesis','llm_multi_view_hypothesis'].includes(room.status);
        const name=room.name||'Local em investigação';
        const caption=`${name} · ${room.independent_views} vistas distintas. ${room.description||'Em investigação.'} Objetos: ${room.labels.join(', ')||'nenhum localizado'}. Acessibilidade não medida.`;
        const frames=memory.keyframes.filter(f=>f.region_id===room.id);
        if(consolidated){
          const marker=labeledPin(room.x,room.y,0,3.2,name,0xfacc15,.15,'place');
          marker.traverse(child=>child.userData={placeId:room.id,caption,captureId:room.keyframe_ids.at(-1),consolidated:true});placeGroup.add(marker);
        }else{
          const area=labeledPin(room.x,room.y,0,2.0,'Local em investigação',0xfacc15,.1,'place');
          area.traverse(child=>child.userData={placeId:room.id,caption,captureId:room.keyframe_ids.at(-1),investigating:true});placeGroup.add(area);
          for(const frame of frames.slice(-40)){
            const marker=new THREE.Mesh(new THREE.SphereGeometry(.055,8,6),new THREE.MeshBasicMaterial({color:0xfacc15}));marker.position.set(frame.pose.x,.16,-frame.pose.y);
            marker.traverse(child=>child.userData={placeId:room.id,caption:frame.description,captureId:frame.id,provisional:true});placeGroup.add(marker);
          }
        }
      }
      for(const door of memory.portals||[]){
        if(door.kind!=='visual_rgbd_door')continue;
        const roles=memory.regions.flatMap(r=>[(r.entry_portal_ids||[]).includes(door.id)?'entrada de '+r.name:null,(r.exit_portal_ids||[]).includes(door.id)?'saída de '+r.name:null]).filter(Boolean);
        const name='Porta '+door.id.split('-').at(-1);
        const caption=`${name} · ${door.state==='open'?'aberta':door.state==='closed'?'fechada':'estado incerto'} · largura medida ${door.width_m.toFixed(2)} m · ${door.observed_crossings||0} travessias. ${roles.join('; ')||'Vista, ainda sem travessia registrada'}.`;
        const marker=labeledPin(door.x,door.y,0,2.3,name,0x67e8f9,.11,'door');
        marker.traverse(child=>child.userData={doorId:door.id,caption,captureId:door.evidence_ids?.at(-1)});doorGroup.add(marker);
      }
    }
    const history=document.getElementById('keyframe-history');history.replaceChildren();
    if(hasScene)disposeGroup(viewGroup);
    for(const frame of memory.keyframes.slice(-30).reverse()){
      const button=document.createElement('button');button.className='research-keyframe';button.type='button';
      button.textContent=`${frame.id} · ${frame.room_type.replaceAll('_',' ')} · (${frame.pose.x.toFixed(2)}, ${frame.pose.y.toFixed(2)}) m · ${frame.labels.join(', ')||'sem objetos propostos'}`;
      const caption=`${frame.description} · ${frame.model} · ROS ${frame.stamp_s.toFixed(2)} s · yaw ${frame.pose.yaw.toFixed(2)} rad · ${frame.object_ids.length} objetos localizados com profundidade. Rótulos ainda sujeitos a revisão.`;
      button.onclick=()=>showCapture(frame.id,caption);history.append(button);
      if(hasScene){
        const pin=new THREE.Mesh(new THREE.SphereGeometry(.075,8,6),new THREE.MeshBasicMaterial({color:0xa78bfa}));
        pin.position.set(frame.pose.x,.18,-frame.pose.y);pin.userData.captureId=frame.id;pin.userData.caption=caption;viewGroup.add(pin);
      }
    }
  }
  function renderVisualObservation(observation){
    if(!observation||observation.stamp_s===lastObservation)return;
    lastObservation=observation.stamp_s;
    const image=new Image();
    image.onload=()=>{
      const canvas=document.getElementById('grounding-canvas'),ctx=canvas.getContext('2d');
      ctx.drawImage(image,0,0,canvas.width,canvas.height);
      ctx.font='bold 14px system-ui';ctx.lineWidth=2;
      for(const proposal of observation.proposals){
        const [l,t,r,b]=proposal.bbox;
        if(![l,t,r,b].every(Number.isFinite)||l<0||t<0||r>1||b>1||r<=l||b<=t)continue;
        const x=l*canvas.width,y=t*canvas.height,w=(r-l)*canvas.width,h=(b-t)*canvas.height;
        ctx.strokeStyle='#fbbf24';ctx.strokeRect(x,y,w,h);
        const label=proposal.label.slice(0,60),textWidth=Math.min(canvas.width,ctx.measureText(label).width+10);
        const textX=Math.min(x,canvas.width-textWidth),textY=Math.max(18,y);
        ctx.fillStyle='#111827';ctx.fillRect(textX,textY-18,textWidth,20);
        ctx.fillStyle='#fbbf24';ctx.fillText(label,textX+5,textY-3);
      }
      canvas.setAttribute('aria-label','Regiões propostas: '+observation.proposals.map(p=>p.label).join(', '));
      document.getElementById('grounding-caption').textContent=`${observation.model} · captura ROS ${observation.stamp_s.toFixed(2)} s · ${observation.located_ids.length} propostas localizadas. ${observation.note}`;
      document.getElementById('grounding-evidence').hidden=false;
    };
    image.src='data:image/jpeg;base64,'+observation.image;
  }
  let cloud,reference,objectGroup,viewGroup,placeGroup,doorGroup,mapRoot,lastVersion=-1,objectSignature='',busy=false,latestPoints=[];
  let slamPlane,routeLine,goalPin,candidatePin,gridVersion=-1;
  const hasScene=typeof scene!=='undefined' && typeof THREE!=='undefined';
  if(hasScene){
    mapRoot=new THREE.Group();scene.add(mapRoot);
    cloud=new THREE.Points(new THREE.BufferGeometry(),new THREE.PointsMaterial({size:.045,vertexColors:true})); mapRoot.add(cloud);
    reference=new THREE.Group();reference.visible=false;scene.add(reference);
    objectGroup=new THREE.Group();mapRoot.add(objectGroup);
    viewGroup=new THREE.Group();mapRoot.add(viewGroup);
    placeGroup=new THREE.Group();mapRoot.add(placeGroup);
    doorGroup=new THREE.Group();mapRoot.add(doorGroup);
    const canvas=renderer.domElement;canvas.tabIndex=0;canvas.setAttribute('aria-label','Mapa 3D. WASD e setas deslocam apenas a câmera. Q e E alteram a altura.');
    canvas.addEventListener('pointerdown',()=>{canvas.focus({preventScroll:true});if(currentCameraView!=='orbit')setCameraView('orbit');});
    canvas.addEventListener('keydown',event=>{
      if(event.ctrlKey||event.metaKey||event.altKey)return;
      const key=event.key.toLowerCase();if(!['w','a','s','d','q','e','arrowup','arrowdown','arrowleft','arrowright'].includes(key))return;
      event.preventDefault();event.stopPropagation();if(currentCameraView!=='orbit')setCameraView('orbit');
      const direction=new THREE.Vector3();camera.getWorldDirection(direction);direction.y=0;direction.normalize();
      const right=new THREE.Vector3().crossVectors(direction,new THREE.Vector3(0,1,0)).normalize();
      const delta=new THREE.Vector3(),step=event.shiftKey?1.2:.35;
      if(key==='w'||key==='arrowup')delta.copy(direction).multiplyScalar(step);
      if(key==='s'||key==='arrowdown')delta.copy(direction).multiplyScalar(-step);
      if(key==='a'||key==='arrowleft')delta.copy(right).multiplyScalar(-step);
      if(key==='d'||key==='arrowright')delta.copy(right).multiplyScalar(step);
      if(key==='q')delta.y=step;if(key==='e')delta.y=-Math.min(step,Math.max(0,camera.position.y-.2));
      camera.position.add(delta);controls.target.add(delta);controls.update();
    });
    const tooltip=document.createElement('div');tooltip.className='research-place-tooltip';tooltip.hidden=true;tooltip.setAttribute('role','status');mapViewport.append(tooltip);
    canvas.addEventListener('pointermove',event=>{
      const bounds=canvas.getBoundingClientRect(),ray=new THREE.Raycaster();ray.setFromCamera(new THREE.Vector2((event.clientX-bounds.left)/bounds.width*2-1,-(event.clientY-bounds.top)/bounds.height*2+1),camera);
      const hit=ray.intersectObjects([...placeGroup.children,...doorGroup.children,...objectGroup.children,...viewGroup.children],true).find(h=>h.object.userData.caption);
      tooltip.hidden=!hit;hoveredMarker=hit?(hit.object.isSprite?hit.object.parent:hit.object.parent?.isGroup&&hit.object.parent!==objectGroup&&hit.object.parent!==placeGroup&&hit.object.parent!==viewGroup?hit.object.parent:hit.object):null;if(!hit)return;
      tooltip.textContent=hit.object.userData.caption;
      tooltip.style.left=Math.max(8,Math.min(event.clientX-bounds.left+14,bounds.width-330))+'px';
      tooltip.style.top=Math.max(8,Math.min(event.clientY-bounds.top+14,bounds.height-tooltip.offsetHeight-12))+'px';
    });
    canvas.addEventListener('pointerleave',()=>{tooltip.hidden=true;hoveredMarker=null;});
    renderer.domElement.addEventListener('click',event=>{
      const bounds=renderer.domElement.getBoundingClientRect();
      const pointer=new THREE.Vector2((event.clientX-bounds.left)/bounds.width*2-1,-(event.clientY-bounds.top)/bounds.height*2+1);
      const ray=new THREE.Raycaster();ray.setFromCamera(pointer,camera);
      const hit=ray.intersectObjects([...objectGroup.children,...viewGroup.children,...placeGroup.children,...doorGroup.children],true)[0];
      if(!hit)return;
      const d=hit.object.userData;
      if(d.captureId)showCapture(d.captureId,d.caption);
    });
    document.getElementById('show-cloud').onchange=e=>cloud.visible=e.target.checked;
    document.getElementById('show-reference').onchange=e=>reference.visible=e.target.checked;
    document.getElementById('show-slam').onchange=e=>{if(slamPlane)slamPlane.visible=e.target.checked;};
    document.getElementById('hide-floor').onchange=()=>renderCloud();
  }
  function message(text,error=false){status.textContent=text;status.dataset.error=String(error);if(error){notice.hidden=false;notice.textContent=text;notice.dataset.error='true';}}
  function clearVisualSession(){
    latestPoints=[];lastVersion=-1;objectSignature='';memorySignature='';lastObservation=null;gridVersion=-1;
    document.getElementById('keyframe-preview').hidden=true;document.getElementById('grounding-evidence').hidden=true;
    document.getElementById('vision-evidence').hidden=true;
    if(!hasScene)return;
    renderCloud();disposeGroup(objectGroup);disposeGroup(viewGroup);disposeGroup(placeGroup);disposeGroup(doorGroup);
    if(slamPlane){scene.remove(slamPlane);slamPlane.geometry.dispose();slamPlane.material.map.dispose();slamPlane.material.dispose();slamPlane=null;}
    if(routeLine){scene.remove(routeLine);routeLine.geometry.dispose();routeLine.material.dispose();routeLine=null;}
    if(goalPin)goalPin.visible=false;if(candidatePin)candidatePin.visible=false;
    if(typeof clearTrajectory==='function')clearTrajectory();
    setCameraView('follow');
  }
  function renderCloud(){
    if(!hasScene)return;
    const points=latestPoints.filter(p=>!document.getElementById('hide-floor').checked||p[2]>.12);
    const positions=new Float32Array(points.length*3),colors=new Float32Array(points.length*3);
    points.forEach((p,i)=>{positions.set([p[0],p[2],-p[1]],i*3);colors.set(p.slice(3,6),i*3);});
    const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(positions,3));geometry.setAttribute('color',new THREE.BufferAttribute(colors,3));
    cloud.geometry.dispose();cloud.geometry=geometry;
  }
  async function api(path,options){const response=await fetch(path,options);const data=await response.json();if(!response.ok)throw Error(data.detail||`HTTP ${response.status}`);return data;}
  function disposeGroup(group){while(group.children.length){const child=group.children[0];group.remove(child);child.traverse(item=>{item.geometry?.dispose();item.material?.map?.dispose();item.material?.dispose();});}}
  function labeledPin(x,y,z,height,name,color,radius=.15,kind='object'){
    const marker=new THREE.Group();marker.position.set(x,z,-y);
    marker.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0,.03,0),new THREE.Vector3(0,height,0)]),new THREE.LineBasicMaterial({color})));
    const ball=new THREE.Mesh(new THREE.SphereGeometry(radius,12,8),new THREE.MeshBasicMaterial({color}));ball.position.y=height;marker.add(ball);
    const canvas=document.createElement('canvas');const ctx=canvas.getContext('2d');ctx.font='600 22px Inter, sans-serif';
    const text=name.length>42?name.slice(0,39)+'…':name;canvas.width=Math.ceil(Math.min(490,ctx.measureText(text).width+24));canvas.height=44;
    ctx.fillStyle='rgba(12,19,34,.78)';ctx.beginPath();if(ctx.roundRect)ctx.roundRect(0,0,canvas.width,44,7);else ctx.rect(0,0,canvas.width,44);ctx.fill();
    ctx.fillStyle=kind==='door'?'#a5f3fc':'#fde68a';ctx.font='600 22px Inter, sans-serif';ctx.textAlign='center';ctx.fillText(text,canvas.width/2,29,canvas.width-16);
    const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(canvas),depthTest:false}));sprite.position.y=height+.23;
    sprite.naraLabel={kind,width:Math.max(60,Math.min(210,canvas.width*.65)),height:24};sprite.visible=false;marker.add(sprite);
    return marker;
  }
  // Keep screen space readable: place names first, then nearby doors/objects.
  // The complete evidence remains available through hover and capture history.
  let hoveredMarker=null,lastLabelLayout=0;
  function layoutMapLabels(now){
    requestAnimationFrame(layoutMapLabels);if(!hasScene||now-lastLabelLayout<100)return;lastLabelLayout=now;
    mapRoot.updateMatrixWorld(true);camera.updateMatrixWorld(true);
    const bounds=renderer.domElement.getBoundingClientRect(),candidates=[];
    for(const group of [placeGroup,doorGroup,objectGroup])group.traverse(sprite=>{
      if(!sprite.naraLabel)return;sprite.visible=false;
      const world=sprite.getWorldPosition(new THREE.Vector3()),distance=camera.position.distanceTo(world),p=world.clone().project(camera);
      const kind=sprite.naraLabel.kind,hovered=sprite.parent===hoveredMarker;
      if(p.z< -1||p.z>1||Math.abs(p.x)>.98||Math.abs(p.y)>.98)return;
      if(!hovered&&kind==='object'&&distance>11)return;
      if(!hovered&&kind==='door'&&distance>18)return;
      const depth=-world.clone().applyMatrix4(camera.matrixWorldInverse).z;
      candidates.push({sprite,distance,depth,hovered,kind,x:(p.x+1)*bounds.width/2,y:(1-p.y)*bounds.height/2,
        priority:hovered?1000:kind==='place'?200:kind==='door'?100:40-distance});
    });
    candidates.sort((a,b)=>b.priority-a.priority);
    const occupied=[],counts={place:0,door:0,object:0},limits={place:6,door:4,object:5};
    for(const candidate of candidates){
      const {sprite,kind,hovered,x,y,depth}=candidate,{width,height}=sprite.naraLabel;
      const rect={left:x-width/2-6,right:x+width/2+6,top:y-height/2-4,bottom:y+height/2+4};
      if(!hovered&&(counts[kind]>=limits[kind]||occupied.some(r=>rect.left<r.right&&rect.right>r.left&&rect.top<r.bottom&&rect.bottom>r.top)))continue;
      const scale=2*depth*Math.tan(camera.fov*Math.PI/360)/Math.max(1,bounds.height);
      sprite.scale.set(width*scale,height*scale,1);sprite.visible=true;occupied.push(rect);counts[kind]++;
    }
  }
  if(hasScene)requestAnimationFrame(layoutMapLabels);
  function renderObjects(objects){
    const signature=JSON.stringify(objects);if(signature===objectSignature)return;objectSignature=signature;
    const list=document.getElementById('observed-objects');list.replaceChildren();
    if(hasScene)disposeGroup(objectGroup);
    if(!objects.length){const p=document.createElement('p');p.textContent='Nenhum objeto localizado. Capture uma cena com RGB-D disponível.';list.append(p);return;}
    objects.forEach(obj=>{
      const button=document.createElement('button');button.type='button';button.textContent=obj.label;
      const small=document.createElement('small');small.textContent=`${obj.x.toFixed(2)}, ${obj.y.toFixed(2)}, ${obj.z.toFixed(2)} m · ${obj.semantic_status==='human_confirmed'?'revisado':obj.semantic_status==='multi_view_supported'?'suporte multivista':obj.semantic_status==='human_rejected'?'rejeitado':'proposta VLM'}`;button.append(small);list.append(button);
      if(obj.semantic_status==='vlm_proposal'){
        const input=document.createElement('input');input.value=obj.label;input.maxLength=80;input.setAttribute('aria-label',`Corrigir rótulo de ${obj.id}`);list.append(input);
        const actions=document.createElement('div');actions.className='review-actions';list.append(actions);
        for(const [text,decision] of [['Confirmar','human_confirmed'],['Rejeitar','human_rejected']]){
          const review=document.createElement('button');review.textContent=text;actions.append(review);
          review.onclick=async()=>{review.disabled=true;try{await api(`/api/mapping/objects/${obj.id}/review`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({decision,label:input.value.trim()||obj.label})});message('Revisão salva. A acessibilidade permanece não verificada.');}catch(error){message(error.message,true);review.disabled=false;}};
        }
      }
      const caption=`${obj.label} · (${obj.x.toFixed(2)}, ${obj.y.toFixed(2)}, ${obj.z.toFixed(2)}) m · proposta sujeita a revisão; a profundidade não confirma o rótulo.`;
      button.onclick=()=>{if(obj.evidence_keyframe_id)showCapture(obj.evidence_keyframe_id,caption);if(hasScene){setCameraView('orbit');const p=mapRoot.localToWorld(new THREE.Vector3(obj.x,obj.z,-obj.y));controls.target.copy(p);camera.position.copy(p).add(new THREE.Vector3(3,4,5));controls.update();}};
      if(hasScene&&obj.semantic_status!=='human_rejected'){
        const pin=labeledPin(obj.x,obj.y,obj.z,.35,obj.label,obj.semantic_status==='human_confirmed'?0x34d399:0xfbbf24,.10);
        pin.traverse(child=>child.userData={objectId:obj.id,captureId:obj.evidence_keyframe_id,caption});objectGroup.add(pin);
      }
    });
  }
  async function poll(){
    try{
      const data=await api('/api/mapping');const s=data.status;busy=s.job==='running';
      renderVisualObservation(data.visual_observation);
      renderMemory(data.semantic_memory);
      const robot=await api('/api/state');
      const e=robot.exploration||{};
      const reset=robot.reset||{};resetBusy=Boolean(reset.active);
      const resetButton=document.getElementById('reset-simulation');resetButton.disabled=resetBusy;resetButton.textContent=resetBusy?'Resetando…':'Resetar no corredor';
      if(resetBusy&&!shownReset){shownReset=true;clearVisualSession();}
      if((reset.generation||0)>lastResetGeneration){lastResetGeneration=reset.generation;clearVisualSession();shownReset=false;notice.hidden=false;notice.textContent=reset.detail;notice.dataset.error='false';}
      if(resetBusy||reset.status==='failed'){notice.hidden=false;notice.textContent=reset.detail;notice.dataset.error=String(reset.status==='failed');}
      else if(s.sensor==='ready'&&s.job!=='failed'&&notice.dataset.source==='mapping'){notice.hidden=true;}
      const labels={planning:'Escolhendo próximo ponto',navigating:'Explorando',recovering:'Recuperando movimento',replanning:'Buscando outro caminho',waiting_for_safe_goal:'Aguardando área livre',blocked:'Precisa de intervenção',sensor_fault:'Sensor indisponível',localization_fault:'Localização indisponível',failed:'Exploração interrompida'};
      operationLabel.textContent=resetBusy?'Resetando':e.active?(labels[e.status]||'Explorando'):labels[e.status]||(robot.stop_latched?'Parada':'Pronta');
      document.getElementById('connection-status').textContent=robot.status==='online'?'Simulação conectada':'Simulação desconectada';
      document.getElementById('exploration-status').textContent=e.active?`${(e.distance_m||0).toFixed(1)} m percorridos · ${e.goals_reached||0} pontos alcançados · ${data.semantic_memory?.keyframe_count||0} imagens registradas`:e.status==='blocked'||e.status==='failed'?e.detail:'Explorar mantém a navegação ativa. Parar interrompe a missão.';
      if(typeof setExplorationState==='function')setExplorationState(Boolean(e.active));
      exploreButton.disabled=resetBusy;
      proposed=robot.mission_proposal;proposalPanel.hidden=!proposed;
      if(proposed){document.getElementById('proposal-description').textContent=`Destino proposto: ${proposed.label} · (${proposed.x.toFixed(2)}, ${proposed.y.toFixed(2)}) m. Confirme antes da execução.`;
        document.getElementById('approve-proposal').disabled=robot.stop_latched||Date.now()/1000>proposed.expires_at;}
      document.getElementById('safety-explanation').textContent=robot.safety_reason||'';
      document.getElementById('llm-decision').textContent=Object.keys(robot.decision||{}).length?JSON.stringify(robot.decision,null,2):'Nenhum comando interpretado nesta sessão.';
      const v=robot.vision||{};
      if(v.status==='done'){
        document.getElementById('vision-description').textContent=`${v.description} (${v.model}; captura ${v.frame_seq}; ${v.latency_s}s)`;
        const image=document.getElementById('vision-evidence');image.src='data:image/jpeg;base64,'+v.thumbnail;image.hidden=false;
      }else if(v.status==='failed')document.getElementById('vision-description').textContent='Análise visual falhou: '+v.error;
      if(!resetBusy&&!e.active&&document.getElementById('auto-vision').checked&&!busy&&s.sensor==='ready'&&models.value&&Date.now()-lastAuto>15000&&
         (!lastAutoPose||Math.hypot(robot.x-lastAutoPose.x,robot.y-lastAutoPose.y)>.5||Math.abs(robot.yaw-lastAutoPose.yaw)>.4)){
        lastAuto=Date.now();lastAutoPose=robot;
        api('/api/mapping/observe',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:models.value})}).catch(error=>message(error.message,true));
      }
      analyze.disabled=resetBusy||busy||s.sensor!=='ready'||!models.value;
      analyze.textContent=busy?'Analisando…':'Analisar cena';
      message(`${s.detail} · ${data.geometry_source==='rtabmap'?'RTAB-Map otimizado':'RGB-D + odometria'} · ${data.frame_id||'sem frame'}${s.latency_s!=null?` · VLM ${s.latency_s}s`:''}`,s.job==='failed'||s.sensor==='unavailable');
      if(s.job==='failed'||s.sensor==='unavailable')notice.dataset.source='mapping';
      stats.textContent=`${data.voxel_count.toLocaleString('pt-BR')} pontos · ${data.objects.length} objetos propostos · ${data.semantic_memory?.keyframe_count||0} fotos`;
      if(hasScene&&data.version!==lastVersion){
        latestPoints=data.points;renderCloud();lastVersion=data.version;
      }
      renderObjects(data.objects);
      if(resetBusy)clearVisualSession();
    }catch(error){message(`Mapa indisponível: ${error.message}. Tentando reconectar.`,true);analyze.disabled=true;}
    setTimeout(poll,1500);
  }
  analyze.onclick=async()=>{
    if(busy)return;busy=true;analyze.disabled=true;analyze.textContent='Solicitando…';
    try{await api('/api/mapping/observe',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:models.value})});message('Análise enviada; o controle ROS continua independente.');}
    catch(error){busy=false;message(error.message,true);}
  };
  document.getElementById('save-research-map').onclick=async event=>{
    const button=event.currentTarget;button.disabled=true;button.textContent='Salvando…';
    try{const result=await api('/api/mapping/save',{method:'POST'});button.textContent=result.slam_backup==='done'?'Lugares e SLAM salvos':result.slam_backup==='deferred_until_stop'?'Lugares salvos · pause para salvar SLAM':'Lugares salvos · backup SLAM indisponível';}
    catch(error){button.textContent='Tentar salvar novamente';message(error.message,true);}
    finally{button.disabled=false;}
  };
  document.getElementById('resume-control').onclick=async()=>{try{await api('/api/control/resume',{method:'POST'});message('Controle liberado. Escolha uma nova missão.');}catch(error){message(error.message,true);}};
  document.getElementById('fit-map').onclick=()=>{
    if(!hasScene)return;
    const target=reference.visible?reference:cloud;
    const box=new THREE.Box3().setFromObject(target);
    if(box.isEmpty())return;
    const center=box.getCenter(new THREE.Vector3()),size=box.getSize(new THREE.Vector3());
    const distance=Math.max(5,Math.max(size.z,size.x/camera.aspect,size.y)/(2*Math.tan(camera.fov*Math.PI/360))*1.3);
    setCameraView('orbit');controls.target.copy(center);
    camera.position.copy(center).add(new THREE.Vector3(.25,.85,.5).normalize().multiplyScalar(distance));controls.update();
  };
  api('/api/models').then(data=>{
    models.replaceChildren();const vision=data.models.filter(m=>m.capabilities.includes('vision')||/llava|moondream|vision|qwen.*(?:vl|3\.5)/i.test(m.name));
    vision.forEach(m=>{const option=document.createElement('option');option.value=m.name;option.textContent=m.name;models.append(option);});
    if(vision.some(m=>m.name==='qwen3.5:2b'))models.value='qwen3.5:2b';
    models.onchange=()=>api('/api/vision/model',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:models.value})}).catch(error=>message(error.message,true));
    if(models.value)models.onchange();
    if(!vision.length)message('Nenhum modelo visual instalado no Ollama.',true);
  }).catch(error=>message(`Modelos indisponíveis: ${error.message}`,true));
  api('/api/research/environment').then(data=>{
    if(!hasScene)return;
    function addPart(obj,parent){
      let geometry;if(obj.geometry==='cylinder')geometry=new THREE.CylinderGeometry(obj.size[0],obj.size[0],obj.size[2],16);
      else if(obj.geometry==='sphere')geometry=new THREE.SphereGeometry(obj.size[0],16,12);
      else geometry=new THREE.BoxGeometry(obj.size[0],obj.size[2],obj.size[1]);
      const channels=(obj.color||'.5 .6 .7 1').split(' ').map(Number);
      const mesh=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({color:new THREE.Color(...channels.slice(0,3)),roughness:.8}));
      mesh.position.set(obj.position[0],obj.position[2],-obj.position[1]);mesh.rotation.z=-(obj.rpy?.[1]||0);parent.add(mesh);
    }
    data.objects.forEach(obj=>{
      if(obj.geometry==='compound'){
        const group=new THREE.Group();group.position.set(obj.position[0],obj.position[2],-obj.position[1]);reference.add(group);
        obj.parts.forEach(part=>addPart({...part,geometry:'box'},group));
      }else if(obj.id!=='floor')addPart(obj,reference);
    });
    document.getElementById('show-reference').title=`${data.name}: verdade de referência do cenário, não resultado do mapeamento`;
  }).catch(()=>{});
  const navStatus=document.getElementById('nav-status'),navSend=document.getElementById('nav-send');
  let navError='';
  let mapTransform=null;
  if(hasScene)renderer.domElement.addEventListener('dblclick',event=>{
    if(!mapTransform)return;
    const bounds=renderer.domElement.getBoundingClientRect();
    const pointer=new THREE.Vector2((event.clientX-bounds.left)/bounds.width*2-1,-(event.clientY-bounds.top)/bounds.height*2+1);
    const ray=new THREE.Raycaster();ray.setFromCamera(pointer,camera);
    const hit=ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0,1,0),0),new THREE.Vector3());
    if(!hit)return;
    const t=mapTransform,c=Math.cos(t.yaw),s=Math.sin(t.yaw),dx=hit.x-t.x,dy=-hit.z-t.y;
    document.getElementById('nav-x').value=(c*dx+s*dy).toFixed(2);
    document.getElementById('nav-y').value=(-s*dx+c*dy).toFixed(2);
    if(!candidatePin){candidatePin=new THREE.Mesh(new THREE.TorusGeometry(.22,.035,8,24),new THREE.MeshBasicMaterial({color:0x67e8f9}));candidatePin.rotation.x=-Math.PI/2;scene.add(candidatePin);}
    candidatePin.position.copy(hit);candidatePin.position.y=.11;candidatePin.visible=true;
    navError='';navStatus.textContent='Destino selecionado. Use Navegar até destino para autorizar a missão.';
  });
  document.getElementById('nav-goal-form').addEventListener('input',()=>{navError='';});
  document.getElementById('nav-goal-form').onsubmit=async event=>{
    event.preventDefault();navSend.disabled=true;
    try{const data=await api('/api/navigation/goal',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({x:Number(document.getElementById('nav-x').value),y:Number(document.getElementById('nav-y').value),yaw:Number(document.getElementById('nav-yaw').value)*Math.PI/180})});if(candidatePin)candidatePin.visible=false;navError='';navStatus.textContent=data.detail;}
    catch(error){navError=error.message;navStatus.textContent=error.message;navStatus.dataset.error='true';}
  };
  document.getElementById('nav-cancel').onclick=async()=>{try{await api('/api/explore/stop',{method:'POST'});navStatus.textContent='Parada travada. Libere o controle para uma nova missão.';}catch(error){navStatus.textContent=error.message;}};
  async function pollNavigation(){
    try{
      const data=await api('/api/navigation');navSend.disabled=resetBusy||data.active||data.stop_latched||!data.server_ready||!data.grid;
      navStatus.dataset.error=String(Boolean(navError));
      navStatus.textContent=navError||`${data.detail}${data.feedback.distance_remaining!=null?` · ${data.feedback.distance_remaining.toFixed(2)} m restantes`:''}`;
      mapTransform=data.map_to_odom;
      if(hasScene&&mapTransform){mapRoot.position.set(mapTransform.x,0,-mapTransform.y);mapRoot.rotation.y=mapTransform.yaw;}
      if(hasScene&&data.map_to_odom){
        const t=data.map_to_odom,c=Math.cos(t.yaw),s=Math.sin(t.yaw);
        const point=(x,y,h=.035)=>new THREE.Vector3(t.x+c*x-s*y,h,-(t.y+s*x+c*y));
        if(data.grid&&data.grid.version!==gridVersion){
          const g=data.grid,version=g.version;
          new THREE.TextureLoader().load(`/api/navigation/map.png?v=${version}`,texture=>{
            if(slamPlane){scene.remove(slamPlane);slamPlane.geometry.dispose();slamPlane.material.map.dispose();slamPlane.material.dispose();}
            texture.minFilter=THREE.NearestFilter;texture.magFilter=THREE.NearestFilter;
            slamPlane=new THREE.Mesh(new THREE.PlaneGeometry(g.width*g.resolution,g.height*g.resolution),new THREE.MeshBasicMaterial({map:texture,transparent:true,depthWrite:false,side:THREE.DoubleSide}));
            slamPlane.rotation.set(-Math.PI/2,0,0);slamPlane.rotateZ(t.yaw);
            slamPlane.position.copy(point(g.origin[0]+g.width*g.resolution/2,g.origin[1]+g.height*g.resolution/2,.02));
            slamPlane.visible=document.getElementById('show-slam').checked;scene.add(slamPlane);
          });gridVersion=version;
        }
        if(routeLine){scene.remove(routeLine);routeLine.geometry.dispose();routeLine.material.dispose();routeLine=null;}
        if(data.plan.length>1){routeLine=new THREE.Line(new THREE.BufferGeometry().setFromPoints(data.plan.map(p=>point(...p,.07))),new THREE.LineBasicMaterial({color:0x34d399}));scene.add(routeLine);}
        if(data.goal){if(!goalPin){goalPin=new THREE.Mesh(new THREE.TorusGeometry(.22,.045,8,24),new THREE.MeshBasicMaterial({color:0x34d399}));goalPin.rotation.x=-Math.PI/2;scene.add(goalPin);}goalPin.visible=true;goalPin.position.copy(point(data.goal.x,data.goal.y,.10));}
      }
    }catch(error){navStatus.textContent=`Navegação indisponível: ${error.message}`;navSend.disabled=true;}
    setTimeout(pollNavigation,1000);
  }
  pollNavigation();
  poll();
})();
