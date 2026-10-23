/* Same-origin, source-checked bridge: scene in the approved HTML; session/API in React. */
(function(){
'use strict';
const channel='nara-selection-v1', pending=new Map();
let admin=false, serial=0, selected=null, baseURL=location.origin, initialized=false;
const byId=id=>document.getElementById(id);
function rpc(action,payload={}){
  return new Promise((resolve,reject)=>{
    const id=++serial;
    const timeout=setTimeout(()=>{pending.delete(id);reject(new Error('A conexão com a HMI não respondeu.'));},action==='upload'?60000:15000);
    pending.set(id,{resolve,reject,timeout});
    parent.postMessage({channel,id,action,payload},location.origin);
  });
}
addEventListener('message',async e=>{
  if(e.source!==parent||e.origin!==location.origin||e.data?.channel!==channel)return;
  const data=e.data;
  if(data.action==='init'&&!initialized){
    initialized=true;admin=!!data.payload.isAdmin;baseURL=data.payload.gatewayBase;
    if(!admin)byId('modal').remove();
    try{await window.SelectionPrototype.initialize(data.payload);if(data.payload.error)byId('status').textContent=data.payload.error;}
    catch(error){byId('status').textContent=error.message;}
    return;
  }
  const request=pending.get(data.id);if(!request)return;
  clearTimeout(request.timeout);pending.delete(data.id);
  if(data.error)request.reject(new Error(data.error));else request.resolve(data.result);
});
function field(id,label,options={}){
  const section=document.createElement('div');section.className='field';
  const title=document.createElement('label');title.className='lbl';title.htmlFor=id;title.textContent=label;
  const input=document.createElement(options.choices?'select':'input');input.id=id;input.name=id;
  if(options.choices)for(const [value,text] of options.choices){const option=document.createElement('option');option.value=value;option.textContent=text;input.append(option);}
  else input.type=options.type||'text';
  if(options.value!==undefined){input.value=options.value;if(input instanceof HTMLInputElement)input.defaultValue=options.value;}
  if(options.required)input.required=true;
  if(options.placeholder)input.placeholder=options.placeholder;
  if(options.pattern)input.pattern=options.pattern;
  if(options.maxLength)input.maxLength=options.maxLength;
  section.append(title,input);
  if(options.help){const help=document.createElement('small');help.textContent=options.help;section.append(help);}
  return section;
}
const target=byId('robot-fields');
target.append(field('robotName','Nome',{required:true,maxLength:80}),field('robotId','Identificador',{required:true,pattern:'[a-z][a-z0-9_-]{0,47}',maxLength:48,placeholder:'ex.: narinha'}),field('namespace','Namespace ROS',{required:true,placeholder:'ex.: noblenara/alfa'}));
const alternative=document.createElement('details');
alternative.innerHTML='<summary>Modelo integrado ou URL</summary>';
alternative.append(field('modelURL','Modelo integrado ou URL HTTPS',{value:'builtin:nara',help:'Selecione arquivos acima ou use o modelo NARA integrado.'}),field('modelUp','Eixo vertical',{choices:[['z','Z — CAD / NARA'],['y','Y — GLB padrão']]}));target.append(alternative);
const connection=document.createElement('details');connection.open=true;connection.innerHTML='<summary>Conexão e tópicos ROS 2</summary>';
connection.append(field('transport','Transporte',{choices:[['rosbridge','ROSBridge — robô configurável'],['gateway','Gateway — NARA local']]}),field('bridgeURL','WebSocket ROSBridge',{type:'url',value:'ws://'+location.hostname+':9090',required:true}),field('videoURL','Servidor de vídeo',{type:'url',value:'http://'+location.hostname+':8080',required:true}),field('mapFrame','Referencial do mapa',{value:'map',required:true}));
const actions=document.createElement('div');actions.className='actions';
const discover=document.createElement('button');discover.type='button';discover.className='btn ghost';discover.textContent='Detectar tópicos';
const fill=document.createElement('button');fill.type='button';fill.className='btn ghost';fill.textContent='Preencher pelo namespace';fill.disabled=true;actions.append(discover,fill);connection.append(actions);
const topicNames={cmd_vel:'Controle de velocidade',camera_main:'Câmera principal / ZED',camera_secondary:'Câmera secundária / tablet',map:'Mapa de ocupação',pose:'Posição do robô',goal:'Destino de navegação',battery:'Bateria'};
for(const [key,label] of Object.entries(topicNames)){
  const node=field('topic-'+key,label,{required:['cmd_vel','camera_main','map','pose','goal'].includes(key),help:key==='camera_secondary'?'Deixe vazio enquanto o tópico do tablet não estiver confirmado.':undefined});
  const list=document.createElement('datalist');list.id='choices-'+key;node.querySelector('input').setAttribute('list',list.id);node.append(list);connection.append(node);
}
connection.append(field('poseType','Tipo da mensagem de posição',{choices:[['nav_msgs/msg/Odometry','nav_msgs/msg/Odometry'],['geometry_msgs/msg/PoseWithCovarianceStamped','geometry_msgs/msg/PoseWithCovarianceStamped'],['geometry_msgs/msg/PoseStamped','geometry_msgs/msg/PoseStamped']]}));target.append(connection);
const note=document.createElement('p');note.id='formNote';note.setAttribute('role','status');target.append(note);
let topics=[],manualId=false;
byId('robotId').addEventListener('input',()=>{manualId=true;});
byId('robotName').addEventListener('input',()=>{if(!manualId)byId('robotId').value=byId('robotName').value.normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-+|-+$/g,'').slice(0,48);});
byId('namespace').addEventListener('input',()=>{byId('mapFrame').value=byId('namespace').value.replace(/^\/+|\/+$/g,'')+'/map';});
byId('transport').addEventListener('change',()=>{const gateway=byId('transport').value==='gateway';byId('bridgeURL').disabled=gateway;byId('videoURL').disabled=gateway;});
discover.onclick=async()=>{
  discover.disabled=true;discover.textContent='Consultando…';note.textContent='';
  try{
    topics=await rpc('discover',{transport:byId('transport').value,url:byId('bridgeURL').value});
    for(const key of Object.keys(topicNames)){const list=byId('choices-'+key);list.replaceChildren(...topics.map(t=>{const option=document.createElement('option');option.value=t.name;option.textContent=t.types.join(', ');return option;}));}
    fill.disabled=!topics.length;note.textContent=topics.length+' tópicos encontrados. Revise as sugestões antes de adicionar.';
  }catch(error){byId('ferr').textContent=error.message;}
  finally{discover.disabled=false;discover.textContent='Detectar tópicos';}
};
fill.onclick=()=>{
  const ns='/'+byId('namespace').value.replace(/^\/+|\/+$/g,'');
  if(ns==='/'){byId('ferr').textContent='Informe o namespace.';return;}
  const lookup=(type,pattern)=>topics.find(t=>t.name.startsWith(ns+'/')&&t.types.includes(type)&&pattern.test(t.name))?.name;
  const images=topics.filter(t=>t.name.startsWith(ns+'/')&&t.types.includes('sensor_msgs/msg/Image')&&!/depth|disparity/i.test(t.name));
  const main=images.find(t=>/zed|camera_link|front/i.test(t.name))?.name||images[0]?.name;
  const values={cmd_vel:lookup('geometry_msgs/msg/Twist',/cmd_vel$/),camera_main:main,camera_secondary:images.find(t=>t.name!==main&&/user|tablet|lower|second/i.test(t.name))?.name||'',map:lookup('nav_msgs/msg/OccupancyGrid',/map$/),pose:lookup('nav_msgs/msg/Odometry',/odom$/),goal:lookup('geometry_msgs/msg/PoseStamped',/goal_pose$/),battery:lookup('sensor_msgs/msg/BatteryState',/battery/)};
  for(const [key,value] of Object.entries(values))if(value!==undefined)byId('topic-'+key).value=value;
  note.textContent='Sugestões preenchidas pelos tipos publicados no namespace. Confira os tópicos.';
};
function resetForm(){
  byId('form').reset();manualId=false;topics=[];fill.disabled=true;note.textContent='';byId('bridgeURL').disabled=byId('videoURL').disabled=false;
  connection.open=true;alternative.open=false;byId('ferr').textContent='';
}
async function register(files,prepare){
  try{
    let modelURL=byId('modelURL').value,modelUp=byId('modelUp').value;
    if(files.length){
      // Import the author's supported formats and export a self-contained GLB.
      // One platform has one robot; support meshes never become extra platforms.
      const parsed=await prepare(files,{prepare:true});if(!parsed.ok)throw new Error(parsed.error);
      if(parsed.models.length!==1)throw new Error('Selecione um único robô e seus arquivos de apoio.');
      const object=parsed.models[0];object.updateMatrixWorld(true);
      const bytes=await new Promise((ok,er)=>{try{new THREE.GLTFExporter().parse(object,ok,{binary:true,onlyVisible:false});}catch(error){er(error);}});
      const file=new File([bytes],byId('robotId').value+'.glb',{type:'model/gltf-binary'});
      modelURL=(await rpc('upload',{file})).model_url;modelUp='y';
    }
    const robot={id:byId('robotId').value,name:byId('robotName').value,description:'',namespace:byId('namespace').value,frame_map:byId('mapFrame').value,transport:byId('transport').value,bridge_url:byId('bridgeURL').value,video_url:byId('videoURL').value,model_url:modelURL,model_up:modelUp,topics:{pose_type:byId('poseType').value}};
    for(const key of Object.keys(topicNames))robot.topics[key]=byId('topic-'+key).value;
    const saved=await rpc('save',{robot});
    saved.model_url=saved.model_url.startsWith('/')?new URL(saved.model_url,baseURL).href:saved.model_url;
    await window.SelectionPrototype.addProfile(saved,true);
    return {ok:true};
  }catch(error){return {ok:false,error:error.message};}
}
function trapFocus(e){
  if(e.key!=='Tab')return;
  const nodes=[...byId('form').querySelectorAll('button,input,select,summary')].filter(n=>!n.disabled&&n.getClientRects().length);
  const first=nodes[0],last=nodes.at(-1),active=document.activeElement;
  if(e.shiftKey&&(active===first||active===byId('form'))){e.preventDefault();last?.focus();}
  else if(!e.shiftKey&&(active===last||active===byId('form'))){e.preventDefault();first?.focus();}
}
byId('logout').onclick=()=>void rpc('logout');
window.NaraSelection={
  rpc,register,resetForm,trapFocus,isAdmin:()=>admin,
  ready:()=>parent.postMessage({channel,action:'ready'},location.origin),
  fileState:info=>{if(info&&info.main&&!byId('robotName').value){byId('robotName').value=info.main.name.replace(/\.[^.]+$/,'');byId('robotName').dispatchEvent(new Event('input'));}},
  choose:id=>void rpc('choose',{id}).catch(error=>{byId('status').textContent=error.message;}),
  selectionChanged:item=>{selected=item;document.body.dataset.selected=item?.id||(item?.add?'add':'');byId('status').textContent=item?.error||(item&&!item.add&&!item.ready?'Carregando modelo 3D…':!item?'Nenhum robô cadastrado.':'');byId('name').setAttribute('aria-label',item?.add?'Adicionar modelo':item?'Controlar '+item.name:'Nenhum robô');}
};
})();
