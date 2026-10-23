import {useEffect,useRef,useState} from 'react';
import * as THREE from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
import {STLLoader} from 'three/examples/jsm/loaders/STLLoader.js';
import {OBJLoader} from 'three/examples/jsm/loaders/OBJLoader.js';
import {gateway,gatewayURL} from '../services/GatewayAPI';
import type {RobotProfile} from '../services/RobotRegistry';

function dispose(root:THREE.Object3D){root.traverse(o=>{if(o instanceof THREE.Mesh){o.geometry.dispose();for(const m of Array.isArray(o.material)?o.material:[o.material]){for(const value of Object.values(m))if(value instanceof THREE.Texture)value.dispose();m.dispose();}}});}
type Visual={url:string;xyz:number[];rpy:number[];scale:number[]};
type NaraModel={links:{name:string;visuals:Visual[]}[];joints:{parent:string;child:string;xyz:number[];rpy:number[]}[]};
export async function loadRobotModel(profile:Pick<RobotProfile,'model_url'|'model_up'>){
 let root:THREE.Object3D;
 if(profile.model_url==='builtin:nara'){
  const model=await gateway<NaraModel>('/api/research/robot-model');root=new THREE.Group();
  const links=new Map(model.links.map(l=>[l.name,new THREE.Group()]));
  for(const j of model.joints){const child=links.get(j.child),parent=links.get(j.parent);if(child&&parent){child.position.fromArray(j.xyz);child.rotation.set(j.rpy[0],j.rpy[1],j.rpy[2],'ZYX');parent.add(child);}}
  for(const link of links.values())if(!link.parent)root.add(link);
  const loader=new STLLoader();
  await Promise.all(model.links.flatMap(l=>l.visuals.map(async v=>{
   const geometry=await loader.loadAsync(gatewayURL(v.url));geometry.computeVertexNormals();
   const mesh=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({color:l.name.includes('wheel')?0x263b38:0xd5e4de,metalness:.32,roughness:.48}));
   mesh.scale.fromArray(v.scale);mesh.position.fromArray(v.xyz);mesh.rotation.set(v.rpy[0],v.rpy[1],v.rpy[2],'ZYX');links.get(l.name)!.add(mesh);
  })));
 }else{
  const url=profile.model_url.startsWith('/')?gatewayURL(profile.model_url):profile.model_url;
  const extension=new URL(url,location.href).pathname.split('.').pop()?.toLowerCase();
  if(extension==='glb')root=(await new GLTFLoader().loadAsync(url)).scene;
  else if(extension==='obj')root=await new OBJLoader().loadAsync(url);
  else root=new THREE.Mesh(await new STLLoader().loadAsync(url),new THREE.MeshStandardMaterial({color:0xcbded5,metalness:.3,roughness:.48}));
 }
 if(profile.model_up==='z')root.rotation.x=-Math.PI/2;
 const wrapper=new THREE.Group();wrapper.add(root);root.updateMatrixWorld(true);
 const bounds=new THREE.Box3().setFromObject(root),size=bounds.getSize(new THREE.Vector3());
 const scale=2.2/Math.max(size.x,size.y,size.z,.001);root.scale.multiplyScalar(scale);root.updateMatrixWorld(true);
 const fitted=new THREE.Box3().setFromObject(root),center=fitted.getCenter(new THREE.Vector3());root.position.sub(new THREE.Vector3(center.x,fitted.min.y,center.z));
 wrapper.traverse(o=>{if(o instanceof THREE.Mesh){o.castShadow=true;o.receiveShadow=true;}});
 return wrapper;
}

export function RobotCarousel({robots,index,onSelect}:{robots:RobotProfile[];index:number;onSelect:(index:number)=>void}){
 const host=useRef<HTMLDivElement>(null),selected=useRef(index),select=useRef(onSelect);
 const [errors,setErrors]=useState<Record<string,string>>({});const [ready,setReady]=useState<Record<string,boolean>>({});
 useEffect(()=>{selected.current=index;select.current=onSelect;},[index,onSelect]);
 useEffect(()=>{
  const element=host.current;if(!element)return;let closed=false,raf=0;
  let renderer:THREE.WebGLRenderer;
  try{renderer=new THREE.WebGLRenderer({alpha:true,antialias:true,powerPreference:'low-power'});}catch{setErrors(Object.fromEntries(robots.map(r=>[r.id,'Visualização 3D indisponível neste navegador'])));return;}
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.8));renderer.setClearColor(0,0);renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
  renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.3;element.append(renderer.domElement);
  const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(33,1,.05,100);
  scene.add(new THREE.HemisphereLight(0xffffff,0x38594e,3));const light=new THREE.DirectionalLight(0xffffff,4);light.position.set(2,6,5);light.castShadow=true;scene.add(light);
  const models=robots.map((robot,i)=>{const item=new THREE.Group();item.userData.index=i;scene.add(item);
   const base=new THREE.Mesh(new THREE.CylinderGeometry(1.45,1.55,.12,64),new THREE.MeshStandardMaterial({color:0xe0ece6,metalness:.2,roughness:.7}));base.position.y=-.1;base.receiveShadow=true;item.add(base);
   const ring=new THREE.Mesh(new THREE.TorusGeometry(1.5,.016,8,80),new THREE.MeshBasicMaterial({color:0x16cba0}));ring.rotation.x=Math.PI/2;ring.position.y=-.025;item.add(ring);
   void loadRobotModel(robot).then(model=>{if(closed){dispose(model);return;}item.add(model);setReady(old=>({...old,[robot.id]:true}));}).catch(()=>!closed&&setErrors(old=>({...old,[robot.id]:'Não foi possível abrir este modelo 3D. Verifique o arquivo ou a URL.'})));
   return item;
  });
  const observer=new ResizeObserver(()=>{const w=element.clientWidth,h=Math.max(element.clientHeight,1);renderer.setSize(w,h);camera.aspect=w/h;camera.position.set(0,2.4,camera.aspect<.8?11.5:7.8);camera.lookAt(0,.9,0);camera.updateProjectionMatrix();});observer.observe(element);
  const reduced=matchMedia('(prefers-reduced-motion:reduce)').matches;let position=index,previous=performance.now();
  function render(now:number){const dt=Math.min((now-previous)/1000,.05);previous=now;position=reduced?selected.current:THREE.MathUtils.lerp(position,selected.current,1-Math.exp(-dt*7));
   models.forEach((m,i)=>{const delta=i-position;m.position.set(delta*3.65,0,-Math.abs(delta)*1.2);m.scale.setScalar(Math.abs(delta)<.6?1:.78);m.visible=Math.abs(delta)<2.3;if(!reduced)m.rotation.y+=dt*.12;});renderer.render(scene,camera);raf=requestAnimationFrame(render);
  }
  raf=requestAnimationFrame(render);
  const ray=new THREE.Raycaster(),pointer=new THREE.Vector2();let start=0;
  const down=(e:PointerEvent)=>{start=e.clientX;renderer.domElement.setPointerCapture(e.pointerId);};
  const up=(e:PointerEvent)=>{const dx=e.clientX-start;if(Math.abs(dx)>45){select.current(Math.max(0,Math.min(robots.length-1,selected.current+(dx>0?-1:1))));return;}
   const rect=element.getBoundingClientRect();pointer.set((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1);ray.setFromCamera(pointer,camera);
   const hit=ray.intersectObjects(models,true)[0];if(hit){let root=hit.object;while(root.parent&&root.userData.index===undefined)root=root.parent;if(root.userData.index!==undefined)select.current(root.userData.index);}
  };
  renderer.domElement.addEventListener('pointerdown',down);renderer.domElement.addEventListener('pointerup',up);
  return()=>{closed=true;cancelAnimationFrame(raf);observer.disconnect();dispose(scene);renderer.dispose();renderer.domElement.remove();};
 },[robots]);
 const robot=robots[index];
 return <div className="robot-stage"><div ref={host} className="robot-canvas" aria-label="Modelos tridimensionais dos robôs"/>
  {robot&&<p className="robot-model-state" role="status">{errors[robot.id]||(!ready[robot.id]?'Carregando modelo 3D…':'')}</p>}</div>;
}
