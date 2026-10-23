import {useCallback,useEffect,useRef,useState} from 'react';
import {useStore} from 'zustand';
import {GlobalStore} from '../contexts/Store';
import {listRobots,saveRobot,uploadRobotModel,discoverRosbridge} from '../services/RobotRegistry';
import type {RobotProfile,RosTopic} from '../services/RobotRegistry';
import {gateway,gatewayURL} from '../services/GatewayAPI';
import {selectionRevision} from '../selectionRevision';
import './RobotSelection.css';

const CHANNEL='nara-selection-v1';
type ModelManifest={links:{name:string;visuals:{url:string;xyz:number[];rpy:number[];scale:number[];rgba:number[]}[]}[];joints:unknown[]};

/** Hosts the user's complete HTML. Its scene owns presentation; React owns the session/API. */
export function RobotSelection({onChoose}:{onChoose:(robot:RobotProfile)=>void}){
 const frame=useRef<HTMLIFrameElement>(null);
 const user=useStore(GlobalStore,s=>s.userConfig),logout=useStore(GlobalStore,s=>s.logout);
 const [frameError,setFrameError]=useState('');
 const focusSelection=useCallback(()=>{
  if(document.visibilityState==='visible'&&document.hasFocus()&&document.activeElement!==frame.current)
   frame.current?.contentWindow?.focus();
 },[]);
 useEffect(()=>{
  window.addEventListener('focus',focusSelection);
  document.addEventListener('visibilitychange',focusSelection);
  return()=>{window.removeEventListener('focus',focusSelection);document.removeEventListener('visibilitychange',focusSelection);};
 },[focusSelection]);
 useEffect(()=>{
  let disposed=false;const profiles=new Map<string,RobotProfile>();let model:Promise<ModelManifest>|undefined;
  const absolute=(url:string)=>new URL(url,location.href).href;
  const visualProfile=(p:RobotProfile)=>({...p,model_url:p.model_url.startsWith('/')?absolute(gatewayURL(p.model_url)):p.model_url});
  const post=(message:object)=>{if(!disposed)frame.current?.contentWindow?.postMessage({channel:CHANNEL,...message},location.origin);};
  async function initialize(){
   let error='';try{const data=await listRobots();for(const robot of data.robots)profiles.set(robot.id,robot);}catch(e){error=e instanceof Error?e.message:String(e);}
   post({action:'init',payload:{isAdmin:user.isAdmin,robots:[...profiles.values()].map(visualProfile),gatewayBase:absolute(gatewayURL('/')),error}});
  }
  async function request(event:MessageEvent){
   if(event.source!==frame.current?.contentWindow||event.origin!==location.origin||event.data?.channel!==CHANNEL)return;
   const {id,action,payload={}}=event.data;
   if(action==='ready'){focusSelection();void initialize();return;}
   try{
    let result:unknown;
    switch(action){
     case 'builtin':
      model??=gateway<ModelManifest>('/api/research/robot-model').then(data=>({...data,links:data.links.map(link=>({...link,visuals:link.visuals.map(v=>({...v,url:absolute(gatewayURL(v.url))}))}))}));
      result=await model;break;
     case 'choose':{
      const robot=profiles.get(payload.id);if(!robot)throw new Error('Robô não cadastrado.');onChoose(robot);return;
     }
     case 'logout':post({id,result:null});logout();return;
     case 'discover':
      if(!user.isAdmin)throw new Error('Apenas o administrador pode configurar robôs.');
      result=payload.transport==='gateway'?(await gateway<{topics:RosTopic[]}>('/api/ros/topics')).topics:await discoverRosbridge(payload.url);break;
     case 'upload':
      if(!user.isAdmin)throw new Error('Apenas o administrador pode cadastrar modelos.');
      result=await uploadRobotModel(payload.file);break;
     case 'save':{
      if(!user.isAdmin)throw new Error('Apenas o administrador pode cadastrar robôs.');
      const saved=await saveRobot(payload.robot);profiles.set(saved.id,saved);result=saved;break;
     }
     default:throw new Error('Solicitação da seleção inválida.');
    }
    post({id,result});
   }catch(e){post({id,error:e instanceof Error?e.message:String(e)});}
  }
  window.addEventListener('message',request);return()=>{disposed=true;window.removeEventListener('message',request);};
 },[user.isAdmin,logout,onChoose,focusSelection]);
 return <main className="robot-selection"><iframe ref={frame} title="Seleção 3D de robôs" src={'/assets/selection/index.html?v='+selectionRevision} onLoad={focusSelection} onError={()=>setFrameError('Não foi possível abrir a seleção 3D.')}/>{frameError&&<p role="alert">{frameError}</p>}</main>;
}
