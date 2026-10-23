import {useEffect,useRef,useState} from 'react';
import {useStore} from 'zustand';
import {ROStore} from '../contexts/Store';
import {gateway,gatewayURL} from '../services/GatewayAPI';
import './Map.css';
type Grid={data:number[];info:{width:number;height:number;resolution:number;origin:{position:{x:number;y:number};orientation:{z:number;w:number}}}};
type Pose={header:{frame_id:string};pose:{position?:{x:number;y:number};orientation?:{z:number;w:number};pose?:{position:{x:number;y:number};orientation:{z:number;w:number}}}};
type Navigation={grid:{width:number;height:number;resolution:number;origin:[number,number];version:number}|null;detail:string;stop_latched:boolean;active:boolean};
export function Map(){
 const profile=useStore(ROStore,s=>s.selectedRobot),ros=useStore(ROStore,s=>s.ros),connected=useStore(ROStore,s=>s.isConnected);
 const [nav,setNav]=useState<Navigation>(),[message,setMessage]=useState(''),[mapReady,setMapReady]=useState(false);
 const [cursor,setCursor]=useState({u:.5,v:.5,visible:false});
 const canvas=useRef<HTMLCanvasElement>(null),grid=useRef<Grid|null>(null),pose=useRef<Pose|null>(null);
 function draw(){const c=canvas.current,g=grid.current;if(!c||!g)return;const ctx=c.getContext('2d');if(!ctx)return;c.width=g.info.width;c.height=g.info.height;
  const image=ctx.createImageData(c.width,c.height);for(let y=0;y<c.height;y++)for(let x=0;x<c.width;x++){const occupancy=g.data[y*c.width+x],color=occupancy<0?160:255-Math.round(occupancy*2.55),i=((c.height-1-y)*c.width+x)*4;image.data[i]=color;image.data[i+1]=color;image.data[i+2]=color;image.data[i+3]=255;}ctx.putImageData(image,0,0);
  const p=pose.current;if(p&&p.header.frame_id===profile?.frame_map){const position=p.pose.pose?.position||p.pose.position;if(position){const q=g.info.origin.orientation,yaw=2*Math.atan2(q.z,q.w),dx=position.x-g.info.origin.position.x,dy=position.y-g.info.origin.position.y;ctx.fillStyle='#098466';ctx.beginPath();ctx.arc((dx*Math.cos(yaw)+dy*Math.sin(yaw))/g.info.resolution,c.height-(-dx*Math.sin(yaw)+dy*Math.cos(yaw))/g.info.resolution,4,0,Math.PI*2);ctx.fill();}}
 }
 useEffect(()=>{setMapReady(false);setNav(undefined);setMessage('');grid.current=null;pose.current=null;if(!profile||!connected)return;
  if(profile.transport==='gateway'){
   let closed=false,timer:ReturnType<typeof setTimeout>;const poll=async()=>{try{const result=await gateway<Navigation>('/api/navigation');if(!closed)setNav(result);}catch(e){if(!closed)setMessage(String(e));}finally{if(!closed)timer=setTimeout(poll,1500);}};void poll();return()=>{closed=true;clearTimeout(timer);};
  }
  const m=ros.subscribe(profile.topics.map,'nav_msgs/msg/OccupancyGrid',value=>{grid.current=value as Grid;setMapReady(true);draw();});
  const p=ros.subscribe(profile.topics.pose,profile.topics.pose_type,value=>{pose.current=value as Pose;draw();});
  return()=>{m.unsubscribe();p.unsubscribe();};
  // draw uses the profile bound to this subscription.
  // eslint-disable-next-line react-hooks/exhaustive-deps
 },[profile,connected,ros]);
 async function select(u:number,v:number){if(!profile||!connected){setMessage('Sem conexão com o robô.');return;}
  if(profile.transport==='gateway'){
   const g=nav?.grid;if(!g||nav.stop_latched||nav.active){setMessage('Libere o controle e aguarde a missão atual.');return;}
   try{await gateway('/api/navigation/goal',{x:g.origin[0]+u*g.width*g.resolution,y:g.origin[1]+v*g.height*g.resolution,yaw:0});setMessage('Destino enviado ao Nav2.');}catch(e){setMessage(e instanceof Error?e.message:String(e));}return;
  }
  const g=grid.current;if(!g)return;const x=Math.min(g.info.width-1,Math.floor(u*g.info.width)),y=Math.min(g.info.height-1,Math.floor(v*g.info.height));
  if(x<0||y<0||g.data[y*g.info.width+x]<0||g.data[y*g.info.width+x]>=25){setMessage('Escolha uma área livre observada no mapa.');return;}
  const q=g.info.origin.orientation,angle=2*Math.atan2(q.z,q.w),lx=(x+.5)*g.info.resolution,ly=(y+.5)*g.info.resolution;
  ros.publish(profile.topics.goal,'geometry_msgs/msg/PoseStamped',{header:{frame_id:profile.frame_map},pose:{position:{x:g.info.origin.position.x+lx*Math.cos(angle)-ly*Math.sin(angle),y:g.info.origin.position.y+lx*Math.sin(angle)+ly*Math.cos(angle),z:0},orientation:{x:0,y:0,z:0,w:1}}});setMessage('Destino publicado no tópico configurado.');
 }
 function click(event:React.MouseEvent<HTMLElement>){const rect=event.currentTarget.getBoundingClientRect();void select((event.clientX-rect.left)/rect.width,1-(event.clientY-rect.top)/rect.height);}
 function keyboard(event:React.KeyboardEvent<HTMLElement>){
  const delta:Record<string,[number,number]>={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,1],ArrowDown:[0,-1]};
  if(delta[event.key]){event.preventDefault();const step=1/(grid.current?.info.width||nav?.grid?.width||20),[x,y]=delta[event.key];setCursor(c=>({u:Math.max(0,Math.min(.999,c.u+x*step)),v:Math.max(0,Math.min(.999,c.v+y*step)),visible:true}));}
  if(event.key==='Enter'||event.key===' '){event.preventDefault();void select(cursor.u,cursor.v);}
 }
 return <div className="Map"><p>{message||'Clique em uma área livre para navegar'}</p><div className="map-viewport" role="button" tabIndex={0} aria-label="Selecionar destino no mapa: use setas e Enter" aria-disabled={!connected} onKeyDown={keyboard}>
 {profile?.transport==='gateway'?nav?.grid?<img alt="Mapa SLAM clicável" src={gatewayURL('/api/navigation/map.png?v='+nav.grid.version)} onClick={click} style={{width:'100%',height:'auto',display:'block'}}/>:<p>Aguardando mapa SLAM</p>:<><canvas aria-label="Mapa de ocupação ROS 2 clicável" ref={canvas} onClick={click} style={{width:'100%',height:'auto',display:mapReady?'block':'none'}}/>{!mapReady&&<p>Aguardando {profile?.topics.map||'robô selecionado'}</p>}</>}
 {cursor.visible&&<span aria-hidden="true" className="map-cursor" style={{left:cursor.u*100+'%',top:(1-cursor.v)*100+'%'}}/>}</div><small>Teclado: setas selecionam, Enter envia o destino.</small><small>{nav?.detail}</small></div>;
}
