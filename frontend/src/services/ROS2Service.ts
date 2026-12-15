/** Selected profile owns every subscription and publication. */
import { LogAtom } from '../contexts/Molecule';
import { ROStore } from '../contexts/Store';
import { getDefaultStore } from 'jotai';
import { gateway, gatewayURL } from './GatewayAPI';
import type { Telemetry } from './GatewayAPI';
import type { RobotProfile } from './RobotRegistry';
import { applyOperationalSnapshot } from './useRobotControl';
export class ROS2Service {
 private ws:WebSocket|null=null;
 private listeners:Record<string,{type:string;callback:(message:unknown)=>void}[]>={};
 private desired=false;private generation=0;
 private reconnect:ReturnType<typeof setTimeout>|undefined;
 private motionPending=false;private motionEpoch=-1;
 public profile:RobotProfile|null=null;
 public hostIP=window.location.hostname;
 public configure(profile:RobotProfile){this.disconnect();this.profile=profile;this.listeners={};}
 public connect=async():Promise<boolean>=>{
  if(!this.profile)return false;
  if(this.ws&&this.ws.readyState<=WebSocket.OPEN)return true;
  if(this.reconnect!==undefined){clearTimeout(this.reconnect);this.reconnect=undefined;}
  this.desired=true;const generation=++this.generation;const profile=this.profile;
  try{
   let url=profile.bridge_url;
   if(profile.transport==='gateway'){
    const state=await gateway<{motion_epoch:number;robot_codename:string}>('/api/state');
    if(generation!==this.generation)return false;
    if(profile.namespace.replace(/^\//,'')!=='noblenara/'+state.robot_codename)throw new Error('O gateway não atende o robô selecionado');
    this.motionEpoch=state.motion_epoch;
    const target=new URL(gatewayURL('/ws'),window.location.href);target.protocol=target.protocol==='https:'?'wss:':'ws:';url=target.href;
   }
   const ws=new WebSocket(url);this.ws=ws;
   ws.onopen=()=>{if(generation!==this.generation){ws.close();return;}ROStore.getState().setisConnected(true);ROStore.getState().computeLinks();
    if(profile.transport==='rosbridge')for(const [topic,entries] of Object.entries(this.listeners))if(entries.length)this.send({op:'subscribe',topic,type:entries[0].type,throttle_rate:100,queue_length:1});
   };
   ws.onmessage=e=>{if(generation!==this.generation)return;try{const data=JSON.parse(e.data);
    if(data.type==='TELEMETRY')this.receive(data.payload);
    if(data.op==='publish'&&data.topic)this.emit(data.topic,data.msg);
    if(data.op==='service_response')ROStore.getState().setrosapiData(data.values||{});
   }catch{this.log('Telemetria inválida recebida');}};
   ws.onclose=()=>{if(generation!==this.generation)return;ROStore.getState().setisConnected(false);this.ws=null;
    this.scheduleReconnect();};
   ws.onerror=()=>ws.close();return true;
  }catch(e){if(generation!==this.generation)return false;this.log(e instanceof Error?e.message:'Conexão indisponível');ROStore.getState().setisConnected(false);
   this.scheduleReconnect();return false;}
 };
 private scheduleReconnect(){
  if(this.reconnect!==undefined){clearTimeout(this.reconnect);this.reconnect=undefined;}
  if(this.desired)this.reconnect=setTimeout(()=>{this.reconnect=undefined;void this.connect();},2000);
 }
 public syncMotionEpoch=(epoch:number)=>{
  if(Number.isFinite(epoch)&&epoch>=0)this.motionEpoch=epoch;
 };
 private send(message:unknown){if(this.ws?.readyState===WebSocket.OPEN)this.ws.send(JSON.stringify(message));}
 private emit(topic:string,message:unknown){for(const entry of this.listeners[topic]||[])entry.callback(message);}
 private receive(t:Telemetry){
  if(t.motion_epoch!==undefined)this.motionEpoch=t.motion_epoch;
  applyOperationalSnapshot(t);
  const profile=this.profile;if(!profile)return;
  this.emit(profile.topics.pose,{header:{frame_id:profile.namespace.replace(/^\//,'')+'/odom'},pose:{pose:{position:{x:t.x,y:t.y,z:0},orientation:{x:0,y:0,z:Math.sin(t.yaw/2),w:Math.cos(t.yaw/2)}}}});
 }
 public disconnect=()=>{
  this.desired=false;if(this.reconnect!==undefined){clearTimeout(this.reconnect);this.reconnect=undefined;}
  if(this.ws?.readyState===WebSocket.OPEN)this.stopRobot();
  this.generation++;this.ws?.close();this.ws=null;ROStore.getState().setisConnected(false);
 };
 public subscribe=(topic:string,type:string,callback:(message:unknown)=>void)=>{
  const entries=this.listeners[topic]||=[];entries.push({type,callback});
  if(entries.length===1&&this.profile?.transport==='rosbridge')this.send({op:'subscribe',topic,type,throttle_rate:100,queue_length:1});
  return {unsubscribe:()=>this.unsubscribe(topic,callback)};
 };
 public unsubscribe=(topic:string,callback:(message:unknown)=>void)=>{
  this.listeners[topic]=(this.listeners[topic]||[]).filter(e=>e.callback!==callback);
  if(!this.listeners[topic].length&&this.profile?.transport==='rosbridge')this.send({op:'unsubscribe',topic});
 };
 public publish=(topic:string,type:string,message:unknown)=>{
  if(this.profile?.transport==='rosbridge'){this.send({op:'publish',topic,type,msg:message});return;}
  if(topic!==this.profile?.topics.goal)return;
  const m=message as {pose:{position:{x:number;y:number};orientation:{z:number;w:number}}};
  void gateway('/api/navigation/goal',{x:m.pose.position.x,y:m.pose.position.y,yaw:2*Math.atan2(m.pose.orientation.z,m.pose.orientation.w)}).catch(e=>this.log(e.message));
 };
 public publishVelocity=async(linear:number,angular:number)=>{
  if(!ROStore.getState().isConnected||!this.profile)return;
  if(this.profile.transport==='rosbridge'){
   this.publish(this.profile.topics.cmd_vel,'geometry_msgs/msg/Twist',{linear:{x:linear,y:0,z:0},angular:{x:0,y:0,z:angular}});return;
  }
  if(this.motionPending)return;this.motionPending=true;
  try{await gateway('/api/motion',{linear,angular,motion_epoch:this.motionEpoch});}catch(e){this.log(e instanceof Error?e.message:'Falha no movimento');}finally{this.motionPending=false;}
 };
 public stopRobot=async():Promise<boolean>=>{
  if(this.profile?.transport==='rosbridge'){
   if(this.ws?.readyState!==WebSocket.OPEN)return false;
   this.publish(this.profile.topics.cmd_vel,'geometry_msgs/msg/Twist',{linear:{x:0,y:0,z:0},angular:{x:0,y:0,z:0}});return true;
  }
  if(!this.profile)return false;
  this.motionEpoch=-1;
  try{await gateway('/api/explore/stop',{});return true;}catch(e){this.log(e instanceof Error?e.message:'Parada não confirmada');return false;}
 };
 public callrosapi=async(call:string)=>{
  if(this.profile?.transport==='rosbridge'){if(['topics','services','nodes'].includes(call))this.send({op:'call_service',service:'/rosapi/'+call,id:'hmi-'+Date.now(),args:{}});return;}
  try{const info=await gateway<{topics:{name:string}[]}>('/api/ros/topics');ROStore.getState().setrosapiData({[call]:call==='topics'?info.topics.map(t=>t.name):[]});}
  catch(e){this.log(e instanceof Error?e.message:'Gateway indisponível');}
 };
 private lastError='';private lastErrorAt=0;
 private log(msg:string){if(msg===this.lastError&&Date.now()-this.lastErrorAt<3000)return;this.lastError=msg;this.lastErrorAt=Date.now();getDefaultStore().set(LogAtom,{msg,id:Date.now(),error:true});}
}
