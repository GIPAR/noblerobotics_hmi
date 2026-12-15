import { gateway, gatewayURL } from './GatewayAPI';
export type RobotTopics={cmd_vel:string;camera_main:string;camera_secondary:string;map:string;pose:string;goal:string;battery:string;pose_type:'nav_msgs/msg/Odometry'|'geometry_msgs/msg/PoseWithCovarianceStamped'|'geometry_msgs/msg/PoseStamped'};
export type RobotProfile={id:string;name:string;description:string;namespace:string;frame_map:string;transport:'gateway'|'rosbridge';bridge_url:string;video_url:string;model_url:string;model_up:'y'|'z';topics:RobotTopics};
export type RosTopic={name:string;types:string[]};
export const listRobots=()=>gateway<{robots:RobotProfile[];ai_enabled:boolean}>('/api/robots');
export async function uploadRobotModel(file:File){
 const data=new FormData();data.append('file',file);
 const response=await fetch(gatewayURL('/api/robot-models'),{method:'POST',body:data});
 const result=await response.json().catch(()=>({})) as {detail?:unknown;model_url?:string};
 if(!response.ok)throw new Error(typeof result.detail==='string'?result.detail:'Falha ao enviar o modelo');
 return result as {model_url:string};
}
export async function saveRobot(robot:RobotProfile,editing=false){
 const response=await fetch(gatewayURL('/api/robots'+(editing?'/'+encodeURIComponent(robot.id):'')),{method:editing?'PUT':'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(robot)});
 const result=await response.json().catch(()=>({})) as {detail?:unknown};
 if(!response.ok)throw new Error(typeof result.detail==='string'?result.detail:'Verifique os tópicos e endereços informados');
 return result as RobotProfile;
}
export function discoverRosbridge(url:string):Promise<RosTopic[]>{
 return new Promise((resolve,reject)=>{
  const ws=new WebSocket(url);let finished=false;
  const timer=setTimeout(()=>finish(new Error('ROSBridge não respondeu em 10 segundos')),10000);
  function finish(error?:Error,data?:RosTopic[]){if(finished)return;finished=true;clearTimeout(timer);ws.close();if(error)reject(error);else resolve(data||[]);}
  ws.onopen=()=>ws.send(JSON.stringify({op:'call_service',service:'/rosapi/topics',id:'registry-topics',args:{}}));
  ws.onmessage=e=>{try{const data=JSON.parse(e.data);if(data.id==='registry-topics'&&data.op==='service_response'){
   if(data.result===false)return finish(new Error('rosapi/topics indisponível'));
   finish(undefined,(data.values?.topics||[]).map((name:string,i:number)=>({name,types:[data.values?.types?.[i]].filter(Boolean)})));
  }}catch{finish(new Error('Resposta ROS inválida'));}};
  ws.onerror=()=>finish(new Error('Não foi possível conectar ao ROSBridge informado'));
  ws.onclose=()=>{if(!finished)finish(new Error('ROSBridge encerrou a conexão'));};
 });
}
