import {useEffect,useState} from 'react';
import {gateway} from '../services/GatewayAPI';
import './Research.css';
import {useAtom} from 'jotai';
import {ShowTeleopAtom} from '../contexts/Molecule';
import {useStore} from 'zustand';
import {ROStore} from '../contexts/Store';

export function navigateTo(path:string){
  window.history.pushState({}, '', path);
  window.dispatchEvent(new Event('nara:navigate'));
}

export {SpatialMap} from './SceneView';

type GraphEvent={sequence:number;graph:string;node:string;status:string;duration_s:number|null;detail:Record<string,unknown>};
type Graph={name:string;topology:{nodes:{id:string}[];edges:{source:string;target:string;conditional?:boolean}[]};nodes:Record<string,GraphEvent>};
export function GraphPage({onBack}:{onBack?:()=>void}={}){
  const [data,setData]=useState<{graphs:Graph[];events:GraphEvent[]}>({graphs:[],events:[]});const [name,setName]=useState('commands');const [node,setNode]=useState('');const [error,setError]=useState('');
  useEffect(()=>{let closed=false;let timer:ReturnType<typeof setTimeout>;const poll=async()=>{try{const d=await gateway<typeof data>('/api/orchestration');if(!closed){setData(d);setError('');}}catch(e){if(!closed)setError(String(e));}finally{if(!closed)timer=setTimeout(poll,250);}};void poll();return()=>{closed=true;clearTimeout(timer);};},[]);
  const graph=data.graphs.find(g=>g.name===name);const current=graph?.nodes[node];
  const activeId=graph?.topology.nodes.find(n=>graph.nodes[n.id]?.status==='running')?.id;
  return <section className="graph-page"><header><h1>Orquestração da NARA</h1><button onClick={()=>onBack?onBack():navigateTo('/')}>Voltar à operação</button></header><p>Execuções reais do LangGraph. A malha de colisão continua independente dos modelos.</p>
    <nav aria-label="Grafos">{data.graphs.map(g=><button key={g.name} aria-pressed={name===g.name} onClick={()=>{setName(g.name);setNode('');}}>{{commands:'Comandos e diálogo',perception:'Percepção e memória',exploration:'Missão e exploração'}[g.name]||g.name}</button>)}</nav>
    {error&&<p role="alert">{error}</p>}
    <div className="graph-workspace"><div className="graph-topology">{graph?.topology.nodes.map(n=>{const isActive=activeId===n.id;return <div className={'graph-row '+(isActive?'active-row':'')} key={n.id}><button className={'graph-node '+(graph.nodes[n.id]?.status||'idle')+(isActive?' active-now':'')} aria-pressed={node===n.id} onClick={()=>setNode(n.id)}><strong>{n.id}</strong><span>{isActive?'Executando agora':(graph.nodes[n.id]?.status||'Ainda não executado')}{graph.nodes[n.id]?.duration_s!=null?' · '+graph.nodes[n.id].duration_s+'s':''}</span></button><div className="graph-edges">{graph.topology.edges.filter(e=>e.source===n.id).map((e,i)=><span key={i}>→ {e.target}{e.conditional?' · condicional':''}</span>)}</div></div>})}{!graph&&<p>Aguardando grafo compilado no gateway…</p>}</div>
      <aside><h2>{node||'Inspecione um nó'}</h2><pre>{current?JSON.stringify(current.detail,null,2):'Selecione um nó para ver o resultado da última execução.'}</pre><h2>Eventos recentes</h2><ol>{data.events.filter(e=>e.graph===name).slice(-30).reverse().map(e=><li key={e.sequence}><strong>{e.node}</strong><span>{e.status} {e.duration_s!=null?`· ${e.duration_s}s`:''}</span></li>)}</ol></aside></div>
  </section>;
}
type MissionState={motion?:{status:string;requested_m:number|null;traveled_m:number;detail?:string};stop_latched:boolean;safety_reason:string;reset:{active:boolean;status:string;detail:string};exploration:{active:boolean;status:string;detail:string;goals_sent:number;goals_reached:number;distance_m:number}};
export function MissionBar(){
  const connected=useStore(ROStore,s=>s.isConnected);
  const [teleop,setTeleop]=useAtom(ShowTeleopAtom);
  async function toggleTeleop(){setBusy(true);try{if(teleop){setTeleop(false);await gateway('/api/explore/stop',{});}else{await gateway('/api/explore/stop',{});await gateway('/api/control/resume',{});setTeleop(true);setMessage('WASD controla a cadeira, inclusive sobre o mapa. Use mouse/setas para a câmera. Digitar no chat não move a cadeira.');}}catch(e){setMessage(String(e));}finally{setBusy(false);}}

  const [message,setMessage]=useState('');const [busy,setBusy]=useState(false);const [state,setState]=useState<MissionState>();const [error,setError]=useState('');
  useEffect(()=>{let closed=false;let timer:ReturnType<typeof setTimeout>;const poll=async()=>{try{const data=await gateway<MissionState>('/api/state');if(!closed){setState(data);setError('');}}catch{if(!closed)setError('Gateway desconectado');}finally{if(!closed)timer=setTimeout(poll,500);}};void poll();return()=>{closed=true;clearTimeout(timer);};},[]);
  useEffect(()=>{if(!message)return;const timeout=setTimeout(()=>setMessage(''),5000);return()=>clearTimeout(timeout);},[message]);
  async function action(path:string){setBusy(true);setMessage('');try{const result=await gateway<{detail?:string;message?:string;status?:string}>(path,{});setMessage(result.detail||result.message||result.status||'Solicitação concluída');}catch(e){setMessage(e instanceof Error?e.message:'Falha na solicitação');}finally{setBusy(false);}}
  const e=state?.exploration,r=state?.reset;
  const motion=state?.motion;
  const status=error||(motion&&['running','waiting_sensors','waiting_control'].includes(motion.status)?`Movimento · ${motion.traveled_m.toFixed(2)} / ${motion.requested_m??'—'} m · ${motion.status==='waiting_sensors'?'Aguardando sensores':motion.status==='waiting_control'?'Aguardando comunicação estável':'Executando'}`:r?.active?'Reset: '+r.detail:r?.status==='failed'?'Reset falhou: '+r.detail:e?.active?'Exploração · '+e.distance_m.toFixed(1)+' m · '+e.goals_reached+'/'+e.goals_sent+' metas · '+e.detail:e&&['blocked','sensor_fault','localization_fault','failed','authorization_lost','safety_fault'].includes(e.status)?e.detail:r?.status==='done'&&e?.status==='idle'?r.detail:state?.safety_reason||'Conectando ao gateway…');
  const disabled=busy||r?.active;
  return <div className="mission-bar"><button className="graph-link" onClick={()=>navigateTo('/langgraph')}>LangGraph</button><button disabled={disabled} onClick={()=>void action('/api/control/resume')}>Liberar controle</button><button disabled={disabled||!connected} title={connected?'Controle manual da cadeira':'Aguardando conexão de telemetria'} aria-pressed={teleop} onClick={()=>void toggleTeleop()}>{teleop?'Desativar WASD':'Controle WASD'}</button><button disabled={disabled||e?.active} onClick={()=>void action('/api/explore/start')}>Explorar</button><button disabled={disabled} onClick={()=>void action('/api/mapping/save')}>Salvar mapa</button><button disabled={disabled} onClick={()=>void action('/api/simulation/reset')}>{r?.active?'Resetando…':'Resetar no corredor'}</button><button className="emergency" onClick={()=>void action('/api/explore/stop')}>Parar</button><span role="status">{status}</span>{message&&<small role="status">{message}</small>}</div>;
}
