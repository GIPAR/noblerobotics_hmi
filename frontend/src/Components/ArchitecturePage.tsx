import {useEffect,useState} from 'react';
import {gateway} from '../services/GatewayAPI';
import './ArchitecturePage.css';
type Block={id:string;name:string;layer:string;lines:number;purpose:string;symbols:string[];status:string};
type Edge={source:string;target:string;kind:string;label?:string};
type CodeMap={nodes:Block[];edges:Edge[];limits:string};
const timeline=[
 ['Entrar','Intro.tsx → people.py → auth.py','O login original abre uma sessão assinada. O servidor define a permissão.'],
 ['Selecionar','RobotSelection.tsx → robots.py','O cadastro fornece modelo 3D, conexão, câmeras e tópicos do robô.'],
 ['Conectar','Store.ts → ROS2Service.ts','O perfil escolhido configura as assinaturas e publicações ROS.'],
 ['Observar','Dashboard.tsx → SwitchCode.tsx → Map.tsx','Câmeras e mapa observado chegam dos sensores; nenhuma cena do Gazebo é usada como mapa.'],
 ['Comandar','TeleopService.tsx / Map.tsx → ROS2Service.ts','WASD publica movimento. O clique no mapa envia um destino ao transporte configurado.'],
 ['Executar e acompanhar','Gateway ROS / ROSBridge → Nav2 / segurança','O controle local e a ponte de segurança (30 Hz) executam e vetam o movimento de forma estritamente independente do LLM/VLM.'],
];
export function ArchitecturePage({onBack}:{onBack:()=>void}){
 const [data,setData]=useState<CodeMap>(),[error,setError]=useState(''),[query,setQuery]=useState(''),[focus,setFocus]=useState<Block>();
 useEffect(()=>{let closed=false;gateway<CodeMap>('/api/code-map').then(v=>!closed&&setData(v)).catch(e=>!closed&&setError(String(e)));return()=>{closed=true;};},[]);
 const filtered=data?.nodes.filter(n=>(n.id+' '+n.purpose+' '+n.symbols.join(' ')).toLowerCase().includes(query.toLowerCase()))||[];
 const links=focus?data?.edges.filter(e=>e.source===focus.id||e.target===focus.id)||[]:[];
 const layers=[...new Set(filtered.map(n=>n.layer))];
 return <main className="architecture-page"><header><div><h1>Código e comunicação</h1></div><button onClick={onBack}>Voltar</button></header>
 <section aria-labelledby="timeline-title"><h2 id="timeline-title">Da entrada ao movimento</h2><ol className="code-timeline">{timeline.map(([name,files,text],i)=><li key={name}><span>{i+1}</span><div><h3>{name}</h3><code>{files}</code><p>{text}</p></div></li>)}</ol></section>
 <section className="code-browser" aria-labelledby="blocks-title"><div className="code-browser-header"><div><h2 id="blocks-title">Cada arquivo, um bloco</h2><p>{data?`${data.nodes.length} arquivos · ${data.edges.length} conexões`:'Carregando mapa do código…'}</p></div><label>Buscar arquivo, função ou responsabilidade<input type="search" value={query} onChange={e=>setQuery(e.target.value)} placeholder="Ex.: câmera, RobotSelection, safety"/></label></div>
 {error&&<p role="alert">{error}</p>}<p>{data?.limits}</p><div className="code-layout"><div>{layers.map(layer=><section className="code-layer" key={layer}><h3>{layer}</h3><div className="code-blocks">{filtered.filter(n=>n.layer===layer).map(n=><button key={n.id} aria-pressed={focus?.id===n.id} onClick={()=>setFocus(n)}><strong>{n.name}</strong><small>{n.lines} linhas</small><span>{n.purpose}</span>{n.status.includes('futura')&&<em>IA · fase futura</em>}</button>)}</div></section>)}{data&&!filtered.length&&<p>Nenhum arquivo corresponde à busca.</p>}</div>
 <aside aria-label="Conexões do arquivo selecionado">{focus?<><h3>{focus.name}</h3><code>{focus.id}</code><p>{focus.purpose}</p><p>{focus.lines} linhas · {focus.status}</p><h4>Definições</h4><p>{focus.symbols.join(', ')||'Estilos, configuração ou execução de módulo.'}</p><h4>Blocos conectados</h4>{links.map((e,i)=>{const other=e.source===focus.id?e.target:e.source;return <button key={i} onClick={()=>setFocus(data?.nodes.find(n=>n.id===other))}><small>{e.source===focus.id?'→ utiliza / envia':'← utilizado / recebido'} · {e.kind==='import'?'importação':e.label}</small><span>{other}</span></button>;})}{!links.length&&<p>Sem importações locais extraídas. Configurações podem ser carregadas por launch ou em tempo de execução.</p>}</>:<><h3>Explore as conexões</h3><p>Selecione um bloco para ver suas definições, arquivos de origem e destinos. Cada conexão abre o próximo arquivo.</p></>}</aside></div></section></main>;
}
