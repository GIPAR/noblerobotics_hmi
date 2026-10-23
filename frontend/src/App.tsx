import {useEffect,useState} from 'react';
import {useStore} from 'zustand';
import {useAtom,useSetAtom} from 'jotai';
import {Intro} from './Components/Intro';
import {Dashboard} from './Components/Dashboard/Dashboard';
import {ConfigurationMenu} from './Components/Configuration';
import {MessageLog} from './Components/MessageLog';
import {RobotSelection} from './Components/RobotSelection';
import {GlobalStore,ROStore} from './contexts/Store';
import {ThemeAtom,ShowTeleopAtom,DashboardAtom} from './contexts/Molecule';
import {gateway} from './services/GatewayAPI';
import type {RobotProfile} from './services/RobotRegistry';
import './App.css';
function navigate(path:string){history.pushState({},'',path);window.dispatchEvent(new PopStateEvent('popstate'));}
function App(){
 const [route,setRoute]=useState(location.pathname),[checking,setChecking]=useState(true),[message,setMessage]=useState('');
 const userConfig=useStore(GlobalStore,s=>s.userConfig),logout=useStore(GlobalStore,s=>s.logout);
 const robot=useStore(ROStore,s=>s.selectedRobot),ros=useStore(ROStore,s=>s.ros),connected=useStore(ROStore,s=>s.isConnected);
 const [theme]=useAtom(ThemeAtom),[manual,setManual]=useAtom(ShowTeleopAtom),setTeleop=useSetAtom(ShowTeleopAtom);
 const setDashboard=useSetAtom(DashboardAtom);
 useEffect(()=>{const change=()=>setRoute(location.pathname);window.addEventListener('popstate',change);return()=>window.removeEventListener('popstate',change);},[]);
 useEffect(()=>{let cancelled=false;gateway<{username:string;role:string}>('/api/session').then(session=>{
  if(!cancelled)GlobalStore.getState().setuserConfig({Login:true,isAdmin:session.role==='admin',Intro:false});
 }).catch(()=>{if(!cancelled)logout();}).finally(()=>!cancelled&&setChecking(false));return()=>{cancelled=true;};},[logout]);
 useEffect(()=>()=>ros.disconnect(),[ros]);
 function choose(profile:RobotProfile){setTeleop(false);setMessage('');setDashboard({main:1,firstside:2});ROStore.getState().selectRobot(profile);navigate('/operacao');void ros.connect();}
 function selectAnother(){setTeleop(false);ros.disconnect();navigate('/robos');}
 async function enableManual(){try{if(!connected)return;if(manual){setManual(false);ros.stopRobot();return;}
  if(robot?.transport==='gateway')await gateway('/api/control/resume',{});setManual(true);setMessage('');
 }catch(error){setMessage(error instanceof Error?error.message:String(error));}}
 if(checking)return <div className="session-loading" role="status">Verificando sessão…</div>;
 if(!userConfig.Login)return <Intro/>;
 if(!robot||route!=='/operacao')return <RobotSelection onChoose={choose}/>;
 return <div className={'App app-ready operating '+theme}><header className="operation-bar"><div className="operation-title"><strong>{robot.name}</strong><small>{connected?'ROS conectado':'ROS desconectado'}</small></div><nav>
  <button onClick={selectAnother}>Trocar robô</button>
  {!connected&&<button onClick={()=>void ros.connect()}>Conectar</button>}
  {robot.transport==='gateway'&&<button disabled={!connected} onClick={()=>void gateway('/api/control/resume',{}).then(()=>setMessage('Controle liberado')).catch(e=>setMessage(e.message))}>Liberar controle</button>}
  <button disabled={!connected} aria-pressed={manual} onClick={()=>void enableManual()}>{manual?'Desativar WASD':'Controle WASD'}</button>
  <button className="stop-button" onClick={async()=>{setManual(false);setMessage('Solicitando parada…');const sent=await ros.stopRobot();setMessage(sent?'Comando de parada enviado':'Sem conexão: parada não confirmada');}}>Parar</button>
 </nav></header><main><MessageLog/>{message&&<p className="operation-message" role="status">{message}</p>}<ConfigurationMenu onManual={()=>void enableManual()}/><Dashboard/></main></div>;
}
export default App;
