import { useState, useEffect } from 'react'
import './Configuration.css'

import { useStore } from 'zustand'
import { GlobalStore, ROStore } from '../contexts/Store'
import { useAtom, useSetAtom } from 'jotai'
import { LogAtom, ShowMenuAtom, ShowTeleopAtom, ShowRosapiAtom, ThemeAtom, ShowMapAtom, ShowBatteryAtom } from '../contexts/Molecule'

export const ConfigurationMenu = ({onManual}: {onManual:()=>void}) => {
    const [ConfigOption, setConfigOption] = useState(1)

    const ros = useStore(ROStore, (s) => s.ros)
    const isConnected = useStore(ROStore, (s) => s.isConnected)
    const userConfig = useStore(GlobalStore, (s) => s.userConfig)
    const robot = useStore(ROStore, (state) => state.selectedRobot)
    const logout = useStore(GlobalStore, (state) => state.logout)
    const [ShowMenu, setShowMenu]= useAtom(ShowMenuAtom)
    const [ShowRosapi, setShowRosapi] = useAtom(ShowRosapiAtom)
    const [StartTeleop] = useAtom(ShowTeleopAtom)
    const [Theme, setTheme] = useAtom(ThemeAtom)
    const [ShowMap, setShowMap] = useAtom(ShowMapAtom)
    const [ShowBattery, setShowBattery] = useAtom(ShowBatteryAtom)
    const setLogData = useSetAtom(LogAtom)

    useEffect(() => {
        if(isConnected === false){
            setShowRosapi(false);
        }
    }, [isConnected, setShowRosapi]);

    return (
        <div className='Configuration'>
          <button type="button" aria-label="Configurações" aria-expanded={ShowMenu} className={`configuration-button ${ShowMenu ? 'enabled' : 'disabled'}`} onClick={() => setShowMenu(!ShowMenu)}>{"<"}</button>

          <div inert={!ShowMenu} className={`configuration-panel ${ShowMenu ? 'show' : 'hide'} ${Theme === 'light' ? 'light' : 'dark'}`}>

            <div className='configuration-options'>
              <button type="button" className='configuration-options-button' onClick={() => setConfigOption(1)}>Principal</button>
              <button type="button" className='configuration-options-button' onClick={() => setConfigOption(2)}>Ferramentas</button>
              <button type="button" className='configuration-options-button' onClick={() => setConfigOption(3)}>Aparência</button>
              <button type="button" className='configuration-options-button' onClick={() => setConfigOption(4)}>Avançado</button>
            </div>

            {ConfigOption === 1 ?
            <>
            <div className='configuration-header'>
              <h1>Opções de Conexão</h1>
            </div>

            <div className='configuration-box'>
              <button type="button" aria-label="Conectar ao ROS 2" className={`configuration-box-button ${isConnected ? 'active' : ''} `} onClick={() => ros.connect()}> </button>
              <div className='configuration-box-text'> {isConnected ? 'Conectado ao ROS2!' : 'Conectar-se ao ROS2'} </div>
            </div>

            <div className='configuration-box'>
              <button type="button" aria-label="Desconectar do ROS 2" className='configuration-box-button' onClick={ros.disconnect}> </button>
              <div className='configuration-box-text'> Desconectar </div>
            </div>

            <div className='configuration-box'>
              <button type="button" aria-label="Sair da sessão" className='configuration-box-button' onClick={() => {
                logout(); setShowMenu(false); setShowRosapi(false); setLogData({msg: "Retornado a tela Inicial", id: Date.now(), error: false}); }}> </button>
              <div className='configuration-box-text'> Deslogar </div>
            </div>

            <div className='configuration-header'>
              <h1>Opções do Robô</h1>
            </div>

            <div className='configuration-box'>
              <button type="button" aria-label="Ativar ou desativar WASD" className={`configuration-box-button ${StartTeleop ? 'active' : ''} `} onClick={onManual}> </button>
              <div className='configuration-box-text'> {StartTeleop ? 'Desativar Teclado' : 'Ativar Teclado'} </div>
            </div>

            <div className='configuration-box'>
              <button type="button" aria-label="Enviar parada ao robô" className='configuration-box-button' onClick={ros.stopRobot}> </button>
              <div className='configuration-box-text'> Parar Robô </div>
            </div>
            </>
            : null}



            {ConfigOption === 2 ?
            <>
            <div className='configuration-header'>
              <h1>Ferramentas Gerais</h1>
            </div>

            <div className='configuration-box'>
              <button type="button" aria-label="Mostrar ou ocultar bateria" className={`configuration-box-button ${ShowBattery ? 'active' : ''}`} onClick={() => setShowBattery(!ShowBattery)}> </button>
              <div className='configuration-box-text'> {ShowBattery ? 'Esconder Visualização da Carga' : 'Visualização da Carga'} </div>
            </div>

            <div className='configuration-header'>
              <h1>Ferramentas do ROS2</h1>
            </div>

            {userConfig.isAdmin === true ?
            <>
            <div className='configuration-box'>
              <button type="button" aria-label="Mostrar ou ocultar mapa SLAM" className={`configuration-box-button ${ShowMap ? 'active' : ''} `} onClick={() => {if(isConnected == false && ShowMap == false){setLogData({msg: "Primeiramente conecte ao ROS!", id: Date.now(), error: true});} else{setShowMap(!ShowMap)}}}> </button>
              <div className='configuration-box-text'> {ShowMap ? 'Desativar Mapa SLAM' : 'Ativar Mapa Slam'} </div>
            </div>

            <div className='configuration-box'>
              <button type="button" aria-label="Mostrar ou ocultar menu ROS" className={`configuration-box-button ${ShowRosapi ? 'active' : ''} `} onClick={() => {if(isConnected == false){setLogData({msg: "Primeiramente conecte ao ROS!", id: Date.now(), error: true});} else{setShowRosapi(!ShowRosapi)}}}> </button>
              <div className='configuration-box-text'> {ShowRosapi ? 'Desativar Menu ROS' : 'Ativar Menu ROS'} </div>
            </div>
            </>
            : null}

            </>
            : null}


            {ConfigOption === 3 ?
            <>
            <div className='configuration-header'>
              <h1>Opções de Customização</h1>
            </div>

            <div className='configuration-box'>
              <button type="button" aria-label="Alternar tema" className={`configuration-box-button ${Theme === 'light' ? 'active' : ''} `} onClick={() => { if(Theme === 'light'){ setTheme('dark') } else{ setTheme('light') }}}> </button>
              <div className='configuration-box-text'> {Theme === 'light' ? 'Ativar Tema Escuro' : 'Ativar Tema Claro'} </div>
            </div>
            </>
            : null}


            {ConfigOption === 4 ? <section style={{padding:24}}>
              <h2>Perfil selecionado</h2><p>{robot?.name}</p><p>{robot?.transport} · {robot?.namespace}</p>
              <dl>{Object.entries(robot?.topics||{}).map(([key,value])=><div key={key}><dt>{key}</dt><dd style={{overflowWrap:'anywhere',margin:0}}>{value||'Não configurado'}</dd></div>)}</dl>
              <p>Para editar conexões, modelos e tópicos, use “Trocar robô” e “Editar cadastro”.</p>
            </section> : null}
          </div>
        </div>
    );
}
