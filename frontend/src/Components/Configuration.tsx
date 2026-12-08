import { useState } from 'react'
import './Configuration.css'

import { useStore } from 'zustand'
import { GlobalStore, ROStore } from '../contexts/Store'
import { useAtom, useSetAtom } from 'jotai'
import { TeleopSection, LogAtom, ShowMenuAtom, ShowTeleopAtom, ThemeAtom, ShowAssistantAtom, ShowBatteryAtom, SectionsAtom, currentSectionAtom, RobotsAtom, ShowRosapiAtom, ShowMapAtom, ConfigOptionAtom } from '../contexts/Molecule'

export const ConfigurationMenu = () => {
    const ros = useStore(ROStore, (s) => s.ros)
    const isConnected = useStore(ROStore, (s) => s.isConnected)
    const userConfig = useStore(GlobalStore, (s) => s.userConfig)
    const logout = useStore(GlobalStore, (state) => state.logout)
    const compute = useStore(ROStore, (state) => state.computeTopics)

    const [ShowMenu, setShowMenu]= useAtom(ShowMenuAtom)
    const [TeleopKey, setTeleopKey]= useAtom(TeleopSection)
    const [StartTeleop, setStartTeleop] = useAtom(ShowTeleopAtom)
    const [Theme, setTheme] = useAtom(ThemeAtom)
    const [ShowAssistant, setShowAssistant] = useAtom(ShowAssistantAtom)
    const [ShowBattery, setShowBattery] = useAtom(ShowBatteryAtom)
    const [ShowRosapi, setShowRosapi] = useAtom(ShowRosapiAtom)
    const [ShowMap, setShowMap] = useAtom(ShowMapAtom)
    const setSections = useSetAtom(SectionsAtom)
    const setLogData = useSetAtom(LogAtom)

    const [sRobot, setRobots] = useAtom(RobotsAtom)
    const [currentSection] = useAtom(currentSectionAtom)
    const currentRobot = useStore(ROStore, (state) => state.currentrobot)
    const robots = useStore(ROStore, (state) => state.robots)
    const setcurrentRobot = useStore(ROStore, (state) => state.setcurrentRobot)
    const addrobot = useStore(ROStore, (state) => state.addrobot)
    const updaterobots = useStore(ROStore, (state) => state.updaterobots)
    const removerobot = useStore(ROStore, (state) => state.removerobot)

    const [ConfigOption, setConfigOption] = useAtom(ConfigOptionAtom)
    const [AltSections, setAltSections] = useState<string>("")
    const [AltnewRobot, setAltnewRobot] = useState<string>("")

    return (
        <div className='Configuration'>
          <div className={`configuration-button ${ShowMenu ? 'enabled' : 'disabled'}`} onClick={() => setShowMenu(!ShowMenu)}>{"<"}</div>

          <div className={`configuration-panel ${ShowMenu ? 'show' : 'hide'} ${Theme === 'light' ? 'light' : 'dark'}`}>

            <div className='configuration-options'>
              <div className='configuration-options-button' onClick={() => setConfigOption(1)}>Principal</div>
              <div className='configuration-options-button' onClick={() => setConfigOption(2)}>Ferramentas</div>
              <div className='configuration-options-button' onClick={() => setConfigOption(3)}>Aparência</div>
              <div className='configuration-options-button' onClick={() => setConfigOption(4)}>Avançado</div>
            </div>

            {ConfigOption === 1 ?
            <>
            <div className='configuration-header'>
              <h1>Opções de Visualização</h1>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${ShowAssistant ? 'active' : ''}`} onClick={() => setShowAssistant(!ShowAssistant)}> </div>
              <div className='configuration-box-text'> {ShowAssistant ? 'Desativar Assistente' : 'Ativar Assistente'} </div>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${ShowBattery.active ? 'active' : ''}`} onClick={() => setShowBattery({...ShowBattery, active: !ShowBattery.active })}> </div>
              <div className='configuration-box-text'> {ShowBattery.active ? 'Esconder Carga' : 'Visualização da Carga'} </div>
            </div>

            <div className='configuration-box'>
              <input className="configuration-box-select"
                type="text" inputMode="numeric"
                pattern="[0-9]*" placeholder="0"
                value={AltSections}
                onChange={(e) => {
                  setAltSections(e.target.value.replace(/\D/g, ""));
                  if(Number(e.target.value) >= 1){
                    setSections(Number(e.target.value))
                  }
                }}          
              />
              <div className='configuration-box-text'> Número de Seções </div>
            </div>

            <div className='configuration-header'>
              <h1>Opções de Conexão</h1>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${isConnected ? 'active' : ''} `} onClick={() => ros.connect()}> </div>
              <div className='configuration-box-text'> {isConnected ? 'Conectado ao ROS2!' : 'Conectar-se ao ROS2'} </div>
            </div>

            <div className='configuration-box'>
              <div className='configuration-box-button' onClick={ros.disconnect}> </div>
              <div className='configuration-box-text'> Desconectar </div>
            </div>

            <div className='configuration-box'>
              <div className='configuration-box-button' onClick={() => { 
                logout(); setShowMenu(false); setLogData({msg: "Retornado a tela Inicial", id: Date.now(), error: false}); }}> </div>
              <div className='configuration-box-text'> Deslogar </div>
            </div>
            
            </>
            : null}



            {ConfigOption === 2 ?
            <>
            <div className='configuration-header'>
              <h1>Configurações da Sessão</h1>
            </div>

            <div className='configuration-header borderless'>
              <h2>Sessão Selecionada: {currentSection}</h2>
            </div>

            <div className='configuration-header borderless'>
              <h2>Robô Selecionado: {currentRobot}</h2>
            </div>

            {Object.entries(robots).map(([id]) => (
              <div key={id} className='configuration-box reduced'>
                <div className='configuration-box-list'> {id} </div>

                <div className='configuration-box-list'>
                  <div className='configuration-box-list-icon' 
                    onClick={() => {
                      setcurrentRobot( id )
                      setLogData({msg: `Robô ${id} selecionado!`, id: Date.now(), error: false}); 
                    }}>
                    <svg xmlns="http://www.w3.org/2000/svg" fill="#16afa2" viewBox="0 0 256 256"><path d="M128,24A104,104,0,1,0,232,128,104.11,104.11,0,0,0,128,24Zm0,192a88,88,0,1,1,88-88A88.1,88.1,0,0,1,128,216Zm12-88a12,12,0,1,1-12-12A12,12,0,0,1,140,128Zm44,0a12,12,0,1,1-12-12A12,12,0,0,1,184,128Zm-88,0a12,12,0,1,1-12-12A12,12,0,0,1,96,128Z"></path></svg>
                  </div>
                </div>
              </div>
            ))}

            <div className='configuration-header'>
              <h1>Visualização</h1>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${sRobot[currentSection as keyof typeof sRobot]?.which === 1 ? 'active' : ''} `} 
                onClick={() => {
                  setRobots({ ...sRobot, [currentSection]: {robot: currentRobot, which: 1} })
                  // setLogData({msg: `Câmera Principal Selecionada!`, id: Date.now(), error: false})
                }}>
                
              </div>
              <div className='configuration-box-text'> Câmera Principal </div>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${sRobot[currentSection as keyof typeof sRobot]?.which === 2 ? 'active' : ''} `} 
                onClick={() => {
                  setRobots({ ...sRobot, [currentSection]: {robot: currentRobot, which: 2} })
                  // setLogData({msg: `Câmera Secundária Selecionada!`, id: Date.now(), error: false})
                }}>
                
              </div>
              <div className='configuration-box-text'> Câmera Secundária </div>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${sRobot[currentSection as keyof typeof sRobot]?.which === 3 ? 'active' : ''} `} 
                onClick={() => {
                  setRobots({ ...sRobot, [currentSection]: {robot: currentRobot, which: 3} })
                  // setLogData({msg: `Mapa Selecionado!`, id: Date.now(), error: false})
                }}>
              </div>
              <div className='configuration-box-text'> Visualização do Mapa </div>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${sRobot[currentSection as keyof typeof sRobot]?.which === 4 ? 'active' : ''} `} 
                onClick={() => {
                  setRobots({ ...sRobot, [currentSection]: {robot: currentRobot, which: 4} })
                  if( TeleopKey === currentSection ){ setStartTeleop(false); }
                }}>
              </div>
              <div className='configuration-box-text'> Ativar Menu rosapi </div>
            </div>

            <div className='configuration-header'>
              <h1>Seleção de Ferramentas</h1>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${TeleopKey === currentSection && StartTeleop === true ? 'active' : ''} `} 
                onClick={() => {
                  if(isConnected == false){setLogData({msg: "Primeiramente conecte ao ROS!", id: Date.now(), error: true});} 
                  else if( sRobot[currentSection as keyof typeof sRobot]?.which !== 4 ){
                    setStartTeleop(!StartTeleop);
                    setTeleopKey(currentSection)
                  }
                  else {setLogData({msg: "Teleoperação em Menu rosapi não Permitida!", id: Date.now(), error: true})} 
                }}>
              </div>
              <div className='configuration-box-text'> {TeleopKey === currentSection && StartTeleop === true ? 'Desativar Teleoperação' : 'Ativar Teleoperação'} </div>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${ShowBattery.key === currentRobot && ShowBattery.active === true ? 'active' : ''}`} 
                onClick={() => {
                  setShowBattery({ active: !ShowBattery.active, key: currentRobot })
                }}> 
              </div>
              <div className='configuration-box-text'> {ShowBattery.key === currentRobot && ShowBattery.active === true ? 'Visualização da Bateria' : 'Visualização da Bateria'} </div>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${ShowMap.active === true ? 'active' : ''}`} 
                onClick={() => { setShowMap({ active: !ShowMap.active, key: currentRobot }) }}> 
              </div>
              <div className='configuration-box-text'> {ShowMap.active ===  true ? 'Desativar Mapa Lateral' : 'Ativar Mapa Lateral'} </div>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${ShowRosapi === true ? 'active' : ''}`} 
                onClick={() => { setShowRosapi(!ShowRosapi) }}> 
              </div>
              <div className='configuration-box-text'> {ShowRosapi ===  true ? 'Desativar rosapi Lateral' : 'Menu rosapi Lateral'} </div>
            </div>

            </>
            : null}


            {ConfigOption === 3 ?
            <>
            <div className='configuration-header'>
              <h1>Opções de Customização</h1>
            </div>

            <div className='configuration-box'>
              <div className={`configuration-box-button ${Theme === 'light' ? 'active' : ''} `} onClick={() => { if(Theme === 'light'){ setTheme('dark') } else{ setTheme('light') }}}> </div>
              <div className='configuration-box-text'> {Theme === 'light' ? 'Ativar Tema Escuro' : 'Ativar Tema Claro'} </div>
            </div>
            </>
            : null}


            {ConfigOption === 4 && userConfig.isAdmin === true ?
            <>
            <div className='configuration-header'>
              <h1>Cadastramento de Robôs</h1>
            </div>

            <div className='configuration-header borderless'>
              <h2>Robô Selecionado: {currentRobot}</h2>
            </div>

            {/* [id, data] */}
            {Object.entries(robots).map(([id]) => (
              <div className='configuration-box reduced'>
                <div className='configuration-box-list'> {id} </div>

                <div className='configuration-box-list'>
                  <div className='configuration-box-list-icon' 
                    onClick={() => {
                      setcurrentRobot(id);
                      setLogData({msg: `Robô ${id} selecionado!`, id: Date.now(), error: false}); 
                    }}>
                    <svg xmlns="http://www.w3.org/2000/svg" fill="#14cf88" viewBox="0 0 256 256"><path d="M128,24A104,104,0,1,0,232,128,104.11,104.11,0,0,0,128,24Zm0,192a88,88,0,1,1,88-88A88.1,88.1,0,0,1,128,216Zm12-88a12,12,0,1,1-12-12A12,12,0,0,1,140,128Zm44,0a12,12,0,1,1-12-12A12,12,0,0,1,184,128Zm-88,0a12,12,0,1,1-12-12A12,12,0,0,1,96,128Z"></path></svg>
                  </div>
                  <div className='configuration-box-list-icon' 
                    onClick={() => {
                      if(Object.keys(robots)[1] !== undefined){

                        if(currentRobot === id && Object.keys(robots)[0] !== currentRobot){ 
                          setcurrentRobot(Object.keys(robots)[0])
                        }
                        else { setcurrentRobot(Object.keys(robots)[1]) };
                        removerobot(id);
                        setLogData({msg: `Robô ${id} removido!`, id: Date.now(), error: false});

                      }
                    else { setLogData({msg: `Não é possível remover o único robô da lista!`, id: Date.now(), error: true}); }
                    }}>
                    <svg xmlns="http://www.w3.org/2000/svg" fill="#14cf88" viewBox="0 0 256 256"><path d="M205.66,194.34a8,8,0,0,1-11.32,11.32L128,139.31,61.66,205.66a8,8,0,0,1-11.32-11.32L116.69,128,50.34,61.66A8,8,0,0,1,61.66,50.34L128,116.69l66.34-66.35a8,8,0,0,1,11.32,11.32L139.31,128Z"></path></svg>
                  </div>
                </div>
              </div>
            ))}

            <div className='configuration-box reduced'>
                <input type="text" placeholder="Adicionar novo Robô" value={ AltnewRobot }
                  onChange={(e) => { setAltnewRobot( e.target.value ) }}
                  onKeyDown={(e) => { if(  e.key === "Enter" ){ if(AltnewRobot === ""){ setLogData({msg: `Não é possível adicionar um robô sem nome!`, id: Date.now(), error: true}); } else addrobot( AltnewRobot ); setAltnewRobot("") } }}
                  className="configuration-box-list input"
                />

                <div className='configuration-box-list' onClick={() => { if(AltnewRobot === ""){ setLogData({msg: `Não é possível adicionar um robô sem nome!`, id: Date.now(), error: true}); } else addrobot( AltnewRobot ); setAltnewRobot("") }}>
                  <div className='configuration-box-list-icon'>
                    <svg xmlns="http://www.w3.org/2000/svg" fill="#14cf88" viewBox="0 0 256 256"><path d="M128,24A104,104,0,1,0,232,128,104.11,104.11,0,0,0,128,24Zm0,192a88,88,0,1,1,88-88A88.1,88.1,0,0,1,128,216Zm48-88a8,8,0,0,1-8,8H136v32a8,8,0,0,1-16,0V136H88a8,8,0,0,1,0-16h32V88a8,8,0,0,1,16,0v32h32A8,8,0,0,1,176,128Z"></path></svg>
                  </div>
                </div>
            </div>

            <div className='configuration-header'>
              <h1>Configurações do Robô</h1>
            </div>

            <div className='configuration-box reduced'>
              <div className='configuration-box-list h2'> <h2>Projeto:</h2> </div>
              <input className="configuration-box-list input2" type="text" 
                placeholder="Namespace do Robô" value={robots[currentRobot].project}
                onChange={(e) => {
                    updaterobots( {...robots[currentRobot], project: e.target.value}, currentRobot )
                    compute();
                }}
                
              />
            </div>

            <div className='configuration-box reduced'>
              <div className='configuration-box-list h2'> <h2>Prefixo:</h2> </div>
              <input className="configuration-box-list input2" type="text" 
                placeholder="Namespace" value={robots[currentRobot].prefix}
                onChange={(e) => {
                    updaterobots( {...robots[currentRobot], prefix: e.target.value}, currentRobot )
                    compute();
                }}
                
              />
            </div>

            <div className='configuration-header borderless'>
              <h2>Tópicos</h2>
            </div>

            <div className='configuration-box topics'>
              <div className='configuration-box-list h3'> Comando de Velocidade: </div>
              <input className="configuration-box-list input3" type="text" 
                placeholder="Namespace" value={robots[currentRobot].topic_cmd_vel}
                onChange={(e) => {
                  updaterobots( {...robots[currentRobot], topic_cmd_vel: e.target.value}, currentRobot )
                }} 
              />
            </div>

            <div className='configuration-box topics'>
              <div className='configuration-box-list h3'> Câmera Principal: </div>
              <input className="configuration-box-list input3" type="text" 
                placeholder="Tópico da Câmera Link" value={robots[currentRobot].topic_camera_link}
                onChange={(e) => { 
                  updaterobots( {...robots[currentRobot], topic_camera_link: e.target.value}, currentRobot )
                }}
              />
            </div>

            <div className='configuration-box topics'>
              <div className='configuration-box-list h3'> Câmera Secundária: </div>
              <input className="configuration-box-list input3" type="text" 
                placeholder="Tópico da Câmera Secundária" value={robots[currentRobot].topic_camera_user}
                onChange={(e) => { 
                  updaterobots( {...robots[currentRobot], topic_camera_user: e.target.value}, currentRobot )
                }}
              />
            </div>

            <div className='configuration-box topics'>
              <div className='configuration-box-list h3'> Tópico da Bateria: </div>
              <input className="configuration-box-list input3" type="text" 
                placeholder="Tópico da Bateria" value={robots[currentRobot].topic_battery}
                onChange={(e) => { 
                  updaterobots( {...robots[currentRobot], topic_battery: e.target.value}, currentRobot )
                }}
              />
            </div>

            <div className='configuration-box topics'>
              <div className='configuration-box-list h3'> Tópico do Mapa: </div>
              <input className="configuration-box-list input3" type="text" 
                placeholder="Tópico do Mapa SLAM" value={robots[currentRobot].topic_map}
                onChange={(e) => { 
                  updaterobots( {...robots[currentRobot], topic_map: e.target.value}, currentRobot )
                }}
              />
            </div>

            <div className='configuration-box topics'>
              <div className='configuration-box-list h3'> Tópico da Localização: </div>
              <input className="configuration-box-list input3" type="text" 
                placeholder="Tópico da Posição" value={robots[currentRobot].topic_pose}
                onChange={(e) => {
                  updaterobots( {...robots[currentRobot], topic_pose: e.target.value}, currentRobot )
                }}
              />
            </div>

            <div className='configuration-box topics'>
              <div className='configuration-box-list h3'> Navegação Autônoma: </div>
              <input className="configuration-box-list input3" type="text" 
                placeholder="Tópico do Comando de Nav2" value={robots[currentRobot].topic_goal_pose}
                onChange={(e) => {
                  updaterobots( {...robots[currentRobot], topic_goal_pose: e.target.value}, currentRobot )
                }}
              />
            </div>

            <div className='configuration-header borderless'>
              <h2>Frames</h2>
            </div>

            <div className='configuration-box topics'>
              <div className='configuration-box-list h3'> Frame do Mapa: </div>
              <input className="configuration-box-list input3" type="text" 
                placeholder="Frame do Mapa" value={robots[currentRobot].frame_map}
                onChange={(e) => {
                  updaterobots( {...robots[currentRobot], frame_map: e.target.value}, currentRobot )  
                }}
              />
            </div>
            </>
            : null}

          </div>
        </div>
    );
}