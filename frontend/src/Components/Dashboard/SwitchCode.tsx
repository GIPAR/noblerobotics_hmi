import { useRef } from 'react'
import { useStore } from 'zustand'
import { useSetAtom } from 'jotai'
import { ROStore } from '../../contexts/Store'
import { LogAtom } from '../../contexts/Molecule'
import { RosapiMenu } from '../Rosapi'
import { Map } from '../Map'


export const SwitchCode = ({ robot, which }: { robot: string, which: number }) => {
    const robotData = useStore(ROStore, (s) => s.robots[robot])
    const convert = useStore(ROStore, (s) => s.ConvertTopic)
    const setLogData = useSetAtom(LogAtom)
    const cameraLoadedRef = useRef<{ main: boolean | null; minor: boolean | null }>({  main: null,  minor: null });
    if (!robotData) return null

    const Camera_Handle = () => {

        let topic

        if( which === 1 ){ topic = useStore(ROStore, (s) => s.robots[robot].topic_camera_link) }
        else{ topic = useStore(ROStore, (s) => s.robots[robot].topic_camera_user) }

        topic = convert(topic)

        return(
            <>
                <img src={ convert(topic) }
                    onError={() => {
                        if(cameraLoadedRef.current.main !== false){
                            cameraLoadedRef.current.main = false;}
                            setLogData({msg: "Erro ao carregar a câmera, verifique a conexão.", id: Date.now(), error: true});}}
                    onLoad={() => {
                        if (cameraLoadedRef.current.main !== true){
                            cameraLoadedRef.current.main = true
                            setLogData({msg: "Camera carregada com sucesso.", id: Date.now(), error: false})
                        }}}
                />
            </>
        )

    }

    return (
        <>
        {(which === 1 || which === 2) && <Camera_Handle />}

        {which === 3 && <Map robot={robot} />}

        {which === 4 && <RosapiMenu/>}
        </>
        );
    }