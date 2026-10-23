import { useEffect } from 'react'
import { useStore } from 'zustand'
import { useSetAtom } from 'jotai'
import { ROStore } from '../../contexts/Store'
import { LogAtom } from '../../contexts/Molecule'
import { RosapiMenu } from '../Rosapi'
import { Map } from '../Map'

export const SwitchCode = ({which}: {which: number}) => {
    const urls = useStore(ROStore, (s) => s.Link)
    const topics = useStore(ROStore, (s) => s.robotData)
    const robotId = useStore(ROStore, (s) => s.selectedRobot?.id || '')
    const setLogData = useSetAtom(LogAtom)
    const url = which === 1 ? urls.link : urls.user
    useEffect(() => {
        if (which !== 1 && which !== 2) return
        setLogData(previous => {
            const source = previous.source
            const retired = source?.kind === 'camera' &&
                (source.robotId !== robotId || (source.slot === which && source.url !== url))
            return retired ? {msg:'',id:Date.now(),error:false} : previous
        })
    }, [robotId, url, which, setLogData])
    if (which === 3) return <RosapiMenu/>
    if (which === 4) return <Map/>
    if (which !== 1 && which !== 2) return null

    const topic = which === 1 ? topics.topic_camera_link : topics.topic_camera_user
    const name = topic.endsWith('/camera_link/image') ? 'ZED · frontal'
        : topic.endsWith('/camera_user') ? 'Câmera de usuário'
        : which === 1 ? 'Câmera principal' : 'Câmera secundária'
    if (!url) return <div className="camera-placeholder"><i className="bi bi-camera-video"/><strong>{name}</strong><p>Tópico ainda não configurado.</p></div>

    return <>
        <img key={url} alt={name} style={{minHeight:140}} src={url}
            onError={() => setLogData({msg:`Não foi possível carregar ${name.toLowerCase()}. Verifique a conexão.`,id:Date.now(),error:true,
                source:{kind:'camera',robotId,url,slot:which}})}
            onLoad={() => setLogData(previous => {
                const source = previous.source
                return source?.kind === 'camera' && source.robotId === robotId && source.url === url && source.slot === which
                    ? {msg:'',id:Date.now(),error:false} : previous
            })}/>
        <span className="camera-source" title={topic}>{name}</span>
    </>
}
