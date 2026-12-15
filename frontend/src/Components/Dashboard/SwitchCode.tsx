import { useEffect } from 'react'
import { useStore } from 'zustand'
import { useSetAtom } from 'jotai'
import { ROStore } from '../../contexts/Store'
import { LogAtom } from '../../contexts/Molecule'
import { RosapiMenu } from '../Rosapi'
import { Map } from '../Map'
import { DetectionCamera } from './DetectionCamera'
import { useUiLanguage } from '../../i18n/messages'

export const SwitchCode = ({which}: {which: number}) => {
    const urls = useStore(ROStore, (s) => s.Link)
    const topics = useStore(ROStore, (s) => s.robotData)
    const robotId = useStore(ROStore, (s) => s.selectedRobot?.id || '')
    const gatewayRobot = useStore(ROStore, (s) => s.selectedRobot?.transport === 'gateway')
    const setLogData = useSetAtom(LogAtom)
    const { messages: ui } = useUiLanguage()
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
    const name = topic.endsWith('/camera_link/image') ? ui.cameraAltFront
        : topic.endsWith('/camera_user') ? ui.cameraUser
        : which === 1 ? ui.cameraPrimary : ui.cameraSecondary
    if (!url) return <div className="camera-placeholder"><i className="bi bi-camera-video"/><strong>{name}</strong><p>{ui.cameraTopicUnconfigured}</p></div>

    return <>
        {which===1&&gatewayRobot?<DetectionCamera key={url} liveURL={url}/>:<img key={url} alt={name} style={{minHeight:140}} src={url}
            onError={() => setLogData({msg:`${ui.cameraLoadErrorPrefix} ${name.toLowerCase()}${ui.cameraLoadErrorSuffix}`,id:Date.now(),error:true,
                source:{kind:'camera',robotId,url,slot:which}})}
            onLoad={() => setLogData(previous => {
                const source = previous.source
                return source?.kind === 'camera' && source.robotId === robotId && source.url === url && source.slot === which
                    ? {msg:'',id:Date.now(),error:false} : previous
            })}/>}
        <span className="camera-source" title={topic}>{name}</span>
    </>
}
