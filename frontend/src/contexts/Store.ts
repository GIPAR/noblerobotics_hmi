import { create } from 'zustand'
import { ROS2Service } from '../services/ROS2Service'
import type { RobotProfile } from '../services/RobotRegistry'
import { gatewayURL } from '../services/GatewayAPI'
import {
  getLanguageMode,
  resetAssistantConversation,
  setLanguageMode as persistLanguageMode,
  type LanguageMode,
} from '../services/LLMService'
import { speechService } from '../services/SpeechService'

const defaultuserConfig = { Login: false, isAdmin: false, Intro: true }
const nullUser = { name: '' }

function persistedUserConfig() {
  if (typeof window === 'undefined') return defaultuserConfig
  try {
    const value = JSON.parse(window.localStorage.getItem('nara:hmi-session') || 'null')
    if (value && typeof value === 'object') return { ...defaultuserConfig, ...value }
  } catch { /* storage may be disabled in an embedded browser */ }
  return defaultuserConfig
}

// Loja 1/2 => Loja Geral
interface GlobalState {
  User: typeof nullUser
  setUser: (newuser: typeof nullUser) => void

  userConfig: typeof defaultuserConfig
  setuserConfig: (newconfig: typeof defaultuserConfig ) => void
  logout: () => void
}

export const GlobalStore = create<GlobalState>()((set) => ({
  User: nullUser,
  setUser: ( newuser: typeof nullUser ) => set({ User: newuser }),

  userConfig: persistedUserConfig(),
  setuserConfig: ( newconfig ) => {
    if (typeof window !== 'undefined') {
      try { window.localStorage.setItem('nara:hmi-session', JSON.stringify(newconfig)) } catch { /* optional persistence */ }
    }
    set({ userConfig: newconfig })
  },
  logout: () => {
    ROStore.getState().ros.disconnect();
    ROStore.setState({selectedRobot:null});
    void fetch(gatewayURL('/api/logout'),{method:'POST'}).catch(()=>{});
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.removeItem('nara:hmi-session')
      } catch { /* storage may be disabled in an embedded browser */ }
    }
    resetAssistantConversation();
    speechService.resetSessionLanguage();
    ChatStore.setState({History:[], unreadCount: 0, lastReply: ''});
    set({ userConfig: defaultuserConfig, User: nullUser })
  },
}))



// Loja 2/2 => Loja ROS

const defaultbatteryConfig: { voltage: number | null; percentage: number | null; status: string } = {
  voltage: null, percentage: null, status: 'Sem dados',
}
const defaultrobotData = {
  project: 'noblenara',
  prefix: '',

  topic_cmd_vel: '/noblenara/alfa/cmd_vel',
  topic_camera_link: '/noblenara/alfa/camera_link/image',
  topic_camera_user: '/noblenara/alfa/camera_user',
  topic_map: '/noblenara/alfa/map',
  topic_pose: '/noblenara/alfa/pose',
  topic_goal_pose: '/noblenara/alfa/goal_pose',
  topic_battery: '/noblenara/alfa/battery_status',

  frame_map: 'noblenara/alfa/map'
}
const defaultLink = {link: '/api/camera_stream', user: '/api/camera_stream'}

interface ROSProps {
  selectedRobot: RobotProfile | null
  selectRobot: (profile:RobotProfile) => void
  isConnected: boolean
  setisConnected: ( newState: boolean ) => void

  ros: ROS2Service
  rosapiData: Record<string, string | string[] | number | boolean>
  setrosapiData: ( newState: Record<string, string | string[] | number | boolean>, ) => void
  batteryData: typeof defaultbatteryConfig
  setbatteryData: ( newconfig: typeof defaultbatteryConfig ) => void
  robotData: typeof defaultrobotData
  setrobotData: ( newData: typeof defaultrobotData ) => void

  Link: typeof defaultLink
  setLink: ( newLink: typeof defaultLink ) => void
  
  computeTopics: () => void
  computeLinks: () => void
}

export const ROStore = create<ROSProps>()((set,get) => ({
  selectedRobot:null,
  selectRobot:(profile)=>{
    get().ros.configure(profile);
    set({selectedRobot:profile,batteryData:defaultbatteryConfig,robotData:{project:profile.name,prefix:profile.namespace,
      topic_cmd_vel:profile.topics.cmd_vel,topic_camera_link:profile.topics.camera_main,topic_camera_user:profile.topics.camera_secondary,
      topic_map:profile.topics.map,topic_pose:profile.topics.pose,topic_goal_pose:profile.topics.goal,topic_battery:profile.topics.battery,frame_map:profile.frame_map}});
    get().computeLinks();
  },
  isConnected: false,
  setisConnected: ( newState: boolean ) => set({ isConnected: newState }),

  ros: new ROS2Service(),
  rosapiData: {} as Record<string, string | string[] | number | boolean>,
  setrosapiData: ( newState: Record<string, string | string[] | number | boolean>) => set({ rosapiData: newState }),
  batteryData: defaultbatteryConfig,

  setbatteryData: ( newconfig ) => set({ batteryData: newconfig }),
  robotData: defaultrobotData,
  setrobotData: ( newData ) => set({ robotData: newData }),

  Link: defaultLink,
  setLink: ( newLink ) => set({ Link: newLink }),

  computeTopics: () => {const profile=get().selectedRobot;if(profile)get().selectRobot(profile);},
  computeLinks: () => {
    const profile=get().selectedRobot;if(!profile)return;
    const link=(slot:'main'|'secondary')=>profile.topics[slot==='main'?'camera_main':'camera_secondary']?(profile.transport==='gateway'?
       gatewayURL('/api/robots/'+encodeURIComponent(profile.id)+'/camera/'+slot):profile.video_url.replace(/\/$/,'')+'/stream?topic='+encodeURIComponent(profile.topics[slot==='main'?'camera_main':'camera_secondary'])+'&type=mjpeg'):'';
    set({Link:{link:link('main'),user:link('secondary')}});
  },
}))
// Loja 3/3 => Loja chatBot

interface Message {
  role: "user" | "assistant";
  content: string;
}

const defaultHistory: Message[] = [];

interface ChatProps {
  History: typeof defaultHistory;
  unreadCount: number;
  ttsMuted: boolean;
  lastReply: string;
  languageMode: LanguageMode;
  setHistory: ( role: "user" | "assistant", content: string ) => void;
  incrementUnread: () => void;
  clearUnread: () => void;
  setTtsMuted: (muted: boolean) => void;
  setLastReply: (text: string) => void;
  setLanguageMode: (mode: LanguageMode) => void;
}

function syncDocumentLanguage(mode: LanguageMode) {
  if (typeof document !== 'undefined' && document.documentElement) {
    document.documentElement.lang = mode === 'en-US' ? 'en' : 'pt-BR';
  }
}

const initialLanguageMode = getLanguageMode();
syncDocumentLanguage(initialLanguageMode);

export const ChatStore = create<ChatProps>((set, get) => ({
  History: defaultHistory,
  unreadCount: 0,
  ttsMuted: false,
  lastReply: '',
  languageMode: initialLanguageMode,

  setHistory: ( role: "user" | "assistant", content: string ) => {
    const History = get().History;

    set({
      History: [...History, { role: role, content: content }].slice(-40),
    });
  },
  incrementUnread: () => set({ unreadCount: get().unreadCount + 1 }),
  clearUnread: () => set({ unreadCount: 0 }),
  setTtsMuted: (muted: boolean) => set({ ttsMuted: muted }),
  setLastReply: (text: string) => set({ lastReply: text }),
  setLanguageMode: (mode: LanguageMode) => {
    const next = persistLanguageMode(mode);
    syncDocumentLanguage(next);
    speechService.setLanguageMode(next);
    set({ languageMode: next });
  },
}));
