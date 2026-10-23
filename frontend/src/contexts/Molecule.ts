import { atom } from 'jotai'

// Átomos de Ativação;
export const ShowMenuAtom = atom(false)

export const ShowRosapiAtom = atom(false)

export const ShowTeleopAtom = atom(false)

export const ShowMapAtom = atom(true)

export const ShowBatteryAtom = atom(true)

export const ShowAssistantAtom = atom(false)

// Átomos de Configurações;
export const DashboardAtom = atom({ main: 1, firstside: 2 })

export const ThemeAtom = atom('light')

export const BatteryAtom = atom(false) // Átomo para lógica da informação da bateria

// Átomos de Variáveis;
export const SpeedLimitAtom = atom({ linear: .25, angular: .4 })

//Átomos de Log Message : Use "useSetAtom" para apenas modificar o valor mas não causar renderização extra
export interface LogMessage {
    msg: string
    id: number
    error: boolean
    source?: { kind: 'camera'; robotId: string; url: string; slot: number }
}
export const LogAtom = atom<LogMessage>( { msg: '', id: 0, error: false } )
