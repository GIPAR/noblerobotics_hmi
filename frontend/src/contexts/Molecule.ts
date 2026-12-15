import { atom } from 'jotai';

export type ThemeMode = 'light' | 'dark';

const THEME_STORAGE_KEY = 'nara:theme';

function readStoredTheme(): ThemeMode {
  if (typeof window === 'undefined') return 'light';
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === 'dark' || saved === 'light') return saved;
  } catch {
    /* storage may be unavailable */
  }
  return 'light';
}

export function applyDocumentTheme(mode: ThemeMode): void {
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.theme = mode;
  }
}

const initialTheme = readStoredTheme();
applyDocumentTheme(initialTheme);

// Átomos de Ativação
export const ShowMenuAtom = atom(false);

export const ShowRosapiAtom = atom(false);

export const ShowTeleopAtom = atom(false);

export const ShowMapAtom = atom(true);

export const ShowBatteryAtom = atom(true);

export const ShowAssistantAtom = atom(false);

// Átomos de Configurações
export const DashboardAtom = atom({ main: 1, firstside: 2 });

const BaseThemeAtom = atom<ThemeMode>(initialTheme);
export const ThemeAtom = atom(
  (get) => get(BaseThemeAtom),
  (get, set, next: ThemeMode | ((prev: ThemeMode) => ThemeMode)) => {
    const resolved = typeof next === 'function' ? next(get(BaseThemeAtom)) : next;
    const mode: ThemeMode = resolved === 'dark' ? 'dark' : 'light';
    set(BaseThemeAtom, mode);
    applyDocumentTheme(mode);
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.setItem(THEME_STORAGE_KEY, mode);
      } catch {
        /* optional persistence */
      }
    }
  },
);

export const BatteryAtom = atom(false); // Átomo para lógica da informação da bateria

// Átomos de Variáveis
export const SpeedLimitAtom = atom({ linear: 0.25, angular: 0.4 });

// Átomos de Log Message: use "useSetAtom" para apenas modificar o valor sem causar renderização extra
export interface LogMessage {
  msg: string;
  id: number;
  error: boolean;
  source?: { kind: 'camera'; robotId: string; url: string; slot: number };
}
export const LogAtom = atom<LogMessage>({ msg: '', id: 0, error: false });
