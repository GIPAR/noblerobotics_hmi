import { formatGatewayError, gateway, gatewayURL, isCallerAbortError } from './GatewayAPI';
import type { VoiceProsody } from './SpeechService';

export const LANGUAGE_MODE_STORAGE_KEY = 'nara_language_mode';
export type LanguageMode = 'auto' | 'pt-BR' | 'en-US';
export type ResolvedLanguage = 'pt-BR' | 'en-US';

export type AssistantReplyDetail = {
  ok: boolean;
  aborted?: boolean;
  reply: string;
  language?: ResolvedLanguage;
  languageMode: LanguageMode;
};

// Keep the same backend transcript across navigation/reload in this tab.
// Logout removes it. Never share a conversation ID through localStorage.
const key = 'nara:conversation-id';
let storageFallbackId: string | undefined;
let fallbackLanguageMode: LanguageMode = 'auto';

export function isLanguageMode(value: unknown): value is LanguageMode {
  return value === 'auto' || value === 'pt-BR' || value === 'en-US';
}

export function isResolvedLanguage(value: unknown): value is ResolvedLanguage {
  return value === 'pt-BR' || value === 'en-US';
}

export function getLanguageMode(): LanguageMode {
  try {
    if (typeof localStorage !== 'undefined') {
      const saved = localStorage.getItem(LANGUAGE_MODE_STORAGE_KEY);
      if (isLanguageMode(saved)) {
        fallbackLanguageMode = saved;
        return saved;
      }
    }
  } catch {
    /* storage optional */
  }
  return fallbackLanguageMode;
}

export function setLanguageMode(mode: LanguageMode): LanguageMode {
  const next: LanguageMode = isLanguageMode(mode) ? mode : 'auto';
  fallbackLanguageMode = next;
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(LANGUAGE_MODE_STORAGE_KEY, next);
    }
  } catch {
    /* storage optional */
  }
  return next;
}

function conversationId() {
  try {
    const saved = sessionStorage.getItem(key);
    if (saved && /^[a-f0-9]{32}$/.test(saved)) return saved;
  } catch {
    /* storage optional */
  }
  if (storageFallbackId) return storageFallbackId;
  const id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('');
  try {
    sessionStorage.setItem(key, id);
  } catch {
    storageFallbackId = id;
  }
  return id;
}

export function resetAssistantConversation() {
  storageFallbackId = undefined;
  try {
    const prior = sessionStorage.getItem(key);
    if (prior) sessionStorage.removeItem(`nara:assistant-events:${prior}`);
    sessionStorage.removeItem(key);
  } catch {
    /* storage optional */
  }
}

export const assistantEventStages = [
  'inspection_arrived',
  'at_handle',
  'approach_interrupted',
  'grip_ready',
  'pull_interrupted',
  'pull_segment_complete',
  'pull_released',
  'table_arrived',
  'table_edge_retrying',
  'table_no_free_edge',
  'door_help_received',
  'door_approaching_to_inspect',
  'door_inspection_confirmed_crossing',
  'door_inspection_blocked',
  'door_inspection_confirmed',
  'door_inspection_closed',
  'door_inspection_interrupted',
  'door_crossed',
  'door_crossing_complete',
] as const;

export type AssistantEvent = {
  id: string;
  text: string;
  stage: (typeof assistantEventStages)[number];
  navigation_token: number;
  motion_epoch: number;
  language?: ResolvedLanguage;
};

export function watchAssistantEvents(receive: (event: AssistantEvent) => void) {
  const owner = conversationId();
  const cursorKey = `nara:assistant-events:${owner}`;
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  type ActivePoll = {
    aborted: boolean;
    signal?: AbortSignal;
    abort: () => void;
  };
  let activePoll: ActivePoll | null = null;
  const seen = new Set<string>();
  try {
    const saved = JSON.parse(sessionStorage.getItem(cursorKey) || '[]');
    if (Array.isArray(saved)) {
      for (const id of saved.slice(-64)) {
        if (typeof id === 'string') seen.add(id);
      }
    }
  } catch {
    /* optional */
  }

  const isDocumentHidden = () => typeof document !== 'undefined' && Boolean(document.hidden);

  const clearTimer = () => {
    if (timer !== undefined) {
      clearTimeout(timer);
      timer = undefined;
    }
  };

  function createPollHandle(): ActivePoll {
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    const timeoutSignal =
      typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function'
        ? AbortSignal.timeout(5000)
        : undefined;
    let signal: AbortSignal | undefined = controller?.signal ?? timeoutSignal;
    let cleanupTimeoutLink: (() => void) | undefined;

    if (controller && timeoutSignal) {
      if (typeof AbortSignal.any === 'function') {
        signal = AbortSignal.any([controller.signal, timeoutSignal]);
      } else {
        const onTimeoutAbort = () => controller.abort(timeoutSignal.reason);
        timeoutSignal.addEventListener('abort', onTimeoutAbort, { once: true });
        cleanupTimeoutLink = () => timeoutSignal.removeEventListener('abort', onTimeoutAbort);
        signal = controller.signal;
      }
    }

    const handle: ActivePoll = {
      aborted: false,
      signal,
      abort() {
        if (handle.aborted) return;
        handle.aborted = true;
        cleanupTimeoutLink?.();
        controller?.abort();
      },
    };
    return handle;
  }

  async function poll() {
    if (stopped || activePoll || isDocumentHidden()) return;
    clearTimer();
    const currentPoll = createPollHandle();
    activePoll = currentPoll;
    try {
      const response = await fetch(gatewayURL('/api/chat/events'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ conversation_id: owner }),
        signal: currentPoll.signal,
      });
      if (!response.ok) throw new Error('Assistant events unavailable');
      const payload = await response.json();
      if (stopped || currentPoll.aborted) return;
      if (conversationId() !== owner) {
        stopped = true;
        return;
      }
      if (Array.isArray(payload.events)) {
        for (const event of payload.events.slice(0, 4)) {
          if (
            !event ||
            typeof event.id !== 'string' ||
            event.id.length > 128 ||
            typeof event.text !== 'string' ||
            event.text.length > 2000 ||
            !assistantEventStages.includes(event.stage) ||
            seen.has(event.id)
          ) {
            continue;
          }
          seen.add(event.id);
          while (seen.size > 64) seen.delete(seen.values().next().value!);
          try {
            sessionStorage.setItem(cursorKey, JSON.stringify([...seen]));
          } catch {
            /* optional */
          }
          receive(event as AssistantEvent);
        }
      }
    } catch {
      /* keep the conversation usable during a gateway restart */
    } finally {
      if (activePoll === currentPoll) {
        activePoll = null;
        if (!stopped && !isDocumentHidden()) {
          clearTimer();
          timer = setTimeout(() => void poll(), 1000);
        }
      }
    }
  }

  const onVisibilityChange = () => {
    if (isDocumentHidden()) {
      clearTimer();
      activePoll?.abort();
      activePoll = null;
    } else if (!stopped) {
      void poll();
    }
  };

  if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
    document.addEventListener('visibilitychange', onVisibilityChange);
  }
  if (!isDocumentHidden()) void poll();

  return () => {
    stopped = true;
    clearTimer();
    activePoll?.abort();
    activePoll = null;
    if (typeof document !== 'undefined' && typeof document.removeEventListener === 'function') {
      document.removeEventListener('visibilitychange', onVisibilityChange);
    }
  };
}

type ChatApiPayload = {
  reply?: unknown;
  language?: unknown;
  language_mode?: unknown;
};

export async function askAssistantDetailed(
  prompt: string,
  languageModeOverride?: LanguageMode,
  signal?: AbortSignal,
  voiceProsody?: VoiceProsody,
): Promise<AssistantReplyDetail> {
  const effectiveMode =
    languageModeOverride && isLanguageMode(languageModeOverride)
      ? languageModeOverride
      : getLanguageMode();
  try {
    const body: Record<string, unknown> = {
      message: prompt,
      conversation_id: conversationId(),
      language_mode: effectiveMode,
    };
    if (voiceProsody) {
      body.voice_prosody = voiceProsody;
    }
    const payload = await gateway<ChatApiPayload>(
      '/api/chat',
      body,
      signal ? { signal } : undefined,
    );
    const reply =
      payload && typeof payload === 'object' && typeof payload.reply === 'string'
        ? payload.reply
        : '';
    const language =
      payload && typeof payload === 'object' && isResolvedLanguage(payload.language)
        ? payload.language
        : undefined;
    const returnedMode =
      payload && typeof payload === 'object' && isLanguageMode(payload.language_mode)
        ? payload.language_mode
        : effectiveMode;
    return {
      ok: true,
      reply,
      language,
      languageMode: returnedMode,
    };
  } catch (error) {
    const aborted =
      Boolean(signal?.aborted) ||
      (typeof isCallerAbortError === 'function' && isCallerAbortError(error, signal));
    if (aborted) {
      return {
        ok: false,
        aborted: true,
        reply: '',
        language: effectiveMode === 'en-US' ? 'en-US' : undefined,
        languageMode: effectiveMode,
      };
    }
    const isEn = effectiveMode === 'en-US';
    const defaultFallback = isEn
      ? 'Could not reach NARA.'
      : 'Não foi possível consultar a NARA.';
    const reply =
      typeof formatGatewayError === 'function'
        ? formatGatewayError(error, defaultFallback, effectiveMode)
        : error instanceof Error
          ? error.message
          : defaultFallback;
    return {
      ok: false,
      reply,
      language: isEn ? 'en-US' : undefined,
      languageMode: effectiveMode,
    };
  }
}

export async function askAssistant(
  prompt: string,
  languageModeOverride?: LanguageMode,
): Promise<string> {
  return (await askAssistantDetailed(prompt, languageModeOverride)).reply;
}
