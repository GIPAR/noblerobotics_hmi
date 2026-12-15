export const gatewayURL = (path: string) => `${import.meta.env.VITE_GATEWAY_URL || ''}${path}`;

export type GatewayRequestOptions = {
  timeoutMs?: number;
  signal?: AbortSignal;
  headers?: Record<string, string>;
};

export type GatewayConditionalOptions = {
  etag?: string | null;
  timeoutMs?: number;
  signal?: AbortSignal;
  headers?: Record<string, string>;
};

export type GatewayConditionalResult<T> =
  | { status: 304; etag: string | null }
  | { status: 200; data: T; etag: string | null };

function makeAbortReason(message: string, name: 'AbortError' | 'TimeoutError'): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException(message, name);
  }
  const err = new Error(message);
  err.name = name;
  return err;
}

export function composeAbortSignal(
  timeoutMs: number,
  externalSignal?: AbortSignal,
): { signal: AbortSignal; cleanup: () => void } {
  const controller = new AbortController();
  const onExternalAbort = () => {
    controller.abort(externalSignal?.reason ?? makeAbortReason('Request aborted', 'AbortError'));
  };

  if (externalSignal) {
    if (externalSignal.aborted) {
      onExternalAbort();
      return { signal: controller.signal, cleanup: () => {} };
    }
    externalSignal.addEventListener('abort', onExternalAbort, { once: true });
  }

  const timer =
    Number.isFinite(timeoutMs) && timeoutMs > 0
      ? setTimeout(() => {
          controller.abort(makeAbortReason('signal timed out', 'TimeoutError'));
        }, timeoutMs)
      : undefined;

  const cleanup = () => {
    if (timer !== undefined) clearTimeout(timer);
    if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort);
  };

  return { signal: controller.signal, cleanup };
}

export function isCallerAbortError(error: unknown, externalSignal?: AbortSignal): boolean {
  if (externalSignal) {
    return externalSignal.aborted;
  }
  if (error && typeof error === 'object') {
    const name = 'name' in error ? String((error as { name?: unknown }).name || '') : '';
    const message = 'message' in error ? String((error as { message?: unknown }).message || '') : '';
    if (name === 'AbortError' && !/timed out/i.test(message)) return true;
  }
  return false;
}

export function isTimeoutOrAbortError(error: unknown): boolean {
  if (!error || typeof error !== 'object') {
    return typeof error === 'string' && /timeout|timed out|aborted/i.test(error);
  }
  const name = 'name' in error ? String((error as { name?: unknown }).name || '') : '';
  const message = 'message' in error ? String((error as { message?: unknown }).message || '') : '';
  return (
    name === 'TimeoutError' ||
    name === 'AbortError' ||
    /signal timed out|timed out|timeout|aborted/i.test(message)
  );
}

export type GatewayErrorLang = 'pt' | 'en' | 'pt-BR' | 'en-US' | 'auto';

const GATEWAY_ERROR_TEXT = {
  pt: {
    defaultFallback: 'Não foi possível comunicar com o robô.',
    timeout: 'Tempo esgotado na comunicação com o robô. Tente novamente em instantes.',
    network: 'Falha de conexão com o gateway do robô.',
  },
  en: {
    defaultFallback: 'Could not communicate with the robot.',
    timeout: 'Communication with the robot timed out. Please try again shortly.',
    network: 'Failed to connect to the robot gateway.',
  },
} as const;

export class GatewayHttpError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'GatewayHttpError';
    this.status = status;
  }
}

export function isUnauthorizedError(error: unknown): boolean {
  if (!error || typeof error !== 'object') return false;
  if ('status' in error && (error as { status?: unknown }).status === 401) {
    return true;
  }
  if ('message' in error) {
    const msg = String((error as { message?: unknown }).message || '');
    if (/^Gateway:\s*HTTP\s*401\b/i.test(msg)) return true;
  }
  return false;
}

export function resolveGatewayErrorLang(lang?: GatewayErrorLang | string | null): 'pt' | 'en' {
  if (lang === 'en' || lang === 'en-US') return 'en';
  if (lang === 'pt' || lang === 'pt-BR' || lang === 'auto') return 'pt';
  try {
    if (typeof localStorage !== 'undefined') {
      const saved = localStorage.getItem('nara_language_mode');
      if (saved === 'en-US') return 'en';
      if (saved === 'pt-BR' || saved === 'auto') return 'pt';
    }
  } catch {
    /* storage optional */
  }
  if (typeof document !== 'undefined' && document.documentElement?.lang === 'en') {
    return 'en';
  }
  return 'pt';
}

export function formatGatewayError(
  error: unknown,
  fallback?: string,
  lang?: GatewayErrorLang | string | null,
): string {
  const table = GATEWAY_ERROR_TEXT[resolveGatewayErrorLang(lang)];
  const effectiveFallback = fallback ?? table.defaultFallback;
  if (isTimeoutOrAbortError(error)) {
    return table.timeout;
  }
  if (error && typeof error === 'object' && 'message' in error) {
    const name = 'name' in error ? String((error as { name?: unknown }).name || '') : '';
    const msg = String((error as { message?: unknown }).message || '').trim();
    if (!msg) return effectiveFallback;
    if (
      name === 'TypeError' ||
      name === 'SyntaxError' ||
      /failed to fetch|networkerror|load failed|fetch failed|unexpected token|json/i.test(msg)
    ) {
      return table.network;
    }
    if (/^Gateway:\s*HTTP\s*(\d+)/i.test(msg)) {
      return effectiveFallback;
    }
    return msg;
  }
  if (typeof error === 'string') {
    const msg = error.trim();
    if (msg && !/TimeoutError|TypeError|AbortError|Failed to fetch|signal timed out/i.test(msg)) {
      return msg;
    }
  }
  return effectiveFallback;
}

async function readErrorMessage(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { detail?: unknown; message?: unknown };
    if (typeof data?.detail === 'string' && data.detail.trim()) return data.detail.trim();
    if (typeof data?.message === 'string' && data.message.trim()) return data.message.trim();
  } catch {
    /* response body may not be JSON */
  }
  return `Gateway: HTTP ${response.status}`;
}

export async function gateway<T = Record<string, unknown>>(
  path: string,
  body?: unknown,
  options?: GatewayRequestOptions,
): Promise<T> {
  const timeoutMs = options?.timeoutMs ?? (path.includes('chat') ? 480000 : 10000);
  const { signal, cleanup } = composeAbortSignal(timeoutMs, options?.signal);
  const headers: Record<string, string> = { ...(options?.headers || {}) };
  if (body !== undefined && !('Content-Type' in headers)) {
    headers['Content-Type'] = 'application/json';
  }
  try {
    const response = await fetch(gatewayURL(path), {
      method: body === undefined ? 'GET' : 'POST',
      headers: Object.keys(headers).length > 0 ? headers : undefined,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
    if (!response.ok) {
      throw new GatewayHttpError(response.status, await readErrorMessage(response));
    }
    return (await response.json()) as T;
  } finally {
    cleanup();
  }
}

export async function gatewayConditional<T = Record<string, unknown>>(
  path: string,
  options?: GatewayConditionalOptions,
): Promise<GatewayConditionalResult<T>> {
  const timeoutMs = options?.timeoutMs ?? 8000;
  const { signal, cleanup } = composeAbortSignal(timeoutMs, options?.signal);
  const headers: Record<string, string> = { ...(options?.headers || {}) };
  if (options?.etag) {
    headers['If-None-Match'] = options.etag;
  }
  try {
    const response = await fetch(gatewayURL(path), {
      method: 'GET',
      headers: Object.keys(headers).length > 0 ? headers : undefined,
      signal,
    });
    const nextEtag = response.headers?.get('ETag') ?? response.headers?.get('etag') ?? null;
    if (response.status === 304) {
      return { status: 304, etag: nextEtag || options?.etag || null };
    }
    if (!response.ok) {
      throw new GatewayHttpError(response.status, await readErrorMessage(response));
    }
    const data = (await response.json()) as T;
    return { status: 200, data, etag: nextEtag };
  } finally {
    cleanup();
  }
}

export type Telemetry = {
  x: number;
  y: number;
  yaw: number;
  laser: { front: number; left: number; right: number };
  stop_latched?: boolean;
  motion_epoch?: number;
  battery?: {
    voltage: number | null;
    percentage: number | null;
    status: string;
    source?: string | null;
  } | null;
  runtime_profile?: {
    mode?: string;
    actuation_owner?: string;
    shadow_mode?: boolean;
    confirm_motion?: boolean;
    push_to_talk_default?: boolean;
  } | null;
  mission_proposal?: {
    proposal_id: string;
    action_type?: string;
    summary: string;
    remaining_s?: number | null;
    kind?: string;
    language?: string;
  } | null;
};

export type MotionProposalReply = {
  status?: string;
  proposal_id?: string | null;
  safety_approved?: boolean;
  language?: 'pt-BR' | 'en-US';
  detail?: string;
  message?: string;
  reply?: string;
  [key: string]: unknown;
};

function proposalBody(proposalId?: string): Record<string, string> {
  const id = typeof proposalId === 'string' ? proposalId.trim() : '';
  return id ? { proposal_id: id } : {};
}

/**
 * Explicitly approves the pending propose-and-confirm `mission_proposal`
 * (`POST /api/agent/confirm-proposal`). Confirmation runs the validated
 * navigation synchronously on the backend, so the default timeout matches
 * `/api/chat` (480 s).
 */
export function confirmMotionProposal(
  proposalId?: string,
  options?: GatewayRequestOptions,
): Promise<MotionProposalReply> {
  return gateway<MotionProposalReply>('/api/agent/confirm-proposal', proposalBody(proposalId), {
    timeoutMs: 480000,
    ...options,
  });
}

/** Rejects the pending `mission_proposal` (`POST /api/agent/cancel-proposal`); no motion is sent. */
export function cancelMotionProposal(
  proposalId?: string,
  options?: GatewayRequestOptions,
): Promise<MotionProposalReply> {
  return gateway<MotionProposalReply>('/api/agent/cancel-proposal', proposalBody(proposalId), {
    timeoutMs: 10000,
    ...options,
  });
}
