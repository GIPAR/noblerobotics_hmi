import { useEffect, useRef, useState } from 'react';
import { gateway } from '../services/GatewayAPI';
import { formatDoorHelpKind, getUiMessages, useUiLanguage, type UiLang } from '../i18n/messages';

type DoorHelpRequest = {
  id: string;
  robot: string;
  door_kind?: string | null;
  expires_in_s?: number | null;
  region_id?: string | null;
  requester?: string | null;
};
type DoorHelpResponse = { request: DoorHelpRequest | null };
const helpPath = '/api/assistance/door-help';

export function DoorHelpNotice({ robotName }: { robotName: string }) {
  const { lang, messages: ui } = useUiLanguage();
  const langRef = useRef<UiLang>(lang);
  langRef.current = lang;
  const [request, setRequest] = useState<DoorHelpRequest | null>(null);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const [elapsedSincePoll, setElapsedSincePoll] = useState(0);
  const acknowledged = useRef<string | null>(null);
  const consecutiveErrors = useRef(0);

  useEffect(() => {
    let closed = false;
    let timer: number | undefined;

    async function refresh() {
      if (closed) return;
      if (document.hidden) {
        timer = window.setTimeout(refresh, 3000);
        return;
      }
      try {
        const { request: current } = await gateway<DoorHelpResponse>(helpPath);
        consecutiveErrors.current = 0;
        if (!closed) {
          setError('');
          setElapsedSincePoll(0);
          if (current === null || current.id !== acknowledged.current) {
            setRequest(current);
          }
        }
      } catch {
        consecutiveErrors.current += 1;
        // Preserve active request across transient GET errors; clear only after repeated failures.
        if (!closed && consecutiveErrors.current >= 3) {
          setRequest(null);
        }
      } finally {
        if (!closed) timer = window.setTimeout(refresh, 2000);
      }
    }

    const onVisibility = () => {
      if (!document.hidden && !closed) {
        if (timer !== undefined) window.clearTimeout(timer);
        void refresh();
      }
    };

    document.addEventListener('visibilitychange', onVisibility);
    void refresh();
    return () => {
      closed = true;
      document.removeEventListener('visibilitychange', onVisibility);
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    if (!request || typeof request.expires_in_s !== 'number') return;
    const tick = window.setInterval(() => setElapsedSincePoll((prev) => prev + 1), 1000);
    return () => window.clearInterval(tick);
  }, [request]);

  async function acknowledge(id: string) {
    setSending(true);
    setError('');
    try {
      await gateway<DoorHelpResponse>(helpPath, { id });
      acknowledged.current = id;
      setRequest((current) => (current?.id === id ? null : current));
    } catch (failure) {
      setError(
        failure instanceof Error ? failure.message : getUiMessages(langRef.current).doorHelpAckFailed,
      );
    } finally {
      setSending(false);
    }
  }

  const remaining =
    request && typeof request.expires_in_s === 'number' && Number.isFinite(request.expires_in_s)
      ? Math.max(0, Math.ceil(request.expires_in_s - elapsedSincePoll))
      : null;

  return (
    <>
      {request && (
        <aside className="door-help-notice" aria-label={ui.doorHelpAria}>
          <div className="door-help-notice-info">
            <span
              role="alert"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: '8px 10px',
              }}
            >
              <span className="door-help-badge">{ui.doorHelpUrgentBadge}</span>
              <span>
                {robotName} {ui.doorHelpAskedPrefix} {formatDoorHelpKind(request.door_kind, lang)}
                {request.region_id ? ` · ${request.region_id}` : ''}.
              </span>
            </span>
            {remaining !== null && (
              <span className="door-help-countdown" aria-live="off">
                {ui.doorHelpExpiresIn} {remaining} s
              </span>
            )}
          </div>
          <button type="button" disabled={sending} onClick={() => void acknowledge(request.id)}>
            {sending ? ui.doorHelpAckSending : ui.doorHelpAckBtn}
          </button>
        </aside>
      )}
      {error && (
        <p className="operation-message" role="alert">
          {error}
        </p>
      )}
    </>
  );
}
