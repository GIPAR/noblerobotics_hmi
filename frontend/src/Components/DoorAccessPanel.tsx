import { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { gateway, gatewayURL, isCallerAbortError } from '../services/GatewayAPI';
import { speechService } from '../services/SpeechService';
import { formatCount, getUiMessages, useUiLanguage, type UiLang } from '../i18n/messages';
import './DoorAccessPanel.css';

type ObservedDoor = { id: string; device_id: string | null } & (
  | { source: 'portal'; distance_m: number; bearing_deg: number }
  | { source?: undefined; kind: string; keyframe_id: string; bbox?: number[] }
);

type DoorOperation = {
  id: string;
  device_id: string;
  state: string;
  detail: string;
  position_m?: number;
  open_position_m?: number;
  feedback_fresh?: boolean;
  feedback_age_ms?: number;
};

type AccessDevice = {
  id: string;
  name: string;
  password_configured: boolean;
  room_label?: string;
  distance_m?: number | null;
  bearing_error_deg?: number | null;
  in_range?: boolean;
  proximity_warning?: string;
};

type AccessState = {
  devices: AccessDevice[];
  doors: ObservedDoor[];
  operations: DoorOperation[];
  can_configure: boolean;
};

function doorLabel(door: ObservedDoor, index: number, lang: UiLang) {
  const ui = getUiMessages(lang);
  if (door.source === 'portal') {
    const side =
      Math.abs(door.bearing_deg) <= 10
        ? ui.doorAhead
        : door.bearing_deg > 0
          ? ui.doorLeft
          : ui.doorRight;
    const distance = formatCount(door.distance_m, lang);
    return lang === 'en'
      ? `Doorway ${side} · ${distance} m (${door.id})`
      : `Batente ${side} · ${distance} m (${door.id})`;
  }
  if (lang === 'en') {
    return door.kind === 'glass_sliding'
      ? `Door ${index + 1} · possible sliding glass`
      : `Door ${index + 1}`;
  }
  return door.kind === 'glass_sliding'
    ? `Porta ${index + 1} · possível vidro de correr`
    : `Porta ${index + 1}`;
}

function operationStateLabel(state: string, lang: UiLang): string {
  const ui = getUiMessages(lang);
  switch (state) {
    case 'opening':
      return ui.doorOpOpening;
    case 'open':
      return ui.doorOpOpen;
    case 'interrupted':
      return ui.doorOpInterrupted;
    case 'canceled':
      return ui.doorOpCanceled;
    default:
      return state || ui.doorOpInProgress;
  }
}

export function DoorAccessPanel() {
  const { lang, messages: ui } = useUiLanguage();
  const [data, setData] = useState<AccessState>();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  const [device, setDevice] = useState('');
  const [door, setDoor] = useState('');
  const [password, setPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [imageFailed, setImageFailed] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const mountedRef = useRef(true);
  const refreshSerialRef = useRef(0);
  const activeRefreshControllersRef = useRef<Set<AbortController>>(new Set());

  useEffect(() => {
    mountedRef.current = true;
    const controllers = activeRefreshControllersRef.current;
    return () => {
      mountedRef.current = false;
      for (const controller of controllers) {
        controller.abort();
      }
      controllers.clear();
    };
  }, []);

  const refresh = useCallback(async (externalSignal?: AbortSignal) => {
    const controller = new AbortController();
    const controllers = activeRefreshControllersRef.current;
    controllers.add(controller);
    const serial = ++refreshSerialRef.current;
    const onExternalAbort = () => controller.abort();
    if (externalSignal) {
      if (externalSignal.aborted) {
        controller.abort();
      } else {
        externalSignal.addEventListener('abort', onExternalAbort, { once: true });
      }
    }
    try {
      const next = await gateway<AccessState>('/api/door-access', undefined, {
        signal: controller.signal,
      });
      if (!mountedRef.current || controller.signal.aborted || serial !== refreshSerialRef.current) {
        return undefined;
      }
      setData(next);
      setDevice((current) =>
        next.devices.some((d) => d.id === current) ? current : next.devices[0]?.id || '',
      );
      return next;
    } catch (error) {
      if (
        !mountedRef.current ||
        controller.signal.aborted ||
        isCallerAbortError(error, controller.signal)
      ) {
        return undefined;
      }
      throw error;
    } finally {
      externalSignal?.removeEventListener('abort', onExternalAbort);
      controllers.delete(controller);
    }
  }, []);

  useEffect(() => {
    let closed = false;
    let timer: ReturnType<typeof setTimeout>;
    const pollController = new AbortController();
    const poll = async () => {
      if (!closed && !document.hidden) {
        try {
          await refresh(pollController.signal);
        } catch {
          /* Operation stays disabled while unavailable. */
        }
      }
      if (!closed) {
        // Poll actively at 2s while dialog is open, lightly at 12s while closed.
        timer = setTimeout(() => void poll(), open ? 2000 : 12000);
      }
    };
    void poll();
    return () => {
      closed = true;
      clearTimeout(timer);
      pollController.abort();
    };
  }, [open, refresh]);

  useEffect(() => {
    const el = dialog.current;
    if (open) el?.showModal();
    return () => el?.close();
  }, [open]);

  // Preserve non-empty door selection across a transient poll dropout rather than wiping mid-PIN entry.
  const selected = data?.doors.find((d) => d.id === door);
  const doorMissingFromPoll = Boolean(door && data && !selected);
  const captured = selected?.source === 'portal' ? undefined : selected;
  const latestOp = data?.operations
    .filter((op) => !device || op.device_id === device)
    .at(-1);

  useEffect(() => {
    setImageFailed(false);
  }, [door, captured?.keyframe_id]);

  useEffect(() => {
    if (!open || !latestOp) return;
    if (latestOp.state === 'open') {
      setStatus(ui.doorMechanismOpen);
    } else if (latestOp.state === 'interrupted') {
      setStatus(`${ui.doorInterruptedPrefix} ${latestOp.detail}`);
    }
  }, [open, latestOp, ui.doorMechanismOpen, ui.doorInterruptedPrefix]);

  function close() {
    if (busy) return;
    setPassword('');
    setNewPassword('');
    setOpen(false);
    setStatus('');
  }

  async function show() {
    setBusy(true);
    speechService.stopListening();
    try {
      await gateway('/api/explore/stop', {});
    } catch {
      if (mountedRef.current) {
        setStatus(ui.doorStopFailed);
        setBusy(false);
      }
      return;
    }
    if (!mountedRef.current) return;
    setOpen(true);
    setStatus(ui.doorStoppedReady);
    try {
      await refresh();
    } catch {
      /* Wheelchair is already stopped; background polling will resync door state. */
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  }

  async function act(path: string, body: unknown, message: string) {
    setBusy(true);
    let succeeded = false;
    try {
      await gateway(path, body);
      succeeded = true;
      if (mountedRef.current) setStatus(message);
    } catch (error) {
      if (mountedRef.current) {
        setStatus(error instanceof Error ? error.message : ui.doorActionFailed);
      }
    }
    if (succeeded && mountedRef.current) {
      try {
        await refresh();
      } catch {
        /* Action already succeeded; background polling will resync door state. */
      }
    }
    if (mountedRef.current) {
      setBusy(false);
      setPassword('');
      setNewPassword('');
    }
  }

  if (!data?.devices.length) return null;
  const selectedDevice = data.devices.find((d) => d.id === device);
  const configured = selectedDevice?.password_configured;
  const deviceOutOfRange = selectedDevice?.in_range === false;
  const binding =
    selected?.source === 'portal'
      ? { path: '/api/door-access/bind-portal', body: { device_id: device, portal_id: door } }
      : { path: '/api/door-access/bind', body: { device_id: device, observation_id: door } };
  const canSubmitOpen =
    !busy &&
    !deviceOutOfRange &&
    password.length >= 4 &&
    Boolean(configured) &&
    Boolean(selected) &&
    !doorMissingFromPoll &&
    selected?.device_id === device;

  return (
    <>
      <button
        className="door-access-trigger"
        type="button"
        disabled={busy}
        onClick={() => void show()}
        title={ui.doorTriggerTitle}
      >
        {ui.doorTrigger}
      </button>
      {!open && status && <p role="status">{status}</p>}
      {open &&
        createPortal(
          <dialog
            ref={dialog}
            className="door-access-dialog"
            onCancel={(event) => {
              event.preventDefault();
              close();
            }}
            onKeyDown={(event) => event.stopPropagation()}
            aria-labelledby="door-access-title"
          >
            <header>
              <h2 id="door-access-title">{ui.doorDialogTitle}</h2>
              <button type="button" disabled={busy} onClick={close}>
                {ui.doorClose}
              </button>
            </header>
            <p>{ui.doorPrivacyNote}</p>

            <label htmlFor="access-device">{ui.doorDeviceLabel}</label>
            <select
              id="access-device"
              value={device}
              disabled={busy}
              onChange={(event) => setDevice(event.target.value)}
            >
              {data.devices.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.room_label
                    ? `${d.name} (${d.room_label}${typeof d.distance_m === 'number' ? ` · ~${formatCount(d.distance_m, lang)} m` : ''})`
                    : d.name}
                </option>
              ))}
            </select>

            {selectedDevice?.room_label && (
              <div className="door-access-portal-card" role="note">
                <strong>
                  {ui.doorDeviceLocationLabel}: {selectedDevice.room_label}
                </strong>
                {typeof selectedDevice.distance_m === 'number' && (
                  <span>
                    {ui.doorDistanceLabel}: ~{formatCount(selectedDevice.distance_m, lang)} m
                    {typeof selectedDevice.bearing_error_deg === 'number'
                      ? ` · ${Math.round(selectedDevice.bearing_error_deg)}°`
                      : ''}
                  </span>
                )}
              </div>
            )}

            {deviceOutOfRange && (
              <p className="door-access-stale" role="alert">
                {selectedDevice?.proximity_warning || ui.doorOutOfRangeNote}
              </p>
            )}

            <label htmlFor="access-door">{ui.doorObservedLabel}</label>
            <select
              id="access-door"
              value={door}
              disabled={busy || (!data.doors.length && !door)}
              onChange={(event) => {
                setDoor(event.target.value);
                setPassword('');
              }}
            >
              <option value="">
                {data.doors.length ? ui.doorSelectPlaceholder : ui.doorNoneObserved}
              </option>
              {door && !selected && (
                <option value={door}>
                  {door} ({ui.doorAwaitingReadingOption})
                </option>
              )}
              {data.doors.map((d, i) => (
                <option key={d.id} value={d.id}>
                  {doorLabel(d, i, lang)}
                </option>
              ))}
            </select>

            {doorMissingFromPoll && door && (
              <p className="door-access-stale" role="status">
                {ui.doorAwaitingReadingNotice}
              </p>
            )}

            <button
              type="button"
              disabled={busy}
              onClick={() => void act('/api/mapping/observe', {}, ui.doorObserveRequested)}
            >
              {ui.doorObserveBtn}
            </button>

            {selected?.source === 'portal' && (
              <div className="door-access-portal-card" role="note">
                <strong>
                  {ui.doorPortalRefPrefix} ({selected.id})
                </strong>
                <span>
                  {ui.doorDistanceLabel}: {formatCount(selected.distance_m, lang)} m ·{' '}
                  {ui.doorDirectionLabel}:{' '}
                  {Math.abs(selected.bearing_deg) <= 10
                    ? ui.doorAhead
                    : selected.bearing_deg > 0
                      ? `${Math.round(selected.bearing_deg)}° ${ui.doorLeft}`
                      : `${Math.round(Math.abs(selected.bearing_deg))}° ${ui.doorRight}`}
                </span>
              </div>
            )}

            {captured &&
              (imageFailed ? (
                <p>{ui.doorCaptureUnavailable}</p>
              ) : (
                <div className="door-access-capture">
                  <img
                    alt={ui.doorCaptureAlt}
                    src={gatewayURL(
                      `/api/mapping/keyframes/${encodeURIComponent(captured.keyframe_id)}/image`,
                    )}
                    onError={() => setImageFailed(true)}
                  />
                  {captured.bbox?.length === 4 && (
                    <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
                      <rect
                        x={captured.bbox[0]}
                        y={captured.bbox[1]}
                        width={captured.bbox[2] - captured.bbox[0]}
                        height={captured.bbox[3] - captured.bbox[1]}
                      />
                    </svg>
                  )}
                </div>
              ))}

            {selected &&
              selected.device_id !== device &&
              (data.can_configure ? (
                <button
                  type="button"
                  disabled={busy || deviceOutOfRange}
                  onClick={() => void act(binding.path, binding.body, ui.doorBindSuccess)}
                >
                  {ui.doorBindBtn}
                </button>
              ) : (
                <p>{ui.doorBindAdminNote}</p>
              ))}

            <form
              onSubmit={(event) => {
                event.preventDefault();
                if (!canSubmitOpen) return;
                void act(
                  '/api/door-access/open',
                  { device_id: device, observation_id: door, password },
                  ui.doorOpenRequested,
                );
              }}
            >
              <label htmlFor="access-password">{ui.doorPasswordLabel}</label>
              <input
                autoFocus
                id="access-password"
                type="password"
                autoComplete="off"
                minLength={4}
                maxLength={128}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                disabled={busy || !configured}
              />
              {password.length > 0 && password.length < 4 && (
                <small className="door-access-hint">{ui.doorPasswordHint}</small>
              )}
              <button type="submit" disabled={!canSubmitOpen}>
                {ui.doorAuthorizeOpen}
              </button>
            </form>

            {data.can_configure && (
              <details>
                <summary>
                  {configured ? ui.doorChangePasswordSummary : ui.doorSetPasswordSummary}
                </summary>
                <form
                  onSubmit={(event) => {
                    event.preventDefault();
                    void act(
                      '/api/door-access/password',
                      { device_id: device, password: newPassword },
                      ui.doorPasswordSaved,
                    );
                  }}
                >
                  <label htmlFor="access-new-password">{ui.doorNewPasswordLabel}</label>
                  <input
                    id="access-new-password"
                    type="password"
                    autoComplete="new-password"
                    minLength={4}
                    maxLength={128}
                    value={newPassword}
                    onChange={(event) => setNewPassword(event.target.value)}
                    disabled={busy}
                  />
                  <button type="submit" disabled={busy || newPassword.length < 4}>
                    {ui.doorSavePasswordBtn}
                  </button>
                </form>
              </details>
            )}

            <p role="status" aria-live="polite" className="door-access-status">
              {busy ? ui.doorProcessing : status}
            </p>

            {data.operations.slice(-3).map((op) => {
              const hasProgress =
                typeof op.position_m === 'number' &&
                typeof op.open_position_m === 'number' &&
                op.open_position_m > 0;
              const progressPct = hasProgress
                ? Math.min(100, Math.max(0, Math.round((op.position_m! / op.open_position_m!) * 100)))
                : null;
              return (
                <section key={op.id} className="door-access-op">
                  <div className="door-access-op-head">
                    <span className={`door-op-badge door-op-${op.state}`}>
                      {operationStateLabel(op.state, lang)}
                    </span>
                    {op.feedback_age_ms != null && (
                      <small>Feedback: {Math.round(op.feedback_age_ms)} ms</small>
                    )}
                  </div>
                  <p>{op.detail}</p>
                  {progressPct !== null && (
                    <div
                      className="door-op-progress"
                      role="progressbar"
                      aria-label={ui.doorProgressAria}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={progressPct}
                    >
                      <span style={{ width: `${progressPct}%` }} />
                    </div>
                  )}
                  {op.state === 'opening' && (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        void act(
                          `/api/door-access/${encodeURIComponent(op.id)}/cancel`,
                          {},
                          ui.doorOpenCanceled,
                        )
                      }
                    >
                      {ui.doorCancelOpenBtn}
                    </button>
                  )}
                </section>
              );
            })}
          </dialog>,
          document.body,
        )}
    </>
  );
}
