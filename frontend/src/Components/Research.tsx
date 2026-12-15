import { useEffect, useRef, useState } from 'react';
import { gateway, isCallerAbortError } from '../services/GatewayAPI';
import './Research.css';
import { useAtom } from 'jotai';
import { ShowTeleopAtom } from '../contexts/Molecule';
import { useStore } from 'zustand';
import { ROStore } from '../contexts/Store';
import { navigateTo } from '../services/navigation';
import { useUiLanguage } from '../i18n/messages';

export { SpatialMap } from './SceneView';

export { GraphPage } from './LangGraphView';

type MissionState = {
  motion?: { status: string; requested_m: number | null; traveled_m: number; detail?: string };
  stop_latched: boolean;
  safety_reason: string;
  reset: { active: boolean; status: string; detail: string };
  exploration: {
    active: boolean;
    status: string;
    detail: string;
    goals_sent: number;
    goals_reached: number;
    distance_m: number;
  };
};

function missionStateSignature(state: MissionState): string {
  return [
    state.stop_latched ? '1' : '0',
    state.safety_reason || '',
    state.motion?.status || '',
    state.motion?.requested_m ?? '',
    state.motion ? Math.round(state.motion.traveled_m * 100) : '',
    state.motion?.detail || '',
    state.reset?.active ? '1' : '0',
    state.reset?.status || '',
    state.reset?.detail || '',
    state.exploration?.active ? '1' : '0',
    state.exploration?.status || '',
    state.exploration?.detail || '',
    state.exploration?.goals_sent ?? '',
    state.exploration?.goals_reached ?? '',
    state.exploration ? Math.round(state.exploration.distance_m * 10) : '',
  ].join('|');
}

export function MissionBar() {
  const { isEn, messages: ui } = useUiLanguage();
  const connected = useStore(ROStore, (s) => s.isConnected);
  const [teleop, setTeleop] = useAtom(ShowTeleopAtom);
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  const [state, setState] = useState<MissionState>();
  const [disconnected, setDisconnected] = useState(false);
  const lastSignatureRef = useRef('');

  async function toggleTeleop() {
    setBusy(true);
    try {
      if (teleop) {
        setTeleop(false);
        await gateway('/api/explore/stop', {});
      } else {
        await gateway('/api/explore/stop', {});
        await gateway('/api/control/resume', {});
        setTeleop(true);
        setMessage(
          isEn
            ? 'WASD drives the chair, even over the map. Use mouse/arrows for the camera. Typing in chat does not move the chair.'
            : 'WASD controla a cadeira, inclusive sobre o mapa. Use mouse/setas para a câmera. Digitar no chat não move a cadeira.',
        );
      }
    } catch (e) {
      setMessage(String(e));
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    let closed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let activeController: AbortController | null = null;

    const clearTimer = () => {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
    };

    const scheduleNext = () => {
      clearTimer();
      if (!closed && !document.hidden) {
        timer = setTimeout(() => void poll(), 500);
      }
    };

    const poll = async () => {
      if (closed || activeController || document.hidden) return;
      const controller = new AbortController();
      activeController = controller;
      try {
        const data = await gateway<MissionState>('/api/state', undefined, {
          signal: controller.signal,
        });
        if (!closed && !controller.signal.aborted) {
          const sig = missionStateSignature(data);
          if (sig !== lastSignatureRef.current) {
            lastSignatureRef.current = sig;
            setState(data);
          }
          setDisconnected(false);
        }
      } catch (err) {
        if (!closed && !isCallerAbortError(err, controller.signal)) {
          setDisconnected(true);
        }
      } finally {
        if (activeController === controller) {
          activeController = null;
          if (!closed && !document.hidden) scheduleNext();
        }
      }
    };

    const onVisibilityChange = () => {
      if (document.hidden) {
        clearTimer();
        activeController?.abort();
        activeController = null;
      } else if (!closed) {
        void poll();
      }
    };

    document.addEventListener('visibilitychange', onVisibilityChange);
    if (!document.hidden) void poll();
    return () => {
      closed = true;
      clearTimer();
      activeController?.abort();
      activeController = null;
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, []);

  useEffect(() => {
    if (!message) return;
    const timeout = setTimeout(() => setMessage(''), 5000);
    return () => clearTimeout(timeout);
  }, [message]);

  async function action(path: string) {
    setBusy(true);
    setMessage('');
    try {
      const result = await gateway<{ detail?: string; message?: string; status?: string }>(
        path,
        {},
      );
      setMessage(
        result.detail ||
          result.message ||
          result.status ||
          (isEn ? 'Request completed' : 'Solicitação concluída'),
      );
    } catch (e) {
      setMessage(
        e instanceof Error
          ? e.message
          : isEn
            ? 'Request failed'
            : 'Falha na solicitação',
      );
    } finally {
      setBusy(false);
    }
  }

  const e = state?.exploration;
  const r = state?.reset;
  const motion = state?.motion;
  const error = disconnected ? ui.missionGatewayDisconnected : '';
  const status =
    error ||
    (motion && ['running', 'waiting_sensors', 'waiting_control'].includes(motion.status)
      ? isEn
        ? `Motion · ${motion.traveled_m.toFixed(2)} / ${motion.requested_m ?? '—'} m · ${motion.status === 'waiting_sensors' ? 'Awaiting sensors' : motion.status === 'waiting_control' ? 'Awaiting stable link' : 'Running'}`
        : `Movimento · ${motion.traveled_m.toFixed(2)} / ${motion.requested_m ?? '—'} m · ${motion.status === 'waiting_sensors' ? 'Aguardando sensores' : motion.status === 'waiting_control' ? 'Aguardando comunicação estável' : 'Executando'}`
      : r?.active
        ? `Reset: ${r.detail}`
        : r?.status === 'failed'
          ? `${isEn ? 'Reset failed' : 'Reset falhou'}: ${r.detail}`
          : e?.active
            ? isEn
              ? `Exploration · ${e.distance_m.toFixed(1)} m · ${e.goals_reached}/${e.goals_sent} goals · ${e.detail}`
              : `Exploração · ${e.distance_m.toFixed(1)} m · ${e.goals_reached}/${e.goals_sent} metas · ${e.detail}`
            : e &&
                [
                  'blocked',
                  'sensor_fault',
                  'localization_fault',
                  'failed',
                  'authorization_lost',
                  'safety_fault',
                ].includes(e.status)
              ? e.detail
              : r?.status === 'done' && e?.status === 'idle'
                ? r.detail
                : state?.safety_reason || ui.missionConnecting);
  const disabled = busy || r?.active;

  return (
    <div className="mission-bar">
      <button className="graph-link" onClick={() => navigateTo('/langgraph')}>
        {ui.langGraph}
      </button>
      <button disabled={disabled} onClick={() => void action('/api/control/resume')}>
        {ui.releaseControl}
      </button>
      <button
        disabled={disabled || !connected}
        title={
          connected
            ? isEn
              ? 'Manual wheelchair control'
              : 'Controle manual da cadeira'
            : isEn
              ? 'Awaiting telemetry connection'
              : 'Aguardando conexão de telemetria'
        }
        aria-pressed={teleop}
        onClick={() => void toggleTeleop()}
      >
        {teleop ? ui.disableWasd : ui.enableWasd}
      </button>
      <button disabled={disabled || e?.active} onClick={() => void action('/api/explore/start')}>
        {ui.missionExplore}
      </button>
      <button disabled={disabled} onClick={() => void action('/api/mapping/save')}>
        {ui.missionSaveMap}
      </button>
      <button disabled={disabled} onClick={() => void action('/api/simulation/reset')}>
        {r?.active ? ui.missionResetting : ui.missionResetCorridor}
      </button>
      <button className="emergency" onClick={() => void action('/api/explore/stop')}>
        {ui.stop}
      </button>
      <span role="status">{status}</span>
      {message && <small role="status">{message}</small>}
    </div>
  );
}
