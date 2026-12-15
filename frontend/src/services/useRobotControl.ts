import { useCallback, useEffect, useRef, useState } from 'react';
import { create } from 'zustand';
import { ROStore } from '../contexts/Store';
import { BATTERY_STATUS_CANONICAL, resolveBatteryStatusKey } from '../i18n/messages';
import { gateway, isCallerAbortError } from './GatewayAPI';
import { getLanguageMode } from './LLMService';

export type HandleTelemetry = {
  observation_state?: string | null;
  stage?: string | null;
  door_id?: string | null;
  multi_view_count?: number;
  required_views?: number;
  visual_age_s?: number | null;
  ttl_s?: number;
  oldest_confirmed_view_age_s?: number | null;
  max_baseline_m?: number | null;
  max_parallax_deg?: number | null;
  has_conflict?: boolean;
  detail?: string | null;
  remaining_freshness_s?: number | null;
  oldest_view_age_s?: number | null;
  newest_view_age_s?: number | null;
  freshness_window_s?: number | null;
  freshness_basis?: string | null;
  max_parallax_rad?: number | null;
  view_diversity?: {
    max_baseline_m?: number | null;
    max_parallax_deg?: number | null;
    max_parallax_rad?: number | null;
  } | null;
  handle_conflict?: boolean;
};

export type OperationalDoorInspection = {
  active?: boolean;
  target_id?: string | null;
  stage?: string | null;
  detail?: string | null;
  distance_m?: number | null;
  side?: string | null;
};

/** Real `/noblenara/battery_status` reading exposed by `/api/state` (`percentage` in 0..100). */
export type OperationalBattery = {
  voltage: number | null;
  percentage: number | null;
  status: string;
  source?: string | null;
};

/** Pending propose-and-confirm motion awaiting explicit operator approval. */
export type MissionProposal = {
  proposal_id: string;
  action_type?: string;
  summary: string;
  remaining_s?: number | null;
  kind?: string;
  language?: string;
};

/** Active runtime profile (`sim` / `real_chair`) and its interaction guards. */
export type RuntimeProfile = {
  mode?: string;
  actuation_owner?: string;
  shadow_mode?: boolean;
  confirm_motion?: boolean;
  push_to_talk_default?: boolean;
};

export type OperationalState = {
  status?: string;
  stop_latched: boolean;
  motion_epoch: number;
  safety_reason?: string;
  safety_bridge?: {
    status?: string;
    age_s: number;
    epoch?: number;
    enabled?: boolean;
  };
  safety_scan_ages_s?: {
    front?: number | null;
    rear?: number | null;
  };
  laser?: {
    front?: number;
    left?: number;
    right?: number;
  };
  motion?: {
    status?: string;
    requested_m?: number | null;
    traveled_m?: number;
    detail?: string;
  };
  exploration?: {
    active?: boolean;
    status?: string;
    detail?: string;
    goals_sent?: number;
    goals_reached?: number;
    distance_m?: number;
  };
  active_state_node?: string;
  decision?: string | Record<string, unknown> | null;
  x?: number;
  y?: number;
  yaw?: number;
  handle_telemetry?: HandleTelemetry | null;
  door_inspection?: OperationalDoorInspection | null;
  battery?: OperationalBattery | null;
  mission_proposal?: MissionProposal | null;
  runtime_profile?: RuntimeProfile | null;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/**
 * Normalizes `state.battery` from `/api/state` / WebSocket snapshots into the
 * `ROStore.batteryData` shape. Returns `null` when the snapshot carries no
 * battery object. Missing/NaN readings stay `null` (“Sem dados” / “No data”),
 * never a fictitious `0%`.
 */
export function normalizeBatterySnapshot(
  raw: unknown,
): { voltage: number | null; percentage: number | null; status: string } | null {
  if (!isRecord(raw)) return null;
  const pctRaw = raw.percentage;
  const percentage =
    typeof pctRaw === 'number' && Number.isFinite(pctRaw) && pctRaw >= 0
      ? Math.round(Math.min(100, pctRaw))
      : null;
  const voltRaw = raw.voltage;
  const voltage =
    typeof voltRaw === 'number' && Number.isFinite(voltRaw) && voltRaw > 0
      ? Math.round(voltRaw * 100) / 100
      : null;
  const status = BATTERY_STATUS_CANONICAL[
    resolveBatteryStatusKey(typeof raw.status === 'string' ? raw.status : null, percentage)
  ];
  return { voltage, percentage, status };
}

export function normalizeMissionProposal(raw: unknown): MissionProposal | null {
  if (!isRecord(raw)) return null;
  if ('kind' in raw && raw.kind !== 'motion_confirmation') return null;
  const id = typeof raw.proposal_id === 'string' ? raw.proposal_id.trim() : '';
  const summary = typeof raw.summary === 'string' ? raw.summary.trim() : '';
  if (!id || !summary) return null;
  const remaining = raw.remaining_s;
  const normalized: MissionProposal = {
    proposal_id: id,
    summary,
    action_type: typeof raw.action_type === 'string' ? raw.action_type : undefined,
    remaining_s:
      typeof remaining === 'number' && Number.isFinite(remaining) ? Math.max(0, remaining) : null,
  };
  if (typeof raw.kind === 'string') normalized.kind = raw.kind;
  if (typeof raw.language === 'string') normalized.language = raw.language;
  return normalized;
}

export function normalizeRuntimeProfile(raw: unknown): RuntimeProfile | null {
  if (!isRecord(raw)) return null;
  return {
    mode: typeof raw.mode === 'string' ? raw.mode : undefined,
    actuation_owner: typeof raw.actuation_owner === 'string' ? raw.actuation_owner : undefined,
    shadow_mode: raw.shadow_mode === true,
    confirm_motion: raw.confirm_motion === true,
    push_to_talk_default: raw.push_to_talk_default === true,
  };
}

type OperationalRuntimeState = {
  missionProposal: MissionProposal | null;
  runtimeProfile: RuntimeProfile | null;
};

/**
 * Lightweight store so the assistant panel can read the active proposal and
 * runtime profile without prop-drilling through `<App />`.
 */
export const OperationalRuntimeStore = create<OperationalRuntimeState>()(() => ({
  missionProposal: null,
  runtimeProfile: null,
}));

function sameProposal(a: MissionProposal | null, b: MissionProposal | null): boolean {
  if (!a || !b) return a === b;
  return a.proposal_id === b.proposal_id && a.summary === b.summary && a.action_type === b.action_type;
}

function sameProfile(a: RuntimeProfile | null, b: RuntimeProfile | null): boolean {
  if (!a || !b) return a === b;
  return (
    a.mode === b.mode &&
    a.actuation_owner === b.actuation_owner &&
    Boolean(a.shadow_mode) === Boolean(b.shadow_mode) &&
    Boolean(a.confirm_motion) === Boolean(b.confirm_motion) &&
    Boolean(a.push_to_talk_default) === Boolean(b.push_to_talk_default)
  );
}

/**
 * Applies the non-render side effects of an operational snapshot (from
 * `/api/state` polling or a WebSocket broadcast): syncs `state.battery` into
 * `ROStore` only when present, and publishes proposal/profile changes.
 * Store writes happen only on real value changes, so idle snapshots are free.
 */
export function applyOperationalSnapshot(snapshot: Partial<OperationalState> | null | undefined): void {
  if (!snapshot || typeof snapshot !== 'object') return;

  const battery = normalizeBatterySnapshot(snapshot.battery);
  if (battery) {
    const ros = ROStore.getState();
    const current = ros.batteryData;
    if (
      !current ||
      current.voltage !== battery.voltage ||
      current.percentage !== battery.percentage ||
      current.status !== battery.status
    ) {
      ros.setbatteryData(battery);
    }
  }

  const runtime = OperationalRuntimeStore.getState();
  const nextProposal =
    'mission_proposal' in snapshot
      ? normalizeMissionProposal(snapshot.mission_proposal)
      : runtime.missionProposal;
  const nextProfile =
    'runtime_profile' in snapshot
      ? normalizeRuntimeProfile(snapshot.runtime_profile)
      : runtime.runtimeProfile;
  const proposalChanged = !sameProposal(runtime.missionProposal, nextProposal);
  const profileChanged = !sameProfile(runtime.runtimeProfile, nextProfile);
  if (proposalChanged || profileChanged) {
    OperationalRuntimeStore.setState({
      missionProposal: proposalChanged ? nextProposal : runtime.missionProposal,
      runtimeProfile: profileChanged ? nextProfile : runtime.runtimeProfile,
    });
  }
}

export function resetOperationalRuntime(): void {
  const runtime = OperationalRuntimeStore.getState();
  if (runtime.missionProposal !== null || runtime.runtimeProfile !== null) {
    OperationalRuntimeStore.setState({ missionProposal: null, runtimeProfile: null });
  }
}

const BRIDGE_HEALTH_AGE_LIMIT_S = 0.5;
const SCAN_STALE_AGE_LIMIT_S = 0.5;

function isBridgeAgeHealthy(age?: number): boolean {
  return typeof age === 'number' && Number.isFinite(age) && age < BRIDGE_HEALTH_AGE_LIMIT_S;
}

/**
 * Evaluates whether `/api/state` confirms control release.
 * On `sim` (`actuation_owner === 'safety_bridge'`), the 30 Hz SafetyBridge must
 * report `enabled === true` at the current `motion_epoch` with a fresh heartbeat.
 * On `real_chair` (`actuation_owner === 'base_nav2'`, not in `shadow_mode`), the
 * physical chair's Nav2 + collision_monitor + ESP32 own motor actuation, so
 * `safety_bridge.enabled` is intentionally `false` (`status === 'external_base_nav2'`).
 */
export function isSnapshotControlReleased(
  snapshot: OperationalState,
  stoppedEpoch: number,
): boolean {
  if (snapshot.stop_latched !== false || !(snapshot.motion_epoch > stoppedEpoch)) {
    return false;
  }
  if (
    snapshot.runtime_profile?.shadow_mode === true ||
    snapshot.safety_bridge?.status === 'shadow_readonly'
  ) {
    return false;
  }
  if (
    snapshot.runtime_profile?.actuation_owner === 'base_nav2' ||
    snapshot.safety_bridge?.status === 'external_base_nav2'
  ) {
    return true;
  }
  return (
    snapshot.safety_bridge?.enabled === true &&
    snapshot.safety_bridge.epoch === snapshot.motion_epoch &&
    isBridgeAgeHealthy(snapshot.safety_bridge.age_s)
  );
}

function scanAgeBucket(age?: number | null): string {
  if (typeof age !== 'number' || !Number.isFinite(age)) return 'none';
  if (age <= SCAN_STALE_AGE_LIMIT_S) return 'ok';
  return `stale:${Math.round(age * 10)}`;
}

function quantize(value: number | null | undefined, scale: number, cap?: number): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  const clamped = cap !== undefined && value >= cap ? cap : value;
  return Math.round(clamped * scale);
}

function floorSecond(value: number | null | undefined): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  return Math.floor(value);
}

function deepValueEqual(a: unknown, b: unknown, depth = 0): boolean {
  if (Object.is(a, b)) return true;
  if (depth >= 4 || a == null || b == null || typeof a !== 'object' || typeof b !== 'object') {
    return false;
  }
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!deepValueEqual(a[i], b[i], depth + 1)) return false;
    }
    return true;
  }
  const recA = a as Record<string, unknown>;
  const recB = b as Record<string, unknown>;
  const keysA = Object.keys(recA);
  const keysB = Object.keys(recB);
  if (keysA.length !== keysB.length) return false;
  for (const key of keysA) {
    if (!Object.prototype.hasOwnProperty.call(recB, key)) return false;
    if (!deepValueEqual(recA[key], recB[key], depth + 1)) return false;
  }
  return true;
}

function handleTelemetryEqual(
  a?: HandleTelemetry | null,
  b?: HandleTelemetry | null,
): boolean {
  if (!a && !b) return true;
  if (!a || !b) return false;
  return (
    (a.observation_state ?? null) === (b.observation_state ?? null) &&
    (a.stage ?? null) === (b.stage ?? null) &&
    (a.door_id ?? null) === (b.door_id ?? null) &&
    (a.multi_view_count ?? 0) === (b.multi_view_count ?? 0) &&
    (a.required_views ?? 0) === (b.required_views ?? 0) &&
    (a.ttl_s ?? null) === (b.ttl_s ?? null) &&
    Boolean(a.has_conflict) === Boolean(b.has_conflict) &&
    Boolean(a.handle_conflict) === Boolean(b.handle_conflict) &&
    (a.detail ?? null) === (b.detail ?? null) &&
    (a.freshness_basis ?? null) === (b.freshness_basis ?? null) &&
    (a.freshness_window_s ?? null) === (b.freshness_window_s ?? null) &&
    quantize(a.max_baseline_m, 100) === quantize(b.max_baseline_m, 100) &&
    quantize(a.max_parallax_deg, 10) === quantize(b.max_parallax_deg, 10) &&
    quantize(a.max_parallax_rad, 100) === quantize(b.max_parallax_rad, 100) &&
    quantize(a.view_diversity?.max_baseline_m, 100) ===
      quantize(b.view_diversity?.max_baseline_m, 100) &&
    quantize(a.view_diversity?.max_parallax_deg, 10) ===
      quantize(b.view_diversity?.max_parallax_deg, 10) &&
    quantize(a.view_diversity?.max_parallax_rad, 100) ===
      quantize(b.view_diversity?.max_parallax_rad, 100) &&
    floorSecond(a.visual_age_s) === floorSecond(b.visual_age_s) &&
    floorSecond(a.newest_view_age_s) === floorSecond(b.newest_view_age_s) &&
    floorSecond(a.oldest_confirmed_view_age_s) === floorSecond(b.oldest_confirmed_view_age_s) &&
    floorSecond(a.oldest_view_age_s) === floorSecond(b.oldest_view_age_s) &&
    floorSecond(a.remaining_freshness_s) === floorSecond(b.remaining_freshness_s)
  );
}

/**
 * Shallow-compare operational fields of `/api/state` snapshots while ignoring
 * sub-second `safety_bridge.age_s` / healthy LiDAR scan age jitter so idle
 * 2 Hz polling produces 0 unnecessary `<App />` re-renders, yet reacts
 * immediately whenever `safety_bridge.age_s` or LiDAR scan age crosses 0.5 s.
 */
export function isOperationalStateEquivalent(
  prev: OperationalState | null,
  next: OperationalState,
): boolean {
  if (!prev) return false;

  if (
    prev.status !== next.status ||
    prev.stop_latched !== next.stop_latched ||
    prev.motion_epoch !== next.motion_epoch ||
    prev.safety_reason !== next.safety_reason ||
    prev.active_state_node !== next.active_state_node ||
    !deepValueEqual(prev.decision ?? null, next.decision ?? null)
  ) {
    return false;
  }

  const pb = prev.safety_bridge;
  const nb = next.safety_bridge;
  if (Boolean(pb) !== Boolean(nb)) return false;
  if (pb && nb) {
    if (
      pb.status !== nb.status ||
      pb.epoch !== nb.epoch ||
      pb.enabled !== nb.enabled ||
      isBridgeAgeHealthy(pb.age_s) !== isBridgeAgeHealthy(nb.age_s)
    ) {
      return false;
    }
  }

  if (
    scanAgeBucket(prev.safety_scan_ages_s?.front) !== scanAgeBucket(next.safety_scan_ages_s?.front) ||
    scanAgeBucket(prev.safety_scan_ages_s?.rear) !== scanAgeBucket(next.safety_scan_ages_s?.rear)
  ) {
    return false;
  }

  const pl = prev.laser;
  const nl = next.laser;
  if (Boolean(pl) !== Boolean(nl)) return false;
  if (pl && nl) {
    if (
      quantize(pl.front, 100, 10) !== quantize(nl.front, 100, 10) ||
      quantize(pl.left, 100, 10) !== quantize(nl.left, 100, 10) ||
      quantize(pl.right, 100, 10) !== quantize(nl.right, 100, 10)
    ) {
      return false;
    }
  }

  const pm = prev.motion;
  const nm = next.motion;
  if (Boolean(pm) !== Boolean(nm)) return false;
  if (pm && nm) {
    if (
      pm.status !== nm.status ||
      pm.detail !== nm.detail ||
      quantize(pm.requested_m, 100) !== quantize(nm.requested_m, 100) ||
      quantize(pm.traveled_m, 100) !== quantize(nm.traveled_m, 100)
    ) {
      return false;
    }
  }

  const pe = prev.exploration;
  const ne = next.exploration;
  if (Boolean(pe) !== Boolean(ne)) return false;
  if (pe && ne) {
    if (
      Boolean(pe.active) !== Boolean(ne.active) ||
      pe.status !== ne.status ||
      pe.detail !== ne.detail ||
      (pe.goals_sent ?? 0) !== (ne.goals_sent ?? 0) ||
      (pe.goals_reached ?? 0) !== (ne.goals_reached ?? 0) ||
      quantize(pe.distance_m, 10) !== quantize(ne.distance_m, 10)
    ) {
      return false;
    }
  }

  const pd = prev.door_inspection;
  const nd = next.door_inspection;
  if (Boolean(pd) !== Boolean(nd)) return false;
  if (pd && nd) {
    if (
      Boolean(pd.active) !== Boolean(nd.active) ||
      (pd.target_id ?? null) !== (nd.target_id ?? null) ||
      (pd.stage ?? null) !== (nd.stage ?? null) ||
      (pd.detail ?? null) !== (nd.detail ?? null) ||
      (pd.side ?? null) !== (nd.side ?? null) ||
      quantize(pd.distance_m, 10) !== quantize(nd.distance_m, 10)
    ) {
      return false;
    }
  }

  if (!handleTelemetryEqual(prev.handle_telemetry, next.handle_telemetry)) {
    return false;
  }

  const pbat = prev.battery;
  const nbat = next.battery;
  if (Boolean(pbat) !== Boolean(nbat)) return false;
  if (pbat && nbat) {
    if (
      (pbat.status ?? null) !== (nbat.status ?? null) ||
      quantize(pbat.percentage, 1) !== quantize(nbat.percentage, 1) ||
      quantize(pbat.voltage, 10) !== quantize(nbat.voltage, 10)
    ) {
      return false;
    }
  }

  const pp = prev.mission_proposal;
  const np = next.mission_proposal;
  if (Boolean(pp) !== Boolean(np)) return false;
  if (pp && np) {
    if (
      (pp.proposal_id ?? null) !== (np.proposal_id ?? null) ||
      (pp.summary ?? null) !== (np.summary ?? null)
    ) {
      return false;
    }
  }

  const prp = prev.runtime_profile;
  const nrp = next.runtime_profile;
  if (Boolean(prp) !== Boolean(nrp)) return false;
  if (prp && nrp) {
    if (
      (prp.mode ?? null) !== (nrp.mode ?? null) ||
      (prp.actuation_owner ?? null) !== (nrp.actuation_owner ?? null) ||
      Boolean(prp.shadow_mode) !== Boolean(nrp.shadow_mode) ||
      Boolean(prp.confirm_motion) !== Boolean(nrp.confirm_motion) ||
      Boolean(prp.push_to_talk_default) !== Boolean(nrp.push_to_talk_default)
    ) {
      return false;
    }
  }

  if (
    quantize(prev.x, 100) !== quantize(next.x, 100) ||
    quantize(prev.y, 100) !== quantize(next.y, 100) ||
    quantize(prev.yaw, 100) !== quantize(next.yaw, 100)
  ) {
    return false;
  }

  return true;
}

// Authorization is confirmed by the safety bridge, independently of keyboard focus.
export function useRobotControl(
  enabled: boolean,
  stopRobot: () => Promise<boolean>,
  onReleaseEpoch?: (epoch: number) => void,
) {
  const [released, setReleased] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const [state, setState] = useState<OperationalState | null>(null);
  const generation = useRef(0);
  const busy = useRef(false);
  const stoppedEpoch = useRef(-1);
  const knownEpoch = useRef(-1);
  const lastStateRef = useRef<OperationalState | null>(null);

  useEffect(() => {
    let closed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let activeController: AbortController | null = null;
    const gen = generation;
    gen.current++;
    busy.current = false;
    setPending(false);
    setReleased(false);
    lastStateRef.current = null;
    setState(null);
    knownEpoch.current = -1;
    stoppedEpoch.current = -1;
    resetOperationalRuntime();

    if (!enabled) {
      return () => {
        closed = true;
        gen.current++;
      };
    }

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

    async function poll() {
      if (closed || activeController || document.hidden) return;
      const ticket = gen.current;
      const controller = new AbortController();
      activeController = controller;
      try {
        const snapshot = await gateway<OperationalState>('/api/state', undefined, {
          signal: controller.signal,
        });
        if (!closed && !controller.signal.aborted && ticket === gen.current) {
          applyOperationalSnapshot(snapshot);
          if (!isOperationalStateEquivalent(lastStateRef.current, snapshot)) {
            lastStateRef.current = snapshot;
            setState(snapshot);
          }
          if (!busy.current) {
            knownEpoch.current = snapshot.motion_epoch;
            setReleased(isSnapshotControlReleased(snapshot, stoppedEpoch.current));
          }
        }
      } catch (err) {
        if (closed || isCallerAbortError(err, controller.signal)) return;
        if (ticket === gen.current) setReleased(false);
      } finally {
        if (activeController === controller) {
          activeController = null;
          if (!closed && !document.hidden) scheduleNext();
        }
      }
    }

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
      gen.current++;
    };
  }, [enabled]);

  const release = useCallback(async () => {
    if (!enabled || busy.current) return false;
    if (released) return true;
    const ticket = ++generation.current;
    busy.current = true;
    setPending(true);
    setError('');
    try {
      const reply = await gateway<{ status: string; motion_epoch: number }>('/api/control/resume', {});
      if (ticket !== generation.current) return false;
      if (reply.status !== 'ready') {
        throw Error(
          getLanguageMode() === 'en-US'
            ? 'The safety bridge did not confirm control release. Please try again.'
            : 'A ponte não confirmou a liberação. Tente novamente.',
        );
      }
      knownEpoch.current = reply.motion_epoch;
      onReleaseEpoch?.(reply.motion_epoch);
      setReleased(true);
      return true;
    } catch (e) {
      if (ticket === generation.current) {
        setReleased(false);
        setError(e instanceof Error ? e.message : String(e));
      }
      return false;
    } finally {
      if (ticket === generation.current) {
        busy.current = false;
        setPending(false);
      }
    }
  }, [enabled, released, onReleaseEpoch]);

  const stop = useCallback(async () => {
    const ticket = ++generation.current;
    stoppedEpoch.current = knownEpoch.current;
    busy.current = true;
    setPending(true);
    setReleased(false);
    setError('');
    try {
      const sent = await stopRobot();
      if (!sent && ticket === generation.current) {
        setError(
          getLanguageMode() === 'en-US'
            ? 'Stop not confirmed: check the connection.'
            : 'Parada não confirmada: verifique a conexão.',
        );
      }
      return sent;
    } catch (e) {
      if (ticket === generation.current) {
        const fallback =
          getLanguageMode() === 'en-US'
            ? 'Stop not confirmed: check the connection.'
            : 'Parada não confirmada: verifique a conexão.';
        const detail =
          e &&
          typeof e === 'object' &&
          'message' in e &&
          typeof (e as { message?: unknown }).message === 'string'
            ? (e as { message: string }).message.trim()
            : '';
        setError(detail || fallback);
      }
      return false;
    } finally {
      if (ticket === generation.current) {
        busy.current = false;
        setPending(false);
      }
    }
  }, [stopRobot]);

  return { released, pending, error, release, stop, state };
}
