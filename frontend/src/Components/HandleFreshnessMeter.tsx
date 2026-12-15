import { useEffect, useState } from 'react';
import type { HandleTelemetry } from '../services/useRobotControl';
import { useUiLanguage } from '../i18n/messages';
import './HandleFreshnessMeter.css';

type HandleViewDiversity = {
  max_baseline_m?: number | null;
  max_parallax_deg?: number | null;
  max_parallax_rad?: number | null;
};

type HandleTelemetryExtended = HandleTelemetry & {
  remaining_freshness_s?: number | null;
  oldest_view_age_s?: number | null;
  newest_view_age_s?: number | null;
  freshness_window_s?: number | null;
  freshness_basis?: string | null;
  max_parallax_rad?: number | null;
  view_diversity?: HandleViewDiversity | null;
  handle_conflict?: boolean;
};

const STAGE_LABELS: Record<string, string> = {
  idle: 'Inativo',
  following_approach: 'Acompanhando aproximação',
  capture_queued: 'Captura na fila',
  gathering_views: 'Coletando vistas',
  views_ready: 'Vistas prontas',
  analyzing: 'Analisando puxador',
  observation_rejected: 'Vista rejeitada',
  observation_completed: 'Observação concluída',
  viewpoint: 'Ponto de vista',
  approach: 'Aproximação ao puxador',
  inspection_arrived: 'No ponto de inspeção',
  at_handle: 'Posição do puxador',
  awaiting_grip: 'Aguardando pegada',
  grip_ready: 'Pegada pronta',
  awaiting_consent: 'Aguardando consentimento',
  pulling: 'Puxando porta',
  complete: 'Trecho concluído',
  interrupted: 'Interrompido',
  awaiting_retry: 'Aguardando nova tentativa',
  expired: 'Vistas expiradas',
  ready: 'Pronto para aproximação',
  ended: 'Inspeção encerrada',
  conflict: 'Conflito entre vistas',
};

const STAGE_LABELS_EN: Record<string, string> = {
  idle: 'Idle',
  following_approach: 'Following approach',
  capture_queued: 'Capture queued',
  gathering_views: 'Gathering views',
  views_ready: 'Views ready',
  analyzing: 'Analyzing handle',
  observation_rejected: 'View rejected',
  observation_completed: 'Observation complete',
  viewpoint: 'Viewpoint',
  approach: 'Approaching handle',
  inspection_arrived: 'At inspection point',
  at_handle: 'At handle position',
  awaiting_grip: 'Awaiting grip',
  grip_ready: 'Grip ready',
  awaiting_consent: 'Awaiting consent',
  pulling: 'Pulling door',
  complete: 'Segment complete',
  interrupted: 'Interrupted',
  awaiting_retry: 'Awaiting retry',
  expired: 'Views expired',
  ready: 'Ready for approach',
  ended: 'Inspection ended',
  conflict: 'Conflict between views',
};

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function resolveBaselineM(t: HandleTelemetryExtended): number | null {
  if (isFiniteNumber(t.max_baseline_m)) return t.max_baseline_m;
  if (isFiniteNumber(t.view_diversity?.max_baseline_m)) return t.view_diversity.max_baseline_m;
  return null;
}

function resolveParallaxDeg(t: HandleTelemetryExtended): number | null {
  if (isFiniteNumber(t.max_parallax_deg)) return t.max_parallax_deg;
  if (isFiniteNumber(t.view_diversity?.max_parallax_deg)) return t.view_diversity.max_parallax_deg;
  const rad = isFiniteNumber(t.max_parallax_rad)
    ? t.max_parallax_rad
    : isFiniteNumber(t.view_diversity?.max_parallax_rad)
      ? t.view_diversity.max_parallax_rad
      : null;
  return rad !== null ? (rad * 180) / Math.PI : null;
}

function computeRemainingFreshness(
  t: HandleTelemetryExtended,
  ttl: number,
  elapsedSinceSample: number,
): number | null {
  if (isFiniteNumber(t.remaining_freshness_s)) {
    return Math.max(0, t.remaining_freshness_s - elapsedSinceSample);
  }
  const oldestAge = isFiniteNumber(t.oldest_view_age_s)
    ? Math.max(0, t.oldest_view_age_s)
    : isFiniteNumber(t.oldest_confirmed_view_age_s)
      ? Math.max(0, t.oldest_confirmed_view_age_s)
      : null;
  const newestAge = isFiniteNumber(t.newest_view_age_s)
    ? Math.max(0, t.newest_view_age_s)
    : isFiniteNumber(t.visual_age_s)
      ? Math.max(0, t.visual_age_s)
      : null;
  if (oldestAge !== null && newestAge !== null) {
    const remainingFromOldest = Math.max(0, ttl - (oldestAge + elapsedSinceSample));
    const baseWindow = Math.min(120, ttl);
    const remainingFromNewest = Math.max(0, baseWindow - (newestAge + elapsedSinceSample));
    return Math.min(remainingFromOldest, remainingFromNewest);
  }
  if (oldestAge !== null) {
    return Math.max(0, ttl - (oldestAge + elapsedSinceSample));
  }
  if (newestAge !== null) {
    return Math.max(0, ttl - (newestAge + elapsedSinceSample));
  }
  return null;
}

function isActiveTelemetry(t?: HandleTelemetryExtended | null): t is HandleTelemetryExtended {
  if (!t) return false;
  const stage = (t.stage || t.observation_state || '').trim();
  const hasViews = isFiniteNumber(t.multi_view_count) && t.multi_view_count > 0;
  const hasFreshness =
    isFiniteNumber(t.remaining_freshness_s) ||
    isFiniteNumber(t.visual_age_s) ||
    isFiniteNumber(t.oldest_view_age_s) ||
    isFiniteNumber(t.oldest_confirmed_view_age_s);
  const activeStage = Boolean(stage && stage !== 'idle' && stage !== 'none');
  return hasViews || hasFreshness || activeStage || Boolean(t.has_conflict || t.handle_conflict);
}

export function HandleFreshnessMeter({
  telemetry,
  compact = false,
}: {
  telemetry?: HandleTelemetryExtended | null;
  compact?: boolean;
}) {
  const { isEn, messages: ui } = useUiLanguage();
  const active = isActiveTelemetry(telemetry);
  const [elapsedSinceSample, setElapsedSinceSample] = useState(0);

  const sampleKey = active
    ? `${telemetry.door_id || ''}:${telemetry.multi_view_count ?? 0}:${telemetry.remaining_freshness_s ?? ''}:${telemetry.oldest_view_age_s ?? telemetry.oldest_confirmed_view_age_s ?? ''}:${telemetry.visual_age_s ?? ''}:${telemetry.stage || telemetry.observation_state || ''}`
    : '';

  useEffect(() => {
    setElapsedSinceSample(0);
    if (!active) return;
    const sampledAt = Date.now();
    let timer: number | undefined;

    const updateElapsed = () => {
      setElapsedSinceSample(Math.max(0, Math.floor((Date.now() - sampledAt) / 1000)));
    };

    const startTimer = () => {
      if (timer === undefined && !document.hidden) {
        timer = window.setInterval(updateElapsed, 1000);
      }
    };

    const stopTimer = () => {
      if (timer !== undefined) {
        window.clearInterval(timer);
        timer = undefined;
      }
    };

    const onVisibilityChange = () => {
      if (document.hidden) {
        stopTimer();
      } else {
        updateElapsed();
        startTimer();
      }
    };

    document.addEventListener('visibilitychange', onVisibilityChange);
    startTimer();
    return () => {
      stopTimer();
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, [active, sampleKey]);

  if (!active) return null;

  const requiredViews = Math.max(1, telemetry.required_views ?? 3);
  const viewCount = Math.max(0, Math.min(requiredViews, telemetry.multi_view_count ?? 0));
  const rawTtl = isFiniteNumber(telemetry.ttl_s)
    ? telemetry.ttl_s
    : isFiniteNumber(telemetry.freshness_window_s)
      ? telemetry.freshness_window_s
      : telemetry.freshness_basis === 'chain_of_custody' ||
          telemetry.freshness_basis === 'active_mission_drift_bounded'
        ? 240
        : 120;
  const ttl = Math.max(1, rawTtl);
  const remaining = computeRemainingFreshness(telemetry, ttl, elapsedSinceSample);
  const ratio = remaining !== null ? Math.max(0, Math.min(1, remaining / ttl)) : 0;

  const conflict = Boolean(telemetry.has_conflict || telemetry.handle_conflict);
  const rawStage = (
    telemetry.stage ||
    telemetry.observation_state ||
    (viewCount >= requiredViews ? 'ready' : 'analyzing')
  ).trim();
  const expired =
    (remaining !== null && remaining <= 0) ||
    rawStage === 'expired' ||
    telemetry.freshness_basis === 'expired';
  const health =
    conflict || expired || (remaining !== null && remaining < 15)
      ? 'critical'
      : remaining !== null && remaining < 45
        ? 'aging'
        : 'fresh';

  const stageMap = isEn ? STAGE_LABELS_EN : STAGE_LABELS;
  const stageText = conflict ? ui.handleConflictStage : stageMap[rawStage] || rawStage;
  const baselineM = resolveBaselineM(telemetry);
  const parallaxDeg = resolveParallaxDeg(telemetry);
  const displayTtl = Math.round(ttl);
  const viewsAria = isEn
    ? `${viewCount} of ${requiredViews} confirmed views`
    : `${viewCount} de ${requiredViews} vistas confirmadas`;

  return (
    <section
      className={`handle-meter handle-meter-${health}${compact ? ' handle-meter-compact' : ''}`}
      aria-label={ui.handleMeterAria}
    >
      <div className="handle-meter-head">
        <strong>
          {ui.handleTitle}
          {telemetry.door_id ? ` · ${telemetry.door_id}` : ''}
        </strong>
        <span className="handle-meter-stage">{stageText}</span>
        <span className="handle-meter-views" aria-label={viewsAria}>
          {viewCount}/{requiredViews} {ui.handleViewsUnit}
        </span>
      </div>

      <div
        className="handle-meter-segments"
        role="progressbar"
        aria-label={ui.handleProgressAria}
        aria-valuemin={0}
        aria-valuemax={requiredViews}
        aria-valuenow={viewCount}
      >
        {Array.from({ length: requiredViews }, (_, i) => (
          <span
            key={i}
            className={`handle-segment${i < viewCount ? ' filled' : ''}`}
            aria-hidden="true"
          />
        ))}
      </div>

      {remaining !== null && (
        <div className="handle-meter-freshness">
          <div className="handle-meter-bar" aria-hidden="true">
            <span className="handle-meter-fill" style={{ width: `${Math.round(ratio * 100)}%` }} />
          </div>
          <span className="handle-meter-time">
            {expired
              ? ui.handleExpired
              : `${ui.handleFreshnessLabel}: ${Math.ceil(remaining)} s / ${displayTtl} s`}
          </span>
        </div>
      )}

      {(baselineM !== null || parallaxDeg !== null || conflict) && (
        <div className="handle-meter-meta">
          {baselineM !== null && (
            <span>
              {ui.handleBaselineLabel}: {baselineM.toFixed(2)} m
            </span>
          )}
          {parallaxDeg !== null && (
            <span>
              {ui.handleParallaxLabel}: {parallaxDeg.toFixed(1)}°
            </span>
          )}
          {conflict && <span className="handle-meter-conflict">{ui.handleConflictNote}</span>}
        </div>
      )}
    </section>
  );
}
