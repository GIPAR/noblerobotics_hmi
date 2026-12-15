import { useEffect, useRef, useState } from 'react';
import {
  composeAbortSignal,
  gatewayURL,
  isCallerAbortError,
} from '../services/GatewayAPI';
import {
  compactSafetyNavLabel,
  describeSafetyBridge,
  formatLangGraphNode,
  isClearSafetyBridgeStatus,
  SAFETY_BRIDGE_CATALOG_EN,
  type SafetySeverity,
} from '../services/langGraphMeta';
import type { HandleTelemetry, OperationalState } from '../services/useRobotControl';
import type { DoorInspectionTelemetry } from './Dashboard/detectionOverlayModel';
import { HandleFreshnessMeter } from './HandleFreshnessMeter';
import {
  formatDecimal,
  formatInspectionBannerTextLocalized,
  useUiLanguage,
  type UiLang,
} from '../i18n/messages';
import './CognitiveExplainBanner.css';

type ExplainVetoObject = {
  source?: string;
  code?: string;
  reason_pt?: string;
  reason_en?: string;
  remediation_pt?: string;
  remediation_en?: string;
  severity?: string;
  measured_evidence?: Record<string, unknown>;
};

type ExplainVeto = string | ExplainVetoObject;

type ExplainAuthorityBoundary =
  | string
  | {
      independent_safety_invariant?: boolean;
      llm_can_command_velocity?: boolean;
      llm_can_bypass_estop?: boolean;
      statement_pt?: string;
      statement_en?: string;
    };

type ExplainResponse = {
  summary?: string;
  summary_pt?: string;
  summary_en?: string;
  why?: string;
  reason?: string;
  safety_reason?: string;
  safety_bridge_status?: string;
  safety_bridge?: { status?: string; age_s?: number; enabled?: boolean };
  active_vetoes?: ExplainVeto[];
  veto_reasons_pt?: string[];
  veto_reasons_en?: string[];
  vetoes?: ExplainVeto[];
  active_node?: string;
  langgraph_node?: string;
  langgraph_trace?: { active_node?: string };
  authority?: ExplainAuthorityBoundary;
  authority_boundary?: ExplainAuthorityBoundary;
  authority_statement_pt?: string;
  authority_statement_en?: string;
  recommended_action?: string;
  recommended_action_en?: string;
  recovery?: string;
  recovery_en?: string;
  handle_telemetry?: HandleTelemetry | null;
  door_inspection?: DoorInspectionTelemetry | null;
};

type OperationalStateWithInspection = OperationalState & {
  door_inspection?: DoorInspectionTelemetry | null;
};

function pickText(...values: unknown[]): string {
  for (const value of values) {
    if (typeof value === 'string') {
      const trimmed = value.trim();
      if (trimmed) return trimmed;
    }
  }
  return '';
}

function normalizeForDedupe(text: string): string {
  return text
    .toLowerCase()
    .replace(/[\s.,;:!?—–-]+/g, ' ')
    .trim();
}

function formatVeto(veto: ExplainVeto, lang: UiLang): string {
  if (typeof veto === 'string') return veto.trim();
  if (!veto || typeof veto !== 'object') return '';
  if (lang === 'en') {
    const reasonEn = typeof veto.reason_en === 'string' ? veto.reason_en.trim() : '';
    const remediationEn = typeof veto.remediation_en === 'string' ? veto.remediation_en.trim() : '';
    if (reasonEn && remediationEn) {
      return /[.!?]$/.test(reasonEn)
        ? `${reasonEn} ${remediationEn}`
        : `${reasonEn} — ${remediationEn}`;
    }
    if (reasonEn) return reasonEn;
    if (remediationEn) return remediationEn;
    const codeKey = typeof veto.code === 'string' ? veto.code.trim() : '';
    if (codeKey && SAFETY_BRIDGE_CATALOG_EN[codeKey]) {
      const entry = SAFETY_BRIDGE_CATALOG_EN[codeKey];
      return `${entry.label} — ${entry.recovery}`;
    }
  }
  const reason = typeof veto.reason_pt === 'string' ? veto.reason_pt.trim() : '';
  const remediation = typeof veto.remediation_pt === 'string' ? veto.remediation_pt.trim() : '';
  if (reason && remediation) {
    return /[.!?]$/.test(reason) ? `${reason} ${remediation}` : `${reason} — ${remediation}`;
  }
  if (reason) return reason;
  if (remediation) return remediation;
  return [veto.source, veto.code]
    .filter((part): part is string => typeof part === 'string' && part.trim().length > 0)
    .map((part) => part.trim())
    .join(': ');
}

function formatAuthority(authority: ExplainAuthorityBoundary | null | undefined, lang: UiLang): string {
  if (typeof authority === 'string') return authority.trim();
  if (!authority || typeof authority !== 'object') return '';
  if (lang === 'en' && typeof authority.statement_en === 'string' && authority.statement_en.trim()) {
    return authority.statement_en.trim();
  }
  return typeof authority.statement_pt === 'string' ? authority.statement_pt.trim() : '';
}

function formatDistance(value: number | undefined, lang: UiLang): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  if (value >= 10) return '>10 m';
  return `${formatDecimal(value, 2, lang)} m`;
}

export function CognitiveExplainBanner({
  state,
  enabled,
  aiEnabled,
  onOpenGraph,
}: {
  state: OperationalState | null;
  enabled: boolean;
  aiEnabled: boolean;
  onOpenGraph?: () => void;
}) {
  const { lang, isEn, messages: ui } = useUiLanguage();
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [expanded, setExpanded] = useState(false);
  const anchorRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!enabled) {
      setExplain(null);
      setExpanded(false);
      return;
    }
    let closed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let activeController: AbortController | null = null;
    let fallbackBackoff = false;

    const clearTimer = () => {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
    };

    const scheduleNext = (delayMs: number) => {
      clearTimer();
      if (!closed && !document.hidden) {
        timer = setTimeout(() => void pollExplain(), delayMs);
      }
    };

    async function pollExplain() {
      if (closed || activeController || document.hidden) return;
      const controller = new AbortController();
      activeController = controller;
      const { signal, cleanup } = composeAbortSignal(2500, controller.signal);

      try {
        const res = await fetch(gatewayURL('/api/cognitive/explain'), {
          signal,
        });
        if (!res.ok) {
          // Graceful fallback to /api/state when explain endpoint is unavailable.
          fallbackBackoff = res.status === 404 || res.status === 405 || res.status === 501;
          if (!closed && !controller.signal.aborted) setExplain(null);
        } else {
          const payload = (await res.json()) as ExplainResponse;
          fallbackBackoff = false;
          if (!closed && !controller.signal.aborted) setExplain(payload);
        }
      } catch (error) {
        if (closed || isCallerAbortError(error, controller.signal)) return;
        setExplain(null);
        fallbackBackoff = true;
      } finally {
        cleanup();
        if (activeController === controller) {
          activeController = null;
          if (!closed && !document.hidden) {
            scheduleNext(fallbackBackoff ? 20000 : 2500);
          }
        }
      }
    }

    const onVisibilityChange = () => {
      if (document.hidden) {
        clearTimer();
        activeController?.abort();
        activeController = null;
      } else if (!closed) {
        void pollExplain();
      }
    };

    document.addEventListener('visibilitychange', onVisibilityChange);
    if (!document.hidden) void pollExplain();

    return () => {
      closed = true;
      clearTimer();
      activeController?.abort();
      activeController = null;
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, [enabled]);

  // Dismiss popover on click-outside and passive Escape (NEVER stops propagation or prevents global E-Stop!).
  useEffect(() => {
    if (!expanded) return;

    const onPointerDown = (event: PointerEvent) => {
      if (anchorRef.current && !anchorRef.current.contains(event.target as Node)) {
        setExpanded(false);
      }
    };

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setExpanded(false);
      }
    };

    document.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [expanded]);

  if (!enabled || (!state && !explain)) return null;

  const rawBridgeStatus = pickText(
    state?.safety_bridge?.status,
    explain?.safety_bridge_status,
    explain?.safety_bridge?.status,
  );
  const isShadowReadonly =
    state?.runtime_profile?.shadow_mode === true ||
    state?.safety_bridge?.status === 'shadow_readonly';
  const bridgeStatus = isShadowReadonly
    ? 'shadow_readonly'
    : state?.stop_latched
      ? rawBridgeStatus && /estop|latched/i.test(rawBridgeStatus)
        ? rawBridgeStatus
        : 'estop'
      : rawBridgeStatus || undefined;

  const explainMatchesState =
    !state?.safety_bridge?.status ||
    !explain?.safety_bridge_status ||
    explain.safety_bridge_status === state.safety_bridge.status;

  const motion = state?.motion;
  const motionActive =
    motion &&
    motion.status &&
    ['running', 'waiting_sensors', 'waiting_control'].includes(motion.status);
  const exploration = state?.exploration;
  const doorInspection =
    explain?.door_inspection ??
    (state as OperationalStateWithInspection | null)?.door_inspection ??
    null;

  const info = describeSafetyBridge(bridgeStatus, lang);
  const isClearBridge = isClearSafetyBridgeStatus(bridgeStatus);

  const activeNode =
    pickText(
      explain?.active_node,
      explain?.langgraph_node,
      explain?.langgraph_trace?.active_node,
      state?.active_state_node,
    ) || undefined;

  const rawVetoes: ExplainVeto[] = !explainMatchesState
    ? []
    : isEn && Array.isArray(explain?.veto_reasons_en) && explain.veto_reasons_en.length > 0
      ? explain.veto_reasons_en
      : Array.isArray(explain?.active_vetoes) && explain.active_vetoes.length > 0
        ? explain.active_vetoes
        : Array.isArray(explain?.veto_reasons_pt) && explain.veto_reasons_pt.length > 0
          ? explain.veto_reasons_pt
          : Array.isArray(explain?.vetoes) && explain.vetoes.length > 0
            ? explain.vetoes
            : [];

  const computedVetoes = rawVetoes
    .map((veto) => formatVeto(veto, lang))
    .filter((entry) => entry.length > 0);

  if (!computedVetoes.length && bridgeStatus && !isClearBridge) {
    computedVetoes.push(info.label);
  }

  const frontAge = state?.safety_scan_ages_s?.front;
  const rearAge = state?.safety_scan_ages_s?.rear;
  const scanStale =
    (typeof frontAge === 'number' && frontAge > 0.5) ||
    (typeof rearAge === 'number' && rearAge > 0.5);
  if (scanStale && !computedVetoes.some((v) => /lidar|sensor/i.test(v))) {
    computedVetoes.push(ui.explainLidarStaleVeto);
  }

  const effectiveSeverity: SafetySeverity = scanStale
    ? 'danger'
    : info.severity === 'ok' && computedVetoes.length > 0
      ? 'warn'
      : info.severity;

  const navState = compactSafetyNavLabel(bridgeStatus, {
    scanStale,
    hasVetoes: computedVetoes.length > 0,
    doorInspectionActive: Boolean(doorInspection?.active),
    doorInspectionStage: doorInspection?.stage,
    lang,
  });

  const rawHeadline = isEn
    ? (explainMatchesState ? pickText(explain?.summary_en) : '') || info.explanation
    : (explainMatchesState
        ? pickText(explain?.summary, explain?.summary_pt, explain?.why, explain?.reason)
        : '') ||
      (bridgeStatus && !isClearBridge
        ? pickText(state?.safety_reason) || info.explanation
        : info.explanation);

  // Deduplicate headline against the first veto so the popover never prints the exact same paragraph twice.
  const firstVetoNorm = computedVetoes[0] ? normalizeForDedupe(computedVetoes[0]) : '';
  const rawHeadlineNorm = normalizeForDedupe(rawHeadline);
  const headlineDuplicatesVeto =
    Boolean(firstVetoNorm) &&
    (rawHeadlineNorm === firstVetoNorm || firstVetoNorm.startsWith(rawHeadlineNorm));
  const headline =
    headlineDuplicatesVeto && normalizeForDedupe(info.explanation) !== firstVetoNorm
      ? info.explanation
      : rawHeadline;

  const recovery = isEn
    ? pickText(explain?.recommended_action_en, explain?.recovery_en) || info.recovery
    : pickText(explain?.recommended_action, explain?.recovery) || info.recovery;

  const authorityText = isEn
    ? formatAuthority(explain?.authority_statement_en, 'en') ||
      (typeof explain?.authority_boundary === 'object' && explain.authority_boundary?.statement_en
        ? explain.authority_boundary.statement_en.trim()
        : '') ||
      ui.explainAuthorityFallback
    : formatAuthority(explain?.authority_boundary, 'pt') ||
      formatAuthority(explain?.authority_statement_pt, 'pt') ||
      formatAuthority(explain?.authority, 'pt') ||
      ui.explainAuthorityFallback;

  const handleTelemetry = explain?.handle_telemetry || state?.handle_telemetry || null;
  const inspectionText = formatInspectionBannerTextLocalized(doorInspection, lang);

  return (
    <div className="cognitive-hud-anchor" ref={anchorRef}>
      <button
        type="button"
        className={`hud-nav-trigger hud-nav-${navState.dot}`}
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
        title={`${ui.explainTriggerPrefix} ${info.label} ${ui.explainTriggerSuffix}`}
      >
        <span className={`hud-nav-dot hud-dot-${navState.dot}`} aria-hidden="true" />
        <span>{navState.label}</span>
      </button>

      {expanded && (
        <section
          className={`cognitive-hud-popover cognitive-hud-${effectiveSeverity}`}
          role="region"
          aria-label={ui.explainRegionAria}
        >
          <div className="cognitive-hud-row">
            <div className="cognitive-hud-primary">
              <span className={`hud-status-pill hud-pill-${effectiveSeverity}`}>
                {info.label}
              </span>
              {inspectionText && (
                <span className="hud-mission-pill hud-mission-verifying">
                  {inspectionText}
                </span>
              )}
              {state?.laser && (
                <span
                  className={`hud-lidar${scanStale ? ' hud-lidar-stale' : ''}`}
                  title={ui.explainLidarTitle}
                >
                  LiDAR {ui.explainLidarF} {formatDistance(state.laser.front, lang)} ·{' '}
                  {ui.explainLidarL} {formatDistance(state.laser.left, lang)} ·{' '}
                  {ui.explainLidarR} {formatDistance(state.laser.right, lang)}
                </span>
              )}
              {motionActive && (
                <span className="hud-mission-pill">
                  {ui.explainMotionLabel} {formatDecimal(motion.traveled_m ?? 0, 2, lang)} /{' '}
                  {motion.requested_m != null
                    ? formatDecimal(motion.requested_m, 2, lang)
                    : '—'}{' '}
                  m
                </span>
              )}
              {!motionActive && exploration?.active && (
                <span className="hud-mission-pill">
                  {ui.explainExplorationLabel} {exploration.goals_reached ?? 0}/
                  {exploration.goals_sent ?? 0} {ui.explainGoalsUnit} ·{' '}
                  {formatDecimal(exploration.distance_m ?? 0, 1, lang)} m
                </span>
              )}
              {aiEnabled && (
                <button
                  type="button"
                  className="hud-node-pill"
                  onClick={onOpenGraph}
                  title={ui.explainLangGraphTitle}
                >
                  LangGraph: {formatLangGraphNode(activeNode, lang)}
                </button>
              )}
            </div>

            <button
              type="button"
              className="hud-explain-toggle"
              onClick={() => setExpanded(false)}
            >
              {ui.explainClose}
            </button>
          </div>

          {handleTelemetry && (
            <div className="cognitive-hud-handle">
              <HandleFreshnessMeter telemetry={handleTelemetry} compact />
            </div>
          )}

          <div className="cognitive-hud-details">
            <div className="hud-detail-card">
              <h4>{ui.explainCurrentStatus}</h4>
              <p>{headline}</p>
              <p className="hud-recovery">
                <strong>{ui.explainNextStep}</strong> {recovery}
              </p>
            </div>
            <div className="hud-detail-card">
              <h4>{ui.explainVetoesTitle}</h4>
              {computedVetoes.length > 0 ? (
                <ul>
                  {computedVetoes.map((veto, idx) => (
                    <li key={idx}>{veto}</li>
                  ))}
                </ul>
              ) : (
                <p>{ui.explainNoVetoes}</p>
              )}
              {(frontAge != null || rearAge != null) && (
                <p className="hud-scan-ages">
                  LiDAR — {ui.explainScanFront}:{' '}
                  {frontAge != null ? `${formatDecimal(frontAge, 2, lang)} s` : '—'} ·{' '}
                  {ui.explainScanRear}:{' '}
                  {rearAge != null ? `${formatDecimal(rearAge, 2, lang)} s` : '—'}
                </p>
              )}
              {state?.safety_reason && !isClearBridge && (
                <p className="hud-bridge-reason">
                  <strong>{ui.explainBridgeReason}</strong> {state.safety_reason}
                </p>
              )}
            </div>
          </div>

          <p className="hud-authority-footer" title={authorityText}>
            <strong>{ui.explainAuthorityStrong}</strong> · {ui.explainAuthorityRest}
          </p>
        </section>
      )}
    </div>
  );
}
