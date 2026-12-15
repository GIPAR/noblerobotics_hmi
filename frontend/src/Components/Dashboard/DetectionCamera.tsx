import { useEffect, useMemo, useState } from 'react';
import { useSetAtom } from 'jotai';
import { useStore } from 'zustand';
import { LogAtom } from '../../contexts/Molecule';
import { ROStore } from '../../contexts/Store';
import {
  gatewayConditional,
  isCallerAbortError,
} from '../../services/GatewayAPI';
import type { HandleTelemetry } from '../../services/useRobotControl';
import { HandleFreshnessMeter } from '../HandleFreshnessMeter';
import {
  formatDetectionSummaryLocalized,
  formatDoorBadgeLocalized,
  formatInspectionBannerTextLocalized,
  formatObjectBadgeLocalized,
  useUiLanguage,
} from '../../i18n/messages';
import {
  classifyDoorStatus,
  DOOR_VISUAL_STYLES,
  isDoorDetection,
  resolveLabelRects,
  type DetectionOverlayState,
  type DoorVisualStatus,
  type OverlayDetection,
} from './detectionOverlayModel';

type DetectionState = DetectionOverlayState & {
  handle_telemetry?: HandleTelemetry | null;
};

type PreparedDetection = {
  key: string;
  item: OverlayDetection;
  bbox: number[];
  isDoor: boolean;
  doorStatus: DoorVisualStatus | null;
  color: string;
  strokeWidth: number;
  dashArray?: string;
  fillTint?: string;
  animated: boolean;
  label: string;
};

const POLL_INTERVAL_MS = 350;
const REQUEST_TIMEOUT_MS = 2500;
const STALENESS_GRACE_MS = 1500;

export function DetectionCamera({ liveURL }: { liveURL: string }) {
  const { lang, messages: ui } = useUiLanguage();
  const [enabled, setEnabled] = useState(true);
  const [data, setData] = useState<DetectionState>();
  const [reconnecting, setReconnecting] = useState(false);
  const robotId = useStore(ROStore, (s) => s.selectedRobot?.id || '');
  const setLogData = useSetAtom(LogAtom);

  useEffect(() => {
    if (!enabled) {
      setData(undefined);
      setReconnecting(false);
      return;
    }

    let closed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let activeController: AbortController | null = null;
    let consecutiveErrors = 0;
    let lastValidAtMs = 0;
    let lastEtag: string | null = null;
    let lastStampS: number | undefined;
    let lastReady: boolean | undefined;
    let lastOverlayValid: boolean | undefined;
    let lastMetaSignature = '';

    function clearTimer() {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
    }

    function scheduleNext(delayMs: number) {
      clearTimer();
      if (!closed && !document.hidden) {
        timer = setTimeout(() => void poll(), delayMs);
      }
    }

    async function poll() {
      if (closed || activeController || document.hidden) return;
      const controller = new AbortController();
      activeController = controller;

      try {
        const prevEtag = lastEtag;
        const result = await gatewayConditional<DetectionState>('/api/perception/detections', {
          etag: prevEtag,
          timeoutMs: REQUEST_TIMEOUT_MS,
          signal: controller.signal,
        });
        if (closed || controller.signal.aborted) return;
        consecutiveErrors = 0;
        lastValidAtMs = Date.now();
        lastEtag = result.etag;
        setReconnecting(false);
        if (result.status === 304) {
          return;
        }
        const next = result.data;
        const hasNewEtag = result.etag !== null && result.etag !== prevEtag;
        const metaSignature = [
          next.door_inspection?.active ? '1' : '0',
          next.door_inspection?.target_id ?? '',
          next.door_inspection?.stage ?? '',
          next.handle_telemetry?.observation_state ?? '',
          next.handle_telemetry?.stage ?? '',
          next.handle_telemetry?.multi_view_count ?? '',
          next.handle_telemetry?.has_conflict || next.handle_telemetry?.handle_conflict ? '1' : '0',
        ].join('|');
        const hasFiniteStamp = typeof next.stamp_s === 'number' && Number.isFinite(next.stamp_s);
        if (
          !hasNewEtag &&
          hasFiniteStamp &&
          next.stamp_s === lastStampS &&
          next.ready === lastReady &&
          next.overlay_valid === lastOverlayValid &&
          metaSignature === lastMetaSignature
        ) {
          return;
        }
        lastStampS = hasFiniteStamp ? next.stamp_s : undefined;
        lastReady = next.ready;
        lastOverlayValid = next.overlay_valid;
        lastMetaSignature = metaSignature;
        setData(next);
      } catch (error) {
        if (closed || isCallerAbortError(error, controller.signal)) return;
        consecutiveErrors += 1;
        const stale = lastValidAtMs === 0 || Date.now() - lastValidAtMs >= STALENESS_GRACE_MS;
        if (consecutiveErrors >= 3 || stale) {
          lastEtag = null;
          lastStampS = undefined;
          lastReady = undefined;
          lastOverlayValid = undefined;
          lastMetaSignature = '';
          setData(undefined);
          setReconnecting(true);
        }
      } finally {
        if (activeController === controller) {
          activeController = null;
          if (!closed && !document.hidden) {
            const delay =
              consecutiveErrors === 0
                ? POLL_INTERVAL_MS
                : Math.min(1500, 500 * consecutiveErrors);
            scheduleNext(delay);
          }
        }
      }
    }

    function handleVisibilityChange() {
      if (document.hidden) {
        clearTimer();
        activeController?.abort();
        activeController = null;
      } else if (!closed) {
        void poll();
      }
    }

    document.addEventListener('visibilitychange', handleVisibilityChange);
    if (!document.hidden) void poll();

    return () => {
      closed = true;
      clearTimer();
      activeController?.abort();
      activeController = null;
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, [enabled]);

  const [width, height] = data?.image_size || [640, 480];

  const { prepared, pillRects } = useMemo(() => {
    const rawDetections: OverlayDetection[] =
      enabled && data?.ready && data.overlay_valid
        ? [...(data.doors || []), ...(data.door_candidates || []), ...(data.objects || [])]
        : [];

    const nextPrepared: PreparedDetection[] = [];
    for (let index = 0; index < rawDetections.length && nextPrepared.length < 24; index++) {
      const item = rawDetections[index];
      const box = item.bbox;
      if (!box || box.length !== 4 || !box.every(Number.isFinite)) continue;
      const isDoor = isDoorDetection(item);
      const doorStatus = isDoor ? classifyDoorStatus(item, data?.door_inspection) : null;
      const isMultiview = !isDoor && item.source === 'rgbd_multiview';
      const isSingleView = !isDoor && item.source === 'rgbd_single_view';

      let color: string;
      let strokeWidth = 2;
      let dashArray: string | undefined;
      let fillTint: string | undefined;
      let animated = false;

      if (isDoor && doorStatus) {
        const style = DOOR_VISUAL_STYLES[doorStatus];
        color = style.color;
        strokeWidth = style.strokeWidth;
        dashArray = style.dashArray;
        fillTint = style.fillTint;
        animated = Boolean(style.animated);
      } else {
        color = isMultiview ? '#36e3a5' : isSingleView ? '#8bd8ff' : '#ffc562';
        dashArray = isMultiview ? undefined : '5 4';
      }

      const label =
        isDoor && doorStatus
          ? formatDoorBadgeLocalized(item, doorStatus, data?.door_inspection, lang)
          : formatObjectBadgeLocalized(item, lang);

      nextPrepared.push({
        key: item.id || `${isDoor ? 'door' : 'obj'}-${index}`,
        item,
        bbox: box,
        isDoor,
        doorStatus,
        color,
        strokeWidth,
        dashArray,
        fillTint,
        animated,
        label,
      });
    }

    const nextPillRects = resolveLabelRects(
      nextPrepared.map((entry) => ({
        key: entry.key,
        label: entry.label,
        bbox: entry.bbox,
        frameOutline: entry.item.frame_outline,
      })),
      width,
      height,
      56,
    );

    return { prepared: nextPrepared, pillRects: nextPillRects };
  }, [enabled, data, width, height, lang]);

  const inspectionText = enabled
    ? formatInspectionBannerTextLocalized(data?.door_inspection, lang)
    : null;

  const statusText = !enabled
    ? ui.detectionsLive
    : reconnecting
      ? ui.detectionsReconnecting
      : formatDetectionSummaryLocalized(data, true, lang);

  return (
    <>
      <img
        src={liveURL}
        alt={ui.cameraAltFront}
        style={{ minHeight: 140 }}
        onError={() =>
          setLogData({
            msg: ui.cameraLoadError,
            id: Date.now(),
            error: true,
            source: { kind: 'camera', robotId, url: liveURL, slot: 1 },
          })
        }
        onLoad={() =>
          setLogData((previous) => {
            const source = previous.source;
            return source?.kind === 'camera' &&
              source.robotId === robotId &&
              source.url === liveURL &&
              source.slot === 1
              ? { msg: '', id: Date.now(), error: false }
              : previous;
          })
        }
      />
      <svg
        className="detection-overlay"
        aria-hidden="true"
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="xMidYMid meet"
      >
        <g className="detection-geometry-layer">
          {prepared.map((entry) => {
            const outline = entry.item.frame_outline;
            const hasOutline =
              Array.isArray(outline) &&
              outline.length === 4 &&
              outline.every((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite));
            const outlinePoints = hasOutline
              ? outline.map(([x, y]) => `${x * width},${y * height}`).join(' ')
              : '';
            const box = entry.bbox;

            return (
              <g key={`geom-${entry.key}`} fill="none">
                {hasOutline ? (
                  <>
                    {entry.fillTint && (
                      <polygon points={outlinePoints} fill={entry.fillTint} stroke="none" />
                    )}
                    <polyline
                      points={outlinePoints}
                      stroke={entry.color}
                      strokeWidth={entry.strokeWidth}
                      strokeDasharray={entry.dashArray}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      className={entry.animated ? 'door-outline-verifying' : undefined}
                      vectorEffect="non-scaling-stroke"
                    />
                  </>
                ) : (
                  <rect
                    x={box[0] * width}
                    y={box[1] * height}
                    width={Math.max(1, (box[2] - box[0]) * width)}
                    height={Math.max(1, (box[3] - box[1]) * height)}
                    fill={entry.fillTint || 'none'}
                    stroke={entry.color}
                    strokeWidth={entry.strokeWidth}
                    strokeDasharray={entry.dashArray}
                    className={entry.animated ? 'door-outline-verifying' : undefined}
                    vectorEffect="non-scaling-stroke"
                  />
                )}
              </g>
            );
          })}
        </g>

        <g className="detection-pills-layer">
          {prepared.map((entry, idx) => {
            const rect = pillRects[idx];
            if (!rect) return null;
            const pillCenterX = rect.x + rect.w * 0.5;
            const pillEdgeY =
              rect.y + rect.h < rect.anchorY
                ? rect.y + rect.h
                : rect.y > rect.anchorY
                  ? rect.y
                  : rect.y + rect.h * 0.5;

            return (
              <g key={`pill-${entry.key}`}>
                {rect.needsLeader && (
                  <line
                    x1={pillCenterX}
                    y1={pillEdgeY}
                    x2={rect.anchorX}
                    y2={rect.anchorY}
                    stroke={entry.color}
                    strokeOpacity="0.65"
                    strokeWidth="1"
                    strokeDasharray="3 2"
                  />
                )}
                <rect
                  x={rect.x}
                  y={rect.y}
                  width={rect.w}
                  height={rect.h}
                  rx="6"
                  ry="6"
                  fill="rgba(12, 29, 24, 0.88)"
                  stroke={entry.color}
                  strokeWidth="1.2"
                />
                <circle
                  cx={rect.x + 11}
                  cy={rect.y + rect.h * 0.5}
                  r="3.2"
                  fill={entry.color}
                />
                <text
                  x={rect.x + 19}
                  y={rect.y + rect.h * 0.5 + 4}
                  fill="#eefaf5"
                  fontSize="11.5"
                  fontWeight="600"
                  fontFamily="var(--gipar-font-ui, 'Trebuchet MS', sans-serif)"
                >
                  {entry.label}
                </text>
              </g>
            );
          })}
        </g>
      </svg>

      {inspectionText && (
        <div className="camera-inspection-pill" role="status" aria-live="polite">
          <span className="camera-inspection-dot" aria-hidden="true" />
          <span>{inspectionText}</span>
        </div>
      )}

      {data?.handle_telemetry && (
        <div className="camera-handle-hud">
          <HandleFreshnessMeter telemetry={data.handle_telemetry} compact />
        </div>
      )}

      <div className="detection-controls">
        <button type="button" aria-pressed={enabled} onClick={() => setEnabled(!enabled)}>
          {enabled ? ui.detectionsHide : ui.detectionsShow}
        </button>
        <span role="status">{statusText}</span>
      </div>
    </>
  );
}
