import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { useStore } from 'zustand';
import { ROStore } from '../contexts/Store';
import {
  formatGatewayError,
  gateway,
  gatewayConditional,
  gatewayURL,
  isCallerAbortError,
} from '../services/GatewayAPI';
import { PanelErrorBoundary } from './PanelErrorBoundary';
import { useUiLanguage } from '../i18n/messages';
import './Map.css';

const SurfaceMeshView = lazy(() =>
  import('./SurfaceMeshView').then((m) => ({ default: m.SurfaceMeshView })),
);

type Grid = {
  data: number[];
  info: {
    width: number;
    height: number;
    resolution: number;
    origin: { position: { x: number; y: number }; orientation: { z: number; w: number } };
  };
};

type Pose = {
  header: { frame_id: string };
  pose: {
    position?: { x: number; y: number };
    orientation?: { z: number; w: number };
    pose?: { position: { x: number; y: number }; orientation: { z: number; w: number } };
  };
};

type Navigation = {
  grid: {
    width: number;
    height: number;
    resolution: number;
    origin: [number, number];
    version: number;
  } | null;
  detail: string;
  stop_latched: boolean;
  active: boolean;
};

const POLL_BASE_MS = 1500;
const POLL_TIMEOUT_MS = 4500;
const POLL_BACKOFF_MS = [1500, 2500, 4000, 5000] as const;
const MAX_CANVAS_DIM = 4096;

export function Map() {
  const profile = useStore(ROStore, (s) => s.selectedRobot);
  const ros = useStore(ROStore, (s) => s.ros);
  const connected = useStore(ROStore, (s) => s.isConnected);
  const { messages: ui } = useUiLanguage();

  const [nav, setNav] = useState<Navigation>();
  const [actionMessage, setActionMessage] = useState('');
  const [pollUpdating, setPollUpdating] = useState(false);
  const [mapReady, setMapReady] = useState(false);
  const [cursor, setCursor] = useState({ u: 0.5, v: 0.5, visible: false });
  const [surfaceOpen, setSurfaceOpen] = useState(false);

  const canvas = useRef<HTMLCanvasElement>(null);
  const offscreenGrid = useRef<HTMLCanvasElement | null>(null);
  const grid = useRef<Grid | null>(null);
  const pose = useRef<Pose | null>(null);
  const actionTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  const showActionMessage = useCallback((text: string) => {
    if (actionTimerRef.current !== undefined) {
      clearTimeout(actionTimerRef.current);
      actionTimerRef.current = undefined;
    }
    setActionMessage(text);
    if (text) {
      actionTimerRef.current = setTimeout(() => {
        setActionMessage('');
        actionTimerRef.current = undefined;
      }, 5000);
    }
  }, []);

  useEffect(() => {
    return () => {
      if (actionTimerRef.current !== undefined) {
        clearTimeout(actionTimerRef.current);
      }
    };
  }, []);

  const rebuildOffscreenGrid = useCallback((g: Grid) => {
    const w = g.info.width;
    const h = g.info.height;
    if (w <= 0 || h <= 0) {
      offscreenGrid.current = null;
      return;
    }
    const off = offscreenGrid.current ?? document.createElement('canvas');
    offscreenGrid.current = off;
    if (off.width !== w) off.width = w;
    if (off.height !== h) off.height = h;
    const offCtx = off.getContext('2d');
    if (!offCtx) return;
    const image = offCtx.createImageData(w, h);
    const pixels = image.data;
    const data = g.data;
    for (let y = 0; y < h; y++) {
      const srcRow = y * w;
      const dstRow = (h - 1 - y) * w;
      for (let x = 0; x < w; x++) {
        const occupancy = data[srcRow + x];
        const color = occupancy < 0 ? 160 : 255 - Math.round(Math.min(100, occupancy) * 2.55);
        const i = (dstRow + x) * 4;
        pixels[i] = color;
        pixels[i + 1] = color;
        pixels[i + 2] = color;
        pixels[i + 3] = 255;
      }
    }
    offCtx.putImageData(image, 0, 0);
  }, []);

  const draw = useCallback(() => {
    const c = canvas.current;
    const g = grid.current;
    const off = offscreenGrid.current;
    if (!c || !g || !off || g.info.width <= 0 || g.info.height <= 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const parentRect = c.parentElement?.getBoundingClientRect();
    const gridW = g.info.width;
    const gridH = g.info.height;
    const aspect = gridW / gridH;

    let fitCssW = gridW;
    let targetW = Math.round(gridW * dpr);
    let targetH = Math.round(gridH * dpr);
    if (parentRect && parentRect.width > 0 && parentRect.height > 0) {
      const boxAspect = parentRect.width / parentRect.height;
      fitCssW = aspect > boxAspect ? parentRect.width : parentRect.height * aspect;
      const fitCssH = aspect > boxAspect ? parentRect.width / aspect : parentRect.height;
      targetW = Math.max(gridW, Math.round(fitCssW * dpr));
      targetH = Math.max(gridH, Math.round(fitCssH * dpr));
    }

    const maxScale = Math.min(1, MAX_CANVAS_DIM / Math.max(targetW, targetH, 1));
    const pixelW = Math.max(1, Math.round(targetW * maxScale));
    const pixelH = Math.max(1, Math.round(targetH * maxScale));

    if (c.width !== pixelW) c.width = pixelW;
    if (c.height !== pixelH) c.height = pixelH;

    const ctx = c.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, pixelW, pixelH);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, pixelW, pixelH);

    const p = pose.current;
    if (p && p.header.frame_id === profile?.frame_map) {
      const position = p.pose.pose?.position || p.pose.position;
      const orientation = p.pose.pose?.orientation || p.pose.orientation;
      if (position && g.info.resolution > 0) {
        const q = g.info.origin.orientation;
        const originYaw = 2 * Math.atan2(q.z, q.w);
        const dx = position.x - g.info.origin.position.x;
        const dy = position.y - g.info.origin.position.y;
        const gridX = (dx * Math.cos(originYaw) + dy * Math.sin(originYaw)) / g.info.resolution;
        const gridY = gridH - (-dx * Math.sin(originYaw) + dy * Math.cos(originYaw)) / g.info.resolution;
        const px = (gridX / gridW) * pixelW;
        const py = (gridY / gridH) * pixelH;
        const cssToPixel = fitCssW > 0 ? pixelW / fitCssW : dpr;
        const radius = Math.max(6, Math.min(Math.min(pixelW, pixelH) * 0.08, 7.5 * cssToPixel));
        const strokeWidth = Math.max(1.5, Math.min(radius * 0.25, 1.4 * cssToPixel));

        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.translate(px, py);

        // Soft halo so the robot marker stays crisp over both light free cells and dark walls.
        ctx.fillStyle = 'rgba(9, 132, 102, 0.24)';
        ctx.beginPath();
        ctx.arc(0, 0, radius * 1.45, 0, Math.PI * 2);
        ctx.fill();

        if (orientation && Number.isFinite(orientation.z) && Number.isFinite(orientation.w)) {
          const robotYaw = 2 * Math.atan2(orientation.z, orientation.w);
          // Canvas Y points downward while map +Y points upward, so invert relative heading.
          ctx.rotate(-(robotYaw - originYaw));
          ctx.beginPath();
          ctx.moveTo(radius * 1.3, 0);
          ctx.lineTo(-radius * 0.88, -radius * 0.85);
          ctx.lineTo(-radius * 0.42, 0);
          ctx.lineTo(-radius * 0.88, radius * 0.85);
          ctx.closePath();
          ctx.fillStyle = '#098466';
          ctx.fill();
          ctx.lineWidth = strokeWidth;
          ctx.lineJoin = 'round';
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.arc(0, 0, radius * 0.72, 0, Math.PI * 2);
          ctx.fillStyle = '#098466';
          ctx.fill();
          ctx.lineWidth = strokeWidth;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
        }
        ctx.restore();
      }
    }
  }, [profile?.frame_map]);

  useEffect(() => {
    setMapReady(false);
    setNav(undefined);
    setPollUpdating(false);
    showActionMessage('');
    grid.current = null;
    pose.current = null;
    offscreenGrid.current = null;
    if (!profile || !connected) return;

    if (profile.transport === 'gateway') {
      let closed = false;
      let timer: ReturnType<typeof setTimeout> | undefined;
      let activeController: AbortController | null = null;
      let lastEtag: string | null = null;
      let consecutiveFailures = 0;

      const clearTimer = () => {
        if (timer !== undefined) {
          clearTimeout(timer);
          timer = undefined;
        }
      };

      const scheduleNext = (delayMs: number) => {
        clearTimer();
        if (!closed && !document.hidden) {
          timer = setTimeout(() => void poll(), delayMs);
        }
      };

      const poll = async () => {
        if (closed || activeController || document.hidden) return;
        const controller = new AbortController();
        activeController = controller;
        try {
          const result = await gatewayConditional<Navigation>('/api/navigation', {
            etag: lastEtag,
            timeoutMs: POLL_TIMEOUT_MS,
            signal: controller.signal,
          });
          if (closed || controller.signal.aborted) return;
          consecutiveFailures = 0;
          lastEtag = result.etag;
          setPollUpdating(false);
          if (result.status === 200) {
            setNav(result.data);
          }
        } catch (error) {
          if (closed || isCallerAbortError(error, controller.signal)) return;
          consecutiveFailures += 1;
          if (consecutiveFailures >= 3) {
            setPollUpdating(true);
          }
        } finally {
          if (activeController === controller) {
            activeController = null;
            if (!closed && !document.hidden) {
              const backoffIdx = Math.min(consecutiveFailures, POLL_BACKOFF_MS.length - 1);
              scheduleNext(consecutiveFailures === 0 ? POLL_BASE_MS : POLL_BACKOFF_MS[backoffIdx]);
            }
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
    }

    const m = ros.subscribe(profile.topics.map, 'nav_msgs/msg/OccupancyGrid', (value) => {
      const nextGrid = value as Grid;
      grid.current = nextGrid;
      rebuildOffscreenGrid(nextGrid);
      setMapReady(true);
      draw();
    });
    const p = ros.subscribe(profile.topics.pose, profile.topics.pose_type, (value) => {
      pose.current = value as Pose;
      draw();
    });
    const resizeTarget = canvas.current?.parentElement;
    const resizeObserver =
      resizeTarget && typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(() => draw())
        : null;
    if (resizeTarget && resizeObserver) {
      resizeObserver.observe(resizeTarget);
    }
    return () => {
      resizeObserver?.disconnect();
      m.unsubscribe();
      p.unsubscribe();
    };
  }, [profile, connected, ros, showActionMessage, rebuildOffscreenGrid, draw]);

  async function select(u: number, v: number) {
    if (!profile || !connected) {
      showActionMessage(ui.mapNoConnection);
      return;
    }
    if (profile.transport === 'gateway') {
      const g = nav?.grid;
      if (!g) {
        showActionMessage(ui.mapAwaitingObserved);
        return;
      }
      if (nav.stop_latched) {
        showActionMessage(ui.mapStopLatched);
        return;
      }
      if (nav.active) {
        showActionMessage(ui.mapMissionActive);
        return;
      }
      try {
        await gateway('/api/navigation/goal', {
          x: g.origin[0] + u * g.width * g.resolution,
          y: g.origin[1] + v * g.height * g.resolution,
          yaw: 0,
        });
        showActionMessage(ui.mapGoalSent);
      } catch (error) {
        showActionMessage(formatGatewayError(error, ui.mapGoalFailed));
      }
      return;
    }

    const g = grid.current;
    if (!g) return;
    const x = Math.min(g.info.width - 1, Math.floor(u * g.info.width));
    const y = Math.min(g.info.height - 1, Math.floor(v * g.info.height));
    if (x < 0 || y < 0 || g.data[y * g.info.width + x] < 0 || g.data[y * g.info.width + x] >= 25) {
      showActionMessage(ui.mapChooseFreeArea);
      return;
    }
    const q = g.info.origin.orientation;
    const angle = 2 * Math.atan2(q.z, q.w);
    const lx = (x + 0.5) * g.info.resolution;
    const ly = (y + 0.5) * g.info.resolution;
    ros.publish(profile.topics.goal, 'geometry_msgs/msg/PoseStamped', {
      header: { frame_id: profile.frame_map },
      pose: {
        position: {
          x: g.info.origin.position.x + lx * Math.cos(angle) - ly * Math.sin(angle),
          y: g.info.origin.position.y + lx * Math.sin(angle) + ly * Math.cos(angle),
          z: 0,
        },
        orientation: { x: 0, y: 0, z: 0, w: 1 },
      },
    });
    showActionMessage(ui.mapGoalPublished);
  }

  function click(event: React.MouseEvent<HTMLElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    let left = rect.left;
    let top = rect.top;
    let drawW = rect.width;
    let drawH = rect.height;
    const natW =
      event.currentTarget instanceof HTMLImageElement
        ? event.currentTarget.naturalWidth
        : event.currentTarget instanceof HTMLCanvasElement
          ? event.currentTarget.width
          : 0;
    const natH =
      event.currentTarget instanceof HTMLImageElement
        ? event.currentTarget.naturalHeight
        : event.currentTarget instanceof HTMLCanvasElement
          ? event.currentTarget.height
          : 0;
    if (natW > 0 && natH > 0) {
      const natRatio = natW / natH;
      const boxRatio = rect.width / rect.height;
      if (Math.abs(natRatio - boxRatio) > 0.005) {
        if (natRatio > boxRatio) {
          drawH = rect.width / natRatio;
          top = rect.top + (rect.height - drawH) * 0.5;
        } else {
          drawW = rect.height * natRatio;
          left = rect.left + (rect.width - drawW) * 0.5;
        }
      }
    }
    const u = (event.clientX - left) / drawW;
    const v = 1 - (event.clientY - top) / drawH;
    if (u < 0 || u > 1 || v < 0 || v > 1) return;
    void select(u, v);
  }

  function keyboard(event: React.KeyboardEvent<HTMLElement>) {
    const delta: Record<string, [number, number]> = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, 1],
      ArrowDown: [0, -1],
    };
    if (delta[event.key]) {
      event.preventDefault();
      const step = 1 / (grid.current?.info.width || nav?.grid?.width || 20);
      const [x, y] = delta[event.key];
      setCursor((c) => ({
        u: Math.max(0, Math.min(0.999, c.u + x * step)),
        v: Math.max(0, Math.min(0.999, c.v + y * step)),
        visible: true,
      }));
    }
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      void select(cursor.u, cursor.v);
    }
  }

  const pollNotice = pollUpdating ? ui.mapUpdating : '';
  const footerText = actionMessage || nav?.detail || ui.mapDefaultFooter;

  return (
    <div className="Map">
      <div className="map-header">
        <div className="map-header-info">
          <span className="map-title">{ui.mapTitle}</span>
          {pollNotice ? (
            <span className="map-status-chip map-status-updating" role="status">
              <span className="map-status-dot" aria-hidden="true" />
              {pollNotice}
            </span>
          ) : nav?.active ? (
            <span className="map-status-chip map-status-active" role="status">
              <span className="map-status-dot" aria-hidden="true" />
              {ui.mapNavigating}
            </span>
          ) : null}
        </div>
        {profile?.transport === 'gateway' && (
          <button
            type="button"
            className="surface-open map-mesh-btn"
            onClick={() => setSurfaceOpen(true)}
          >
            {ui.mapOpenMesh}
          </button>
        )}
      </div>

      {surfaceOpen && (
        <PanelErrorBoundary
          title={ui.boundarySurfaceMesh}
          resetKey={String(surfaceOpen)}
          compact
          onReset={() => setSurfaceOpen(false)}
        >
          <Suspense
            fallback={
              <span className="map-status-chip map-status-updating" role="status">
                <span className="map-status-dot" aria-hidden="true" />
                {ui.loadingSurfaceMesh}
              </span>
            }
          >
            <SurfaceMeshView onClose={() => setSurfaceOpen(false)} />
          </Suspense>
        </PanelErrorBoundary>
      )}

      <div
        className="map-viewport"
        role="button"
        tabIndex={0}
        aria-label={ui.mapViewportAria}
        title={ui.mapViewportTitle}
        aria-disabled={!connected}
        onKeyDown={keyboard}
      >
        {profile?.transport === 'gateway' ? (
          nav?.grid ? (
            <img
              alt={ui.mapClickableAlt}
              decoding="async"
              src={gatewayURL('/api/navigation/map.png?v=' + nav.grid.version)}
              onClick={click}
            />
          ) : (
            <p className="map-empty">{pollNotice || ui.mapAwaitingSlam}</p>
          )
        ) : (
          <>
            <canvas
              aria-label={ui.mapRosCanvasAria}
              ref={canvas}
              onClick={click}
              style={{ display: mapReady ? 'block' : 'none' }}
            />
            {!mapReady && (
              <p className="map-empty">
                {ui.mapAwaitingPrefix} {profile?.topics.map || ui.mapSelectedRobot}
              </p>
            )}
          </>
        )}
        {cursor.visible && (
          <span
            aria-hidden="true"
            className="map-cursor"
            style={{ left: cursor.u * 100 + '%', top: (1 - cursor.v) * 100 + '%' }}
          />
        )}
      </div>

      <span className="map-footer" title={footerText}>
        {footerText}
      </span>
    </div>
  );
}
