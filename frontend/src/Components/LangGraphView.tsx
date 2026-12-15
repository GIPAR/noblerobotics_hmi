import { useEffect, useState } from 'react';
import { useAtom } from 'jotai';
import { ThemeAtom } from '../contexts/Molecule';
import { gateway, isCallerAbortError } from '../services/GatewayAPI';
import {
  describeSafetyBridge,
  formatLangGraphNode,
  LANGGRAPH_DESCRIPTIONS,
  LANGGRAPH_LABELS,
  LANGGRAPH_LABELS_EN,
} from '../services/langGraphMeta';
import type { OperationalState } from '../services/useRobotControl';
import {
  LANGGRAPH_DESCRIPTIONS_EN,
  useUiLanguage,
  type UiLang,
  type UiMessageTable,
} from '../i18n/messages';
import './LangGraphView.css';

type Trace = {
  sequence: number;
  node: string;
  graph: string;
  status: string;
  time_s: number;
  duration_s: number | null;
  detail: Record<string, unknown>;
};
type Graph = {
  name: string;
  topology: {
    nodes: { id: string }[];
    edges: { source: string; target: string; conditional?: boolean }[];
  };
  nodes: Record<string, Trace>;
};
type Point = { x: number; y: number };

function getGraphTitles(ui: UiMessageTable): Record<string, string> {
  return {
    commands: ui.graphTitleCommands,
    perception: ui.graphTitlePerception,
    exploration: ui.graphTitleExploration,
  };
}

function getGraphBlurbs(ui: UiMessageTable): Record<string, string> {
  return {
    commands: ui.graphBlurbCommands,
    perception: ui.graphBlurbPerception,
    exploration: ui.graphBlurbExploration,
  };
}

function getStatusText(status: string | undefined, ui: UiMessageTable): string {
  if (status === 'running') return ui.graphStatusRunning;
  if (status === 'completed') return ui.graphStatusCompleted;
  if (status === 'failed') return ui.graphStatusFailed;
  return ui.graphStatusWaiting;
}

const COMMAND_ROW_1 = [
  'query_sensors',
  'query_map',
  'observe_map',
  'vision_describer',
  'autonomous_explorer',
  'map_3d_exporter',
];
const COMMAND_ROW_2 = [
  'navigate_to_landmark',
  'navigate_to_place',
  'resume_navigation',
  'follow_corridor',
  'cross_door',
  'assist_door',
  'safety_guard',
];

function arrange(graph: Graph): { points: Record<string, Point>; width: number; height: number } {
  const points: Record<string, Point> = {};
  if (graph.name === 'commands') {
    const fixed = new Set(['__start__', '__end__', 'parse_intent', 'generate_response', 'motion_executor']);
    const branchIds = graph.topology.nodes.map((n) => n.id).filter((id) => !fixed.has(id));
    const row1 = COMMAND_ROW_1.filter((id) => branchIds.includes(id));
    const row2 = COMMAND_ROW_2.filter((id) => branchIds.includes(id));
    const extras = branchIds.filter((id) => !row1.includes(id) && !row2.includes(id));
    for (const extra of extras) {
      if (row1.length <= row2.length) row1.push(extra);
      else row2.push(extra);
    }
    const maxCols = Math.max(row1.length, row2.length, 4);
    const width = Math.max(1140, maxCols * 168 + 120);
    const mid = width / 2;
    const spreadRow = (ids: string[], y: number) => {
      const margin = 105;
      if (ids.length === 1) {
        points[ids[0]] = { x: mid, y };
        return;
      }
      ids.forEach((id, idx) => {
        points[id] = { x: margin + (idx * (width - margin * 2)) / Math.max(1, ids.length - 1), y };
      });
    };

    points.__start__ = { x: mid, y: 42 };
    points.parse_intent = { x: mid, y: 140 };
    spreadRow(row1, 272);
    spreadRow(row2, 424);
    points.motion_executor = { x: points.safety_guard?.x ?? width - 105, y: 556 };
    points.generate_response = { x: mid, y: 668 };
    points.__end__ = { x: mid, y: 766 };
    return { points, width, height: 828 };
  }
  // A compact serpentine layout preserves every node/edge from the compiled graph.
  graph.topology.nodes.forEach((n, i) => {
    const row = Math.floor(i / 4);
    const col = i % 4;
    points[n.id] = { x: 110 + (row % 2 ? 3 - col : col) * 280, y: 92 + row * 176 };
  });
  return {
    points,
    width: 1060,
    height: Math.ceil(graph.topology.nodes.length / 4) * 176 + 56,
  };
}

function path(a: Point, b: Point) {
  if (Math.abs(b.y - a.y) < 5) {
    const sign = b.x > a.x ? 1 : -1;
    return `M ${a.x + sign * 29} ${a.y} L ${b.x - sign * 36} ${b.y}`;
  }
  const y1 = a.y + 29;
  const y2 = b.y - 36;
  if (b.y < a.y) {
    return `M ${a.x + 29} ${a.y} C ${a.x + 90} ${a.y},${b.x + 90} ${b.y},${b.x + 36} ${b.y}`;
  }
  return `M ${a.x} ${y1} C ${a.x} ${(y1 + y2) / 2},${b.x} ${(y1 + y2) / 2},${b.x} ${y2}`;
}

function formatEventTime(timeSeconds: number, lang: UiLang): string {
  if (!Number.isFinite(timeSeconds)) return '—';
  const date = new Date(timeSeconds * 1000);
  return date.toLocaleTimeString(lang === 'en' ? 'en-US' : 'pt-BR', { hour12: false });
}

function extractHighlights(detail: Record<string, unknown> | undefined, ui: UiMessageTable): string[] {
  if (!detail) return [];
  const tags: string[] = [];
  if (typeof detail.intent_source === 'string') {
    tags.push(`${ui.graphHighlightSource}: ${detail.intent_source}`);
  }
  if (typeof detail.intent_latency_ms === 'number') {
    tags.push(`${Math.round(detail.intent_latency_ms)} ms`);
  }
  if (typeof detail.safety_approved === 'boolean') {
    tags.push(
      detail.safety_approved ? ui.graphHighlightSafetyApproved : ui.graphHighlightSafetyVetoed,
    );
  }
  if (typeof detail.safety_reason === 'string' && detail.safety_reason) {
    tags.push(detail.safety_reason);
  }
  if (typeof detail.action === 'string' && detail.action) {
    tags.push(`${ui.graphHighlightAction}: ${detail.action}`);
  }
  return tags.slice(0, 4);
}

export function GraphPage({ onBack }: { onBack?: () => void } = {}) {
  const [data, setData] = useState<{ graphs: Graph[]; events: Trace[] }>({ graphs: [], events: [] });
  const [tab, setTab] = useState('commands');
  const [selected, setSelected] = useState('');
  const [hasPollError, setHasPollError] = useState(false);
  const [bridgeStatus, setBridgeStatus] = useState<string | null>(null);
  const [theme, setTheme] = useAtom(ThemeAtom);
  const { lang, messages: ui } = useUiLanguage();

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
        timer = setTimeout(() => void poll(), 350);
      }
    };

    async function poll() {
      if (closed || activeController || document.hidden) return;
      clearTimer();
      const controller = new AbortController();
      activeController = controller;
      try {
        const result = await gateway<typeof data>('/api/orchestration', undefined, {
          signal: controller.signal,
        });
        if (!closed && !controller.signal.aborted) {
          setData(result);
          setHasPollError(false);
        }
      } catch (err) {
        if (closed || isCallerAbortError(err, controller.signal)) return;
        setHasPollError(true);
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
    };
  }, []);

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
        timer = setTimeout(() => void pollBridge(), 1200);
      }
    };

    async function pollBridge() {
      if (closed || activeController || document.hidden) return;
      clearTimer();
      const controller = new AbortController();
      activeController = controller;
      try {
        const state = await gateway<OperationalState>('/api/state', undefined, {
          signal: controller.signal,
        });
        if (!closed && !controller.signal.aborted) {
          setBridgeStatus(state.safety_bridge?.status || (state.stop_latched ? 'estop' : null));
        }
      } catch (err) {
        if (closed || isCallerAbortError(err, controller.signal)) return;
        /* Independent bridge badge degrades silently when /api/state is not mocked */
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
        void pollBridge();
      }
    };

    document.addEventListener('visibilitychange', onVisibilityChange);
    if (!document.hidden) void pollBridge();
    return () => {
      closed = true;
      clearTimer();
      activeController?.abort();
      activeController = null;
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, []);

  const titles = getGraphTitles(ui);
  const blurbs = getGraphBlurbs(ui);
  const graph = data.graphs.find((g) => g.name === tab);
  const layout = graph ? arrange(graph) : null;
  const active = graph ? Object.values(graph.nodes).filter((n) => n.status === 'running') : [];
  const detail = graph?.nodes[selected];
  const label = (id: string) => formatLangGraphNode(id, lang);
  const statusText = (s?: string) => getStatusText(s, ui);
  const nodeDescriptions = lang === 'en' ? LANGGRAPH_DESCRIPTIONS_EN : LANGGRAPH_DESCRIPTIONS;

  // Determine recently traversed edges for the active graph from sequential trace events.
  const graphEvents = data.events.filter((e) => e.graph === tab);
  const traversedEdges = new Set<string>();
  for (let i = 1; i < graphEvents.length; i++) {
    const prev = graphEvents[i - 1];
    const curr = graphEvents[i];
    if (prev.node !== curr.node && curr.time_s - prev.time_s < 60) {
      traversedEdges.add(`${prev.node}->${curr.node}`);
    }
  }

  const recentEvents = [...data.events].reverse().slice(0, 18);
  const bridgeInfo = bridgeStatus ? describeSafetyBridge(bridgeStatus, lang) : null;

  return (
    <section className="graph-visual">
      <header>
        <div>
          <h1>{ui.graphHeading}</h1>
          <p>{ui.graphSubheading}</p>
        </div>
        <div className="graph-header-actions">
          {bridgeInfo && (
            <span className={`graph-bridge-badge graph-bridge-${bridgeInfo.severity}`} role="status">
              {ui.graphSafetyBridgePrefix} {bridgeInfo.label}
            </span>
          )}
          <button
            type="button"
            onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
            aria-label={theme === 'light' ? ui.enableDarkTheme : ui.enableLightTheme}
          >
            {theme === 'light' ? ui.darkTheme : ui.lightTheme}
          </button>
          <button type="button" onClick={onBack}>
            {ui.graphBackToOperation}
          </button>
        </div>
      </header>

      <nav aria-label={ui.graphSystemStepsAria}>
        {data.graphs.map((g) => (
          <button
            key={g.name}
            type="button"
            aria-pressed={tab === g.name}
            onClick={() => {
              setTab(g.name);
              setSelected('');
            }}
          >
            {titles[g.name] || g.name}
          </button>
        ))}
      </nav>

      <div className="graph-caption">
        <div>
          <h2>{titles[tab]}</h2>
          <p>{blurbs[tab]}</p>
        </div>
        <span className="graph-live" role="status">
          {hasPollError
            ? ui.graphReconnecting
            : active.length
              ? active.map((n) => label(n.node)).join(' · ')
              : graph
                ? ui.graphReadyNextTask
                : ui.graphConnecting}
        </span>
      </div>

      {hasPollError && (
        <p role="alert">
          {ui.graphPollError} {ui.graphLastReceivedNote}
        </p>
      )}

      <div className="graph-legend">
        <span>
          <i />
          {ui.graphStatusWaiting}
        </span>
        <span>
          <i className="running" />
          {ui.graphStatusRunning}
        </span>
        <span>
          <i className="completed" />
          {ui.graphStatusCompleted}
        </span>
        <span>
          <i className="failed" />
          {ui.graphStatusFailed}
        </span>
        <small>{ui.graphLegendHint}</small>
      </div>

      <div className="graph-canvas" tabIndex={0} aria-label={ui.graphCanvasAria}>
        {graph && layout ? (
          <svg
            viewBox={`0 0 ${layout.width} ${layout.height}`}
            style={{ minWidth: layout.width }}
            role="group"
            aria-label={ui.graphSvgAria}
          >
            <defs>
              <marker
                id="graph-arrow"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 0 L 10 5 L 0 10 z" fill="currentColor" />
              </marker>
            </defs>
            {graph.topology.edges.map((edge, i) => {
              const a = layout.points[edge.source];
              const b = layout.points[edge.target];
              const traversed = !hasPollError && traversedEdges.has(`${edge.source}->${edge.target}`);
              return a && b ? (
                <path
                  key={i}
                  d={path(a, b)}
                  markerEnd="url(#graph-arrow)"
                  className={
                    'graph-wire ' +
                    (selected && ![edge.source, edge.target].includes(selected) ? 'dim' : '') +
                    (edge.conditional ? ' conditional' : '') +
                    (traversed ? ' traversed' : '')
                  }
                />
              ) : null;
            })}
            {graph.topology.nodes.map((n) => {
              const p = layout.points[n.id];
              const event = graph.nodes[n.id];
              const running = !hasPollError && event?.status === 'running';
              const recent =
                !hasPollError &&
                event?.status === 'completed' &&
                Date.now() / 1000 - event.time_s < 2;
              const nodeLines =
                (lang === 'en' ? LANGGRAPH_LABELS_EN[n.id] : undefined) ||
                LANGGRAPH_LABELS[n.id] ||
                [n.id];
              return (
                <g
                  key={n.id}
                  transform={`translate(${p.x} ${p.y})`}
                  className={
                    'graph-state ' +
                    (hasPollError ? 'idle' : event?.status || 'idle') +
                    (running ? ' active-now' : '') +
                    (recent ? ' just-completed' : '') +
                    (selected === n.id ? ' selected' : '')
                  }
                  tabIndex={0}
                  role="button"
                  aria-label={`${label(n.id)}: ${hasPollError ? ui.graphLastStateReceived : statusText(event?.status)}`}
                  aria-pressed={selected === n.id}
                  onClick={() => setSelected(n.id)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      setSelected(n.id);
                    }
                  }}
                >
                  <title>
                    {label(n.id)} · {statusText(event?.status)}
                  </title>
                  <circle r="27" />
                  <circle className="state-center" r="6" />
                  {nodeLines.map((line, i) => (
                    <text key={i} y={48 + i * 17} textAnchor="middle">
                      {line}
                    </text>
                  ))}
                  {!hasPollError && event?.duration_s != null && (
                    <text className="graph-latency" y={48 + nodeLines.length * 17 + 2} textAnchor="middle">
                      {event.duration_s.toFixed(2)} s
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        ) : (
          <p className="graph-loading">{ui.graphLoadingSteps}</p>
        )}
      </div>

      {selected && (
        <aside className="graph-explanation">
          <div>
            <h3>{label(selected)}</h3>
            <p>{nodeDescriptions[selected] || ui.graphDefaultNodeDesc}</p>
          </div>
          <div>
            <p>
              {statusText(detail?.status)}
              {detail?.duration_s != null ? ` · ${detail.duration_s} s` : ''}
            </p>
            <details>
              <summary>{ui.graphTechDetailsSummary}</summary>
              <pre>{JSON.stringify({ node: selected, ...detail?.detail }, null, 2)}</pre>
            </details>
          </div>
          <button type="button" aria-label={ui.graphCloseDetailsAria} onClick={() => setSelected('')}>
            {ui.graphClose}
          </button>
        </aside>
      )}

      <details className="graph-timeline" open={recentEvents.length > 0}>
        <summary>
          {ui.graphTimelinePrefix} ({recentEvents.length}{' '}
          {recentEvents.length === 1 ? ui.graphTimelineEventSingular : ui.graphTimelineEventsPlural})
        </summary>
        {recentEvents.length > 0 ? (
          <ol className="graph-timeline-list">
            {recentEvents.map((ev) => {
              const highlights = extractHighlights(ev.detail, ui);
              return (
                <li key={`${ev.sequence}-${ev.node}`}>
                  <button
                    type="button"
                    className="graph-timeline-item"
                    onClick={() => {
                      if (data.graphs.some((g) => g.name === ev.graph)) setTab(ev.graph);
                      setSelected(ev.node);
                    }}
                  >
                    <time className="timeline-time">{formatEventTime(ev.time_s, lang)}</time>
                    <span className="timeline-graph">{titles[ev.graph] || ev.graph}</span>
                    <strong className="timeline-node">{label(ev.node)}</strong>
                    <span className={`timeline-status timeline-status-${ev.status || 'idle'}`}>
                      {statusText(ev.status)}
                    </span>
                    {ev.duration_s != null && (
                      <span className="timeline-duration">{ev.duration_s.toFixed(2)} s</span>
                    )}
                    {highlights.length > 0 && (
                      <span className="timeline-highlights">{highlights.join(' · ')}</span>
                    )}
                  </button>
                </li>
              );
            })}
          </ol>
        ) : (
          <p className="graph-timeline-empty">{ui.graphTimelineEmpty}</p>
        )}
      </details>

      <p className="graph-safety-note">{ui.graphSafetyFooter}</p>
    </section>
  );
}
