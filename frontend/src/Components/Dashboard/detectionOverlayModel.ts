export type DoorVisualStatus =
  | 'open_confirmed'
  | 'verifying'
  | 'closed_or_glass'
  | 'needs_approach';

export type DoorInspectionTelemetry = {
  active?: boolean;
  target_id?: string | null;
  stage?: string | null;
  detail?: string | null;
  distance_m?: number | null;
  side?: string | null;
};

export type OverlayDetection = {
  id?: string;
  bbox?: number[];
  frame_outline?: number[][];
  width_m?: number;
  frame_span_m?: number;
  label?: string;
  confidence?: number;
  component?: string;
  frame_geometry_status?: string;
  source?: 'rgbd_multiview' | 'rgbd_single_view' | 'yolo_object' | string;
  views?: number;
  depth_m?: number;
  visual_tracking?: string;
  capture_age_s?: number;
  state?: string;
  leaf_state?: string;
  measurement_state?: string;
  blocking_surface_measured?: boolean;
  aperture_state?: string;
  door_status?: string;
  inspection_stage?: string;
  glass_detected?: boolean;
  mechanism_state?: string;
};

export type DetectionOverlayState = {
  ready: boolean;
  overlay_valid?: boolean;
  image_size?: [number, number];
  stamp_s?: number;
  age_s?: number;
  doors?: OverlayDetection[];
  door_candidates?: OverlayDetection[];
  objects?: OverlayDetection[];
  object_detector_enabled?: boolean;
  reason?: string;
  door_inspection?: DoorInspectionTelemetry | null;
};

export type DoorVisualStyle = {
  color: string;
  strokeWidth: number;
  dashArray?: string;
  fillTint?: string;
  animated?: boolean;
};

export const DOOR_VISUAL_STYLES: Record<DoorVisualStatus, DoorVisualStyle> = {
  open_confirmed: {
    color: '#2dd4a8',
    strokeWidth: 2.5,
    fillTint: 'rgba(45, 212, 168, 0.12)',
  },
  verifying: {
    color: '#f5b841',
    strokeWidth: 2.2,
    dashArray: '6 4',
    animated: true,
  },
  closed_or_glass: {
    color: '#f06a7e',
    strokeWidth: 2.2,
    dashArray: '4 3',
    fillTint: 'rgba(240, 106, 126, 0.10)',
  },
  needs_approach: {
    color: '#5ec8f2',
    strokeWidth: 2,
    dashArray: '6 4',
  },
};

const CLOSED_STATES = new Set([
  'closed_hypothesis',
  'closed',
  'closed_or_glass',
  'glass_closed',
  'mechanism_not_open',
  'blocked',
]);

const CLOSED_LEAF_STATES = new Set(['closed', 'glass', 'glass_closed', 'ajar_blocked']);

const CLOSED_APERTURE_STATES = new Set(['closed', 'blocked', 'glass_blocked', 'closed_or_glass']);

const OPEN_STATES = new Set(['open_measured', 'open_confirmed']);

const UNCERTAIN_STATES = new Set(['opening_uncertain', 'unknown', 'unknown_hypothesis']);

const VERIFYING_STAGES = new Set([
  'approaching_to_verify',
  'approaching',
  'door_approaching_to_inspect',
  'measuring_aperture',
  'inspecting',
  'verifying',
]);

const DOOR_STATES = new Set([
  ...CLOSED_STATES,
  ...OPEN_STATES,
  ...UNCERTAIN_STATES,
  'verifying',
  'needs_approach',
]);

function isFinitePositive(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

function clamp(value: number, min: number, max: number): number {
  if (max < min) return min;
  return Math.max(min, Math.min(max, value));
}

export function formatMetersPt(value: number, decimals = 2): string {
  return value.toFixed(decimals).replace('.', ',');
}

export function isDoorDetection(item: OverlayDetection): boolean {
  if (
    item.component === 'door_frame' ||
    item.component === 'clear_aperture' ||
    item.component === 'door_leaf'
  ) {
    return true;
  }
  if (isFinitePositive(item.width_m) || isFinitePositive(item.frame_span_m)) {
    return true;
  }
  if (
    item.frame_geometry_status === 'jamb_depth_measured' ||
    item.frame_geometry_status === 'portal_geometry_verified'
  ) {
    return true;
  }
  if (item.blocking_surface_measured === true || item.glass_detected === true) {
    return true;
  }
  if (
    item.source === 'yolo_rgbd_frame' ||
    item.source === 'current_rgbd_closed_door_projection'
  ) {
    return true;
  }
  if (
    (typeof item.door_status === 'string' && item.door_status.trim().length > 0) ||
    (typeof item.aperture_state === 'string' && item.aperture_state.trim().length > 0) ||
    (typeof item.leaf_state === 'string' && item.leaf_state.trim().length > 0)
  ) {
    return true;
  }
  if (typeof item.state === 'string' && DOOR_STATES.has(item.state)) {
    return true;
  }
  return false;
}

/**
 * Strictly fail-closed real-sensor door classification.
 *
 * Invariants:
 * 1. Any closed-leaf, glass, or blocking-surface measurement ALWAYS wins -> 'closed_or_glass'.
 * 2. 'open_confirmed' requires explicit calibrated real-sensor confirmation
 *    (NEVER promoted from width_m, frame_span_m, or unconfirmed candidates).
 * 3. Active approach/measurement targets render as 'verifying'.
 * 4. All oblique/unconfirmed doorways stay fail-closed as 'needs_approach'.
 */
export function classifyDoorStatus(
  item: OverlayDetection,
  activeInspection?: DoorInspectionTelemetry | null,
): DoorVisualStatus {
  const state = (item.state || '').trim();
  const leafState = (item.leaf_state || '').trim();
  const doorStatus = (item.door_status || '').trim();
  const apertureState = (item.aperture_state || '').trim();
  const inspectionStage = (item.inspection_stage || '').trim();

  if (
    item.blocking_surface_measured === true ||
    item.glass_detected === true ||
    item.component === 'door_leaf' ||
    item.source === 'current_rgbd_closed_door_projection' ||
    CLOSED_STATES.has(state) ||
    CLOSED_LEAF_STATES.has(leafState) ||
    CLOSED_STATES.has(doorStatus) ||
    doorStatus === 'glass' ||
    CLOSED_APERTURE_STATES.has(apertureState)
  ) {
    return 'closed_or_glass';
  }

  const unconfirmed =
    item.measurement_state === 'unconfirmed' || UNCERTAIN_STATES.has(state);

  if (
    !unconfirmed &&
    (OPEN_STATES.has(state) ||
      OPEN_STATES.has(apertureState) ||
      OPEN_STATES.has(doorStatus) ||
      doorStatus === 'open' ||
      leafState === 'open')
  ) {
    return 'open_confirmed';
  }

  const targetedByInspection = Boolean(
    activeInspection?.active &&
      activeInspection.target_id &&
      item.id &&
      activeInspection.target_id === item.id,
  );

  if (
    targetedByInspection ||
    doorStatus === 'verifying' ||
    state === 'verifying' ||
    apertureState === 'verifying' ||
    VERIFYING_STAGES.has(inspectionStage)
  ) {
    return 'verifying';
  }

  return 'needs_approach';
}

export function formatDoorBadge(
  item: OverlayDetection,
  status: DoorVisualStatus,
  activeInspection?: DoorInspectionTelemetry | null,
): string {
  if (status === 'open_confirmed') {
    const crossingTarget = Boolean(
      activeInspection?.active &&
        activeInspection.target_id &&
        item.id === activeInspection.target_id &&
        (activeInspection.stage === 'crossing' ||
          activeInspection.stage === 'door_inspection_confirmed_crossing'),
    );
    // Only display calibrated clear width_m — NEVER outer frame_span_m.
    if (isFinitePositive(item.width_m)) {
      const widthText = `${formatMetersPt(item.width_m, 2)} m`;
      return crossingTarget ? `Atravessando · ${widthText}` : `Aberta · ${widthText}`;
    }
    return crossingTarget ? 'Atravessando' : 'Aberta';
  }
  if (status === 'verifying') {
    return 'Verificando…';
  }
  if (status === 'closed_or_glass') {
    return 'Fechada / Vidro';
  }
  return 'Porta · aproximar';
}

export function formatObjectBadge(item: OverlayDetection): string {
  const base = (item.label || 'Objeto').trim() || 'Objeto';
  const depthTag = isFinitePositive(item.depth_m)
    ? ` · ${formatMetersPt(item.depth_m, 1)} m`
    : '';
  if (item.source === 'rgbd_multiview') {
    return `${base}${depthTag}`;
  }
  if (item.source === 'rgbd_single_view') {
    return `${base}?${depthTag}`;
  }
  if (
    item.source === 'yolo_object' &&
    typeof item.confidence === 'number' &&
    Number.isFinite(item.confidence)
  ) {
    return `${base}? · ${Math.round(item.confidence * 100)}%`;
  }
  return `${base}?`;
}

export type LabelLayoutInput = {
  key: string;
  label: string;
  bbox: number[];
  frameOutline?: number[][];
};

export type ResolvedLabelRect = {
  key: string;
  x: number;
  y: number;
  w: number;
  h: number;
  anchorX: number;
  anchorY: number;
  needsLeader: boolean;
};

function rectsOverlap(
  a: { x: number; y: number; w: number; h: number },
  b: { x: number; y: number; w: number; h: number },
  pad = 4,
): boolean {
  return (
    a.x < b.x + b.w + pad &&
    a.x + a.w + pad > b.x &&
    a.y < b.y + b.h + pad &&
    a.y + a.h + pad > b.y
  );
}

function overlapArea(
  a: { x: number; y: number; w: number; h: number },
  b: { x: number; y: number; w: number; h: number },
  pad = 4,
): number {
  const dx = Math.min(a.x + a.w + pad, b.x + b.w + pad) - Math.max(a.x, b.x);
  const dy = Math.min(a.y + a.h + pad, b.y + b.h + pad) - Math.max(a.y, b.y);
  return dx > 0 && dy > 0 ? dx * dy : 0;
}

function hasValidOutline(outline?: number[][]): outline is number[][] {
  return (
    Array.isArray(outline) &&
    outline.length === 4 &&
    outline.every((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite))
  );
}

/**
 * Deterministic 2D pill placement with AABB collision avoidance.
 * Guarantees simultaneous left/right corridor doors and adjacent boxes never overlap.
 */
export function resolveLabelRects(
  items: LabelLayoutInput[],
  width: number,
  height: number,
  bottomClearance = 56,
): ResolvedLabelRect[] {
  const placed: ResolvedLabelRect[] = [];
  const h = 22;
  const marginX = 6;
  const minY = 8;
  const maxY = Math.max(minY, height - bottomClearance - h);

  for (const item of items) {
    const w = clamp(
      Math.ceil(item.label.length * 6.8 + 26),
      74,
      Math.min(220, Math.max(74, width - marginX * 2)),
    );
    const maxX = Math.max(marginX, width - w - marginX);

    let anchorX = ((item.bbox[0] + item.bbox[2]) * 0.5) * width;
    let anchorY = item.bbox[1] * height;
    if (hasValidOutline(item.frameOutline)) {
      const lintelX = ((item.frameOutline[1][0] + item.frameOutline[2][0]) * 0.5) * width;
      const lintelY = Math.min(item.frameOutline[1][1], item.frameOutline[2][1]) * height;
      anchorX = lintelX;
      anchorY = lintelY;
    }
    anchorX = clamp(anchorX, marginX, width - marginX);
    anchorY = clamp(anchorY, minY, height - marginX);

    const baseX = clamp(anchorX - w * 0.5, marginX, maxX);
    const aboveY = anchorY - h - 6;
    const baseY = clamp(aboveY >= minY ? aboveY : anchorY + 6, minY, maxY);

    const candidates: Array<{ x: number; y: number }> = [{ x: baseX, y: baseY }];
    const stepY = h + 4;
    for (let k = 1; k <= 12; k++) {
      const upY = baseY - stepY * k;
      const downY = baseY + stepY * k;
      if (upY >= minY && upY <= maxY) candidates.push({ x: baseX, y: upY });
      if (downY >= minY && downY <= maxY) candidates.push({ x: baseX, y: downY });
    }
    const shiftX = Math.round(w * 0.55 + 8);
    for (const dx of [-shiftX, shiftX]) {
      const altX = clamp(baseX + dx, marginX, maxX);
      if (Math.abs(altX - baseX) < 4) continue;
      candidates.push({ x: altX, y: baseY });
      for (let k = 1; k <= 6; k++) {
        const upY = baseY - stepY * k;
        const downY = baseY + stepY * k;
        if (upY >= minY && upY <= maxY) candidates.push({ x: altX, y: upY });
        if (downY >= minY && downY <= maxY) candidates.push({ x: altX, y: downY });
      }
    }

    let chosen = candidates[0];
    let bestOverlap = Infinity;
    for (const candidate of candidates) {
      const rect = { x: candidate.x, y: candidate.y, w, h };
      if (!placed.some((other) => rectsOverlap(rect, other, 4))) {
        chosen = candidate;
        bestOverlap = 0;
        break;
      }
      const totalOverlap = placed.reduce((sum, other) => sum + overlapArea(rect, other, 4), 0);
      if (totalOverlap < bestOverlap) {
        bestOverlap = totalOverlap;
        chosen = candidate;
      }
    }

    const centerX = chosen.x + w * 0.5;
    const centerY = chosen.y + h * 0.5;
    const needsLeader = Math.hypot(centerX - anchorX, centerY - anchorY) > h + 16;

    placed.push({
      key: item.key,
      x: Math.round(chosen.x * 10) / 10,
      y: Math.round(chosen.y * 10) / 10,
      w,
      h,
      anchorX: Math.round(anchorX * 10) / 10,
      anchorY: Math.round(anchorY * 10) / 10,
      needsLeader,
    });
  }

  return placed;
}

function pluralPt(count: number, singular: string, plural: string): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

export function formatDetectionSummary(
  data?: DetectionOverlayState,
  enabled = true,
): string {
  if (!enabled) return 'Câmera ao vivo';
  if (!data) return 'Câmera ao vivo · aguardando análise';
  if (!data.ready) return 'Câmera ao vivo · aguardando análise recente';
  if (!data.overlay_valid) return 'Câmera ao vivo · atualizando marcações';

  const doors = [...(data.doors || []), ...(data.door_candidates || [])];
  const objects = data.objects || [];

  const counts: Record<DoorVisualStatus, number> = {
    open_confirmed: 0,
    verifying: 0,
    closed_or_glass: 0,
    needs_approach: 0,
  };
  for (const door of doors) {
    counts[classifyDoorStatus(door, data.door_inspection)]++;
  }

  const parts: string[] = [];
  if (doors.length > 0) {
    parts.push(pluralPt(doors.length, 'porta', 'portas'));
    if (counts.open_confirmed > 0) {
      parts.push(pluralPt(counts.open_confirmed, 'aberta', 'abertas'));
    }
    if (counts.verifying > 0) {
      parts.push(`${counts.verifying} verificando`);
    }
    if (counts.closed_or_glass > 0) {
      parts.push(pluralPt(counts.closed_or_glass, 'fechada', 'fechadas'));
    }
    if (counts.needs_approach > 0) {
      parts.push(`${counts.needs_approach} a aproximar`);
    }
  }

  if (objects.length > 0) {
    parts.push(
      doors.length > 0
        ? pluralPt(objects.length, 'objeto', 'objetos')
        : pluralPt(objects.length, 'objeto detectado', 'objetos detectados'),
    );
  }

  if (parts.length === 0) {
    return 'Câmera ao vivo · sem portas no quadro';
  }
  return parts.join(' · ');
}

export function formatInspectionBannerText(
  inspection?: DoorInspectionTelemetry | null,
): string | null {
  if (!inspection?.active) return null;
  const stage = (inspection.stage || '').trim();
  const detail = (inspection.detail || '').trim();
  if (stage === 'approaching_to_verify' || stage === 'door_approaching_to_inspect' || stage === 'approaching') {
    return 'Aproximando para verificar abertura';
  }
  if (stage === 'measuring_aperture' || stage === 'inspecting' || stage === 'verifying') {
    return 'Verificando abertura com RGB-D e LiDAR';
  }
  if (stage === 'crossing' || stage === 'door_inspection_confirmed_crossing') {
    return 'Abertura confirmada · iniciando travessia';
  }
  if (detail) {
    return detail.length > 64 ? `${detail.slice(0, 61)}…` : detail;
  }
  return 'Verificando porta…';
}
