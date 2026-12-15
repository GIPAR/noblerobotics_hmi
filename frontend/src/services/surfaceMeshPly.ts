export type MeshColorMode = 'rgb' | 'elevation' | 'confidence';

export type SurfacePatchRange = {
  index: number;
  stamp_s?: number | null;
  vertex_start: number;
  vertex_count: number;
  anchored?: boolean;
  rebased?: boolean;
};

export type SurfaceMarkerKind =
  | 'room'
  | 'supported'
  | 'reviewed'
  | 'hypothesis'
  | 'door'
  | 'handle'
  | 'table_slot';

export type SurfaceMarker = {
  id: string;
  kind: SurfaceMarkerKind;
  x: number;
  y: number;
  z?: number;
  top_z?: number;
  label?: string;
  name?: string;
  description?: string;
  views?: number;
};

export type SurfaceData = {
  version: number | string;
  frame_id: string;
  map_id?: string;
  annotations?: SurfaceMarker[];
  vertices: number[][];
  colors: number[][];
  triangles: number[][];
  patches: number;
  patch_ranges?: SurfacePatchRange[];
  elevation_bounds?: [number, number] | null;
  preview_simplified?: boolean;
  storage_full?: boolean;
  archive_error?: string;
  unavailable_patches?: number;
  method?: string;
};

const ELEVATION_STOPS: readonly [number, number, number][] = [
  [16 / 255, 44 / 255, 68 / 255],
  [22 / 255, 127 / 255, 108 / 255],
  [56 / 255, 208 / 255, 162 / 255],
  [244 / 255, 196 / 255, 76 / 255],
];

export function computeElevationRange(surface: SurfaceData): [number, number] | null {
  const bounds = surface.elevation_bounds;
  if (bounds && bounds.length === 2 && Number.isFinite(bounds[0]) && Number.isFinite(bounds[1])) {
    return [bounds[0], bounds[1]];
  }
  if (!surface.vertices.length) return null;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const v of surface.vertices) {
    const z = v[2];
    if (!Number.isFinite(z)) continue;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  return Number.isFinite(minZ) && Number.isFinite(maxZ) ? [minZ, maxZ] : null;
}

export function computeVertexColors(surface: SurfaceData, mode: MeshColorMode): Float32Array {
  const count = surface.vertices.length;
  const out = new Float32Array(count * 3);
  if (!count) return out;

  if (mode === 'rgb') {
    for (let i = 0; i < count; i++) {
      const c = surface.colors[i];
      if (c && c.length >= 3) {
        out[i * 3] = Math.min(1, Math.max(0, Number.isFinite(c[0]) ? c[0] : 0.7));
        out[i * 3 + 1] = Math.min(1, Math.max(0, Number.isFinite(c[1]) ? c[1] : 0.7));
        out[i * 3 + 2] = Math.min(1, Math.max(0, Number.isFinite(c[2]) ? c[2] : 0.7));
      } else {
        out[i * 3] = 0.7;
        out[i * 3 + 1] = 0.7;
        out[i * 3 + 2] = 0.7;
      }
    }
    return out;
  }

  if (mode === 'elevation') {
    const range = computeElevationRange(surface) || [0, 1];
    const lo = range[0];
    const span = Math.max(range[1] - lo, 1e-4);
    const maxStop = ELEVATION_STOPS.length - 1;
    for (let i = 0; i < count; i++) {
      const z = Number.isFinite(surface.vertices[i][2]) ? surface.vertices[i][2] : lo;
      const t = Math.min(1, Math.max(0, (z - lo) / span)) * maxStop;
      const idx = Math.min(Math.floor(t), maxStop - 1);
      const frac = t - idx;
      const a = ELEVATION_STOPS[idx];
      const b = ELEVATION_STOPS[idx + 1];
      out[i * 3] = a[0] + (b[0] - a[0]) * frac;
      out[i * 3 + 1] = a[1] + (b[1] - a[1]) * frac;
      out[i * 3 + 2] = a[2] + (b[2] - a[2]) * frac;
    }
    return out;
  }

  // Confidence / Source provenance view:
  // Rebased SLAM anchors -> emerald; anchored -> turquoise-teal; unanchored odometry -> cool blue.
  const ranges = surface.patch_ranges;
  if (ranges && ranges.length > 0) {
    for (let i = 0; i < count; i++) {
      out[i * 3] = 92 / 255;
      out[i * 3 + 1] = 164 / 255;
      out[i * 3 + 2] = 208 / 255;
    }
    const total = Math.max(1, ranges.length);
    for (let p = 0; p < ranges.length; p++) {
      const entry = ranges[p];
      const start = Math.max(0, entry.vertex_start);
      const end = Math.min(count, start + Math.max(0, entry.vertex_count));
      const recency = (p + 1) / total;
      let r: number;
      let g: number;
      let b: number;
      if (entry.rebased) {
        r = 28 / 255;
        g = (178 + 52 * recency) / 255;
        b = (132 + 40 * recency) / 255;
      } else if (entry.anchored) {
        r = 34 / 255;
        g = (132 + 55 * recency) / 255;
        b = (148 + 42 * recency) / 255;
      } else {
        r = (96 + 48 * recency) / 255;
        g = (144 + 36 * recency) / 255;
        b = 205 / 255;
      }
      for (let i = start; i < end; i++) {
        out[i * 3] = r;
        out[i * 3 + 1] = g;
        out[i * 3 + 2] = b;
      }
    }
    return out;
  }

  // Fallback for archived payloads without patch_ranges: shade smoothly by capture order.
  for (let i = 0; i < count; i++) {
    const recency = count > 1 ? i / (count - 1) : 1;
    out[i * 3] = (42 + 24 * recency) / 255;
    out[i * 3 + 1] = (145 + 75 * recency) / 255;
    out[i * 3 + 2] = (176 - 24 * recency) / 255;
  }
  return out;
}

export function buildAsciiPly(surface: SurfaceData, mode: MeshColorMode): string {
  const nVerts = surface.vertices.length;
  const colors = computeVertexColors(surface, mode);
  const validFaces = surface.triangles.filter(
    (tri) =>
      tri.length === 3 &&
      tri.every((idx) => Number.isInteger(idx) && idx >= 0 && idx < nVerts),
  );
  const lines: string[] = [
    'ply',
    'format ascii 1.0',
    `comment frame_id ${surface.frame_id || 'unknown'}`,
    `comment method ${surface.method || 'observed_rgbd_surface_patches'}`,
    `comment color_mode ${mode}`,
    'comment watertight false',
    'comment hidden_surfaces_reconstructed false',
    `element vertex ${nVerts}`,
    'property float x',
    'property float y',
    'property float z',
    'property uchar red',
    'property uchar green',
    'property uchar blue',
    `element face ${validFaces.length}`,
    'property list uchar int vertex_indices',
    'end_header',
  ];
  for (let i = 0; i < nVerts; i++) {
    const v = surface.vertices[i];
    const x = Number.isFinite(v[0]) ? v[0] : 0;
    const y = Number.isFinite(v[1]) ? v[1] : 0;
    const z = Number.isFinite(v[2]) ? v[2] : 0;
    const r = Math.min(255, Math.max(0, Math.round(colors[i * 3] * 255)));
    const g = Math.min(255, Math.max(0, Math.round(colors[i * 3 + 1] * 255)));
    const b = Math.min(255, Math.max(0, Math.round(colors[i * 3 + 2] * 255)));
    lines.push(`${x.toFixed(4)} ${y.toFixed(4)} ${z.toFixed(4)} ${r} ${g} ${b}`);
  }
  for (const tri of validFaces) {
    lines.push(`3 ${tri[0]} ${tri[1]} ${tri[2]}`);
  }
  return `${lines.join('\n')}\n`;
}

export function downloadAsciiPly(surface: SurfaceData, mode: MeshColorMode): string {
  const content = buildAsciiPly(surface, mode);
  const safeVersion = String(surface.version || 'snapshot').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 20) || 'mesh';
  const filename = `nara-surface-${mode}-${safeVersion}.ply`;
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  return filename;
}
