import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  formatGatewayError,
  gateway,
  gatewayConditional,
  isCallerAbortError,
  isTimeoutOrAbortError,
} from '../services/GatewayAPI';
import {
  computeElevationRange,
  computeVertexColors,
  downloadAsciiPly,
  type MeshColorMode,
  type SurfaceData,
  type SurfaceMarker,
} from '../services/surfaceMeshPly';
import { formatCount, getUiMessages, useUiLanguage, type UiLang } from '../i18n/messages';
import './SurfaceMeshView.css';

/**
 * Convert sRGB channel [0, 1] to linear-sRGB (IEC 61966-2-1) so Three.js 0.180
 * ColorManagement (workingColorSpace = LinearSRGBColorSpace) does not apply
 * double-gamma washout to vertex color attributes.
 */
function srgbToLinearChannel(channel: number): number {
  const c = Math.min(1, Math.max(0, channel));
  return c < 0.04045 ? c * 0.0773993808 : Math.pow(c * 0.9478672986 + 0.0521327014, 2.4);
}

function computeLinearVertexColors(surface: SurfaceData, mode: MeshColorMode): Float32Array {
  const colors = computeVertexColors(surface, mode);
  for (let i = 0; i < colors.length; i++) {
    colors[i] = srgbToLinearChannel(colors[i]);
  }
  return colors;
}

function packPositions(vertices: number[][]): Float32Array {
  const out = new Float32Array(vertices.length * 3);
  for (let i = 0; i < vertices.length; i++) {
    const v = vertices[i];
    out[i * 3] = v[0];
    out[i * 3 + 1] = v[1];
    out[i * 3 + 2] = v[2];
  }
  return out;
}

function packTriangleIndices(triangles: number[][], vertexCount: number): Uint16Array | Uint32Array {
  const out =
    vertexCount > 65535
      ? new Uint32Array(triangles.length * 3)
      : new Uint16Array(triangles.length * 3);
  for (let i = 0; i < triangles.length; i++) {
    const tri = triangles[i];
    out[i * 3] = tri[0];
    out[i * 3 + 1] = tri[1];
    out[i * 3 + 2] = tri[2];
  }
  return out;
}

function markerStyle(kind: SurfaceMarker['kind']) {
  switch (kind) {
    case 'room':
      return { dot: 0x3ad9a6, line: 0x269b75, text: '#c5fce8', radius: 0.075 };
    case 'door':
      return { dot: 0x3cc8f0, line: 0x2b94b4, text: '#c7f2ff', radius: 0.07 };
    case 'handle':
      return { dot: 0xff8a5b, line: 0xd96638, text: '#ffd8c7', radius: 0.065 };
    case 'table_slot':
      return { dot: 0x62f0b0, line: 0x2ea673, text: '#d1ffea', radius: 0.06 };
    case 'hypothesis':
      return { dot: 0x9cd6ff, line: 0x8bb4cc, text: '#c0e6ff', radius: 0.05 };
    default:
      return { dot: 0xffce43, line: 0xc79e29, text: '#ffe4a1', radius: 0.07 };
  }
}

function markerSupportText(marker: SurfaceMarker, lang: UiLang): string {
  if (lang === 'en') {
    switch (marker.kind) {
      case 'reviewed':
        return 'Reviewed label.';
      case 'hypothesis':
        return 'Visual hypothesis.';
      case 'door':
        return 'Doorway / frame measured in 3D.';
      case 'handle':
        return 'Handle localized by depth.';
      case 'table_slot':
        return 'Under-table slot evaluated by depth.';
      default:
        return 'Multi-view supported identification.';
    }
  }
  switch (marker.kind) {
    case 'reviewed':
      return 'Rótulo revisado.';
    case 'hypothesis':
      return 'Hipótese visual.';
    case 'door':
      return 'Portal / batente medido em 3D.';
    case 'handle':
      return 'Puxador localizado por profundidade.';
    case 'table_slot':
      return 'Vaga sob mesa avaliada por profundidade.';
    default:
      return 'Identificação com suporte em várias vistas.';
  }
}

function formatSurfaceStatus(data: SurfaceData, lang: UiLang): string {
  const ui = getUiMessages(lang);
  const warning =
    data.archive_error || data.unavailable_patches
      ? lang === 'en'
        ? ' · part of saved mesh is unavailable'
        : ' · parte da malha salva está indisponível'
      : data.storage_full
        ? lang === 'en'
          ? ' · storage full; new surfaces will not be saved'
          : ' · armazenamento cheio; novas superfícies não serão salvas'
        : '';
  const observed = (data.annotations ?? []).filter((m) => m.kind !== 'hypothesis').length;
  if (!data.triangles.length) {
    return ui.surfaceAwaiting + warning;
  }
  if (lang === 'en') {
    return (
      `${formatCount(data.triangles.length, 'en')} faces · ${data.patches} views · ${observed} observed landmarks${data.preview_simplified ? ' · simplified preview' : ''}` +
      warning
    );
  }
  return (
    `${formatCount(data.triangles.length, 'pt')} faces · ${data.patches} vistas · ${observed} marcos observados${data.preview_simplified ? ' · prévia simplificada' : ''}` +
    warning
  );
}

const DAMPING_SETTLE_EPSILON = 1e-4;
const DAMPING_SETTLE_FRAMES = 2;

export function SurfaceMeshView({ onClose }: { onClose: () => void }) {
  const { lang, messages: ui } = useUiLanguage();
  const langRef = useRef<UiLang>(lang);
  langRef.current = lang;

  const host = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const [status, setStatus] = useState<string>(() => ui.surfaceAwaiting);
  const [inspected, setInspected] = useState('');
  const [showHypotheses, setShowHypotheses] = useState(false);
  const [showMarkers, setShowMarkers] = useState(true);
  const [shaded, setShaded] = useState(true);
  const [hypothesisCount, setHypothesisCount] = useState(0);
  const [colorMode, setColorMode] = useState<MeshColorMode>('rgb');
  const [elevationRange, setElevationRange] = useState<[number, number] | null>(null);
  const [canExport, setCanExport] = useState(false);
  const [exportNote, setExportNote] = useState('');
  const [contextLost, setContextLost] = useState(false);
  const contextLostRef = useRef(false);

  const fit = useRef<() => void>(() => {});
  const showHypothesesRef = useRef(false);
  const showMarkersRef = useRef(true);
  const shadedRef = useRef(true);
  const colorModeRef = useRef<MeshColorMode>('rgb');
  const updateFilter = useRef<() => void>(() => {});
  const applyColorMode = useRef<() => void>(() => {});
  const applyShadingMode = useRef<() => void>(() => {});
  const latestSurfaceRef = useRef<SurfaceData | undefined>(undefined);

  useEffect(() => {
    if (contextLostRef.current) {
      setStatus(getUiMessages(lang).surfaceWebglLost);
      return;
    }
    if (latestSurfaceRef.current) {
      setStatus(formatSurfaceStatus(latestSurfaceRef.current, lang));
      updateFilter.current();
    } else {
      setStatus(getUiMessages(lang).surfaceAwaiting);
    }
  }, [lang]);

  async function stopChair() {
    try {
      await gateway('/api/explore/stop', {});
      setStatus(getUiMessages(langRef.current).surfaceStopped);
    } catch (error) {
      setStatus(String(error));
    }
  }

  function handleExportPly() {
    const surface = latestSurfaceRef.current;
    if (
      !surface ||
      !Array.isArray(surface.vertices) ||
      !Array.isArray(surface.triangles) ||
      !surface.triangles.length
    ) {
      return;
    }
    try {
      const currentLang = langRef.current;
      const filename = downloadAsciiPly(surface, colorModeRef.current);
      setExportNote(
        currentLang === 'en'
          ? `Exported ${filename} (${formatCount(surface.vertices.length, 'en')} vertices · ${formatCount(surface.triangles.length, 'en')} faces).`
          : `Exportado ${filename} (${formatCount(surface.vertices.length, 'pt')} vértices · ${formatCount(surface.triangles.length, 'pt')} faces).`,
      );
    } catch (error) {
      setExportNote(
        error instanceof Error ? error.message : getUiMessages(langRef.current).surfaceExportFailed,
      );
    }
  }

  useEffect(() => {
    const el = dialog.current;
    el?.showModal();
    return () => el?.close();
  }, []);

  useEffect(() => {
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let activeController: AbortController | null = null;
    let cleanup = () => {};

    void (async () => {
      const THREE = await import('three');
      const { OrbitControls } = await import('three/examples/jsm/controls/OrbitControls.js');
      if (disposed || !host.current) return;

      const renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.05;
      renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
      renderer.setClearColor('#182a28');
      host.current.appendChild(renderer.domElement);

      const scene = new THREE.Scene();
      scene.up.set(0, 0, 1);
      const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 150);
      camera.up.set(0, 0, 1);
      camera.position.set(5, -6, 5);

      // Soft studio lighting aligned with Z-up scene for crisp 3D depth cues.
      const hemiLight = new THREE.HemisphereLight(0xf4fbf8, 0x4b5c58, 1.85);
      hemiLight.position.set(0, 0, 1);
      const keyLight = new THREE.DirectionalLight(0xfffaf0, 1.35);
      keyLight.position.set(8, -10, 14);
      const fillLight = new THREE.DirectionalLight(0xcfe8f5, 0.65);
      fillLight.position.set(-10, 8, 6);
      scene.add(hemiLight, keyLight, fillLight);

      const controls = new OrbitControls(camera, renderer.domElement);
      controls.mouseButtons = {
        LEFT: THREE.MOUSE.PAN,
        MIDDLE: THREE.MOUSE.ROTATE,
        RIGHT: THREE.MOUSE.DOLLY,
      };
      controls.enableDamping = true;
      controls.dampingFactor = 0.1;

      const shadedMaterial = new THREE.MeshLambertMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
      const flatMaterial = new THREE.MeshBasicMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
      const mesh = new THREE.Mesh(
        new THREE.BufferGeometry(),
        shadedRef.current ? shadedMaterial : flatMaterial,
      );
      scene.add(mesh);

      let version: number | string = -1;
      let lastEtag: string | null = null;
      let framed = false;
      const pins = new THREE.Group();
      scene.add(pins);
      let signature = '';
      let hovered = '';
      let currentSurface: SurfaceData | undefined;
      let mapIdentity: string | undefined;
      let markers: {
        id: string;
        title: string;
        description: string;
        dot: import('three').Mesh;
        label: import('three').Sprite;
        room: boolean;
      }[] = [];

      const clearPins = () => {
        pins.traverse((item) => {
          if (item instanceof THREE.Mesh || item instanceof THREE.Line) item.geometry.dispose();
          if ('material' in item) {
            const materials = Array.isArray(item.material) ? item.material : [item.material];
            for (const m of materials) {
              if (m instanceof THREE.Material) {
                if ('map' in m) (m.map as import('three').Texture | null)?.dispose();
                m.dispose();
              }
            }
          }
        });
        pins.clear();
        markers = [];
      };

      const projectedMarker = new THREE.Vector3();
      let cachedViewportW = 0;
      let cachedViewportH = 0;

      const drawFrame = () => {
        if (contextLostRef.current) return;
        pins.visible = showMarkersRef.current;
        if (pins.visible && markers.length > 0) {
          const viewportWidth =
            cachedViewportW > 0 ? cachedViewportW : renderer.domElement.clientWidth;
          const viewportHeight = Math.max(
            1,
            cachedViewportH > 0 ? cachedViewportH : renderer.domElement.clientHeight,
          );
          const halfFovTan = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
          const occupied: { x: number; y: number; w: number; h: number }[] = [];
          for (const marker of [...markers].sort(
            (a, b) =>
              Number(b.id === hovered) - Number(a.id === hovered) ||
              Number(b.room) - Number(a.room) ||
              camera.position.distanceTo(a.dot.position) -
                camera.position.distanceTo(b.dot.position),
          )) {
            const p = projectedMarker.copy(marker.label.position).project(camera);
            const distance = camera.position.distanceTo(marker.label.position);
            const height = (22 * 2 * distance * halfFovTan) / viewportHeight;
            const aspect = marker.label.userData.aspect as number;
            marker.label.scale.set(height * aspect, height, 1);
            const box = {
              x: ((p.x + 1) * viewportWidth) / 2 - 11 * aspect,
              y: ((1 - p.y) * viewportHeight) / 2 - 11,
              w: 22 * aspect,
              h: 25,
            };
            const overlap = occupied.some(
              (b) =>
                box.x < b.x + b.w + 8 &&
                box.x + box.w + 8 > b.x &&
                box.y < b.y + b.h &&
                box.y + box.h > b.y,
            );
            marker.label.visible =
              p.z >= -1 &&
              p.z <= 1 &&
              Math.abs(p.x) < 1 &&
              Math.abs(p.y) < 1 &&
              (marker.id === hovered || (!overlap && occupied.length < 10));
            if (marker.label.visible) occupied.push(box);
          }
        }
        if (!disposed && !contextLostRef.current) renderer.render(scene, camera);
      };

      // Demand-driven rAF scheduler: smoothly runs OrbitControls damping and
      // auto-stops at 0% idle GPU once camera + target delta < 1e-4 for 2 frames.
      let rafId = 0;
      let settledFrames = 0;
      let needsRender = false;
      let inControlsUpdate = false;
      let hasPrevCamera = false;
      const prevCamPos = new THREE.Vector3();
      const prevTarget = new THREE.Vector3();

      const scheduleFrame = () => {
        if (disposed || document.hidden || contextLostRef.current || rafId !== 0) return;
        rafId = requestAnimationFrame(tick);
      };

      const invalidate = () => {
        if (disposed) return;
        needsRender = true;
        settledFrames = 0;
        scheduleFrame();
      };

      const tick = () => {
        rafId = 0;
        if (disposed || document.hidden) {
          needsRender = false;
          return;
        }
        const hadPendingChange = needsRender;
        needsRender = false;

        inControlsUpdate = true;
        controls.update();
        inControlsUpdate = false;

        drawFrame();

        const delta = hasPrevCamera
          ? prevCamPos.distanceTo(camera.position) + prevTarget.distanceTo(controls.target)
          : Infinity;
        prevCamPos.copy(camera.position);
        prevTarget.copy(controls.target);
        hasPrevCamera = true;

        if (needsRender) {
          settledFrames = 0;
          scheduleFrame();
          return;
        }

        if (!hadPendingChange && delta < DAMPING_SETTLE_EPSILON) {
          settledFrames += 1;
        } else if (delta < DAMPING_SETTLE_EPSILON) {
          settledFrames = 1;
        } else {
          settledFrames = 0;
        }

        if (settledFrames < DAMPING_SETTLE_FRAMES) {
          scheduleFrame();
        }
      };

      const onControlsChange = () => {
        if (!inControlsUpdate) invalidate();
      };
      controls.addEventListener('change', onControlsChange);

      const updateMeshColors = (data: SurfaceData) => {
        if (!Array.isArray(data.vertices) || !data.vertices.length) return;
        const colors = computeLinearVertexColors(data, colorModeRef.current);
        mesh.geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        invalidate();
      };
      applyColorMode.current = () => {
        if (currentSurface) updateMeshColors(currentSurface);
      };
      applyShadingMode.current = () => {
        mesh.material = shadedRef.current ? shadedMaterial : flatMaterial;
        invalidate();
      };

      const updatePins = (data: SurfaceData, shouldInvalidate = true): boolean => {
        const currentLang = langRef.current;
        const available = (data.annotations ?? []).filter((m) =>
          [m.x, m.y, m.z ?? 0, m.top_z ?? 0].every(Number.isFinite),
        );
        setHypothesisCount(available.filter((m) => m.kind === 'hypothesis').length);
        const values = available.filter(
          (m) => m.kind !== 'hypothesis' || showHypothesesRef.current,
        );
        const next = JSON.stringify([currentLang, data.map_id, data.frame_id, values]);
        if (next === signature) {
          if (shouldInvalidate) invalidate();
          return false;
        }
        signature = next;
        clearPins();
        for (const marker of values) {
          const room = marker.kind === 'room';
          const tentative = marker.kind === 'hypothesis';
          const style = markerStyle(marker.kind);
          const z = room
            ? 3.3
            : Math.max(0.35, Math.max(marker.z ?? 0, marker.top_z ?? 0) + 0.3);
          const defaultName = currentLang === 'en' ? 'Object' : 'Objeto';
          const title = marker.name || `${marker.label || defaultName}${tentative ? '?' : ''}`;
          const views = marker.views ?? 0;
          const support = markerSupportText(marker, currentLang);
          const description =
            marker.description ||
            (room
              ? title
              : currentLang === 'en'
                ? `${title} ${support}${views > 0 ? ` ${views} independent view${views === 1 ? '' : 's'}.` : ''} Partially observed surface.`
                : `${title} ${support}${views > 0 ? ` ${views} vista${views === 1 ? '' : 's'} independente${views === 1 ? '' : 's'}.` : ''} Superfície parcialmente observada.`);

          const geometry =
            marker.kind === 'door'
              ? new THREE.OctahedronGeometry(style.radius)
              : marker.kind === 'table_slot'
                ? new THREE.TorusGeometry(style.radius, 0.018, 8, 18)
                : new THREE.SphereGeometry(style.radius, 10, 8);
          const dot = new THREE.Mesh(
            geometry,
            new THREE.MeshBasicMaterial({ color: style.dot, depthTest: false }),
          );
          dot.position.set(marker.x, marker.y, z);
          pins.add(dot);

          const line = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(marker.x, marker.y, room ? 0.02 : (marker.z ?? 0.1)),
              dot.position.clone(),
            ]),
            new THREE.LineBasicMaterial({ color: style.line }),
          );
          pins.add(line);

          const canvas = document.createElement('canvas');
          const ctx = canvas.getContext('2d')!;
          ctx.font = '600 22px Trebuchet MS';
          canvas.width = Math.ceil(Math.min(460, ctx.measureText(title).width + 24));
          canvas.height = 42;
          ctx.font = '600 22px Trebuchet MS';
          ctx.fillStyle = '#102c2a';
          ctx.fillRect(0, 0, canvas.width, 42);
          ctx.fillStyle = style.text;
          ctx.textBaseline = 'middle';
          ctx.fillText(title, 12, 21, canvas.width - 24);
          const texture = new THREE.CanvasTexture(canvas);
          texture.colorSpace = THREE.SRGBColorSpace;
          const label = new THREE.Sprite(
            new THREE.SpriteMaterial({ map: texture, depthTest: false, depthWrite: false }),
          );
          label.position.set(marker.x, marker.y, z + 0.25);
          label.userData.aspect = canvas.width / 42;
          pins.add(label);
          markers.push({ id: marker.id, title, description, dot, label, room });
        }
        const selected = markers.find((m) => m.id === hovered);
        if (!selected) hovered = '';
        setInspected(selected?.description || '');
        if (shouldInvalidate) invalidate();
        return true;
      };

      updateFilter.current = () => {
        if (currentSurface) updatePins(currentSurface, true);
        else invalidate();
      };

      const pointer = new THREE.Vector2();
      const raycaster = new THREE.Raycaster();
      const inspect = (id: string) => {
        if (id === hovered) return;
        hovered = id;
        setInspected(markers.find((m) => m.id === id)?.description || '');
        invalidate();
      };

      // Throttle pointermove raycasting to at most once per animation frame.
      let pickRafId = 0;
      let pendingClientX = 0;
      let pendingClientY = 0;

      const runRayPick = () => {
        pickRafId = 0;
        if (disposed) return;
        if (!showMarkersRef.current || !markers.length) {
          if (hovered) inspect('');
          return;
        }
        const r = renderer.domElement.getBoundingClientRect();
        if (r.width <= 0 || r.height <= 0) return;
        pointer.set(
          ((pendingClientX - r.left) / r.width) * 2 - 1,
          -((pendingClientY - r.top) / r.height) * 2 + 1,
        );
        raycaster.setFromCamera(pointer, camera);
        const pickables: import('three').Object3D[] = [];
        for (const m of markers) {
          pickables.push(m.dot);
          if (m.label.visible) pickables.push(m.label);
        }
        const hit = raycaster.intersectObjects(pickables, false)[0];
        const nextId = hit
          ? markers.find((m) => m.dot === hit.object || m.label === hit.object)?.id || ''
          : '';
        if (nextId !== hovered) inspect(nextId);
      };

      const point = (event: PointerEvent) => {
        pendingClientX = event.clientX;
        pendingClientY = event.clientY;
        if (pickRafId === 0) {
          pickRafId = requestAnimationFrame(runRayPick);
        }
      };

      const leave = () => {
        if (pickRafId !== 0) {
          cancelAnimationFrame(pickRafId);
          pickRafId = 0;
        }
        if (hovered) inspect('');
      };

      const key = (event: KeyboardEvent) => {
        if (
          !['ArrowLeft', 'ArrowRight'].includes(event.key) ||
          !markers.length ||
          !showMarkersRef.current
        ) {
          return;
        }
        event.preventDefault();
        const current = markers.findIndex((m) => m.id === hovered);
        inspect(
          markers[
            (current + (event.key === 'ArrowRight' ? 1 : markers.length - 1) + markers.length) %
              markers.length
          ].id,
        );
      };

      const handleContextLost = (event: Event) => {
        event.preventDefault();
        if (disposed) return;
        contextLostRef.current = true;
        setContextLost(true);
        if (rafId !== 0) {
          cancelAnimationFrame(rafId);
          rafId = 0;
        }
        if (pickRafId !== 0) {
          cancelAnimationFrame(pickRafId);
          pickRafId = 0;
        }
        setStatus(getUiMessages(langRef.current).surfaceWebglLost);
      };

      const handleContextRestored = () => {
        if (disposed) return;
        contextLostRef.current = false;
        setContextLost(false);
        if (latestSurfaceRef.current) {
          setStatus(formatSurfaceStatus(latestSurfaceRef.current, langRef.current));
        } else {
          setStatus(getUiMessages(langRef.current).surfaceAwaiting);
        }
        invalidate();
      };

      renderer.domElement.addEventListener('webglcontextlost', handleContextLost);
      renderer.domElement.addEventListener('webglcontextrestored', handleContextRestored);
      renderer.domElement.addEventListener('pointermove', point);
      renderer.domElement.addEventListener('pointerleave', leave);
      host.current.addEventListener('keydown', key);
      const element = host.current;

      const resize = new ResizeObserver(() => {
        if (!host.current || disposed) return;
        const { width, height } = host.current.getBoundingClientRect();
        if (width <= 0 || height <= 0) return;
        cachedViewportW = width;
        cachedViewportH = height;
        renderer.setSize(width, height);
        camera.aspect = width / Math.max(1, height);
        camera.updateProjectionMatrix();
        invalidate();
      });
      resize.observe(host.current);

      fit.current = () => {
        const box = new THREE.Box3().setFromObject(mesh);
        if (box.isEmpty()) return;
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3()).length();
        controls.target.copy(center);
        camera.position
          .copy(center)
          .add(new THREE.Vector3(0.8, -1, 0.8).multiplyScalar(Math.max(size, 0.5)));
        inControlsUpdate = true;
        controls.update();
        inControlsUpdate = false;
        hasPrevCamera = false;
        invalidate();
      };

      const schedulePoll = () => {
        clearTimeout(timer);
        if (!disposed && !document.hidden) {
          timer = setTimeout(() => {
            void poll();
          }, 3000);
        }
      };

      async function poll() {
        if (disposed || document.hidden) return;
        clearTimeout(timer);
        activeController?.abort();
        const controller = new AbortController();
        activeController = controller;
        try {
          const result = await gatewayConditional<SurfaceData>(
            '/api/mapping/surface.json?annotations=true',
            {
              etag: lastEtag,
              timeoutMs: 10000,
              signal: controller.signal,
            },
          );
          if (disposed || controller.signal.aborted) return;
          lastEtag = result.etag;
          if (result.status === 304) {
            return;
          }
          const data = result.data;
          if (!data || !Array.isArray(data.vertices) || !Array.isArray(data.triangles)) {
            throw new Error(getUiMessages(langRef.current).surfaceInvalidData);
          }
          const identity = data.map_id || data.frame_id;
          if (identity !== mapIdentity) {
            mapIdentity = identity;
            hovered = '';
            framed = false;
            setExportNote('');
          }
          currentSurface = data;
          latestSurfaceRef.current = data;
          setCanExport(data.triangles.length > 0);
          setElevationRange(computeElevationRange(data));
          const pinsChanged = updatePins(data, false);
          const nextVersion = `${identity}:${data.version}`;
          let geometryChanged = false;
          let didFit = false;
          if (nextVersion !== version) {
            const geometry = new THREE.BufferGeometry();
            geometry.setAttribute(
              'position',
              new THREE.BufferAttribute(packPositions(data.vertices), 3),
            );
            geometry.setAttribute(
              'color',
              new THREE.BufferAttribute(
                computeLinearVertexColors(data, colorModeRef.current),
                3,
              ),
            );
            geometry.setIndex(
              new THREE.BufferAttribute(
                packTriangleIndices(data.triangles, data.vertices.length),
                1,
              ),
            );
            if (data.triangles.length > 0) {
              geometry.computeVertexNormals();
              const normalAttr = geometry.getAttribute('normal');
              if (normalAttr) {
                let sanitized = false;
                for (let i = 0; i < normalAttr.count; i++) {
                  const nx = normalAttr.getX(i);
                  const ny = normalAttr.getY(i);
                  const nz = normalAttr.getZ(i);
                  const lenSq = nx * nx + ny * ny + nz * nz;
                  if (!Number.isFinite(lenSq) || lenSq < 1e-12) {
                    normalAttr.setXYZ(i, 0, 0, 1);
                    sanitized = true;
                  }
                }
                if (sanitized) normalAttr.needsUpdate = true;
              }
            }
            mesh.geometry.dispose();
            mesh.geometry = geometry;
            version = nextVersion;
            geometryChanged = true;
            if (data.vertices.length && !framed) {
              framed = true;
              fit.current();
              didFit = true;
            }
          }
          if ((pinsChanged || geometryChanged) && !didFit) {
            invalidate();
          }
          if (!contextLostRef.current) {
            setStatus(formatSurfaceStatus(data, langRef.current));
          }
        } catch (error) {
          if (disposed || isCallerAbortError(error, controller.signal)) return;
          lastEtag = null;
          const currentUi = getUiMessages(langRef.current);
          setStatus(
            isTimeoutOrAbortError(error)
              ? currentUi.surfaceTimeout
              : formatGatewayError(error, currentUi.surfaceUnavailable, langRef.current),
          );
        } finally {
          if (activeController === controller) {
            activeController = null;
            schedulePoll();
          }
        }
      }

      const handleVisibilityChange = () => {
        if (document.hidden) {
          clearTimeout(timer);
          activeController?.abort();
          activeController = null;
          if (rafId !== 0) {
            cancelAnimationFrame(rafId);
            rafId = 0;
          }
          if (pickRafId !== 0) {
            cancelAnimationFrame(pickRafId);
            pickRafId = 0;
          }
        } else if (!disposed) {
          invalidate();
          if (!activeController) void poll();
        }
      };
      document.addEventListener('visibilitychange', handleVisibilityChange);

      cleanup = () => {
        clearTimeout(timer);
        activeController?.abort();
        activeController = null;
        if (rafId !== 0) {
          cancelAnimationFrame(rafId);
          rafId = 0;
        }
        if (pickRafId !== 0) {
          cancelAnimationFrame(pickRafId);
          pickRafId = 0;
        }
        document.removeEventListener('visibilitychange', handleVisibilityChange);
        resize.disconnect();
        element.removeEventListener('keydown', key);
        renderer.domElement.removeEventListener('pointermove', point);
        renderer.domElement.removeEventListener('pointerleave', leave);
        renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
        renderer.domElement.removeEventListener('webglcontextrestored', handleContextRestored);
        controls.removeEventListener('change', onControlsChange);
        controls.dispose();
        clearPins();
        mesh.geometry.dispose();
        shadedMaterial.dispose();
        flatMaterial.dispose();
        hemiLight.dispose();
        keyLight.dispose();
        fillLight.dispose();
        renderer.dispose();
        renderer.forceContextLoss();
        renderer.domElement.remove();
      };
      invalidate();
      if (!document.hidden) void poll();
    })().catch((error) => {
      if (!disposed) {
        contextLostRef.current = true;
        setContextLost(true);
        setStatus(error instanceof Error ? error.message : String(error));
      }
    });

    return () => {
      disposed = true;
      cleanup();
    };
  }, []);

  const colorModes: readonly { id: MeshColorMode; label: string }[] = [
    { id: 'rgb', label: ui.surfaceColorRgb },
    { id: 'elevation', label: ui.surfaceColorElevation },
    { id: 'confidence', label: ui.surfaceColorConfidence },
  ];

  return createPortal(
    <dialog
      ref={dialog}
      className="surface-dialog"
      onCancel={onClose}
      onKeyDown={(event) => event.stopPropagation()}
      aria-labelledby="surface-title"
    >
      <header>
        <h2 id="surface-title">{ui.surfaceTitle}</h2>
        <div className="surface-header-actions">
          <button type="button" onClick={() => fit.current()}>
            {ui.surfaceFrame}
          </button>
          <button
            type="button"
            disabled={!canExport}
            onClick={handleExportPly}
            title={ui.surfaceExportPlyTitle}
          >
            {ui.surfaceExportPly}
          </button>
          <button type="button" className="surface-stop" onClick={() => void stopChair()}>
            {ui.surfaceStopChair}
          </button>
          <button type="button" autoFocus onClick={onClose}>
            {ui.surfaceClose}
          </button>
        </div>
      </header>

      <div className="surface-toolbar">
        <div className="surface-color-modes" role="group" aria-label={ui.surfaceColorModeAria}>
          <span className="surface-toolbar-label">{ui.surfaceColorLabel}</span>
          {colorModes.map((mode) => (
            <button
              key={mode.id}
              type="button"
              aria-pressed={colorMode === mode.id}
              onClick={() => {
                colorModeRef.current = mode.id;
                setColorMode(mode.id);
                applyColorMode.current();
              }}
            >
              {mode.label}
            </button>
          ))}
        </div>

        <div className="surface-toggles">
          <label title={ui.surfaceShadingTitle}>
            <input
              type="checkbox"
              checked={shaded}
              onChange={(event) => {
                shadedRef.current = event.target.checked;
                setShaded(event.target.checked);
                applyShadingMode.current();
              }}
            />
            {ui.surfaceShadingToggle}
          </label>
          <label>
            <input
              type="checkbox"
              checked={showMarkers}
              onChange={(event) => {
                showMarkersRef.current = event.target.checked;
                setShowMarkers(event.target.checked);
                updateFilter.current();
              }}
            />
            {ui.surfaceMarkers3d}
          </label>
          {hypothesisCount > 0 && (
            <label>
              <input
                type="checkbox"
                checked={showHypotheses}
                onChange={(event) => {
                  showHypothesesRef.current = event.target.checked;
                  setShowHypotheses(event.target.checked);
                  updateFilter.current();
                }}
              />{' '}
              {ui.surfaceShowHypotheses} ({hypothesisCount})
            </label>
          )}
        </div>
      </div>

      {colorMode === 'elevation' && elevationRange && (
        <div className="surface-legend" aria-label={ui.surfaceLegendElevationAria}>
          <span>{elevationRange[0].toFixed(2)} m</span>
          <span className="surface-gradient-bar" aria-hidden="true" />
          <span>{elevationRange[1].toFixed(2)} m</span>
        </div>
      )}
      {colorMode === 'confidence' && (
        <div
          className="surface-legend surface-legend-source"
          aria-label={ui.surfaceLegendConfidenceAria}
        >
          <span>
            <i className="swatch-rebased" />
            {ui.surfaceLegendRebased}
          </span>
          <span>
            <i className="swatch-anchored" />
            {ui.surfaceLegendAnchored}
          </span>
          <span>
            <i className="swatch-odom" />
            {ui.surfaceLegendOdom}
          </span>
        </div>
      )}

      {contextLost && (
        <p
          role="alert"
          style={{
            padding: '8px 12px',
            marginBottom: '8px',
            borderRadius: '6px',
            border: '1px solid var(--gipar-danger, #a62238)',
            background: 'var(--gipar-danger-bg, #fff2f4)',
            color: 'var(--gipar-danger, #a62238)',
            fontWeight: 600,
          }}
        >
          {ui.surfaceWebglLost}
        </p>
      )}

      <div
        ref={host}
        tabIndex={0}
        className="surface-canvas"
        aria-label={ui.surfaceCanvasAria}
        aria-describedby="surface-help"
      />

      <div className="surface-summary">
        <p role="status">{status}</p>
        {exportNote && (
          <p className="surface-export-note" aria-live="polite">
            {exportNote}
          </p>
        )}
      </div>

      <p className="surface-inspection" aria-live="polite">
        {inspected || ui.surfaceInspectHint}
      </p>
      <p id="surface-help">{ui.surfaceHelp}</p>
    </dialog>,
    document.body,
  );
}
