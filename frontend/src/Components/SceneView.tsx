import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import {
  gateway,
  gatewayConditional,
  gatewayURL,
  isCallerAbortError,
} from '../services/GatewayAPI';
import { useAtomValue } from 'jotai';
import { ShowTeleopAtom } from '../contexts/Molecule';
import { getUiMessages, useUiLanguage, type UiLang } from '../i18n/messages';

type Marker = {
  id: string;
  x: number;
  y: number;
  z?: number;
  name?: string;
  label?: string;
  description?: string;
  legacy?: boolean;
  tracking_status?: string;
  keyframe_ids?: string[];
};
type Frame = { id: string; region_id: string; description: string };
type Mapping = {
  frame_id: string;
  points: number[][];
  objects: Marker[];
  semantic_memory: { regions: Marker[]; portals: Marker[]; keyframes: Frame[] };
  persistence: { map_id: string };
};
type Part = {
  id?: string;
  geometry: string;
  position: number[];
  size: number[];
  rpy?: number[];
  color?: string;
  parts?: Part[];
};
type Pose = { x: number; y: number; yaw: number };
type State = Pose & {
  reset: { active: boolean; status: string; generation: number };
  stop_latched: boolean;
};
type Model = {
  links: { name: string; visuals: { xyz: number[]; rpy: number[]; scale: number[]; url: string }[] }[];
  joints: { parent: string; child: string; xyz: number[]; rpy: number[] }[];
};
type View = {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  world: THREE.Group;
  observed: THREE.Group;
  robot: THREE.Group;
  cloud: THREE.Points;
  markers: THREE.Group;
  renderer: THREE.WebGLRenderer;
  fit: () => void;
  focus: () => void;
  invalidate: () => void;
};

const POSE_DELTA_EPSILON = 1e-3;
const DAMPING_SETTLE_EPSILON = 1e-4;
const DAMPING_SETTLE_FRAMES = 2;

function disposeTree(root: THREE.Object3D) {
  root.traverse((o) => {
    if (o instanceof THREE.Mesh || o instanceof THREE.Points || o instanceof THREE.Line) {
      o.geometry.dispose();
    }
    if ('material' in o) {
      const materials = Array.isArray(o.material) ? o.material : [o.material];
      for (const material of materials) {
        if (material instanceof THREE.Material) {
          if ('map' in material) (material.map as THREE.Texture | null)?.dispose();
          material.dispose();
        }
      }
    }
  });
}

function rpy(target: THREE.Object3D, angles: number[] = [0, 0, 0]) {
  target.rotation.set(angles[0], angles[1], angles[2], 'ZYX');
}

function textLabel(text: string, color: string) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d')!;
  ctx.font = '600 28px sans-serif';
  const width = Math.ceil(Math.min(550, ctx.measureText(text).width + 30));
  canvas.width = width;
  canvas.height = 54;
  ctx.font = '600 28px sans-serif';
  ctx.fillStyle = '#102c2a';
  ctx.beginPath();
  ctx.roundRect(0, 0, width, 54, 8);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 15, 27, width - 30);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const label = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: texture, depthTest: false, depthWrite: false }),
  );
  label.userData.labelWidth = width;
  label.renderOrder = 10;
  return label;
}

export function SpatialMap() {
  const { lang, isEn, messages: ui } = useUiLanguage();
  const langRef = useRef<UiLang>(lang);
  langRef.current = lang;
  const teleop = useAtomValue(ShowTeleopAtom);
  const teleopRef = useRef(teleop);
  teleopRef.current = teleop;
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<View | undefined>(undefined);
  const [mapping, setMapping] = useState<Mapping>();
  const [selected, setSelected] = useState<Marker>();
  const [reference, setReference] = useState(false);
  const [showCloud, setShowCloud] = useState(true);
  const [error, setError] = useState('');
  const [modelReady, setModelReady] = useState(false);
  const [resetting, setResetting] = useState(false);
  const epoch = useRef(0);
  const session = useRef('');
  const resetActive = useRef(false);
  const awaitingSensorFit = useRef(true);

  useEffect(() => {
    const element = host.current;
    if (!element) return;
    let closed = false;
    const initController = new AbortController();

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#dce6eb');
    const camera = new THREE.PerspectiveCamera(48, 1, 0.05, 250);
    camera.position.set(26, 28, 32);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    element.append(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.12;
    controls.target.set(12, 0, 0);
    controls.mouseButtons = {
      LEFT: THREE.MOUSE.PAN,
      MIDDLE: THREE.MOUSE.ROTATE,
      RIGHT: THREE.MOUSE.DOLLY,
    };
    controls.screenSpacePanning = false;
    controls.minDistance = 1;
    controls.maxDistance = 90;
    controls.maxPolarAngle = Math.PI / 2 - 0.02;

    const hemiLight = new THREE.HemisphereLight(0xeaf4ff, 0x767469, 2.2);
    scene.add(hemiLight);
    const sun = new THREE.DirectionalLight(0xfff5e1, 2.4);
    sun.position.set(0, 26, 16);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -30, right: 30, top: 30, bottom: -30, far: 90 });
    sun.shadow.normalBias = 0.025;
    scene.add(sun);

    // Everything below uses ROS/Gazebo Z-up, converted once at this boundary.
    const root = new THREE.Group();
    root.rotation.x = -Math.PI / 2;
    scene.add(root);
    const world = new THREE.Group();
    const observed = new THREE.Group();
    const robot = new THREE.Group();
    const markers = new THREE.Group();
    root.add(world, observed, robot);
    observed.add(markers);
    const cloud = new THREE.Points(
      new THREE.BufferGeometry(),
      new THREE.PointsMaterial({ size: 0.045, vertexColors: true }),
    );
    cloud.visible = false;
    observed.add(cloud);
    const grid = new THREE.GridHelper(80, 80, 0xacbdc5, 0xcbd5da);
    grid.position.y = -0.13;
    scene.add(grid);
    const tag = textLabel('NARA', '#a6ffe4');
    tag.position.set(0, 0, 1.65);
    robot.add(tag);
    robot.visible = false;

    const spriteWorldPos = new THREE.Vector3();

    const drawFrame = () => {
      // Labels keep a readable screen size, capped to avoid covering the scene.
      const occupied: { x: number; y: number; w: number }[] = [];
      for (const group of [robot, markers]) {
        group.traverse((o) => {
          if (o instanceof THREE.Sprite) {
            const p = o.getWorldPosition(spriteWorldPos);
            const d = camera.position.distanceTo(p);
            const height =
              (2 * d * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 20) /
              Math.max(element.clientHeight, 1);
            o.scale.set((height * o.userData.labelWidth) / 54, height, 1);
            const screen = p.project(camera);
            const x = ((screen.x + 1) * element.clientWidth) / 2;
            const y = ((1 - screen.y) * element.clientHeight) / 2;
            const w = (o.userData.labelWidth * 20) / 54;
            o.visible =
              screen.z < 1 &&
              !occupied.some(
                (a) => Math.abs(a.x - x) < (a.w + w) / 2 + 8 && Math.abs(a.y - y) < 28,
              );
            if (o.visible) occupied.push({ x, y, w });
          }
        });
      }
      if (!closed) renderer.render(scene, camera);
    };

    // Demand-driven rAF scheduler: 0% idle GPU once damping settles.
    let rafId = 0;
    let settledFrames = 0;
    let needsRender = false;
    let inControlsUpdate = false;
    let hasPrevCamera = false;
    const prevCamPos = new THREE.Vector3();
    const prevTarget = new THREE.Vector3();

    const scheduleFrame = () => {
      if (closed || document.hidden || rafId !== 0) return;
      rafId = requestAnimationFrame(tick);
    };

    const invalidate = () => {
      if (closed) return;
      needsRender = true;
      settledFrames = 0;
      scheduleFrame();
    };

    const tick = () => {
      rafId = 0;
      if (closed || document.hidden) {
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

    const fit = () => {
      root.updateMatrixWorld(true);
      const bounds = new THREE.Box3();
      if (world.visible && world.children.length) bounds.setFromObject(world);
      else if (cloud.geometry.getAttribute('position')?.count) bounds.setFromObject(cloud);
      bounds.expandByPoint(robot.getWorldPosition(new THREE.Vector3()));
      const center = bounds.getCenter(new THREE.Vector3());
      const size = bounds.getSize(new THREE.Vector3());
      const radius = Math.max(4, size.length() / 2);
      const fov = THREE.MathUtils.degToRad(camera.fov / 2);
      const distance =
        (radius / Math.sin(Math.min(fov, Math.atan(Math.tan(fov) * camera.aspect)))) * 1.1;
      controls.target.copy(center);
      camera.position
        .copy(center)
        .add(new THREE.Vector3(1, 1.2, 1).normalize().multiplyScalar(distance));
      inControlsUpdate = true;
      controls.update();
      inControlsUpdate = false;
      hasPrevCamera = false;
      invalidate();
    };

    const focus = () => {
      const p = robot.getWorldPosition(new THREE.Vector3());
      controls.target.copy(p).add(new THREE.Vector3(0, 0.5, 0));
      camera.position.copy(p).add(new THREE.Vector3(2, 7, 1.5));
      inControlsUpdate = true;
      controls.update();
      inControlsUpdate = false;
      hasPrevCamera = false;
      invalidate();
    };

    view.current = {
      scene,
      camera,
      controls,
      world,
      observed,
      robot,
      cloud,
      markers,
      renderer,
      fit,
      focus,
      invalidate,
    };

    function addPart(part: Part, parent: THREE.Group) {
      const group = new THREE.Group();
      group.position.fromArray(part.position);
      rpy(group, part.rpy);
      parent.add(group);
      if (part.geometry === 'compound') {
        part.parts?.forEach((p) => addPart({ ...p, geometry: p.geometry || 'box' }, group));
        return;
      }
      let geometry: THREE.BufferGeometry;
      if (part.geometry === 'cylinder') {
        geometry = new THREE.CylinderGeometry(part.size[0], part.size[0], part.size[2], 24);
        geometry.rotateX(Math.PI / 2);
      } else if (part.geometry === 'sphere') {
        geometry = new THREE.SphereGeometry(part.size[0], 24, 16);
      } else {
        geometry = new THREE.BoxGeometry(...(part.size as [number, number, number]));
      }
      const rgb = (part.color || '.55 .6 .63 1').split(' ').map(Number);
      const material = new THREE.MeshStandardMaterial({
        color: new THREE.Color(rgb[0], rgb[1], rgb[2]),
        roughness: 0.85,
      });
      if (part.id === 'floor') {
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 128;
        const c = canvas.getContext('2d')!;
        c.fillStyle = '#b5babc';
        c.fillRect(0, 0, 128, 128);
        c.fillStyle = '#a7aeb0';
        c.fillRect(0, 0, 64, 64);
        c.fillRect(64, 64, 64, 64);
        const texture = new THREE.CanvasTexture(canvas);
        texture.colorSpace = THREE.SRGBColorSpace;
        texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
        texture.repeat.set(18, 14);
        material.map = texture;
      }
      const mesh = new THREE.Mesh(geometry, material);
      mesh.castShadow = part.id !== 'floor';
      mesh.receiveShadow = true;
      group.add(mesh);
    }

    // Simulator geometry is an optional debugging overlay, never the initial map.
    world.visible = false;
    void gateway<{ objects: Part[] }>('/api/research/environment', undefined, {
      signal: initController.signal,
    })
      .then((data) => {
        if (!closed) {
          data.objects.forEach((p) => addPart(p, world));
          if (world.visible) fit();
          else invalidate();
        }
      })
      .catch((e) => {
        if (!closed && !isCallerAbortError(e, initController.signal) && world.visible) {
          setError(getUiMessages(langRef.current).sceneErrEnv + String(e));
        }
      });

    void gateway<Model>('/api/research/robot-model', undefined, {
      signal: initController.signal,
    })
      .then(async (model) => {
        const modelRoot = new THREE.Group();
        const links = new Map(model.links.map((link) => [link.name, new THREE.Group()]));
        for (const joint of model.joints) {
          const child = links.get(joint.child);
          const parent = links.get(joint.parent);
          if (child && parent) {
            child.position.fromArray(joint.xyz);
            rpy(child, joint.rpy);
            parent.add(child);
          }
        }
        for (const link of links.values()) if (!link.parent) modelRoot.add(link);
        const loader = new STLLoader();
        await Promise.all(
          model.links.flatMap((link) =>
            link.visuals.map(async (v) => {
              const geometry = await loader.loadAsync(gatewayURL(v.url));
              geometry.computeVertexNormals();
              const mesh = new THREE.Mesh(
                geometry,
                new THREE.MeshStandardMaterial({
                  color: link.name.includes('wheel') ? 0x364443 : 0xd9e5e3,
                  metalness: 0.3,
                  roughness: 0.55,
                }),
              );
              mesh.scale.fromArray(v.scale);
              mesh.position.fromArray(v.xyz);
              rpy(mesh, v.rpy);
              mesh.castShadow = true;
              mesh.receiveShadow = true;
              links.get(link.name)!.add(mesh);
            }),
          ),
        );
        if (closed) {
          disposeTree(modelRoot);
          return;
        }
        robot.add(modelRoot);
        setModelReady(true);
        invalidate();
      })
      .catch((e) => {
        if (!closed && !isCallerAbortError(e, initController.signal)) {
          setError(getUiMessages(langRef.current).sceneErrModel + String(e));
        }
      });

    const resize = new ResizeObserver(() => {
      if (closed) return;
      const w = element.clientWidth;
      const h = Math.max(element.clientHeight, 1);
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      invalidate();
    });
    resize.observe(element);

    const ray = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let down: [number, number] = [0, 0];
    const onDown = (e: PointerEvent) => {
      down = [e.clientX, e.clientY];
    };
    const click = (e: MouseEvent) => {
      if (Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
      const r = element.getBoundingClientRect();
      pointer.set(
        ((e.clientX - r.left) / r.width) * 2 - 1,
        -((e.clientY - r.top) / r.height) * 2 + 1,
      );
      ray.setFromCamera(pointer, camera);
      const hit = ray.intersectObjects(markers.children, true).find((h) => h.object.userData.marker);
      if (hit) setSelected(hit.object.userData.marker);
    };
    const keys = (e: KeyboardEvent) => {
      const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
      if (e.ctrlKey || e.altKey || e.metaKey) return;
      // Let robot keys bubble to Teleoperation even while this canvas has focus.
      if (teleopRef.current && ['w', 'a', 's', 'd', ' '].includes(key)) return;
      if (
        !['w', 'a', 's', 'd', 'q', 'e', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(
          key,
        )
      ) {
        return;
      }
      e.preventDefault();
      e.stopPropagation();
      const direction = camera.getWorldDirection(new THREE.Vector3());
      direction.y = 0;
      direction.normalize();
      const right = new THREE.Vector3().crossVectors(direction, new THREE.Vector3(0, 1, 0));
      const delta =
        key === 'q'
          ? new THREE.Vector3(0, 0.5, 0)
          : key === 'e'
            ? new THREE.Vector3(0, -0.5, 0)
            : ['a', 'd', 'ArrowLeft', 'ArrowRight'].includes(key)
              ? right.multiplyScalar(['a', 'ArrowLeft'].includes(key) ? -0.5 : 0.5)
              : direction.multiplyScalar(['s', 'ArrowDown'].includes(key) ? -0.5 : 0.5);
      camera.position.add(delta);
      controls.target.add(delta);
      invalidate();
    };

    const onVisibilityChange = () => {
      if (document.hidden) {
        if (rafId !== 0) {
          cancelAnimationFrame(rafId);
          rafId = 0;
        }
      } else if (!closed) {
        invalidate();
      }
    };

    element.addEventListener('keydown', keys);
    renderer.domElement.addEventListener('pointerdown', onDown);
    renderer.domElement.addEventListener('click', click);
    document.addEventListener('visibilitychange', onVisibilityChange);
    invalidate();

    return () => {
      closed = true;
      initController.abort();
      if (rafId !== 0) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      document.removeEventListener('visibilitychange', onVisibilityChange);
      resize.disconnect();
      controls.removeEventListener('change', onControlsChange);
      controls.dispose();
      hemiLight.dispose();
      sun.dispose();
      disposeTree(scene);
      renderer.dispose();
      element.removeEventListener('keydown', keys);
      renderer.domElement.removeEventListener('pointerdown', onDown);
      renderer.domElement.removeEventListener('click', click);
      renderer.domElement.remove();
      view.current = undefined;
    };
  }, []);

  useEffect(() => {
    if (view.current) {
      view.current.world.visible = reference;
      view.current.fit();
    }
  }, [reference]);

  useEffect(() => {
    if (view.current) {
      view.current.cloud.visible = showCloud;
      view.current.invalidate();
    }
  }, [showCloud]);

  useEffect(() => {
    let closed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let activeController: AbortController | null = null;
    let lastNavEtag: string | null = null;
    let hasMapToOdom = false;

    const clearTimer = () => {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
    };

    const scheduleNext = () => {
      clearTimer();
      if (!closed && !document.hidden) {
        timer = setTimeout(() => void poll(), 250);
      }
    };

    const poll = async () => {
      if (closed || activeController || document.hidden) return;
      const controller = new AbortController();
      activeController = controller;
      try {
        const state = await gateway<State>('/api/state', undefined, { signal: controller.signal });
        if (closed || controller.signal.aborted) return;
        const v = view.current;
        if (!v) return;
        let dirty = false;
        const wasResetting = resetActive.current;
        setResetting(state.reset.active);
        if (state.reset.active && !wasResetting) {
          epoch.current++;
          lastNavEtag = null;
          hasMapToOdom = false;
          setMapping(undefined);
          setSelected(undefined);
          session.current = '';
          disposeTree(v.markers);
          v.markers.clear();
          v.cloud.geometry.dispose();
          v.cloud.geometry = new THREE.BufferGeometry();
          v.observed.visible = false;
          v.robot.visible = false;
          dirty = true;
        } else if (wasResetting && !state.reset.active) {
          // Force a fresh /api/navigation read after reset ends so observed visibility always resyncs.
          lastNavEtag = null;
        }
        resetActive.current = state.reset.active;
        if (!state.reset.active) {
          if (
            !v.robot.visible ||
            Math.abs(v.robot.position.x - state.x) > POSE_DELTA_EPSILON ||
            Math.abs(v.robot.position.y - state.y) > POSE_DELTA_EPSILON ||
            Math.abs(v.robot.rotation.z - state.yaw) > POSE_DELTA_EPSILON
          ) {
            v.robot.position.set(state.x, state.y, 0);
            v.robot.rotation.z = state.yaw;
            v.robot.visible = true;
            dirty = true;
          }
        }
        const navResult = await gatewayConditional<{ map_to_odom: Pose | null }>(
          '/api/navigation',
          { etag: lastNavEtag, signal: controller.signal },
        );
        if (closed || controller.signal.aborted) return;
        lastNavEtag = navResult.etag;
        if (navResult.status === 200) {
          const m2o = navResult.data.map_to_odom;
          hasMapToOdom = Boolean(m2o);
          if (m2o) {
            const nextObservedVisible = !state.reset.active;
            if (
              v.observed.visible !== nextObservedVisible ||
              Math.abs(v.observed.position.x - m2o.x) > POSE_DELTA_EPSILON ||
              Math.abs(v.observed.position.y - m2o.y) > POSE_DELTA_EPSILON ||
              Math.abs(v.observed.rotation.z - m2o.yaw) > POSE_DELTA_EPSILON
            ) {
              v.observed.position.set(m2o.x, m2o.y, 0);
              v.observed.rotation.z = m2o.yaw;
              v.observed.visible = nextObservedVisible;
              dirty = true;
            }
          } else if (v.observed.visible) {
            v.observed.visible = false;
            dirty = true;
          }
        } else if (hasMapToOdom) {
          const nextObservedVisible = !state.reset.active;
          if (v.observed.visible !== nextObservedVisible) {
            v.observed.visible = nextObservedVisible;
            dirty = true;
          }
        }
        if (dirty) v.invalidate();
      } catch (e) {
        if (!closed && !isCallerAbortError(e, controller.signal)) {
          setError(getUiMessages(langRef.current).sceneErrTelemetry + String(e));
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
    let closed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let activeController: AbortController | null = null;
    let lastMappingEtag: string | null = null;
    let etagEpoch = epoch.current;

    const clearTimer = () => {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
    };

    const scheduleNext = () => {
      clearTimer();
      if (!closed && !document.hidden) {
        timer = setTimeout(() => void poll(), 1800);
      }
    };

    const poll = async () => {
      if (closed || activeController || document.hidden) return;
      const captured = epoch.current;
      if (captured !== etagEpoch) {
        etagEpoch = captured;
        lastMappingEtag = null;
      }
      const controller = new AbortController();
      activeController = controller;
      try {
        const result = await gatewayConditional<Mapping>('/api/mapping', {
          etag: lastMappingEtag,
          signal: controller.signal,
        });
        if (closed || controller.signal.aborted) return;
        if (!resetActive.current && captured === epoch.current) {
          lastMappingEtag = result.etag;
          if (result.status === 200) {
            setMapping(result.data);
          }
        }
      } catch (e) {
        if (!closed && !isCallerAbortError(e, controller.signal)) {
          setError(getUiMessages(langRef.current).sceneErrMap + String(e));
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
    const v = view.current;
    if (!mapping || !v) return;
    if (session.current !== mapping.persistence.map_id) {
      session.current = mapping.persistence.map_id;
      setSelected(undefined);
      awaitingSensorFit.current = true;
    }
    const positions: number[] = [];
    const colors: number[] = [];
    for (const p of mapping.points) {
      if (p[2] < 0.07) continue;
      positions.push(p[0], p[1], p[2]);
      colors.push(p[3] ?? 0.5, p[4] ?? 0.7, p[5] ?? 0.7);
    }
    v.cloud.geometry.dispose();
    v.cloud.geometry = new THREE.BufferGeometry();
    v.cloud.geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    v.cloud.geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    if (awaitingSensorFit.current && positions.length) {
      v.fit();
      awaitingSensorFit.current = false;
    }
    disposeTree(v.markers);
    v.markers.clear();
    const regions = mapping.semantic_memory.regions.filter((r) => !r.legacy);
    const pins = [
      ...regions.map((r) => ({ ...r, z: 3.3 })),
      ...mapping.semantic_memory.portals
        .filter((p) => p.tracking_status === 'confirmed')
        .map((p) => ({ ...p, name: isEn ? 'Door' : 'Porta', z: 2.4 })),
      ...mapping.objects
        .filter((o) => !/porta|door|parede|piso/i.test(o.label || ''))
        .slice(-40),
    ];
    for (const pin of pins) {
      const group = new THREE.Group();
      group.position.set(pin.x, pin.y, Math.max(0.2, pin.z ?? 1));
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.09, 10, 8),
        new THREE.MeshBasicMaterial({ color: 0xffce43 }),
      );
      sphere.userData.marker = pin;
      group.add(sphere);
      const label = textLabel(
        pin.name || pin.label || (isEn ? 'Observation' : 'Observação'),
        '#ffe4a1',
      );
      label.position.z = 0.32;
      label.userData.marker = pin;
      group.add(label);
      if (regions.some((r) => r.id === pin.id)) {
        const line = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(0, 0, -group.position.z),
            new THREE.Vector3(0, 0, 0),
          ]),
          new THREE.LineBasicMaterial({ color: 0xc79e29 }),
        );
        group.add(line);
      }
      v.markers.add(group);
    }
    v.invalidate();
  }, [mapping, isEn]);

  const current = selected
    ? mapping?.semantic_memory.regions.find((r) => r.id === selected.id) || selected
    : undefined;
  const frames =
    mapping?.semantic_memory.keyframes.filter((f) => f.region_id === current?.id).slice(-8) || [];

  return (
    <div className="spatial-shell scene-view">
      <div ref={host} tabIndex={0} className="research-map" aria-label={ui.sceneAria} />
      <div className="scene-toolbar">
        <label>
          <input
            type="checkbox"
            checked={reference}
            onChange={(e) => setReference(e.target.checked)}
          />{' '}
          {ui.sceneRefGazebo}
        </label>
        <label>
          <input
            type="checkbox"
            checked={showCloud}
            onChange={(e) => setShowCloud(e.target.checked)}
          />{' '}
          {ui.sceneObservedRgbd}
        </label>
        <button onClick={() => view.current?.focus()}>{ui.sceneFocusNara}</button>
        <button onClick={() => view.current?.fit()}>{ui.sceneFit}</button>
      </div>
      <div className="map-hint">
        {isEn
          ? `Left: pan · Middle: orbit · Wheel: zoom · ${teleop ? 'WASD: chair · Arrows: camera' : 'WASD/arrows: camera'}${reference ? ' · Reference scene' : ''}`
          : `Esquerdo: deslocar · Meio: girar · Roda: zoom · ${teleop ? 'WASD: cadeira · Setas: câmera' : 'WASD/setas: câmera'}${reference ? ' · Cenário de referência' : ''}`}
      </div>
      {resetting && (
        <p className="scene-state" role="status">
          {ui.sceneResetting}
        </p>
      )}
      {!modelReady && <p className="scene-loading">{ui.sceneLoadingModel}</p>}
      {error && (
        <p className="research-error" role="status">
          {error}
        </p>
      )}
      <details className="map-places">
        <summary>
          {ui.sceneObservedPlaces} (
          {mapping?.semantic_memory.regions.filter((r) => !r.legacy).length || 0})
        </summary>
        {mapping?.semantic_memory.regions
          .filter((r) => !r.legacy)
          .map((r) => (
            <button key={r.id} onClick={() => setSelected(r)}>
              {r.name} · {r.keyframe_ids?.length || 0} {ui.scenePhotosUnit}
            </button>
          ))}
      </details>
      {current && (
        <section className="map-detail">
          <button onClick={() => setSelected(undefined)}>{ui.sceneClose}</button>
          <strong>{current.name || current.label}</strong>
          <p>{current.description || ui.sceneVisualHypothesis}</p>
          <small>
            {current.x.toFixed(2)}, {current.y.toFixed(2)} m · {mapping?.frame_id}
          </small>
          <div className="map-photos">
            {frames.map((f) => (
              <figure key={f.id}>
                <img src={gatewayURL('/api/mapping/keyframes/' + f.id + '/image')} alt={f.description} />
                <figcaption>{f.description}</figcaption>
              </figure>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
