import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import type { RobotProfile } from '../services/RobotRegistry';
import { loadRobotModel } from '../services/robotModelLoader';

function dispose(root: THREE.Object3D) {
  root.traverse((o) => {
    if (o instanceof THREE.Mesh) {
      o.geometry.dispose();
      for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
        for (const value of Object.values(m)) {
          if (value instanceof THREE.Texture) value.dispose();
        }
        m.dispose();
      }
    }
  });
}

export function RobotCarousel({
  robots,
  index,
  onSelect,
}: {
  robots: RobotProfile[];
  index: number;
  onSelect: (index: number) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const selected = useRef(index);
  const select = useRef(onSelect);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [ready, setReady] = useState<Record<string, boolean>>({});

  useEffect(() => {
    selected.current = index;
    select.current = onSelect;
  }, [index, onSelect]);

  useEffect(() => {
    const element = host.current;
    if (!element) return;
    let closed = false;
    let raf = 0;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'low-power' });
    } catch {
      setErrors(Object.fromEntries(robots.map((r) => [r.id, 'Visualização 3D indisponível neste navegador'])));
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.8));
    renderer.setClearColor(0, 0);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.3;
    element.append(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(33, 1, 0.05, 100);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x38594e, 3));
    const light = new THREE.DirectionalLight(0xffffff, 4);
    light.position.set(2, 6, 5);
    light.castShadow = true;
    scene.add(light);

    const models = robots.map((robot, i) => {
      const item = new THREE.Group();
      item.userData.index = i;
      scene.add(item);
      const base = new THREE.Mesh(
        new THREE.CylinderGeometry(1.45, 1.55, 0.12, 64),
        new THREE.MeshStandardMaterial({ color: 0xe0ece6, metalness: 0.2, roughness: 0.7 }),
      );
      base.position.y = -0.1;
      base.receiveShadow = true;
      item.add(base);
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(1.5, 0.016, 8, 80),
        new THREE.MeshBasicMaterial({ color: 0x16cba0 }),
      );
      ring.rotation.x = Math.PI / 2;
      ring.position.y = -0.025;
      item.add(ring);
      void loadRobotModel(robot)
        .then((model) => {
          if (closed) {
            dispose(model);
            return;
          }
          item.add(model);
          setReady((old) => ({ ...old, [robot.id]: true }));
        })
        .catch(
          () =>
            !closed &&
            setErrors((old) => ({
              ...old,
              [robot.id]: 'Não foi possível abrir este modelo 3D. Verifique o arquivo ou a URL.',
            })),
        );
      return item;
    });

    const observer = new ResizeObserver(() => {
      const w = element.clientWidth;
      const h = Math.max(element.clientHeight, 1);
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.position.set(0, 2.4, camera.aspect < 0.8 ? 11.5 : 7.8);
      camera.lookAt(0, 0.9, 0);
      camera.updateProjectionMatrix();
    });
    observer.observe(element);

    const reduced = matchMedia('(prefers-reduced-motion:reduce)').matches;
    let position = selected.current;
    let previous = performance.now();
    function render(now: number) {
      const dt = Math.min((now - previous) / 1000, 0.05);
      previous = now;
      position = reduced
        ? selected.current
        : THREE.MathUtils.lerp(position, selected.current, 1 - Math.exp(-dt * 7));
      models.forEach((m, i) => {
        const delta = i - position;
        m.position.set(delta * 3.65, 0, -Math.abs(delta) * 1.2);
        m.scale.setScalar(Math.abs(delta) < 0.6 ? 1 : 0.78);
        m.visible = Math.abs(delta) < 2.3;
        if (!reduced) m.rotation.y += dt * 0.12;
      });
      renderer.render(scene, camera);
      raf = requestAnimationFrame(render);
    }
    raf = requestAnimationFrame(render);

    const ray = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let start = 0;
    const down = (e: PointerEvent) => {
      start = e.clientX;
      renderer.domElement.setPointerCapture(e.pointerId);
    };
    const up = (e: PointerEvent) => {
      const dx = e.clientX - start;
      if (Math.abs(dx) > 45) {
        select.current(Math.max(0, Math.min(robots.length - 1, selected.current + (dx > 0 ? -1 : 1))));
        return;
      }
      const rect = element.getBoundingClientRect();
      pointer.set(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1,
      );
      ray.setFromCamera(pointer, camera);
      const hit = ray.intersectObjects(models, true)[0];
      if (hit) {
        let root = hit.object;
        while (root.parent && root.userData.index === undefined) root = root.parent;
        if (root.userData.index !== undefined) select.current(root.userData.index);
      }
    };
    renderer.domElement.addEventListener('pointerdown', down);
    renderer.domElement.addEventListener('pointerup', up);
    return () => {
      closed = true;
      cancelAnimationFrame(raf);
      observer.disconnect();
      dispose(scene);
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [robots]);

  const robot = robots[index];
  return (
    <div className="robot-stage">
      <div ref={host} className="robot-canvas" aria-label="Modelos tridimensionais dos robôs" />
      {robot && (
        <p className="robot-model-state" role="status">
          {errors[robot.id] || (!ready[robot.id] ? 'Carregando modelo 3D…' : '')}
        </p>
      )}
    </div>
  );
}
