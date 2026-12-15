import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { gateway, gatewayURL } from './GatewayAPI';
import type { RobotProfile } from './RobotRegistry';

type Visual = { url: string; xyz: number[]; rpy: number[]; scale: number[] };
type NaraModel = {
  links: { name: string; visuals: Visual[] }[];
  joints: { parent: string; child: string; xyz: number[]; rpy: number[] }[];
};

export async function loadRobotModel(profile: Pick<RobotProfile, 'model_url' | 'model_up'>) {
  let root: THREE.Object3D;
  if (profile.model_url === 'builtin:nara') {
    const model = await gateway<NaraModel>('/api/research/robot-model');
    root = new THREE.Group();
    const links = new Map(model.links.map((l) => [l.name, new THREE.Group()]));
    for (const j of model.joints) {
      const child = links.get(j.child);
      const parent = links.get(j.parent);
      if (child && parent) {
        child.position.fromArray(j.xyz);
        child.rotation.set(j.rpy[0], j.rpy[1], j.rpy[2], 'ZYX');
        parent.add(child);
      }
    }
    for (const link of links.values()) if (!link.parent) root.add(link);
    const loader = new STLLoader();
    await Promise.all(
      model.links.flatMap((l) =>
        l.visuals.map(async (v) => {
          const geometry = await loader.loadAsync(gatewayURL(v.url));
          geometry.computeVertexNormals();
          const mesh = new THREE.Mesh(
            geometry,
            new THREE.MeshStandardMaterial({
              color: l.name.includes('wheel') ? 0x263b38 : 0xd5e4de,
              metalness: 0.32,
              roughness: 0.48,
            }),
          );
          mesh.scale.fromArray(v.scale);
          mesh.position.fromArray(v.xyz);
          mesh.rotation.set(v.rpy[0], v.rpy[1], v.rpy[2], 'ZYX');
          links.get(l.name)!.add(mesh);
        }),
      ),
    );
  } else {
    const url = profile.model_url.startsWith('/') ? gatewayURL(profile.model_url) : profile.model_url;
    const extension = new URL(url, location.href).pathname.split('.').pop()?.toLowerCase();
    if (extension === 'glb') root = (await new GLTFLoader().loadAsync(url)).scene;
    else if (extension === 'obj') root = await new OBJLoader().loadAsync(url);
    else {
      root = new THREE.Mesh(
        await new STLLoader().loadAsync(url),
        new THREE.MeshStandardMaterial({ color: 0xcbded5, metalness: 0.3, roughness: 0.48 }),
      );
    }
  }
  if (profile.model_up === 'z') root.rotation.x = -Math.PI / 2;
  const wrapper = new THREE.Group();
  wrapper.add(root);
  root.updateMatrixWorld(true);
  const bounds = new THREE.Box3().setFromObject(root);
  const size = bounds.getSize(new THREE.Vector3());
  const scale = 2.2 / Math.max(size.x, size.y, size.z, 0.001);
  root.scale.multiplyScalar(scale);
  root.updateMatrixWorld(true);
  const fitted = new THREE.Box3().setFromObject(root);
  const center = fitted.getCenter(new THREE.Vector3());
  root.position.sub(new THREE.Vector3(center.x, fitted.min.y, center.z));
  wrapper.traverse((o) => {
    if (o instanceof THREE.Mesh) {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  return wrapper;
}
