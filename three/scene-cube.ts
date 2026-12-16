// A lit, spinning cube on three.js's WebGPU backend.
//
// `MeshStandardNodeMaterial` compiles a PBR node graph to WGSL, so this scene
// is the one that exercises three's own shader generation: vertex buffers,
// an index buffer, a depth attachment, and a per-frame uniform for the model
// matrix. The renderer is handed the canvas shim and never creates its own.

import * as THREE from "three/webgpu";
import type { GpuCanvas } from "@verx/webgpu";

export interface CubeScene {
  readonly kind: "cube";
  /** One frame at `seconds` of virtual time. */
  frame(seconds: number): void;
  dispose(): void;
}

export async function startCube(canvas: GpuCanvas): Promise<CubeScene> {
  const renderer = new THREE.WebGPURenderer({
    canvas: canvas as unknown as HTMLCanvasElement,
    antialias: false,
    alpha: true,
  });
  await renderer.init();
  assertWebGpu(renderer);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x10141c);

  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
  camera.position.set(2.4, 1.8, 3.2);
  camera.lookAt(0, 0, 0);

  const geometry = new THREE.BoxGeometry(1.4, 1.4, 1.4);
  const material = new THREE.MeshStandardNodeMaterial({
    color: 0xff7a3c,
    roughness: 0.35,
    metalness: 0.15,
  });
  const mesh = new THREE.Mesh(geometry, material);
  scene.add(mesh);

  const key = new THREE.DirectionalLight(0xffffff, 3);
  key.position.set(3, 5, 4);
  scene.add(key);
  scene.add(new THREE.AmbientLight(0x335577, 1.5));

  const resize = (): void => {
    // `canvas.width` is the region texture in device pixels. The pixel ratio
    // stays 1 because the texture is already at device resolution; applying
    // `devicePixelRatio` would make the viewport larger than the texture.
    const width = canvas.width;
    const height = canvas.height;
    renderer.setPixelRatio(1);
    renderer.setSize(width, height, false);
    camera.aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
    camera.updateProjectionMatrix();
  };
  resize();

  return {
    kind: "cube",
    frame(seconds: number) {
      resize();
      mesh.rotation.y = seconds * 0.9;
      mesh.rotation.x = Math.sin(seconds * 0.45) * 0.5;
      renderer.render(scene, camera);
    },
    dispose() {
      geometry.dispose();
      material.dispose();
      renderer.dispose();
    },
  };
}

/** The backend must be WebGPU. A WebGL fallback renders nothing here. */
function assertWebGpu(renderer: THREE.WebGPURenderer): void {
  const backend = (renderer as unknown as { backend?: { isWebGLBackend?: boolean } }).backend;
  if (backend?.isWebGLBackend === true) {
    throw new Error("three.js fell back to WebGL; this host has no WebGL backend");
  }
}
