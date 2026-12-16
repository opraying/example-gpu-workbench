// A TypeGPU function used as a three.js TSL node, on the shared device.
//
// `toTSL` wraps a `use gpu` function as a node; `fromTSL` reads the UV node
// back inside it. The renderer is the same `WebGPURenderer` as the other
// scenes, so the TypeGPU function runs on the device `navigator.gpu` handed
// out — the one the DrawList already uses.

import { d } from "@verx/typegpu";
import { fract } from "@verx/typegpu/std";
import * as t3 from "@typegpu/three";
import * as THREE from "three/webgpu";
import { uv } from "three/tsl";
import type { GpuCanvas } from "@verx/webgpu";

export interface TypeGpuScene {
  readonly kind: "holt/typegpu";
  frame(seconds: number): void;
  dispose(): void;
}

export async function startTypeGpu(canvas: GpuCanvas): Promise<TypeGpuScene> {
  const renderer = new THREE.WebGPURenderer({
    canvas: canvas as unknown as HTMLCanvasElement,
    antialias: false,
    alpha: true,
  });
  await renderer.init();
  const backend = (renderer as unknown as { backend?: { isWebGLBackend?: boolean } }).backend;
  if (backend?.isWebGLBackend === true) {
    throw new Error("three.js fell back to WebGL; this host has no WebGL backend");
  }

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x10141c);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
  camera.position.set(0, 0, 3.4);

  const uvAccess = t3.fromTSL(uv(), d.vec2f);
  const material = new THREE.MeshBasicNodeMaterial();
  // The material assigns the node to `DiffuseColor`, a vec4. A vec3
  // return makes naga reject the fragment shader (`DiffuseColor = item()`:
  // the value's type doesn't match the store). Four components match.
  material.colorNode = t3.toTSL(() => {
    "use gpu";
    const at = uvAccess.$;
    // A 4x4 checker. `fract` is a TypeGPU std function, so the generated WGSL
    // contains both three's UV varying and TypeGPU's function.
    const cell = fract(at.mul(4));
    const on = cell.x > 0.5 !== cell.y > 0.5;
    return on ? d.vec4f(0.95, 0.85, 0.2, 1) : d.vec4f(0.15, 0.25, 0.55, 1);
  }) as unknown as typeof material.colorNode;

  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2.4, 2.4), material);
  scene.add(mesh);

  const resize = (): void => {
    const width = canvas.width;
    const height = canvas.height;
    renderer.setPixelRatio(1);
    renderer.setSize(width, height, false);
    camera.aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
    camera.updateProjectionMatrix();
  };

  return {
    kind: "holt/typegpu",
    frame() {
      resize();
      renderer.render(scene, camera);
    },
    dispose() {
      mesh.geometry.dispose();
      material.dispose();
      renderer.dispose();
    },
  };
}
