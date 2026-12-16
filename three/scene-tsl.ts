// A TSL material: the colour is a node graph, not a JS value.
//
// `colorNode` is a `mix` of two colours driven by the fragment's UV, so the
// compiled WGSL has to carry a varying and a `mix`. It is a smaller shader
// than the PBR cube, which keeps a naga rejection attributable to one graph.

import * as THREE from "three/webgpu";
import { color, mix, uv } from "three/tsl";
import type { GpuCanvas } from "@verx/webgpu";

export interface TslScene {
  readonly kind: "tsl";
  frame(seconds: number): void;
  dispose(): void;
}

export async function startTsl(canvas: GpuCanvas): Promise<TslScene> {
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

  const material = new THREE.MeshBasicNodeMaterial();
  // Left edge red, right edge blue. `uv()` is a vec2; `.x` is its scalar.
  material.colorNode = mix(color(0xff3355), color(0x33aaff), uv().x);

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
    kind: "tsl",
    frame(seconds: number) {
      resize();
      mesh.rotation.z = Math.sin(seconds * 0.6) * 0.25;
      renderer.render(scene, camera);
    },
    dispose() {
      mesh.geometry.dispose();
      material.dispose();
      renderer.dispose();
    },
  };
}
