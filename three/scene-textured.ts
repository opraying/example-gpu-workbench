// A plane textured from a PNG packed into the app's pak.
//
// `loadPakImage` decodes the entry into the bitmap shape
// `copyExternalImageToTexture` accepts, and three.js uploads it itself. The
// texture is sampled with `MeshBasicNodeMaterial.map`, so the shader is the
// texture-sampling path rather than the PBR path.

import * as THREE from "three/webgpu";
import type { GpuCanvas } from "@verx/webgpu";
import { loadPakImage } from "./pak-image.ts";

export interface TexturedScene {
  readonly kind: "textured";
  frame(seconds: number): void;
  dispose(): void;
}

export async function startTextured(canvas: GpuCanvas): Promise<TexturedScene> {
  const image = await loadPakImage("image:checker");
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
  camera.position.set(0, 0, 3.2);

  const texture = new THREE.Texture(image as unknown as TexImageSource);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.magFilter = THREE.NearestFilter;
  texture.minFilter = THREE.NearestFilter;
  texture.generateMipmaps = false;

  const material = new THREE.MeshBasicNodeMaterial({ map: texture });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 2.6), material);
  scene.add(mesh);

  const resize = (): void => {
    // The region texture is in device pixels. `canvas.width` is that size;
    // `clientWidth` is the layout box, and drawing at it covers one corner.
    const width = canvas.width;
    const height = canvas.height;
    renderer.setPixelRatio(1);
    renderer.setSize(width, height, false);
    camera.aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
    camera.updateProjectionMatrix();
  };

  return {
    kind: "textured",
    frame() {
      resize();
      renderer.render(scene, camera);
    },
    dispose() {
      texture.dispose();
      mesh.geometry.dispose();
      material.dispose();
      image.close();
      renderer.dispose();
    },
  };
}
