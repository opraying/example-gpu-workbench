// A plane textured by three.js `TextureLoader`, unmodified.
//
// `TextureLoader` builds an `Image`, assigns `src`, and waits for `load`.
// The URL is the pak key (`image:checker`): the host publishes `globalThis.__pak`
// and a relative `fetch` reads it, so the loader never sees a Holt API.
// The upload is three.js's own `copyExternalImageToTexture` of that image.

import * as THREE from "three/webgpu";
import type { GpuCanvas } from "@verx/webgpu";
import checker from "./checker.png";

function describe(error: unknown): string {
  const event = error as { type?: unknown; message?: unknown } | null;
  if (event && typeof event === "object") {
    return String(event.message ?? event.type ?? "unknown");
  }
  return String(error);
}

export interface LoaderScene {
  readonly kind: "loader";
  frame(seconds: number): void;
  dispose(): void;
}

export async function startLoader(canvas: GpuCanvas): Promise<LoaderScene> {
  const texture = await new Promise<THREE.Texture>((resolve, reject) => {
    // three's own TextureLoader, statically imported: Hermes has no dynamic
    // `import()`.
    const loader = new THREE.TextureLoader();
    loader.load(checker.id, resolve, undefined, (error: unknown) =>
      reject(
        error instanceof Error ? error : new Error(`TextureLoader failed: ${describe(error)}`),
      ),
    );
  });
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.magFilter = THREE.NearestFilter;
  texture.minFilter = THREE.NearestFilter;
  texture.generateMipmaps = false;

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

  const material = new THREE.MeshBasicNodeMaterial({ map: texture });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 2.6), material);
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
    kind: "loader",
    frame() {
      resize();
      renderer.render(scene, camera);
    },
    dispose() {
      texture.dispose();
      mesh.geometry.dispose();
      material.dispose();
      renderer.dispose();
    },
  };
}
