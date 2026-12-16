/** Three.js WebGPU demo catalog for `example-gpu-workbench`. */

export const THREE_SCENES = [
  { id: "cube", title: "Cube", detail: "Lit mesh, depth", category: "basics" },
  { id: "tsl", title: "TSL", detail: "Node material", category: "shaders" },
  { id: "textured", title: "Texture", detail: "Pak PNG plane", category: "textures" },
  { id: "loader", title: "Loader", detail: "TextureLoader, unchanged", category: "textures" },
  {
    id: "typegpu",
    title: "Three + TypeGPU",
    detail: "toTSL on the shared device",
    category: "packages",
  },
] as const;

export type ThreeSceneId = (typeof THREE_SCENES)[number]["id"];

type ThreeScene = (typeof THREE_SCENES)[number];

export function threeGroups(): { category: string; items: ThreeScene[] }[] {
  const map = new Map<string, ThreeScene[]>();
  for (const scene of THREE_SCENES) {
    const bucket = map.get(scene.category) ?? [];
    bucket.push(scene);
    map.set(scene.category, bucket);
  }
  return [...map.entries()].map(([category, items]) => ({ category, items }));
}
