import type { DialConfig } from "verx/devtools";
import type { TypeGpuSceneId } from "../scenes.ts";

/** Scene dials batch 1 — cube.ts, triangle.ts, gpu.ts (flat), compute.ts, stencil.ts, confetti.ts, tiles.ts, square.ts, sdf.ts */
export const BATCH_1 = {
  cube: {
    name: "Cube",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
  triangle: {
    name: "Triangle",
    config: {
      speed: [0.8, 0, 4, 0.05],
    },
  },
  flat: {
    name: "Uniform",
    config: {
      speed: [1.1, 0, 4, 0.05],
    },
  },
  compute: {
    name: "Compute",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
  stencil: {
    name: "Stencil",
    config: {
      speed: [0.5, 0, 4, 0.05],
    },
  },
  confetti: {
    name: "Confetti",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
  tiles: {
    name: "Tiles",
    config: {
      baseSpan: [4, 1, 24, 0.5],
      spanRange: [14, 0, 32, 0.5],
      speed: [0.6, 0, 4, 0.05],
      yScale: [0.7, 0.1, 2, 0.01],
    },
  },
  square: {
    name: "Square",
    config: {
      speed: [0.7, 0, 4, 0.05],
    },
  },
  sdf: {
    name: "SDF",
    config: {
      baseRadius: [0.35, 0.05, 0.8, 0.01],
      pulse: [0.12, 0, 0.4, 0.01],
      speed: [1, 0, 4, 0.05],
    },
  },
} as const satisfies Partial<Record<TypeGpuSceneId, { name: string; config: DialConfig }>>;
