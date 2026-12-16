import type { DialConfig } from "verx/devtools";
import type { TypeGpuSceneId } from "./scenes.ts";
import { BATCH_1 } from "./dial-fragments/batch1.ts";
import { BATCH_2 } from "./dial-fragments/batch2.ts";
import { BATCH_3 } from "./dial-fragments/batch3.ts";
import { BATCH_4 } from "./dial-fragments/batch4.ts";

export const STAGE_DIALS = {
  paused: false,
  speed: [1, 0, 4, 0.05],
} as const satisfies DialConfig;

export const SCENE_DIALS = {
  ...BATCH_1,
  ...BATCH_2,
  ...BATCH_3,
  ...BATCH_4,
  boids: {
    name: "Boids",
    config: {
      flock: {
        separationDistance: [0.05, 0, 0.4, 0.001],
        separationStrength: [0.001, 0, 0.02, 0.0001],
        alignmentDistance: [0.3, 0, 1, 0.01],
        alignmentStrength: [0.01, 0, 0.1, 0.001],
        cohesionDistance: [0.3, 0, 1, 0.01],
        cohesionStrength: [0.001, 0, 0.02, 0.0001],
      },
    },
  },
  noise: {
    name: "Noise",
    config: {
      gridSize: [4, 1, 16, 0.5],
      sharpness: [0.5, 0, 1, 0.01],
      speed: [0.2, 0, 2, 0.01],
    },
  },
  spin: {
    name: "Spin",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
} satisfies Partial<Record<TypeGpuSceneId, { name: string; config: DialConfig }>>;

export function stagePanelId(sceneId: TypeGpuSceneId): string {
  return `typegpu:${sceneId}:stage`;
}

export function scenePanelId(sceneId: TypeGpuSceneId): string {
  return `typegpu:${sceneId}`;
}
