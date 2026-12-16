import type { DialConfig } from "verx/devtools";
import type { TypeGpuSceneId } from "../scenes.ts";

/** Scene dials batch 3 — disco.ts, game-of-life.ts, function-visualizer.ts, area-light.ts, box-raytracing.ts, simple-shadow.ts, xor-centrifuge.ts, xor-runner.ts */
export const BATCH_3 = {
  disco: {
    name: "Disco",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
  life: {
    name: "Life",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
  "fn-viz": {
    name: "Fn Viz",
    config: {
      lineWidth: [0.01, 0.002, 0.05, 0.001],
    },
  },
  "area-light": {
    name: "Area Light",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
  "box-rt": {
    name: "Box RT",
    config: {
      rotationSpeed: [1.2, 0, 4, 0.05],
    },
  },
  shadow: {
    name: "Shadow",
    config: {
      speed: [0.55, 0, 2, 0.01],
      shadowOnly: false,
      lightDepth: false,
    },
  },
  xor: {
    name: "Xor",
    config: {
      bigStrips: [10, 1, 30, 0.5],
      smallStrips: [5, 1, 20, 0.5],
      dollyZoom: [0.2, 0, 1, 0.01],
      speed: [1, 0, 4, 0.05],
    },
  },
  runner: {
    name: "Runner",
    config: {
      travelSpeed: [0.6, 0, 2, 0.01],
    },
  },
} as const satisfies Partial<Record<TypeGpuSceneId, { name: string; config: DialConfig }>>;
