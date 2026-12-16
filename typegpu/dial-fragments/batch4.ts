import type { DialConfig } from "verx/devtools";
import type { TypeGpuSceneId } from "../scenes.ts";

/** Scene dials batch 4 — bitonic-sort.ts, matrix-multiplication.ts, slime-mold.ts, concurrent-chart.ts, jump-flood-voronoi.ts, matrix-next.ts, fluid-double-buffering.ts, jump-flood-distance.ts, slime-mold-3d.ts, lines-combinations.ts */
export const BATCH_4 = {
  bitonic: {
    name: "Bitonic",
    config: {
      cycleSeconds: [4, 0.5, 16, 0.5],
    },
  },
  slime: {
    name: "Slime",
    config: {
      moveSpeed: [50, 1, 100, 1],
      sensorAngle: [0.5, 0.1, 2, 0.05],
      sensorDistance: [15, 1, 30, 0.5],
      turnSpeed: [2, 0.5, 20, 0.5],
      evaporationRate: [0.05, 0, 0.2, 0.005],
    },
  },
  chart: {
    name: "Chart",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
  voronoi: {
    name: "Voronoi",
    config: {
      seedThreshold: [0.999, 0.95, 0.9999, 0.0001],
    },
  },
  fluid: {
    name: "Fluid",
    config: {
      intensity: [0.1, 0, 1, 0.01],
      radius: [0.01, 0.001, 0.1, 0.001],
      steps: [64, 1, 128, 1],
    },
  },
  jfa: {
    name: "JFA",
    config: {
      showInside: false,
      showOutside: true,
    },
  },
  slime3d: {
    name: "Slime 3D",
    config: {
      moveSpeed: [30, 1, 80, 1],
      sensorAngle: [0.5, 0.1, 2, 0.05],
      sensorDistance: [9, 1, 20, 0.5],
      turnSpeed: [10, 1, 30, 0.5],
      evaporationRate: [0.05, 0, 0.2, 0.005],
    },
  },
  matmul: {
    name: "Matmul",
    config: {
      firstRows: [3, 1, 6, 1],
      innerCols: [4, 1, 6, 1],
      secondCols: [2, 1, 6, 1],
      seed: [0, 0, 999, 1],
    },
  },
  "matmul-next": {
    name: "Matmul Next",
    config: {
      firstRows: [3, 1, 6, 1],
      firstCols: [4, 1, 6, 1],
      secondCols: [2, 1, 6, 1],
      seed: [0, 0, 999, 1],
    },
  },
  lines: {
    name: "Lines",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
} as const satisfies Partial<Record<TypeGpuSceneId, { name: string; config: DialConfig }>>;
