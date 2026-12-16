import type { DialConfig } from "verx/devtools";
import type { TypeGpuSceneId } from "../scenes.ts";

/** Scene dials batch 2 — rendering/simple/react scenes + triangle-gl, texture-gl, wind, circles */
export const BATCH_2 = {
  boxes: {
    name: "Two Boxes",
    config: {
      orbitSpeed: [0.35, 0, 2, 0.01],
      spinSpeed: [0.6, 0, 4, 0.05],
    },
  },
  oklab: {
    name: "Oklab",
    config: {
      hueSpeed: [0.5, 0, 2, 0.01],
      alpha: [0.05, 0, 1, 0.01],
      autoHue: true,
      hue: [0, 0, 6.283, 0.01],
    },
  },
  vaporrave: {
    name: "Vaporrave",
    config: {
      glowIntensity: [0.14, 0, 1, 0.01],
      sphereSpeed: [1, 0, 4, 0.05],
      floorSpeed: [0.25, 0, 2, 0.01],
    },
  },
  shift: {
    name: "Shift",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
  smoky: {
    name: "Smoky",
    config: {
      intensity: [2, 0, 8, 0.1],
      sharpness: [4.5, 1, 10, 0.1],
      distortion: [0.05, 0, 0.3, 0.005],
      polarCoords: false,
      speed: [1, 0, 4, 0.05],
    },
  },
  "ray-march": {
    name: "Ray March",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
  "triangle-gl": {
    name: "Triangle GL",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
  "texture-gl": {
    name: "Texture GL",
    config: {
      speed: [1, 0, 4, 0.05],
      warpFreq: [18, 1, 36, 0.5],
      warpAmount: [0.12, 0, 0.4, 0.01],
      lensStrength: [0.18, 0, 0.5, 0.01],
    },
  },
  wind: {
    name: "Wind",
    config: {
      stepSize: [0.008, 0.001, 0.05, 0.001],
    },
  },
  circles: {
    name: "Circles",
    config: {
      speed: [1, 0, 4, 0.05],
    },
  },
} as const satisfies Partial<Record<TypeGpuSceneId, { name: string; config: DialConfig }>>;
