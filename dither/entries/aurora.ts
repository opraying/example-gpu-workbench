import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "aurora",
  title: "Aurora",
  detail: "Swaying curtains of light",
  category: "atmosphere",
  dialsName: "Aurora",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer8" },
    cell: [3, 1, 8, 1],
    curtains: [3, 1, 6, 1],
    height: [0.42, 0.1, 0.8, 0.02],
    spread: [0.11, 0, 0.3, 0.01],
    sway: [1, 0, 3, 0.25],
    turbulence: [0.6, 0, 2, 0.1],
    rays: [8, 2, 20, 1],
    length: [0.45, 0, 1, 0.05],
    glow: [0.9, 0, 2, 0.1],
    tilt: [0, -30, 30, 1],
    drift: [0, -2, 2, 0.25],
    direction: { type: "select", options: ["up", "down"], default: "up" },
    mask: { type: "select", options: ["none", "top", "bottom", "edges"], default: "none" },
    animate: true,
  } satisfies DialConfig,
};
