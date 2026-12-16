import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "horizon",
  title: "Horizon",
  detail: "Lit rim, aurora, and stars",
  category: "space",
  dialsName: "Horizon",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    horizon: [0.28, 0, 0.95, 0.01],
    curve: [0.6, 0, 1, 0.05],
    glow: [1, 0, 1, 0.05],
    aurora: [1, 0, 1, 0.05],
    stars: [1, 0, 3, 0.25],
    animate: true,
  } satisfies DialConfig,
};
