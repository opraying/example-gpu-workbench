import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "orb",
  title: "Orb",
  detail: "Breathing lit sphere",
  category: "space",
  dialsName: "Orb",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer8" },
    cell: [3, 1, 6, 1],
    size: [0.26, 0.12, 0.48, 0.02],
    morph: [1, 0, 2.5, 0.25],
    lean: [1, 0, 2, 0.25],
    glow: [0.5, 0, 1, 0.05],
    animate: true,
  } satisfies DialConfig,
};
