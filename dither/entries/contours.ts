import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "contours",
  title: "Contours",
  detail: "Survey lines over drifting hills",
  category: "textures",
  dialsName: "Contours",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    lines: [14, 4, 32, 1],
    scale: [1, 0.1, 4, 0.1],
    indexEvery: [5, 0, 10, 1],
    relief: [0.5, 0, 1, 0.05],
    animate: true,
  } satisfies DialConfig,
};
