import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "retro-grid",
  title: "Retro grid",
  detail: "Perspective floor under a striped sun",
  category: "backgrounds",
  dialsName: "Retro grid",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    horizon: [0.42, 0.2, 0.8, 0.02],
    sun: [0.4, 0, 0.6, 0.02],
    columns: [12, 2, 24, 1],
    animate: true,
  } satisfies DialConfig,
};
