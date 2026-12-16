import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "dither-image",
  title: "Dither image",
  detail: "Synthetic photo, ordered dither",
  category: "images",
  dialsName: "Dither image",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    grain: [0.28, 0, 1, 0.02],
    contrast: [1.15, 0.4, 3, 0.05],
  } satisfies DialConfig,
};
