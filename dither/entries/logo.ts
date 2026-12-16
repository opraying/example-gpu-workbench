import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "logo",
  title: "Logo",
  detail: "H mark, solid rim, dither fill",
  category: "images",
  dialsName: "Logo",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [2, 1, 8, 1],
    size: [0.72, 0.3, 1.2, 0.02],
    base: [0.3, 0, 1, 0.05],
    animate: true,
  } satisfies DialConfig,
};
