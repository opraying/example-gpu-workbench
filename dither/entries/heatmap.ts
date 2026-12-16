import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "heatmap",
  title: "Heatmap",
  detail: "Calendar squares of hashed activity",
  category: "charts",
  dialsName: "Heatmap",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "green" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 6, 1],
    weeks: [20, 8, 40, 1],
    steps: [4, 2, 6, 1],
    animate: true,
  } satisfies DialConfig,
};
