import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "line-chart",
  title: "Line chart",
  detail: "Polyline, dither band, last marker",
  category: "charts",
  dialsName: "Line chart",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    amp: [1, 0.3, 1.6, 0.05],
    waves: [2, 0.5, 5, 0.1],
    band: true,
    weight: [2, 1, 6, 0.25],
    animate: true,
  } satisfies DialConfig,
};
