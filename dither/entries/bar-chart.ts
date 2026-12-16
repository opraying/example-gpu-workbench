import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "bar-chart",
  title: "Bar chart",
  detail: "Hashed columns with solid caps",
  category: "charts",
  dialsName: "Bar chart",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    bars: [10, 4, 24, 1],
    amp: [1, 0.3, 1.5, 0.05],
    level: [0.75, 0.2, 1, 0.05],
    animate: true,
  } satisfies DialConfig,
};
