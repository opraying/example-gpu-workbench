import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "stat-card",
  title: "Stat card",
  detail: "5x7 digits over a sine area trend",
  category: "charts",
  dialsName: "Stat card",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    radius: [0.04, 0.01, 0.1, 0.005],
    speed: [0.25, 0.05, 1.5, 0.05],
    amp: [1, 0.3, 1.6, 0.05],
    level: [0.55, 0.2, 1, 0.05],
    animate: true,
  } satisfies DialConfig,
};
