import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "sparkline",
  title: "Sparkline",
  detail: "Thin trend with a latest-dot",
  category: "charts",
  dialsName: "Sparkline",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [2, 1, 6, 1],
    amp: [1, 0.3, 1.6, 0.05],
    level: [0.5, 0.15, 1, 0.05],
    dot: true,
    animate: true,
  } satisfies DialConfig,
};
