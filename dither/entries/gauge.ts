import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "gauge",
  title: "Gauge",
  detail: "Arc blocks with a solid head",
  category: "charts",
  dialsName: "Gauge",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    value: [68, 0, 100, 1],
    variant: { type: "select", options: ["half", "dial", "ring"], default: "half" },
    segments: [28, 8, 64, 1],
    animate: true,
  } satisfies DialConfig,
};
