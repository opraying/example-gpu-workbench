import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "dither-text",
  title: "Dither text",
  detail: "5x7 HOLT, gradient or noise fill",
  category: "text",
  dialsName: "Dither text",
  config: {
    copy: { type: "text", default: "HOLT" },
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    fill: { type: "select", options: ["gradient", "noise"], default: "gradient" },
    dense: [1, 0.2, 1, 0.05],
    sparse: [0.4, 0, 1, 0.05],
    scale: [3, 0.5, 8, 0.1],
    animate: true,
  } satisfies DialConfig,
};
