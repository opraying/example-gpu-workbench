import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "dissolve-text",
  title: "Dissolve text",
  detail: "Bayer reveal left to right",
  category: "text",
  dialsName: "Dissolve text",
  config: {
    copy: { type: "text", default: "HOLT" },
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    speed: [1, 0.25, 3, 0.25],
    level: [0.85, 0.2, 1, 0.05],
    animate: true,
  } satisfies DialConfig,
};
