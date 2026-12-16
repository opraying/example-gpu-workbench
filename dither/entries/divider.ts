import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "divider",
  title: "Divider",
  detail: "Horizontal fade-out rule",
  category: "interface",
  dialsName: "Divider",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    fade: [0.6, 0, 1, 0.05],
    strength: [0.6, 0, 1, 0.05],
    thickness: [10, 1, 40, 1],
    animate: false,
  } satisfies DialConfig,
};
