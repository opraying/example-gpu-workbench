import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "card",
  title: "Card",
  detail: "Rounded plate, rim, and corner glow",
  category: "interface",
  dialsName: "Card",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    radius: [0.045, 0.01, 0.12, 0.005],
    strength: [0.5, 0.1, 1, 0.05],
    reach: [0.55, 0.2, 1.2, 0.05],
    animate: true,
  } satisfies DialConfig,
};
