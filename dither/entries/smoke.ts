import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "smoke",
  title: "Smoke",
  detail: "Billows thinning as they rise",
  category: "atmosphere",
  dialsName: "Smoke",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    scale: [1, 0.4, 2.5, 0.1],
    height: [0.8, 0, 1, 0.05],
    wind: [0.2, -1, 1, 0.1],
    density: [1, 0, 1.5, 0.05],
    animate: true,
  } satisfies DialConfig,
};
