import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "scroll-reveal",
  title: "Scroll reveal",
  detail: "Coarse cells resolve to fine",
  category: "images",
  dialsName: "Scroll reveal",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    progress: [0.35, 0, 1, 0.01],
    grain: [0.28, 0, 1, 0.02],
    contrast: [1.15, 0.4, 3, 0.05],
    animate: true,
  } satisfies DialConfig,
};
