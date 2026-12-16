import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "marquee",
  title: "Marquee",
  detail: "Scrolling H marks, dithered ends",
  category: "images",
  dialsName: "Marquee",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [2, 1, 8, 1],
    size: [0.22, 0.1, 0.45, 0.01],
    speed: [0.18, 0, 0.8, 0.02],
    fade: [0.14, 0, 0.4, 0.02],
    animate: true,
  } satisfies DialConfig,
};
