import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "fade",
  title: "Fade",
  detail: "Dithered edge into ink",
  category: "print",
  dialsName: "Fade",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    size: [240, 80, 360, 20],
    animate: false,
  } satisfies DialConfig,
};
