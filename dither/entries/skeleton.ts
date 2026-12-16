import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "skeleton",
  title: "Skeleton",
  detail: "Sweeping Bayer band / pulse",
  category: "interface",
  dialsName: "Skeleton",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "grey" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    animation: { type: "select", options: ["sweep", "pulse", "none"], default: "sweep" },
    duration: [1.8, 1, 4, 0.2],
    animate: true,
  } satisfies DialConfig,
};
