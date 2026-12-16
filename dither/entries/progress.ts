import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "progress",
  title: "Progress",
  detail: "Horizontal dither bar",
  category: "interface",
  dialsName: "Progress",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "blue" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    amount: [0.62, 0, 1, 0.01],
    thickness: [20, 2, 80, 1],
    segments: [0, 0, 24, 1],
    indeterminate: false,
    animate: true,
  } satisfies DialConfig,
};
