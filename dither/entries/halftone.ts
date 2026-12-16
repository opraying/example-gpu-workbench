import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "halftone",
  title: "Halftone",
  detail: "Rotated print dots from a source",
  category: "print",
  dialsName: "Halftone",
  config: {
    source: { type: "select", options: ["noise", "radial", "linear"], default: "noise" },
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "blue" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    size: [10, 5, 24, 1],
    angle: [45, 0, 90, 5],
    intensity: [0.9, 0.3, 1, 0.05],
    drift: [1, 0, 4, 0.5],
    animate: true,
  } satisfies DialConfig,
};
