import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "globe",
  title: "Globe",
  detail: "Lit land, sea, and atmosphere",
  category: "space",
  dialsName: "Globe",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [2, 1, 8, 1],
    speed: [6, -24, 24, 1],
    tilt: [18, 0, 60, 1],
    light: [300, 0, 360, 5],
    ocean: [0.18, 0, 1, 0.02],
    animate: true,
  } satisfies DialConfig,
};
