import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "loader",
  title: "Loader",
  detail: "Ring, dots, pulse, or bar",
  category: "interface",
  dialsName: "Loader",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    variant: { type: "select", options: ["ring", "dots", "pulse", "bar"], default: "ring" },
    speed: [1, 0.25, 2, 0.25],
    animate: true,
  } satisfies DialConfig,
};
