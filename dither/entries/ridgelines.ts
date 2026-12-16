import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "ridgelines",
  title: "Ridgelines",
  detail: "Stacked pulsar ridges, back to front",
  category: "textures",
  dialsName: "Ridgelines",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    lines: [32, 12, 56, 1],
    amplitude: [1, 0, 2, 0.1],
    spread: [0.5, 0.1, 1, 0.05],
    shade: [0.25, 0, 0.5, 0.05],
    animate: true,
  } satisfies DialConfig,
};
