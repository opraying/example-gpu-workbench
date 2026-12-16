import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "mesh",
  title: "Mesh",
  detail: "Drifting colour blobs",
  category: "backgrounds",
  dialsName: "Mesh",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "blue-noise" },
    cell: [3, 1, 8, 1],
    blobs: [4, 3, 5, 1],
    size: [0.6, 0.3, 1, 0.05],
    animate: true,
  } satisfies DialConfig,
};
