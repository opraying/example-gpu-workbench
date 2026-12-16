import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "metaballs",
  title: "Metaballs",
  detail: "Drifting blobs that merge and split",
  category: "textures",
  dialsName: "Metaballs",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    variant: { type: "select", options: ["solid", "rings"], default: "solid" },
    count: [5, 2, 8, 1],
    size: [1, 0.1, 3, 0.1],
    animate: true,
  } satisfies DialConfig,
};
