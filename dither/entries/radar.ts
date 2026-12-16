import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "radar",
  title: "Radar",
  detail: "Polygon of hashed vertices",
  category: "charts",
  dialsName: "Radar",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "blue" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 6, 1],
    fill: {
      type: "select",
      options: ["gradient", "dotted", "hatched", "solid"],
      default: "gradient",
    },
    grid: { type: "select", options: ["polygon", "circle"], default: "polygon" },
    rings: [4, 2, 6, 1],
    animate: true,
  } satisfies DialConfig,
};
