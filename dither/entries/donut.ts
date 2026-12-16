import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "donut",
  title: "Donut",
  detail: "Ring of hashed slices",
  category: "charts",
  dialsName: "Donut",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "blue" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 6, 1],
    mode: { type: "select", options: ["donut", "pie"], default: "donut" },
    fill: {
      type: "select",
      options: ["gradient", "dotted", "hatched", "solid"],
      default: "gradient",
    },
    thickness: [0.36, 0.1, 0.9, 0.02],
    gap: [1, 0, 3, 1],
    slices: [6, 3, 8, 1],
    animate: true,
  } satisfies DialConfig,
};
