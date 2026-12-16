import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "button",
  title: "Button",
  detail: "Rounded bevel, filled or outline",
  category: "interface",
  dialsName: "Button",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    variant: { type: "select", options: ["filled", "outline"], default: "filled" },
    size: [1, 0.5, 1.8, 0.05],
    radius: [0.035, 0.008, 0.08, 0.001],
    bevel: [0.4, 0.1, 0.8, 0.05],
    animate: true,
  } satisfies DialConfig,
};
