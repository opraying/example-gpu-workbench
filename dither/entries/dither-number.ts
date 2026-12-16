import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "dither-number",
  title: "Dither number",
  detail: "Three rolling 5x7 digits",
  category: "text",
  dialsName: "Dither number",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    speed: [0.4, 0.05, 2, 0.05],
    value: [0, 0, 999, 1],
    animate: true,
  } satisfies DialConfig,
};
