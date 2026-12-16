import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "scramble-text",
  title: "Scramble text",
  detail: "Random blocks settle into HOLT",
  category: "text",
  dialsName: "Scramble text",
  config: {
    copy: { type: "text", default: "HOLT" },
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    speed: [1, 0.25, 3, 0.25],
    rate: [8, 1, 20, 1],
    animate: true,
  } satisfies DialConfig,
};
