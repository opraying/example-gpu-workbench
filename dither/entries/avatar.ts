import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "avatar",
  title: "Avatar",
  detail: "Mirrored 5x5 face over a lit disc",
  category: "interface",
  dialsName: "Avatar",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "blue" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    seed: [7, 1, 64, 1],
    animate: true,
  } satisfies DialConfig,
};
