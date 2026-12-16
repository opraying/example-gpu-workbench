import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "empty",
  title: "Empty",
  detail: "Box, search, folder, or planet",
  category: "interface",
  dialsName: "Empty",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [3, 1, 8, 1],
    variant: { type: "select", options: ["box", "search", "folder", "planet"], default: "box" },
    animate: true,
  } satisfies DialConfig,
};
