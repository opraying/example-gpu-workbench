import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "../matrices.ts";
import { DITHER_COLOR_NAMES } from "../palette.ts";

export const ENTRY = {
  id: "uptime",
  title: "Uptime",
  detail: "Status blocks from hashed days",
  category: "charts",
  dialsName: "Uptime",
  config: {
    ink: { type: "select", options: [...DITHER_COLOR_NAMES], default: "green" },
    matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer4" },
    cell: [2, 1, 4, 1],
    fill: {
      type: "select",
      options: ["gradient", "dotted", "hatched", "solid"],
      default: "gradient",
    },
    days: [48, 24, 90, 1],
    animate: true,
  } satisfies DialConfig,
};
