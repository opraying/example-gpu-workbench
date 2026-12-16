import { TYPEGPU_SCENES } from "../typegpu/scenes.ts";
import { DITHER_SCENES } from "../dither/scenes.ts";
import { THREE_SCENES } from "../three/scenes.ts";

export type TrackId = "typegpu" | "shaders" | "compose" | "dither" | "three";

type TrackInfo = {
  readonly id: TrackId;
  readonly title: string;
  readonly kicker: string;
  readonly summary: string;
  readonly countLabel: string;
  readonly accent: string;
};

/** Lightweight track list for Overview — must not import @holt/shaders. */
export const TRACKS: readonly TrackInfo[] = [
  {
    id: "typegpu",
    title: "TypeGPU",
    kicker: "holt/typegpu",
    summary: "Compute and render pipelines authored in TypeScript, drawn into GPUView.",
    countLabel: `${TYPEGPU_SCENES.length} scenes`,
    accent: "from-sky-900",
  },
  {
    id: "shaders",
    title: "Shaders",
    kicker: "@holt/shaders",
    summary: "Declarative effect components — blurs, shapes, materials, stylize.",
    countLabel: "150+ effects",
    accent: "from-violet-900",
  },
  {
    id: "compose",
    title: "Compose",
    kicker: "nested presets",
    summary: "Stacks of shader layers that show how effects nest and blend.",
    countLabel: "3 presets",
    accent: "from-emerald-900",
  },
  {
    id: "dither",
    title: "Dither",
    kicker: "dithercn",
    summary: "Ordered-dither fields ported onto TypeGPU, tuned with live controls.",
    countLabel: `${DITHER_SCENES.length} fields`,
    accent: "from-amber-900",
  },
  {
    id: "three",
    title: "Three.js",
    kicker: "three/webgpu + TSL",
    summary: "Three.js WebGPU renderer, TSL node shaders, texture loaders, and @typegpu/three.",
    countLabel: `${THREE_SCENES.length} scenes`,
    accent: "from-cyan-900",
  },
] as const;
