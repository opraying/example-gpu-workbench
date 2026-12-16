// dithercn NoiseField (smoke / ridges / contours / marble) as a TypeGPU field.

import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, fbm, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type NoiseVariant = "smoke" | "ridges" | "contours" | "marble";

export type NoiseParams = {
  variant: NoiseVariant;
  scale: number;
  warp: number;
  contrast: number;
  coverage: number;
  intensity: number;
  bands: number;
  angle: number;
  flow: number;
  invert: boolean;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

export const NOISE_DEFAULTS: NoiseParams = {
  variant: "smoke",
  scale: 1.3,
  warp: 1.7,
  contrast: 1.2,
  coverage: 0,
  intensity: 0.9,
  bands: 8,
  angle: 90,
  flow: 1,
  invert: false,
  cell: 3,
  matrix: "bayer8",
  animate: true,
  ink: "ink",
};

export interface NoiseProgram extends DitherProgram {
  readonly kind: "dither-noise";
}

const VARIANT = { smoke: 0, ridges: 1, contours: 2, marble: 3 } as const;

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  variant: d.f32,
  scale: d.f32,
  warp: d.f32,
  contrast: d.f32,
  coverage: d.f32,
  intensity: d.f32,
  bands: d.f32,
  angle: d.f32,
  flow: d.f32,
  flipTone: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startNoise(
  region: GpuRegion,
  seed: Partial<NoiseParams> = {},
): Promise<NoiseProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: NoiseParams = { ...NOISE_DEFAULTS, ...seed };

  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    variant: VARIANT[live.variant],
    scale: live.scale,
    warp: live.warp,
    contrast: live.contrast,
    coverage: live.coverage,
    intensity: live.intensity,
    bands: live.bands,
    angle: live.angle,
    flow: live.flow,
    flipTone: live.invert ? 1 : 0,
    levels: matrixLevels(live.matrix),
    res: d.vec2f(Math.max(1, region.width), Math.max(1, region.height)),
    paper: d.vec3f(...PAPER_RGB),
    ink: d.vec3f(...inkRgb(live.ink)),
  });

  const paramsBuffer = host.root.createBuffer(Params, pack(0)).$usage("uniform");
  const params = paramsBuffer.as("uniform");
  const pipeline = host.root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: (input) => {
      "use gpu";
      const res = params.$.res;
      const cellSize = std.max(params.$.cell, 1);
      const cell = std.floor((input.uv * res) / cellSize);
      const uv = ((cell + 0.5) * cellSize) / res;
      const aspect = res.x / res.y;
      const a = params.$.angle * 0.017453292519943295;
      const drift = d.vec2f(std.cos(a), std.sin(a)) * params.$.time * 0.05 * params.$.flow;
      const p = d.vec2f(uv.x * aspect, uv.y) * params.$.scale;
      const q = d.vec2f(fbm(p - drift), fbm(p + d.vec2f(5.2, 1.3) - drift * 0.8));
      const w = p + q * params.$.warp - drift * 0.6;
      const smoke = fbm(w);
      const ridges = std.pow(1 - std.abs(smoke * 2 - 1), 1.4);
      const ring = std.abs(std.fract(smoke * params.$.bands) - 0.5);
      const contours = std.max(std.smoothstep(0.38, 0.47, ring), smoke * smoke * 0.2);
      const s = std.sin(std.dot(w, d.vec2f(0.35, 1)) * params.$.bands * 2.4 + fbm(w * 0.7) * 2.5);
      const marble = 0.5 + 0.5 * s;
      const mid = std.select(contours, ridges, params.$.variant < 1.5);
      const nSmoke = std.select(mid, smoke, params.$.variant < 0.5);
      const n0 = std.select(nSmoke, marble, params.$.variant > 2.5);
      const shaped = std.clamp((n0 - 0.5 + params.$.coverage) * params.$.contrast + 0.5, 0, 1);
      const n1 = shaped * shaped * (3 - 2 * shaped);
      const n2 = std.mix(n1, 1 - n1, params.$.flipTone);
      const tone = n2 * params.$.intensity;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });

  return {
    kind: "dither-noise",
    dispose: () => host.dispose(),
    tune(values) {
      const variant = str(values, "variant", live.variant);
      live.variant =
        variant === "ridges" || variant === "contours" || variant === "marble" ? variant : "smoke";
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer4" || matrix === "blue-noise" ? matrix : "bayer8";
      live.scale = num(values, "scale", live.scale);
      live.warp = num(values, "warp", live.warp);
      live.contrast = num(values, "contrast", live.contrast);
      live.coverage = num(values, "coverage", live.coverage);
      live.intensity = num(values, "intensity", live.intensity);
      live.bands = num(values, "bands", live.bands);
      live.angle = num(values, "angle", live.angle);
      live.flow = num(values, "flow", live.flow);
      live.cell = num(values, "cell", live.cell);
      live.invert = bool(values, "invert", live.invert);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
