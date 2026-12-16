// dithercn dither-text as a TypeGPU field: 5x7 copy, gradient/noise fill inside glyphs.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, fbm, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { COPY_SLOTS, glyphBit, packCodes } from "./glyphs.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type DitherTextFill = "gradient" | "noise";

export type DitherTextParams = {
  copy: string;
  fill: DitherTextFill;
  dense: number;
  sparse: number;
  scale: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: DitherTextParams = {
  copy: "HOLT",
  fill: "gradient",
  dense: 1,
  sparse: 0.4,
  scale: 3,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  fill: d.f32,
  dense: d.f32,
  sparse: d.f32,
  scale: d.f32,
  levels: d.f32,
  copyLen: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
  codes: d.arrayOf(d.f32, 8),
});

const span = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((a, lo, hi) => {
  "use gpu";
  return std.step(lo, a) * std.step(a, hi);
});

export async function startDitherText(
  region: GpuRegion,
  seed: Partial<DitherTextParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: DitherTextParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    fill: live.fill === "noise" ? 1 : 0,
    dense: live.dense,
    sparse: live.sparse,
    scale: live.scale,
    levels: matrixLevels(live.matrix),
    copyLen: Math.min(COPY_SLOTS, live.copy.length),
    res: d.vec2f(Math.max(1, region.width), Math.max(1, region.height)),
    paper: d.vec3f(...PAPER_RGB),
    ink: d.vec3f(...inkRgb(live.ink)),
    codes: packCodes(live.copy),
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
      const cells = res / cellSize;
      const wordW = std.max(params.$.copyLen * 6 - 1, 1);
      const unit = std.max(1, std.floor(std.min(cells.x / (wordW + 9), cells.y / 14)));
      const origin = (cells - d.vec2f(wordW, 7) * unit) * 0.5;
      const local = (cell - origin) / unit;
      const slot = std.floor(local.x / 6);
      const gx = std.floor(std.mod(local.x, 6));
      const gy = std.floor(local.y);
      const inWord = span(slot, 0, params.$.copyLen - 1) * span(local.y, 0, 6.999);
      const code = params.$.codes[d.u32(std.clamp(slot, 0, 7))];
      const glyph = glyphBit(code, gx, gy) * inWord;
      const t = params.$.time;
      const along = gy / 6;
      const drift = fbm(d.vec2f(uv.x * 1.6 + t * 0.07, uv.y * 1.6 - t * 0.04)) - 0.5;
      const gradient = std.mix(
        params.$.dense,
        params.$.sparse,
        std.clamp(along + drift * 0.28, 0, 1),
      );
      const n = fbm(d.vec2f(uv.x * params.$.scale - t * 0.09, uv.y * params.$.scale + t * 0.06));
      const noise = std.mix(params.$.dense, params.$.sparse, std.clamp((n - 0.22) / 0.56, 0, 1));
      const field = std.select(gradient, noise, params.$.fill > 0.5);
      const tone = field * glyph;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-text",
    dispose: () => host.dispose(),
    tune(values) {
      live.copy = str(values, "copy", live.copy);
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const fill = str(values, "fill", live.fill);
      live.fill = fill === "noise" ? "noise" : "gradient";
      live.dense = num(values, "dense", live.dense);
      live.sparse = num(values, "sparse", live.sparse);
      live.scale = num(values, "scale", live.scale);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
