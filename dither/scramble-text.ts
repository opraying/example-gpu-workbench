// dithercn scramble-text as a TypeGPU field: 5x7 slots start as noise blocks, settle to copy.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { COPY_SLOTS, glyphBit, packCodes } from "./glyphs.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type ScrambleTextParams = {
  copy: string;
  speed: number;
  rate: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: ScrambleTextParams = {
  copy: "HOLT",
  speed: 1,
  rate: 8,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  speed: d.f32,
  rate: d.f32,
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

export async function startScrambleText(
  region: GpuRegion,
  seed: Partial<ScrambleTextParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: ScrambleTextParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 0.7,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    speed: live.speed,
    rate: live.rate,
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
      const cells = res / cellSize;
      const wordW = std.max(params.$.copyLen * 6 - 1, 1);
      const unit = std.max(1, std.floor(std.min(cells.x / (wordW + 9), cells.y / 14)));
      const origin = (cells - d.vec2f(wordW, 7) * unit) * 0.5;
      const local = (cell - origin) / unit;
      const slot = std.floor(local.x / 6);
      const gx = std.floor(std.mod(local.x, 6));
      const gy = std.floor(local.y);
      const inSlot = span(slot, 0, params.$.copyLen - 1) * span(gx, 0, 4) * span(gy, 0, 6);
      const cycle = std.fract(params.$.time * params.$.speed * 0.18);
      const stagger = 1.12 / std.max(params.$.copyLen, 1);
      const progress = std.clamp((cycle * 1.7 - slot * stagger) / 0.7, 0, 1);
      const u = 1 - progress;
      const eased = 1 - u * u * u;
      const tick = std.floor(params.$.time * params.$.rate);
      const rnd = hash21(d.vec2f(gx + slot * 13.1, gy + tick * 0.17 + 4.2));
      const block = std.step(0.45, rnd);
      const code = params.$.codes[d.u32(std.clamp(slot, 0, 7))];
      const glyph = glyphBit(code, gx, gy);
      const tone = std.mix(block, glyph, eased) * inSlot;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "scramble-text",
    dispose: () => host.dispose(),
    tune(values) {
      live.copy = str(values, "copy", live.copy);
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.speed = num(values, "speed", live.speed);
      live.rate = num(values, "rate", live.rate);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
