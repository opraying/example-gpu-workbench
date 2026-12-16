// dithercn dither-number as a TypeGPU field: three 5x7 digits, fract(time) rolls each place.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type DitherNumberParams = {
  value: number;
  speed: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DIGITS = 3;

const DEFAULTS: DitherNumberParams = {
  value: 0,
  speed: 0.4,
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
  value: d.f32,
  animate: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const span = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((a, lo, hi) => {
  "use gpu";
  return std.step(lo, a) * std.step(a, hi);
});

const pickRow = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((r0, r1, r2, r3, r4, r5, r6, gy) => {
  "use gpu";
  const a = std.select(r0, r1, gy > 0.5);
  const b = std.select(a, r2, gy > 1.5);
  const c = std.select(b, r3, gy > 2.5);
  const e = std.select(c, r4, gy > 3.5);
  const f = std.select(e, r5, gy > 4.5);
  return std.select(f, r6, gy > 5.5);
});

const digitRow = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((digit, gy) => {
  "use gpu";
  const row0 = pickRow(14, 17, 17, 17, 17, 17, 14, gy);
  const row1 = pickRow(4, 12, 4, 4, 4, 4, 14, gy);
  const row2 = pickRow(14, 17, 1, 6, 8, 16, 31, gy);
  const row3 = pickRow(14, 17, 1, 14, 1, 17, 14, gy);
  const row4 = pickRow(17, 17, 17, 31, 1, 1, 1, gy);
  const row5 = pickRow(31, 16, 16, 30, 1, 17, 14, gy);
  const row6 = pickRow(14, 16, 16, 30, 17, 17, 14, gy);
  const row7 = pickRow(31, 1, 2, 4, 8, 8, 8, gy);
  const row8 = pickRow(14, 17, 17, 14, 17, 17, 14, gy);
  const row9 = pickRow(14, 17, 17, 15, 1, 17, 14, gy);
  const a = std.select(row0, row1, digit > 0.5);
  const b = std.select(a, row2, digit > 1.5);
  const c = std.select(b, row3, digit > 2.5);
  const e = std.select(c, row4, digit > 3.5);
  const f = std.select(e, row5, digit > 4.5);
  const g = std.select(f, row6, digit > 5.5);
  const h = std.select(g, row7, digit > 6.5);
  const i = std.select(h, row8, digit > 7.5);
  return std.select(i, row9, digit > 8.5);
});

const rowBit = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((row, gx) => {
  "use gpu";
  const shift = std.pow(d.f32(2), d.f32(4) - gx);
  return std.step(0.5, std.mod(std.floor(row / shift + 0.001), 2));
});

const digitBit = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((digit, gx, gy) => {
  "use gpu";
  const ix = std.floor(gx + 0.0001);
  const iy = std.floor(gy + 0.0001);
  return rowBit(digitRow(digit, iy), ix) * span(ix, 0, 4) * span(iy, 0, 6);
});

export async function startDitherNumber(
  region: GpuRegion,
  seed: Partial<DitherNumberParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: DitherNumberParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4.2,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    speed: live.speed,
    value: live.value,
    animate: live.animate ? 1 : 0,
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
      const cells = res / cellSize;
      const places = d.f32(DIGITS);
      const unit = std.max(1, std.floor(std.min(cells.x / 26, cells.y / 16)));
      const origin = (cells - d.vec2f(places * 6 - 1, 7) * unit) * 0.5;
      const local = (cell - origin) / unit;
      const slot = std.floor(local.x / 6);
      const gx = std.floor(std.mod(local.x, 6));
      const gy = local.y;
      const inWord = span(slot, 0, places - 1) * span(gx, 0, 4);
      const phase = std.fract(params.$.time * params.$.speed + (2 - slot) * 0.33);
      const digitF = phase * 10;
      const cur = std.floor(digitF);
      const frac = std.fract(digitF);
      const nxt = std.mod(cur + 1, 10);
      const shifted = gy + frac * 8;
      const onA = digitBit(cur, gx, shifted);
      const onB = digitBit(nxt, gx, shifted - 8);
      const rolled = std.max(onA, onB);
      const held = std.clamp(std.floor(params.$.value + 0.5), 0, 999);
      const hundreds = std.floor(held / 100);
      const tens = std.floor(std.mod(held, 100) / 10);
      const ones = std.mod(held, 10);
      const stillDigit = std.select(std.select(hundreds, tens, slot > 0.5), ones, slot > 1.5);
      const still = digitBit(stillDigit, gx, gy);
      const tone = std.select(still, rolled, params.$.animate > 0.5) * inWord;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-number",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.speed = num(values, "speed", live.speed);
      live.value = num(values, "value", live.value);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
