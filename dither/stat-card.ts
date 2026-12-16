// dithercn stat-card as a TypeGPU field: rounded plate, 5x7 digits, sine area trend.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type StatCardParams = {
  radius: number;
  speed: number;
  amp: number;
  level: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: StatCardParams = {
  radius: 0.04,
  speed: 0.25,
  amp: 1,
  level: 0.55,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  radius: d.f32,
  speed: d.f32,
  amp: d.f32,
  level: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const sdRoundBox = tgpu.fn(
  [d.vec2f, d.vec2f, d.f32],
  d.f32,
)((p, b, r) => {
  "use gpu";
  const q = d.vec2f(std.abs(p.x) - b.x + r, std.abs(p.y) - b.y + r);
  return std.length(d.vec2f(std.max(q.x, 0), std.max(q.y, 0))) + std.min(std.max(q.x, q.y), 0) - r;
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

const seriesY = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((x, t, amp) => {
  "use gpu";
  const a = 0.5 + 0.22 * std.sin(x * 6.2831853 * 1.6 + t * 0.35);
  const b = 0.12 * std.sin(x * 6.2831853 * 3.1 - t * 0.22 + 1.1);
  return std.clamp((a + b - 0.5) * amp + 0.5, 0.08, 0.92);
});

export async function startStatCard(
  region: GpuRegion,
  seed: Partial<StatCardParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: StatCardParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 9.92,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    radius: live.radius,
    speed: live.speed,
    amp: live.amp,
    level: live.level,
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
      const p = d.vec2f((uv.x - 0.5) * aspect, uv.y - 0.5);
      const half = d.vec2f(0.34 * std.min(aspect, 1.15), 0.3);
      const corner = std.max(params.$.radius, 0.001);
      const dist = sdRoundBox(p, half, corner);
      const inside = std.step(dist, 0);
      const rimW = (1.4 * cellSize) / res.y;
      const rim = std.step(-rimW, dist) * inside;
      const plate = 0.07 * inside;
      const unit = half.y * 0.055;
      const origin = d.vec2f(-8.5 * unit, -half.y * 0.72);
      const local = (p - origin) / unit;
      const slot = std.floor(local.x / 6);
      const gx = std.floor(std.mod(local.x, 6));
      const gy = local.y;
      const inWord = span(slot, 0, 2) * span(gx, 0, 4) * span(gy, 0, 6);
      const n = std.floor(std.mod(params.$.time * params.$.speed * 10, 1000));
      const ones = std.mod(n, 10);
      const tens = std.mod(std.floor(n / 10), 10);
      const hund = std.mod(std.floor(n / 100), 10);
      const mid = std.select(hund, tens, slot > 0.5);
      const digit = std.select(mid, ones, slot > 1.5);
      const glyphs = digitBit(digit, gx, gy) * inWord * inside;
      const trendTop = half.y * 0.12;
      const inTrend = std.step(trendTop, p.y) * inside;
      const tx = std.clamp((p.x + half.x * 0.92) / std.max(1.84 * half.x, 0.001), 0, 1);
      const spanY = std.max(half.y - trendTop, 0.04);
      const ty = (half.y - p.y) / spanY;
      const ly = seriesY(tx, params.$.time, params.$.amp);
      const dx = 1.5 / res.x / std.max(1.84 * half.x, 0.2);
      const ly2 = seriesY(tx + dx, params.$.time, params.$.amp);
      const slope = (ly2 - ly) / std.max(dx, 1e-5);
      const lineDist = std.abs(ty - ly) / std.sqrt(1 + slope * slope);
      const stroke = 2 / res.y / spanY;
      const line = (1 - std.smoothstep(0, stroke, lineDist)) * inTrend;
      const under = inTrend * std.step(0, ty) * std.step(ty, ly);
      const depth = ly - ty;
      const share =
        0.25 +
        0.2 * std.step(depth, 0.45) +
        0.2 * std.step(depth, 0.25) +
        0.2 * std.step(depth, 0.1);
      const fill = under * params.$.level * share;
      const tone = std.max(std.max(plate, glyphs), std.max(std.max(fill, line), rim * 0.85));
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-stat-card",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.radius = num(values, "radius", live.radius);
      live.speed = num(values, "speed", live.speed);
      live.amp = num(values, "amp", live.amp);
      live.level = num(values, "level", live.level);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
