// dithercn 404 as a TypeGPU field: 5x7 block digits with print and sweep.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type NotFoundParams = {
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: NotFoundParams = {
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const STILL = 1.1 + 5.5 * 0.7;

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const glyph4 = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((x, y) => {
  "use gpu";
  const inG = std.step(0, x) * std.step(x, 4.5) * std.step(0, y) * std.step(y, 6.5);
  const left = std.step(std.abs(x), 0.5) * std.step(y, 3.5);
  const right = std.step(std.abs(x - 4), 0.5);
  const bar = std.step(std.abs(y - 3), 0.5);
  return inG * std.max(left, std.max(right, bar));
});

const glyph0 = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((x, y) => {
  "use gpu";
  const inG = std.step(0, x) * std.step(x, 4.5) * std.step(0, y) * std.step(y, 6.5);
  const top = std.step(std.abs(y), 0.5) * std.step(0.5, x) * std.step(x, 3.5);
  const bot = std.step(std.abs(y - 6), 0.5) * std.step(0.5, x) * std.step(x, 3.5);
  const left = std.step(std.abs(x), 0.5) * std.step(0.5, y) * std.step(y, 5.5);
  const right = std.step(std.abs(x - 4), 0.5) * std.step(0.5, y) * std.step(y, 5.5);
  return inG * std.max(std.max(top, bot), std.max(left, right));
});

const glyph404 = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((gx, gy) => {
  "use gpu";
  return std.max(glyph4(gx, gy), std.max(glyph0(gx - 6, gy), glyph4(gx - 12, gy)));
});

export async function startNotFound(
  region: GpuRegion,
  seed: Partial<NotFoundParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: NotFoundParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : STILL,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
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
      const unit = (0.8 * std.min(aspect, 1)) / 17;
      const gx = std.floor(p.x / unit + 8.5);
      const gy = std.floor(p.y / unit + 3.5);
      const on = glyph404(gx, gy);
      const above = glyph404(gx, gy - 1);
      const lit = 1 - above;
      const shade = std.mix(0.95 - 0.4 * (gy / 6), 1, lit);
      const clock = params.$.time;
      const printed = std.clamp(clock / 1.1, 0, 1);
      const phase = (clock - 1.1) / 5.5;
      const along = std.fract(std.max(phase, 0)) * 1.8 - 0.3;
      const span = 17 + 7 * 0.7;
      const band = std.max(1 - std.abs((gx + gy * 0.7) / span - along) / 0.12, 0);
      const glow = band * std.step(0, phase) * std.step(along, 1.3);
      const tone = (shade + 0.45 * glow) * printed * on;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-not-found",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
