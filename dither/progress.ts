import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type ProgressParams = {
  amount: number;
  indeterminate: boolean;
  segments: number;
  thickness: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: ProgressParams = {
  amount: 0.62,
  indeterminate: false,
  segments: 0,
  thickness: 20,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "blue",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  amount: d.f32,
  mode: d.f32,
  segments: d.f32,
  thickness: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const easeInOut = tgpu.fn(
  [d.f32],
  d.f32,
)((value) => {
  "use gpu";
  const rising = 4 * value * value * value;
  const u = 2 - 2 * value;
  const falling = 1 - (u * u * u) / 2;
  return std.select(falling, rising, value < 0.5);
});

const fillRun = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((u, left, right, cellPx) => {
  "use gpu";
  const inside = std.step(left, u) * std.step(u, right);
  const behind = (right - u) / std.max(cellPx, 0.0001);
  const fade = std.mix(0.3125, 1, std.clamp(1 - behind / 36, 0, 1));
  const cap = std.step(behind, 1);
  return std.max(fade, cap) * inside;
});

export async function startProgress(
  region: GpuRegion,
  seed: Partial<ProgressParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: ProgressParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 0.85,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    amount: live.amount,
    mode: live.indeterminate ? 1 : 0,
    segments: live.segments,
    thickness: live.thickness,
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
      const cellU = cellSize / res.x;
      const half = (params.$.thickness * cellSize * 0.5) / res.y;
      const inBar = std.step(std.abs(uv.y - 0.5), half);
      const segs = std.max(params.$.segments, 1);
      const pitch = (1 + cellU) / segs;
      const inTile = std.fract(uv.x / pitch) * pitch;
      const gap = std.step(pitch - cellU, inTile);
      const mask = std.select(1, 1 - gap, params.$.segments > 1.5);
      const det = fillRun(uv.x, 0, std.clamp(params.$.amount, 0, 1), cellU);
      const travel = easeInOut(std.fract(params.$.time / 1.7));
      const left = std.mix(-0.34, 1, travel);
      const ind = fillRun(uv.x, left, left + 0.34, cellU);
      const run = std.select(det, ind, params.$.mode > 0.5);
      const tone = std.max(0.16, run) * inBar * mask;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-progress",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.amount = num(values, "amount", live.amount);
      live.indeterminate = bool(values, "indeterminate", live.indeterminate);
      live.segments = num(values, "segments", live.segments);
      live.thickness = num(values, "thickness", live.thickness);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
