import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type HeatmapParams = {
  weeks: number;
  steps: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: HeatmapParams = {
  weeks: 20,
  steps: 4,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "green",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  weeks: d.f32,
  steps: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const cellValue = tgpu.fn(
  [d.vec2f, d.f32],
  d.f32,
)((id, t) => {
  "use gpu";
  const n = hash21(id + d.vec2f(9.1, 2.4));
  const week = 0.55 + 0.45 * std.sin(id.x * 0.28 + t * 0.21);
  const weekday = std.step(0.5, id.y) * (1 - std.step(5.5, id.y));
  const spike = std.smoothstep(0.82, 0.98, hash21(id + d.vec2f(4.4, 1.8)));
  return std.clamp(n * week * std.mix(0.22, 1, weekday) + spike * 0.35, 0, 1);
});

export async function startHeatmap(
  region: GpuRegion,
  seed: Partial<HeatmapParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: HeatmapParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    weeks: Math.min(40, Math.max(8, live.weeks)),
    steps: Math.min(6, Math.max(2, live.steps)),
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
      const cols = params.$.weeks;
      const rows = 7;
      const pitch = 5;
      const origin = d.vec2f(
        (res.x / cellSize - cols * pitch) * 0.5,
        (res.y / cellSize - rows * pitch) * 0.5,
      );
      const local = cell - origin;
      const col = std.floor(local.x / pitch);
      const row = std.floor(local.y / pitch);
      const fx = std.mod(local.x, pitch);
      const fy = std.mod(local.y, pitch);
      const inSquare = std.step(fx, 3.5) * std.step(fy, 3.5);
      const inBounds =
        std.step(0, col) * std.step(col + 0.5, cols) * std.step(0, row) * std.step(row + 0.5, rows);
      const t = params.$.time;
      const span = cols + rows * 0.8;
      const reveal = std.clamp(t * 0.35, 0, 1);
      const shown = std.step((col + row * 0.8) / span, reveal);
      const value = cellValue(d.vec2f(col, row), t);
      const steps = params.$.steps;
      const bucket = std.min(steps, std.floor(value * steps) + std.step(0.0001, value));
      const fill = bucket / steps;
      const backing = 0.08;
      const tone = std.max(backing, fill) * inSquare * inBounds * shown;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-heatmap",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.weeks = num(values, "weeks", live.weeks);
      live.steps = num(values, "steps", live.steps);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
