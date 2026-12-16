// dithercn sparkline as a TypeGPU field: a thin scrolling series with a latest-dot.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type SparklineParams = {
  amp: number;
  level: number;
  dot: boolean;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: SparklineParams = {
  amp: 1,
  level: 0.5,
  dot: true,
  cell: 2,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  amp: d.f32,
  level: d.f32,
  marker: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const sparkY = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((x, t, amp) => {
  "use gpu";
  const a = std.sin(x * 6.2831853 * 1.8 - t * 0.55);
  const b = 0.45 * std.sin(x * 6.2831853 * 3.6 + t * 0.31 + 0.7);
  const c = 0.18 * std.sin(x * 6.2831853 * 7.1 - t * 0.8 + 1.4);
  return std.clamp(0.5 + amp * 0.36 * (a * 0.55 + b + c), 0.08, 0.92);
});

export async function startSparkline(
  region: GpuRegion,
  seed: Partial<SparklineParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: SparklineParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    amp: live.amp,
    level: live.level,
    marker: live.dot ? 1 : 0,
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
      const padX = 0.08;
      const padY = 0.38;
      const plotX = (uv.x - padX) / (1 - 2 * padX);
      const plotY = (1 - uv.y - padY) / (1 - 2 * padY);
      const inX = std.step(0, plotX) * std.step(plotX, 1);
      const inY = std.step(0, plotY) * std.step(plotY, 1);
      const ly = sparkY(plotX, params.$.time, params.$.amp);
      const dx = 1.5 / res.x / std.max(1 - 2 * padX, 0.2);
      const ly2 = sparkY(plotX + dx, params.$.time, params.$.amp);
      const slope = (ly2 - ly) / std.max(dx, 1e-5);
      const dist = std.abs(plotY - ly) / std.sqrt(1 + slope * slope);
      const stroke = 1.6 / res.y / std.max(1 - 2 * padY, 0.2);
      const line = (1 - std.smoothstep(0, stroke, dist)) * inX * inY;
      const under = inX * inY * std.step(0, plotY) * std.step(plotY, ly);
      const near = 1 - std.smoothstep(0, 0.3, ly - plotY);
      const fill = under * params.$.level * std.mix(0.35, 1, near);
      const endY = sparkY(1, params.$.time, params.$.amp);
      const px = (plotX - 1) * (1 - 2 * padX) * aspect;
      const py = (plotY - endY) * (1 - 2 * padY);
      const rad = std.length(d.vec2f(px, py));
      const disc = (1 - std.smoothstep(0.012, 0.02, rad)) * params.$.marker;
      const tone = std.max(std.max(fill, line), disc);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-sparkline",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.amp = num(values, "amp", live.amp);
      live.level = num(values, "level", live.level);
      live.dot = bool(values, "dot", live.dot);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
