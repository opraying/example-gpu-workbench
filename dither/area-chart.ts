// dithercn area-chart as a TypeGPU field: one sine series, line over dither fill.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type AreaChartParams = {
  amp: number;
  waves: number;
  level: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: AreaChartParams = {
  amp: 1,
  waves: 2,
  level: 0.625,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  amp: d.f32,
  waves: d.f32,
  level: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const seriesY = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((x, t, amp, waves) => {
  "use gpu";
  const f = std.max(waves, 0.4);
  const a = 0.5 + 0.2 * std.sin(x * 6.2831853 * f + t * 0.35);
  const b = 0.14 * std.sin(x * 6.2831853 * f * 2.15 - t * 0.22 + 1.1);
  const c = 0.06 * std.sin(x * 6.2831853 * f * 4.4 + t * 0.51 + 0.4);
  return std.clamp((a + b + c - 0.5) * amp + 0.5, 0.04, 0.96);
});

export async function startAreaChart(
  region: GpuRegion,
  seed: Partial<AreaChartParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: AreaChartParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    amp: live.amp,
    waves: live.waves,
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
      const pad = 0.12;
      const plotX = (uv.x - pad) / (1 - 2 * pad);
      const plotY = (1 - uv.y - pad) / (1 - 2 * pad);
      const inX = std.step(0, plotX) * std.step(plotX, 1);
      const inY = std.step(0, plotY) * std.step(plotY, 1);
      const ly = seriesY(plotX, params.$.time, params.$.amp, params.$.waves);
      const dx = 1.5 / res.x / std.max(1 - 2 * pad, 0.2);
      const ly2 = seriesY(plotX + dx, params.$.time, params.$.amp, params.$.waves);
      const slope = (ly2 - ly) / std.max(dx, 1e-5);
      const dist = std.abs(plotY - ly) / std.sqrt(1 + slope * slope);
      const stroke = 2.2 / res.y / std.max(1 - 2 * pad, 0.2);
      const line = (1 - std.smoothstep(0, stroke, dist)) * inX * inY;
      const under = inX * inY * std.step(0, plotY) * std.step(plotY, ly);
      const depth = ly - plotY;
      const share =
        0.2 +
        0.15 * std.step(depth, 0.6) +
        0.15 * std.step(depth, 0.4) +
        0.15 * std.step(depth, 0.25) +
        0.15 * std.step(depth, 0.13) +
        0.2 * std.step(depth, 0.05);
      const fill = under * params.$.level * share;
      const axis = inX * inY * (1 - std.smoothstep(0, 1.4 / res.y, std.abs(plotY))) * 0.22;
      const tone = std.max(std.max(fill, line), axis);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-area-chart",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.amp = num(values, "amp", live.amp);
      live.waves = num(values, "waves", live.waves);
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
