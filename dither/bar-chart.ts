// dithercn bar-chart as a TypeGPU field: hashed/sine columns with a solid cap.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type BarChartParams = {
  bars: number;
  amp: number;
  level: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: BarChartParams = {
  bars: 10,
  amp: 1,
  level: 0.75,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  bars: d.f32,
  amp: d.f32,
  level: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const barHeight = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((idx, t, amp) => {
  "use gpu";
  const wave = 0.5 + 0.5 * std.sin(idx * 1.37 + t * 0.42);
  const hsh = hash21(d.vec2f(idx + 0.37, 9.1));
  const wobble = 0.5 + 0.5 * std.sin(idx * 0.55 + t * 0.19);
  return std.clamp(0.14 + amp * (0.34 * wave + 0.4 * hsh + 0.12 * wobble), 0.06, 0.96);
});

export async function startBarChart(
  region: GpuRegion,
  seed: Partial<BarChartParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: BarChartParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    bars: Math.max(2, live.bars),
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
      const pad = 0.12;
      const plotX = (uv.x - pad) / (1 - 2 * pad);
      const plotY = (1 - uv.y - pad) / (1 - 2 * pad);
      const inPlot =
        std.step(0, plotX) * std.step(plotX, 1) * std.step(0, plotY) * std.step(plotY, 1);
      const count = std.max(params.$.bars, 2);
      const idx = std.floor(std.clamp(plotX, 0, 0.9999) * count);
      const local = std.fract(std.clamp(plotX, 0, 0.9999) * count);
      const inCol = std.step(0.16, local) * std.step(local, 0.84);
      const peak = barHeight(idx, params.$.time, params.$.amp);
      const body = inPlot * inCol * std.step(0, plotY) * std.step(plotY, peak);
      const fromTop = peak - plotY;
      const fadeT = std.clamp(fromTop / 0.7, 0, 1);
      const bodyTone = std.mix(params.$.level, 0.125, fadeT);
      const capH = 3 / res.y / std.max(1 - 2 * pad, 0.2);
      const cap = body * std.step(peak - capH, plotY);
      const last = std.step(count - 1.01, idx);
      const axis =
        inPlot * std.step(plotX, 1) * (1 - std.smoothstep(0, 1.4 / res.y, std.abs(plotY))) * 0.28;
      const tone = std.max(std.max(body * bodyTone, cap), std.max(last * body * 0.92, axis));
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-bar-chart",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.bars = num(values, "bars", live.bars);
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
