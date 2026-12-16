// dithercn cartesian frame as a TypeGPU field: left/bottom axes, y-grid, one polyline.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type CartesianParams = {
  amp: number;
  waves: number;
  weight: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: CartesianParams = {
  amp: 1,
  waves: 2,
  weight: 2,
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
  weight: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const vertexY = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((idx, t, amp, waves) => {
  "use gpu";
  const x = idx / 16;
  const freq = std.max(waves, 0.4);
  const wave = 0.5 + 0.22 * std.sin(x * 6.2831853 * freq + t * 0.35);
  const ripple = 0.08 * std.sin(x * 6.2831853 * freq * 2.15 - t * 0.22 + 1.1);
  const hsh = hash21(d.vec2f(idx + 0.37, 9.1));
  return std.clamp((wave + ripple - 0.5 + (hsh - 0.5) * 0.18) * amp + 0.5, 0.08, 0.92);
});

export async function startCartesian(
  region: GpuRegion,
  seed: Partial<CartesianParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: CartesianParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    amp: live.amp,
    waves: live.waves,
    weight: live.weight,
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
      const padL = 0.14;
      const padR = 0.08;
      const padB = 0.16;
      const padT = 0.1;
      const spanX = std.max(1 - padL - padR, 0.2);
      const spanY = std.max(1 - padT - padB, 0.2);
      const plotX = (uv.x - padL) / spanX;
      const plotY = (1 - uv.y - padB) / spanY;
      const inX = std.step(0, plotX) * std.step(plotX, 1);
      const inY = std.step(0, plotY) * std.step(plotY, 1);
      const inPlot = inX * inY;
      const axisW = 1.8 / res.y;
      const gridW = 1.15 / res.y / spanY;
      const left = (1 - std.smoothstep(0, axisW / spanX, std.abs(plotX))) * inY;
      const bottom = (1 - std.smoothstep(0, axisW / spanY, std.abs(plotY))) * inX;
      const g0 = 1 - std.smoothstep(0, gridW, std.abs(plotY - 0.25));
      const g1 = 1 - std.smoothstep(0, gridW, std.abs(plotY - 0.5));
      const g2 = 1 - std.smoothstep(0, gridW, std.abs(plotY - 0.75));
      const grids = std.max(g0, std.max(g1, g2)) * inPlot * 0.22;
      const tickW = 2.2 / res.x / spanX;
      const tickH = 0.028;
      const nearLeft = std.step(0, plotX) * std.step(plotX, 0.03);
      const t0 = 1 - std.smoothstep(0, gridW, std.abs(plotY - 0.25));
      const t1 = 1 - std.smoothstep(0, gridW, std.abs(plotY - 0.5));
      const t2 = 1 - std.smoothstep(0, gridW, std.abs(plotY - 0.75));
      const yTicks = nearLeft * std.max(t0, std.max(t1, t2));
      const nearBot = std.step(0, plotY) * std.step(plotY, tickH);
      const x0 = 1 - std.smoothstep(0, tickW, std.abs(plotX));
      const x1 = 1 - std.smoothstep(0, tickW, std.abs(plotX - 0.33));
      const x2 = 1 - std.smoothstep(0, tickW, std.abs(plotX - 0.66));
      const x3 = 1 - std.smoothstep(0, tickW, std.abs(plotX - 1));
      const xTicks = nearBot * std.max(std.max(x0, x1), std.max(x2, x3));
      const verts = 16;
      const scaled = std.clamp(plotX, 0, 0.9999) * verts;
      const idx = std.floor(scaled);
      const frac = std.fract(scaled);
      const y0 = vertexY(idx, params.$.time, params.$.amp, params.$.waves);
      const y1 = vertexY(idx + 1, params.$.time, params.$.amp, params.$.waves);
      const ly = std.mix(y0, y1, frac);
      const slope = (y1 - y0) * verts;
      const dist = std.abs(plotY - ly) / std.sqrt(1 + slope * slope);
      const stroke = std.max(params.$.weight, 0.6) / res.y / spanY;
      const trace = (1 - std.smoothstep(0, stroke, dist)) * inPlot;
      const frame = std.max(left, bottom) * 0.85;
      const ticks = std.max(yTicks, xTicks) * 0.7;
      const tone = std.max(std.max(frame, ticks), std.max(grids, trace));
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-cartesian",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.amp = num(values, "amp", live.amp);
      live.waves = num(values, "waves", live.waves);
      live.weight = num(values, "weight", live.weight);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
