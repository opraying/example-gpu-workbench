// dithercn line-chart as a TypeGPU field: polyline, optional dither band, last marker.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type LineChartParams = {
  amp: number;
  waves: number;
  band: boolean;
  weight: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: LineChartParams = {
  amp: 1,
  waves: 2,
  band: true,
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
  band: d.f32,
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
  return std.clamp((wave + ripple - 0.5 + (hsh - 0.5) * 0.22) * amp + 0.5, 0.08, 0.92);
});

const vertexHalf = tgpu.fn(
  [d.f32],
  d.f32,
)((idx) => {
  "use gpu";
  return 0.06 + 0.05 * hash21(d.vec2f(idx + 0.2, 4.1));
});

export async function startLineChart(
  region: GpuRegion,
  seed: Partial<LineChartParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: LineChartParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    amp: live.amp,
    waves: live.waves,
    band: live.band ? 1 : 0,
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
      const aspect = res.x / res.y;
      const padL = 0.12;
      const padR = 0.08;
      const padB = 0.16;
      const padT = 0.08;
      const spanX = std.max(1 - padL - padR, 0.2);
      const spanY = std.max(1 - padT - padB, 0.2);
      const plotX = (uv.x - padL) / spanX;
      const plotY = (1 - uv.y - padB) / spanY;
      const inX = std.step(0, plotX) * std.step(plotX, 1);
      const inY = std.step(0, plotY) * std.step(plotY, 1);
      const inPlot = inX * inY;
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
      const half = std.mix(vertexHalf(idx), vertexHalf(idx + 1), frac);
      const inBand = std.step(ly - half, plotY) * std.step(plotY, ly + half);
      const shade = inPlot * inBand * params.$.band * 0.25;
      const gridW = 1.2 / res.y / spanY;
      const g0 = 1 - std.smoothstep(0, gridW, std.abs(plotY - 0.25));
      const g1 = 1 - std.smoothstep(0, gridW, std.abs(plotY - 0.5));
      const g2 = 1 - std.smoothstep(0, gridW, std.abs(plotY - 0.75));
      const grids = std.max(g0, std.max(g1, g2)) * inPlot * 0.16;
      const axis = (1 - std.smoothstep(0, 1.4 / res.y, std.abs(plotY))) * inX * 0.28;
      const endY = vertexY(verts, params.$.time, params.$.amp, params.$.waves);
      const px = (plotX - 1) * spanX * aspect;
      const py = (plotY - endY) * spanY;
      const rad = std.length(d.vec2f(px, py));
      const disc = 1 - std.smoothstep(0.01, 0.016, rad);
      const tone = std.max(std.max(shade, trace), std.max(grids, std.max(axis, disc)));
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-line-chart",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.amp = num(values, "amp", live.amp);
      live.waves = num(values, "waves", live.waves);
      live.band = bool(values, "band", live.band);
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
