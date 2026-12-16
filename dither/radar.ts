import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type RadarFill = "gradient" | "dotted" | "hatched" | "solid";
export type RadarGrid = "polygon" | "circle";

export type RadarParams = {
  fill: RadarFill;
  grid: RadarGrid;
  rings: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: RadarParams = {
  fill: "gradient",
  grid: "polygon",
  rings: 4,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "blue",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  fill: d.f32,
  grid: d.f32,
  rings: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

function fillIndex(fill: RadarFill): number {
  if (fill === "dotted") return 1;
  if (fill === "hatched") return 2;
  if (fill === "solid") return 3;
  return 0;
}

const unitPolar = tgpu.fn(
  [d.f32],
  d.vec2f,
)((axis) => {
  "use gpu";
  const ang = axis * 1.0471975512;
  return d.vec2f(std.sin(ang), -std.cos(ang));
});

const axisValue = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((axis, t) => {
  "use gpu";
  const n = hash21(d.vec2f(axis + 1.7, 3.9));
  const wave = 0.5 + 0.5 * std.sin(t * 0.42 + axis * 1.17);
  return 0.24 + 0.68 * (n * 0.45 + wave * 0.55);
});

const pickVertex = tgpu.fn(
  [d.f32, d.vec2f, d.vec2f, d.vec2f, d.vec2f, d.vec2f, d.vec2f],
  d.vec2f,
)((axis, v0, v1, v2, v3, v4, v5) => {
  "use gpu";
  const a01 = std.select(v0, v1, axis > 0.5);
  const a23 = std.select(v2, v3, axis > 2.5);
  const a45 = std.select(v4, v5, axis > 4.5);
  const a03 = std.select(a01, a23, axis > 1.5);
  return std.select(a03, a45, axis > 3.5);
});

const edgeReach = tgpu.fn(
  [d.vec2f, d.vec2f, d.vec2f],
  d.f32,
)((dir, a, b) => {
  "use gpu";
  const e = b - a;
  const denom = dir.x * e.y - dir.y * e.x;
  const dnm = std.select(denom, 1e-4, std.abs(denom) < 1e-6);
  return (a.x * e.y - a.y * e.x) / dnm;
});

const pattern = tgpu.fn(
  [d.f32, d.u32, d.u32, d.f32, d.f32],
  d.f32,
)((kind, mx, my, band, outline) => {
  "use gpu";
  const dotted =
    (1 - std.step(0.5, std.mod(d.f32(my), 2))) *
    (1 - std.step(0.5, std.mod(d.f32(mx) + d.f32(my) * 0.5, 2)));
  const hatched = std.step(2.5, std.mod(d.f32(mx + my), 4));
  const gradient = 0.0625 + 0.6875 * std.pow(band, 1.4);
  const high = std.select(1, hatched, kind < 2.5);
  const mid = std.select(high, dotted, kind < 1.5);
  const fill = std.select(mid, gradient, kind < 0.5);
  return std.select(fill, 1, outline > 0.5);
});

export async function startRadar(
  region: GpuRegion,
  seed: Partial<RadarParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: RadarParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    fill: fillIndex(live.fill),
    grid: live.grid === "circle" ? 1 : 0,
    rings: Math.min(6, Math.max(2, live.rings)),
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
      const distance = std.length(p);
      const ang = std.atan2(p.x, -p.y);
      const tau = 6.28318530718;
      const turn = ang + tau * (1 - std.step(0, ang));
      const t = params.$.time;
      const grow = std.clamp(1 - std.pow(1 - std.clamp(t * 0.55, 0, 1), 3), 0, 1);
      const fit = std.min(aspect, 1);
      const radius = 0.42 * fit;
      const v0 = unitPolar(0) * axisValue(0, t) * radius * grow;
      const v1 = unitPolar(1) * axisValue(1, t) * radius * grow;
      const v2 = unitPolar(2) * axisValue(2, t) * radius * grow;
      const v3 = unitPolar(3) * axisValue(3, t) * radius * grow;
      const v4 = unitPolar(4) * axisValue(4, t) * radius * grow;
      const v5 = unitPolar(5) * axisValue(5, t) * radius * grow;
      const step = tau / 6;
      const seg = std.mod(std.floor(turn / step), 6);
      const a = pickVertex(seg, v0, v1, v2, v3, v4, v5);
      const b = pickVertex(std.mod(seg + 1, 6), v0, v1, v2, v3, v4, v5);
      const dir = d.vec2f(std.sin(turn), -std.cos(turn));
      const reach = std.max(edgeReach(dir, a, b), 0);
      const inside = std.step(distance, reach);
      const e = b - a;
      const elen = std.max(std.length(e), 1e-6);
      const across = std.abs(e.x * (p.y - a.y) - e.y * (p.x - a.x)) / elen;
      const outline = inside * std.step(across, cellSize / res.y);
      const rings = params.$.rings;
      const rawBand = (distance / std.max(radius * grow, 1e-4)) * rings;
      const bandN = std.max(1, std.floor(rawBand) + std.step(0.0001, std.fract(rawBand)));
      const band = std.clamp(bandN / rings, 0, 1);
      const fill = pattern(params.$.fill, d.u32(cell.x), d.u32(cell.y), band, outline);
      const ga = unitPolar(seg) * radius;
      const gb = unitPolar(std.mod(seg + 1, 6)) * radius;
      const polyReach = std.max(edgeReach(dir, ga, gb), 1e-4);
      const circleU = (distance / std.max(radius, 1e-4)) * rings;
      const polyU = (distance / polyReach) * rings;
      const u = std.select(polyU, circleU, params.$.grid > 0.5);
      const ringDist = std.abs(std.fract(u + 0.5) - 0.5);
      const ringLine =
        (1 - std.smoothstep(0.04, 0.12, ringDist)) * std.step(distance, radius * 1.02);
      const angOff = std.abs(std.fract(turn / step + 0.5) - 0.5);
      const spoke = (1 - std.smoothstep(0.018, 0.055, angOff)) * std.step(distance, radius);
      const d0 = std.length(p - v0);
      const d1 = std.length(p - v1);
      const d2 = std.length(p - v2);
      const d3 = std.length(p - v3);
      const d4 = std.length(p - v4);
      const d5 = std.length(p - v5);
      const nearest = std.min(d0, std.min(d1, std.min(d2, std.min(d3, std.min(d4, d5)))));
      const mark = 1 - std.smoothstep(0.006 * fit, 0.014 * fit, nearest);
      const grid = std.max(ringLine * 0.42, spoke * 0.28);
      const tone = std.max(std.max(fill * inside, grid), mark);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-radar",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const fill = str(values, "fill", live.fill);
      live.fill = fill === "dotted" || fill === "hatched" || fill === "solid" ? fill : "gradient";
      const grid = str(values, "grid", live.grid);
      live.grid = grid === "circle" ? "circle" : "polygon";
      live.rings = num(values, "rings", live.rings);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
