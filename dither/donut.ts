import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type DonutMode = "donut" | "pie";
export type DonutFill = "gradient" | "dotted" | "hatched" | "solid";

export type DonutParams = {
  mode: DonutMode;
  fill: DonutFill;
  thickness: number;
  gap: number;
  slices: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: DonutParams = {
  mode: "donut",
  fill: "gradient",
  thickness: 0.36,
  gap: 1,
  slices: 6,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "blue",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  mode: d.f32,
  fill: d.f32,
  thickness: d.f32,
  gap: d.f32,
  slices: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

function fillIndex(fill: DonutFill): number {
  if (fill === "dotted") return 1;
  if (fill === "hatched") return 2;
  if (fill === "solid") return 3;
  return 0;
}

const sliceShare = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((fi, t, count) => {
  "use gpu";
  const on = std.step(fi + 0.5, count);
  const base = 0.35 + 0.85 * hash21(d.vec2f(fi * 1.7 + 0.3, 5.9));
  const breathe = 0.08 * std.sin(t * 0.33 + fi * 1.4);
  return std.max(base + breathe, 0.05) * on;
});

const pattern = tgpu.fn(
  [d.f32, d.u32, d.u32, d.f32, d.f32, d.f32],
  d.f32,
)((kind, mx, my, depth, floorAmt, outline) => {
  "use gpu";
  const dotted =
    (1 - std.step(0.5, std.mod(d.f32(my), 2))) *
    (1 - std.step(0.5, std.mod(d.f32(mx) + d.f32(my) * 0.5, 2)));
  const hatched = std.step(2.5, std.mod(d.f32(mx + my), 4));
  const gradient = floorAmt + (1 - floorAmt) * std.pow(1 - depth, 1.4);
  const high = std.select(1, hatched, kind < 2.5);
  const mid = std.select(high, dotted, kind < 1.5);
  const fill = std.select(mid, gradient, kind < 0.5);
  return std.select(fill, 1, outline > 0.5);
});

export async function startDonut(
  region: GpuRegion,
  seed: Partial<DonutParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: DonutParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    mode: live.mode === "pie" ? 1 : 0,
    fill: fillIndex(live.fill),
    thickness: Math.min(0.9, Math.max(0.1, live.thickness)),
    gap: Math.min(3, Math.max(0, live.gap)),
    slices: Math.min(8, Math.max(3, live.slices)),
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
      const r = std.length(p);
      const ang = std.atan2(p.x, -p.y);
      const tau = 6.28318530718;
      const turn = ang + tau * (1 - std.step(0, ang));
      const t = params.$.time;
      const count = params.$.slices;
      const s0 = sliceShare(0, t, count);
      const s1 = sliceShare(1, t, count);
      const s2 = sliceShare(2, t, count);
      const s3 = sliceShare(3, t, count);
      const s4 = sliceShare(4, t, count);
      const s5 = sliceShare(5, t, count);
      const s6 = sliceShare(6, t, count);
      const s7 = sliceShare(7, t, count);
      const total = std.max(s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7, 1e-4);
      const c0 = s0 / total;
      const c1 = c0 + s1 / total;
      const c2 = c1 + s2 / total;
      const c3 = c2 + s3 / total;
      const c4 = c3 + s4 / total;
      const c5 = c4 + s5 / total;
      const c6 = c5 + s6 / total;
      const u = turn / tau;
      const index =
        std.step(c0, u) +
        std.step(c1, u) +
        std.step(c2, u) +
        std.step(c3, u) +
        std.step(c4, u) +
        std.step(c5, u) +
        std.step(c6, u);
      const fit = std.min(aspect, 1);
      const outer = 0.38 * fit;
      const ring = params.$.thickness;
      const inner = outer * (1 - ring) * (1 - params.$.mode);
      const inRing = std.step(inner, r) * (1 - std.step(outer, r));
      const sweep = std.clamp(t * 1.15, 0, tau);
      const revealed = std.step(turn, sweep);
      const d0 = std.min(u, std.abs(u - c0));
      const d1 = std.min(d0, std.abs(u - c1));
      const d2 = std.min(d1, std.abs(u - c2));
      const d3 = std.min(d2, std.abs(u - c3));
      const d4 = std.min(d3, std.abs(u - c4));
      const d5 = std.min(d4, std.abs(u - c5));
      const d6 = std.min(d5, std.abs(u - c6));
      const near = std.min(d6, 1 - u);
      const gapTurn = (params.$.gap * cellSize) / std.max(outer * res.y, 1) / tau;
      const inGap = std.step(near, gapTurn) * std.step(1.5, count);
      const cellUv = cellSize / res.y;
      const outerRim = std.step(outer - r, cellUv);
      const innerRim = std.step(r - inner, cellUv) * std.step(0.0001, inner);
      const rim = std.clamp(outerRim + innerRim, 0, 1);
      const depthFloor = std.select(0.1875, 0.375, params.$.mode > 0.5);
      const depth = std.clamp((outer - r) / std.max(outer - inner, 1e-4), 0, 1);
      const fill = pattern(params.$.fill, d.u32(cell.x), d.u32(cell.y), depth, depthFloor, rim);
      const sliceTint = 0.62 + 0.38 * hash21(d.vec2f(index + 0.4, 6.2));
      const tone = fill * sliceTint * inRing * revealed * (1 - inGap);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-donut",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const mode = str(values, "mode", live.mode);
      live.mode = mode === "pie" ? "pie" : "donut";
      const fill = str(values, "fill", live.fill);
      live.fill = fill === "dotted" || fill === "hatched" || fill === "solid" ? fill : "gradient";
      live.thickness = num(values, "thickness", live.thickness);
      live.gap = num(values, "gap", live.gap);
      live.slices = num(values, "slices", live.slices);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
