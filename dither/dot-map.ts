import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openLandDither, present, type DitherProgram } from "./host.ts";

export type DotMapParams = {
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: DotMapParams = {
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const quadPoint = tgpu.fn(
  [d.f32, d.vec2f, d.vec2f, d.vec2f],
  d.vec2f,
)((t, a, c, b) => {
  "use gpu";
  const s = 1 - t;
  return a * (s * s) + c * (2 * s * t) + b * (t * t);
});

const distSeg = tgpu.fn(
  [d.vec2f, d.vec2f, d.vec2f],
  d.f32,
)((p, a, b) => {
  "use gpu";
  const ab = b - a;
  const t = std.clamp(std.dot(p - a, ab) / std.max(std.dot(ab, ab), 1e-8), 0, 1);
  return std.length(p - a - ab * t);
});

const markerPulse = tgpu.fn(
  [d.vec2f, d.vec2f, d.f32, d.f32],
  d.f32,
)((cellPos, at, phase, moving) => {
  "use gpu";
  const dist = std.length(cellPos - at);
  const core = std.step(dist, 0.85);
  const ringR = 0.6 + phase * 2.8;
  const ring = (1 - phase) * (1 - std.smoothstep(0, 0.45, std.abs(dist - ringR))) * moving;
  return std.max(core, ring);
});

export async function startDotMap(
  region: GpuRegion,
  seed: Partial<DotMapParams> = {},
): Promise<DitherProgram> {
  const host = await openLandDither(region);
  const layout = host.layout as {
    readonly $: { readonly blue: readonly number[]; readonly land: readonly number[] };
  };
  const live: DotMapParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 0,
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
      const px = input.uv * res;
      const cell = std.floor(px / cellSize);
      const local = px / cellSize - cell - 0.5;
      const uv = ((cell + 0.5) * cellSize) / res;
      const lonDeg = uv.x * 360 - 180;
      const latDeg = 90 - uv.y * 180;
      const col = d.u32(std.clamp(std.floor(std.fract((lonDeg + 180) / 360) * 480), 0, 479));
      const row = d.u32(
        std.clamp(std.floor(((90 - std.clamp(latDeg, -90, 90)) / 180) * 240), 0, 239),
      );
      const idx = row * d.u32(480) + col;
      const word = layout.$.land[idx / d.u32(32)];
      const on = d.f32((word >> (idx % d.u32(32))) % d.u32(2));
      const inDot = std.step(std.max(std.abs(local.x), std.abs(local.y)), 0.32);
      const land = on * inDot;
      const a = d.vec2f((-74 + 180) / 360, (90 - 40) / 180);
      const b = d.vec2f((0 + 180) / 360, (90 - 51) / 180);
      const mid = (a + b) * 0.5;
      const lift = std.length(b - a) * 0.32;
      const c = d.vec2f(mid.x, mid.y - lift);
      const q0 = quadPoint(0, a, c, b);
      const q1 = quadPoint(0.125, a, c, b);
      const q2 = quadPoint(0.25, a, c, b);
      const q3 = quadPoint(0.375, a, c, b);
      const q4 = quadPoint(0.5, a, c, b);
      const q5 = quadPoint(0.625, a, c, b);
      const q6 = quadPoint(0.75, a, c, b);
      const q7 = quadPoint(0.875, a, c, b);
      const q8 = quadPoint(1, a, c, b);
      const pix = uv * res;
      const d0 = distSeg(pix, q0 * res, q1 * res);
      const d1 = distSeg(pix, q1 * res, q2 * res);
      const d2 = distSeg(pix, q2 * res, q3 * res);
      const d3 = distSeg(pix, q3 * res, q4 * res);
      const d4 = distSeg(pix, q4 * res, q5 * res);
      const d5 = distSeg(pix, q5 * res, q6 * res);
      const d6 = distSeg(pix, q6 * res, q7 * res);
      const d7 = distSeg(pix, q7 * res, q8 * res);
      const arcDist = std.min(
        std.min(std.min(d0, d1), std.min(d2, d3)),
        std.min(std.min(d4, d5), std.min(d6, d7)),
      );
      const arc = std.step(arcDist, 0.55 * cellSize);
      const moving = std.step(0.0001, params.$.time);
      const phase0 = std.fract(params.$.time / 2.8);
      const phase1 = std.fract(params.$.time / 2.8 + 0.53);
      const cellPos = d.vec2f(cell.x + 0.5, cell.y + 0.5);
      const m0 = markerPulse(cellPos, (a * res) / cellSize, phase0, moving);
      const m1 = markerPulse(cellPos, (b * res) / cellSize, phase1, moving);
      const tone = std.max(land, std.max(arc, std.max(m0, m1)));
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-dot-map",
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
