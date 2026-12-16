import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type RetroGridParams = {
  horizon: number;
  sun: number;
  columns: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: RetroGridParams = {
  horizon: 0.42,
  sun: 0.4,
  columns: 12,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  horizon: d.f32,
  sun: d.f32,
  columns: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const retroLine = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((v, vx, vy) => {
  "use gpu";
  const offset = std.abs(std.fract(v + 0.5) - 0.5);
  const perCell = std.max(std.length(d.vec2f(vx - v, vy - v)), 1e-4);
  const line = 1 - std.smoothstep(0.35, 1.1, offset / perCell);
  return line * (1 - std.smoothstep(0.2, 0.45, perCell));
});

const retroFloor = tgpu.fn(
  [d.vec2f, d.f32, d.f32, d.f32, d.f32],
  d.vec2f,
)((uv, aspect, t, horizon, columns) => {
  "use gpu";
  const below = std.max(horizon - uv.y, 1e-4) / std.max(horizon, 1e-3);
  const depth = 1 / below;
  const across = ((uv.x - 0.5) * aspect * depth * columns) / 1.6;
  const rows = (1.5 * horizon * columns) / 1.6;
  return d.vec2f(across, depth * rows + t * 0.35);
});

export async function startRetroGrid(
  region: GpuRegion,
  seed: Partial<RetroGridParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: RetroGridParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 3,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    horizon: Math.min(0.95, Math.max(0.05, live.horizon)),
    sun: Math.min(1, Math.max(0, live.sun)),
    columns: Math.max(2, live.columns),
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
      const t = params.$.time;
      const horizon = params.$.horizon;
      const columns = params.$.columns;
      const cellStep = d.vec2f(1 / res.x, 1 / res.y);
      const g = retroFloor(uv, aspect, t, horizon, columns);
      const gx = retroFloor(uv + d.vec2f(cellStep.x, 0), aspect, t, horizon, columns);
      const gy = retroFloor(uv + d.vec2f(0, cellStep.y), aspect, t, horizon, columns);
      const lines = std.max(retroLine(g.x, gx.x, gy.x), retroLine(g.y, gx.y, gy.y));
      const near = (horizon - uv.y) / std.max(horizon, 1e-3);
      const haze = std.exp(-near * 14) * 0.4;
      const glareX = (uv.x - 0.5) * aspect * 2.6;
      const glare =
        std.exp(-glareX * glareX) * std.exp(-near * 5) * 0.25 * std.step(0.001, params.$.sun);
      const floorTone = std.max(
        lines * std.mix(0.6, 1, std.smoothstep(0, 0.6, near)),
        haze + glare,
      );
      const floorEdge = std.max(
        floorTone,
        (1 - std.smoothstep(0, 1.6, (horizon - uv.y) * res.y)) * 0.95,
      );
      const above = uv.y - horizon;
      const sky = std.exp(-above * 28) * 0.3;
      const r = params.$.sun * 0.5;
      const c = d.vec2f((uv.x - 0.5) * aspect, uv.y - (horizon + r * 0.2));
      const dist = std.length(c);
      const disc = 1 - std.smoothstep(r - 1.2 / res.y, r, dist);
      const body = std.mix(0.62, 1, std.smoothstep(-r, r, c.y));
      const k = std.clamp((r * 0.6 - c.y) / (r * 0.85), 0, 1);
      const bands = std.fract((c.y / std.max(r, 1e-4)) * 6 + t * 0.08);
      const cut = std.step(bands, k * 0.6) * std.step(0.0001, k);
      const glow = std.exp((-std.max(dist - r, 0) * 9) / std.max(r * 2, 0.2)) * 0.4;
      const sunTone =
        std.max(disc * body * (1 - cut), glow * (1 - disc)) * std.step(0.001, params.$.sun);
      const skyTone = std.max(sky, sunTone);
      const tone = std.clamp(std.select(skyTone, std.clamp(floorEdge, 0, 1), uv.y < horizon), 0, 1);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-retro-grid",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.horizon = num(values, "horizon", live.horizon);
      live.sun = num(values, "sun", live.sun);
      live.columns = num(values, "columns", live.columns);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
