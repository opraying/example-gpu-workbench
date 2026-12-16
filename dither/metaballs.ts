import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type MetaballsVariant = "solid" | "rings";

export type MetaballsParams = {
  variant: MetaballsVariant;
  count: number;
  size: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: MetaballsParams = {
  variant: "solid",
  count: 5,
  size: 1,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  count: d.f32,
  mode: d.f32,
  size: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const blob = tgpu.fn(
  [d.vec2f, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((p, aspect, unit, t, fi, count, size) => {
  "use gpu";
  const active = std.step(fi + 0.5, count);
  const seed = fi * 1.618;
  const centre = d.vec2f(
    aspect * (0.5 + 0.3 * std.sin(t * (0.05 + 0.017 * fi) + seed * 2.3)),
    0.5 + 0.34 * std.sin(t * (0.07 + 0.013 * fi) + seed * 3.1),
  );
  const radius = unit * size * (0.14 + 0.06 * std.fract(seed * 7.3));
  const delta = p - centre;
  return ((radius * radius) / std.max(std.dot(delta, delta), 1e-5)) * active;
});

const metaballsSum = tgpu.fn(
  [d.vec2f, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((p, aspect, unit, t, count, size) => {
  "use gpu";
  const b0 = blob(p, aspect, unit, t, 0, count, size);
  const b1 = blob(p, aspect, unit, t, 1, count, size);
  const b2 = blob(p, aspect, unit, t, 2, count, size);
  const b3 = blob(p, aspect, unit, t, 3, count, size);
  const b4 = blob(p, aspect, unit, t, 4, count, size);
  const b5 = blob(p, aspect, unit, t, 5, count, size);
  const b6 = blob(p, aspect, unit, t, 6, count, size);
  const b7 = blob(p, aspect, unit, t, 7, count, size);
  return b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
});

export async function startMetaballs(
  region: GpuRegion,
  seed: Partial<MetaballsParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: MetaballsParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 20,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    count: Math.min(8, Math.max(2, live.count)),
    mode: live.variant === "rings" ? 1 : 0,
    size: Math.max(0.1, live.size),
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
      const p = d.vec2f(uv.x * aspect, uv.y);
      const unit = std.min(aspect, 1);
      const t = params.$.time;
      const count = params.$.count;
      const size = params.$.size;
      const f = metaballsSum(p, aspect, unit, t, count, size);
      const cellStep = 1 / res.y;
      const hx = metaballsSum(p + d.vec2f(cellStep, 0), aspect, unit, t, count, size);
      const hy = metaballsSum(p + d.vec2f(0, cellStep), aspect, unit, t, count, size);
      const h = std.log(std.max(f, 1e-8)) * 0.693147;
      const hxLog = std.log(std.max(hx, 1e-8)) * 0.693147;
      const hyLog = std.log(std.max(hy, 1e-8)) * 0.693147;
      const ringCount = 3.2;
      const v = h * ringCount + t * 0.12;
      const offset = std.abs(std.fract(v + 0.5) - 0.5);
      const perCell = std.max(std.length(d.vec2f(hxLog - h, hyLog - h)) * ringCount, 1e-4);
      const line = 1 - std.smoothstep(0.3, 1.3, offset / perCell);
      const insideR = std.smoothstep(0.85, 1.15, f);
      const fade = std.smoothstep(0.08, 0.6, f);
      const rings = std.max(line * std.mix(0.45, 1, insideR) * fade, insideR * 0.14);
      const insideS = std.smoothstep(0.92, 1.08, f);
      const core = std.mix(0.55, 0.95, std.smoothstep(1, 3.5, f));
      const halo = 0.24 * std.smoothstep(0.5, 1, f);
      const solid = std.mix(halo, core, insideS);
      const tone = std.select(solid, rings, params.$.mode > 0.5);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-metaballs",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const variant = str(values, "variant", live.variant);
      live.variant = variant === "rings" ? "rings" : "solid";
      live.count = num(values, "count", live.count);
      live.size = num(values, "size", live.size);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
