import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type UptimeFill = "gradient" | "dotted" | "hatched" | "solid";

export type UptimeParams = {
  fill: UptimeFill;
  days: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: UptimeParams = {
  fill: "gradient",
  days: 48,
  cell: 2,
  matrix: "bayer4",
  animate: true,
  ink: "green",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  fill: d.f32,
  days: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

function fillIndex(fill: UptimeFill): number {
  if (fill === "dotted") return 1;
  if (fill === "hatched") return 2;
  if (fill === "solid") return 3;
  return 0;
}

const upPattern = tgpu.fn(
  [d.f32, d.u32, d.u32, d.f32],
  d.f32,
)((kind, mx, my, depth) => {
  "use gpu";
  const dotted =
    (1 - std.step(0.5, std.mod(d.f32(my), 2))) *
    (1 - std.step(0.5, std.mod(d.f32(mx) + d.f32(my) * 0.5, 2)));
  const hatched = std.step(2.5, std.mod(d.f32(mx + my), 4));
  const gradient = std.mix(1, 0.5, std.clamp(depth, 0, 1));
  const high = std.select(1, hatched, kind < 2.5);
  const mid = std.select(high, dotted, kind < 1.5);
  return std.select(mid, gradient, kind < 0.5);
});

export async function startUptime(
  region: GpuRegion,
  seed: Partial<UptimeParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: UptimeParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    fill: fillIndex(live.fill),
    days: Math.min(90, Math.max(24, live.days)),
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
      const days = params.$.days;
      const pitch = 4;
      const barH = 14;
      const originX = (res.x / cellSize - days * pitch) * 0.5;
      const originY = (res.y / cellSize - barH) * 0.5;
      const local = cell - d.vec2f(originX, originY);
      const ix = std.floor(local.x / pitch);
      const fx = std.mod(local.x, pitch);
      const inBar = std.step(fx, 2.5) * std.step(0, local.y) * std.step(local.y, barH - 0.5);
      const inBounds = std.step(0, ix) * std.step(ix + 0.5, days);
      const t = params.$.time;
      const shown = std.step(ix, days * std.clamp(t * 0.4, 0, 1));
      const h = hash21(d.vec2f(ix, 11.3));
      const none = 1 - std.step(0.05, h);
      const down = std.step(0.93, h);
      const degraded = std.step(0.82, h) * (1 - down) * (1 - none);
      const up = (1 - none) * (1 - down) * (1 - degraded);
      const depth = local.y / barH;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const dotted =
        (1 - std.step(0.5, std.mod(d.f32(my), 2))) *
        (1 - std.step(0.5, std.mod(d.f32(mx) + d.f32(my) * 0.5, 2)));
      const hatched = std.step(2.5, std.mod(d.f32(mx + my), 4));
      const upFill = upPattern(params.$.fill, mx, my, depth);
      const status = none * dotted + down * 1 + degraded * hatched + up * upFill;
      const baseline =
        0.12 *
        std.step(std.abs(local.y + 1), 0.5) *
        inBounds *
        std.step(0, local.x) *
        std.step(local.x, days * pitch);
      const tone = std.max(status * inBar * inBounds * shown, baseline);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-uptime",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const fill = str(values, "fill", live.fill);
      live.fill = fill === "dotted" || fill === "hatched" || fill === "solid" ? fill : "gradient";
      live.days = num(values, "days", live.days);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
