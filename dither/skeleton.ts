import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type SkeletonAnimation = "sweep" | "pulse" | "none";

export type SkeletonParams = {
  animation: SkeletonAnimation;
  duration: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: SkeletonParams = {
  animation: "sweep",
  duration: 1.8,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "grey",
};

const Params = d.struct({
  phase: d.f32,
  cell: d.f32,
  matrix: d.f32,
  mode: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const MODE: Record<SkeletonAnimation, number> = { sweep: 0, pulse: 1, none: 2 };

const easeInOut = tgpu.fn(
  [d.f32],
  d.f32,
)((value) => {
  "use gpu";
  const rising = 4 * value * value * value;
  const u = 2 - 2 * value;
  const falling = 1 - (u * u * u) / 2;
  return std.select(falling, rising, value < 0.5);
});

export async function startSkeleton(
  region: GpuRegion,
  seed: Partial<SkeletonParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: SkeletonParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => {
    const duration = Math.max(0.2, live.duration);
    const moving = live.animate && live.animation !== "none";
    const still = live.animation === "pulse" ? 0.5 : 0.4;
    return {
      phase: moving ? (seconds / duration) % 1 : still,
      cell: live.cell,
      matrix: matrixIndex(live.matrix),
      mode: MODE[live.animation],
      levels: matrixLevels(live.matrix),
      res: d.vec2f(Math.max(1, region.width), Math.max(1, region.height)),
      paper: d.vec3f(...PAPER_RGB),
      ink: d.vec3f(...inkRgb(live.ink)),
    };
  };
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
      const rest = std.mix(0.32, 0.1, std.clamp((uv.x * res.x) / cellSize / 40, 0, 1));
      const phase = params.$.phase;
      const travel = easeInOut(std.clamp(phase / 0.8, 0, 1));
      const reach = 120 / res.x;
      const center = std.mix(-reach, 1 + reach, travel);
      const distPx = std.abs(uv.x - center) * res.x;
      const b0 = std.select(0, 0.25, distPx < 120);
      const b1 = std.select(b0, 0.375, distPx < 82);
      const b2 = std.select(b1, 0.5, distPx < 48);
      const band = std.select(b2, 0.6875, distPx < 20);
      const p0 = 0.25 * std.step(0.1, phase) * std.step(phase, 0.9);
      const p1 = 0.375 * std.step(0.22, phase) * std.step(phase, 0.78);
      const p2 = 0.5625 * std.step(0.34, phase) * std.step(phase, 0.66);
      const pulse = std.max(p0, std.max(p1, p2));
      const mode = params.$.mode;
      const moving = std.select(std.max(rest, band), std.max(rest, pulse), mode > 0.5);
      const tone = std.select(moving, rest, mode > 1.5);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-skeleton",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const animation = str(values, "animation", live.animation);
      live.animation = animation === "pulse" || animation === "none" ? animation : "sweep";
      live.duration = num(values, "duration", live.duration);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
