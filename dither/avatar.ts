// dithercn avatar as a TypeGPU field: 5x5 mirrored face over a lit disc.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type AvatarParams = {
  seed: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: AvatarParams = {
  seed: 7,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "blue",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  seed: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const blockTone = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((seed, gx, gy) => {
  "use gpu";
  const mx = std.select(gx, 4 - gx, gx > 2.5);
  const near = 1 - std.length(d.vec2f(mx - 2, gy - 2)) / 2.828427;
  const r1 = hash21(d.vec2f(seed * 0.137 + mx * 13.1, gy * 7.7 + seed * 0.059));
  const r2 = hash21(d.vec2f(seed * 0.271 + mx * 5.9, gy * 11.3 + seed * 0.083));
  const gated = std.step(0.05, near) * std.step(r1, 0.3 + 0.75 * near);
  const tone = std.select(0.5, 1, r2 < 0.25 + 0.6 * near);
  return gated * tone;
});

const faceTone = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((seed, gx, gy) => {
  "use gpu";
  const inGrid = std.step(0, gx) * std.step(gx, 4.5) * std.step(0, gy) * std.step(gy, 4.5);
  const raw = blockTone(seed, gx, gy);
  const c0 = std.step(0.01, blockTone(seed, 2, 0));
  const c1 = std.step(0.01, blockTone(seed, 2, 1));
  const c2 = std.step(0.01, blockTone(seed, 2, 2));
  const c3 = std.step(0.01, blockTone(seed, 2, 3));
  const c4 = std.step(0.01, blockTone(seed, 2, 4));
  const spine = c0 + c1 + c2 + c3 + c4;
  const forced =
    std.step(spine, 1.5) * std.step(0.5, gy) * std.step(gy, 3.5) * std.step(std.abs(gx - 2), 0.5);
  return inGrid * std.max(raw, forced);
});

export async function startAvatar(
  region: GpuRegion,
  seed: Partial<AvatarParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: AvatarParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    seed: live.seed,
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
      const fit = 0.42 * std.min(aspect, 1);
      const p = d.vec2f((uv.x - 0.5) * aspect, uv.y - 0.5);
      const local = (p / fit) * 0.5 + d.vec2f(0.5, 0.5);
      const cx = local.x * 8;
      const cy = local.y * 8;
      const gx = std.floor(cx - 1.5);
      const gy = std.floor(cy - 1.5);
      const nx = (cx - 4) / 4;
      const ny = (cy - 4) / 4;
      const inCircle = std.step(std.length(d.vec2f(nx, ny)), 1);
      const light = 1 - std.length(d.vec2f(nx + 0.45, ny + 0.45)) / 1.6;
      const breathe = 1 + 0.03 * std.sin(params.$.time * 0.5);
      const disc = 0.26 * std.pow(std.max(light, 0), 1.3) * breathe;
      const face = faceTone(params.$.seed, gx, gy);
      const tone = std.max(face, disc * (1 - std.step(0.01, face))) * inCircle;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-avatar",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.seed = num(values, "seed", live.seed);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
