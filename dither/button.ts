// dithercn dither-button as a TypeGPU field: centred rounded bevel, filled or outline.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type ButtonVariant = "filled" | "outline";

export type ButtonParams = {
  variant: ButtonVariant;
  size: number;
  radius: number;
  bevel: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: ButtonParams = {
  variant: "filled",
  size: 1,
  radius: 0.035,
  bevel: 0.4,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  form: d.f32,
  size: d.f32,
  radius: d.f32,
  bevel: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const sdRoundBox = tgpu.fn(
  [d.vec2f, d.vec2f, d.f32],
  d.f32,
)((p, b, r) => {
  "use gpu";
  const q = d.vec2f(std.abs(p.x) - b.x + r, std.abs(p.y) - b.y + r);
  return std.length(d.vec2f(std.max(q.x, 0), std.max(q.y, 0))) + std.min(std.max(q.x, q.y), 0) - r;
});

export async function startButton(
  region: GpuRegion,
  seed: Partial<ButtonParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: ButtonParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 0,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    form: live.variant === "outline" ? 1 : 0,
    size: live.size,
    radius: live.radius,
    bevel: live.bevel,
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
      const scale = std.max(params.$.size, 0.25);
      const half = d.vec2f(0.26, 0.075) * scale;
      const corner = std.max(params.$.radius, 0.001);
      const dist = sdRoundBox(p, half, corner);
      const inside = std.step(dist, 0);
      const rimW = (1.8 * cellSize) / res.y;
      const rim = std.step(-rimW, dist) * inside;
      const localY = std.clamp((p.y + half.y) / std.max(2 * half.y, 0.0001), 0, 1);
      const bevel = std.max(params.$.bevel, 0.06);
      const hi = std.clamp(1 - localY / std.max(bevel * 0.4, 0.05), 0, 1);
      const sh = std.clamp((localY - (1 - bevel)) / bevel, 0, 1);
      const pulse = 1 + 0.03 * std.sin(params.$.time * 0.7);
      const face = std.clamp(0.58 * pulse - hi * 0.42 + sh * 0.3, 0, 1) * inside;
      const filled = std.max(face, rim * 0.95);
      const tone = std.select(filled, rim, params.$.form > 0.5);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-button",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const variant = str(values, "variant", live.variant);
      live.variant = variant === "outline" ? "outline" : "filled";
      live.size = num(values, "size", live.size);
      live.radius = num(values, "radius", live.radius);
      live.bevel = num(values, "bevel", live.bevel);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
