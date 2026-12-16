// dithercn dither-card as a TypeGPU field: rounded plate, rim, corner spotlight.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type CardParams = {
  radius: number;
  strength: number;
  reach: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: CardParams = {
  radius: 0.045,
  strength: 0.5,
  reach: 0.55,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  radius: d.f32,
  strength: d.f32,
  reach: d.f32,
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

export async function startCard(
  region: GpuRegion,
  seed: Partial<CardParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: CardParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 0,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    radius: live.radius,
    strength: live.strength,
    reach: live.reach,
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
      const half = d.vec2f(0.32 * aspect, 0.28);
      const corner = std.max(params.$.radius, 0.001);
      const dist = sdRoundBox(p, half, corner);
      const inside = std.step(dist, 0);
      const rimW = (1.4 * cellSize) / res.y;
      const rim = std.step(-rimW, dist) * inside;
      const origin = d.vec2f(-half.x, -half.y);
      const delta = p - origin;
      const reach = std.max(params.$.reach, 0.05);
      const breathe = 1 + 0.05 * std.sin(params.$.time * 0.4);
      const falloff = std.exp(-std.dot(delta, delta) / (reach * reach));
      const glow = params.$.strength * breathe * falloff * inside;
      const rimTone = (0.22 + 0.78 * std.clamp(falloff * breathe, 0, 1)) * rim;
      const plate = 0.06 * inside;
      const tone = std.max(plate, std.max(glow, rimTone));
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-card",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.radius = num(values, "radius", live.radius);
      live.strength = num(values, "strength", live.strength);
      live.reach = num(values, "reach", live.reach);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
