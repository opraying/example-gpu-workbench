// dithercn logo-marquee as a TypeGPU field: repeating H marks, dithered end fades.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type MarqueeParams = {
  size: number;
  speed: number;
  fade: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: MarqueeParams = {
  size: 0.22,
  speed: 0.18,
  fade: 0.14,
  cell: 2,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  size: d.f32,
  speed: d.f32,
  fade: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const sdBox = tgpu.fn(
  [d.vec2f, d.vec2f],
  d.f32,
)((pt, half) => {
  "use gpu";
  const qx = std.abs(pt.x) - half.x;
  const qy = std.abs(pt.y) - half.y;
  const outer = std.length(d.vec2f(std.max(qx, 0), std.max(qy, 0)));
  return outer + std.min(std.max(qx, qy), 0);
});

const logoDist = tgpu.fn(
  [d.vec2f],
  d.f32,
)((p) => {
  "use gpu";
  const stem = d.vec2f(0.09, 0.42);
  const left = sdBox(p - d.vec2f(-0.26, 0), stem);
  const right = sdBox(p - d.vec2f(0.26, 0), stem);
  const cross = sdBox(p, d.vec2f(0.26, 0.08));
  return std.min(std.min(left, right), cross);
});

export async function startMarquee(
  region: GpuRegion,
  seed: Partial<MarqueeParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: MarqueeParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 0,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    size: live.size,
    speed: live.speed,
    fade: live.fade,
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
      const scale = std.max(params.$.size, 0.05);
      const p = d.vec2f((uv.x - 0.5) * aspect + params.$.time * params.$.speed, uv.y - 0.5);
      const q = p / scale;
      const period = 1.55;
      const wx = std.fract(q.x / period + 0.5) * period - period * 0.5;
      const local = d.vec2f(wx, q.y);
      const dist = logoDist(local);
      const edge = ((cellSize / res.y) * 1.4) / scale;
      const inside = std.step(dist, 0);
      const rim = std.step(-edge, dist) * std.step(dist, 0);
      const depth = std.clamp(local.y * 0.5 + 0.5, 0, 1);
      const fill = inside * std.clamp(0.35 + 0.65 * (1 - depth), 0, 1);
      const mark = std.select(fill, 1, rim > 0.5);
      const fadeW = std.max(params.$.fade, 0.0001);
      const edgeL = uv.x / fadeW;
      const edgeR = (1 - uv.x) / fadeW;
      const ramp = std.clamp(std.min(edgeL, edgeR), 0, 1);
      const faded = std.pow(ramp, 1.35);
      const tone = mark * std.select(1, faded, params.$.fade > 0.001);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-marquee",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.size = num(values, "size", live.size);
      live.speed = num(values, "speed", live.speed);
      live.fade = num(values, "fade", live.fade);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
