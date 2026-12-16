import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type LoaderVariant = "ring" | "dots" | "pulse" | "bar";

export type LoaderParams = {
  variant: LoaderVariant;
  speed: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: LoaderParams = {
  variant: "ring",
  speed: 1,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const STILL = { bar: 0.9, dots: 0.2, pulse: 0.5, ring: 0.4 } as const;

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  variant: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const VARIANT: Record<LoaderVariant, number> = { ring: 0, dots: 1, pulse: 2, bar: 3 };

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

const ringTone = tgpu.fn(
  [d.vec2f, d.f32],
  d.f32,
)((p, t) => {
  "use gpu";
  const radius = std.length(p);
  const angle = std.fract(std.atan2(p.x, -p.y) / 6.28318530718);
  const tail = 0.5 + 0.3 * (0.5 - 0.5 * std.cos(t * 2.1));
  const behind = std.fract(t * 0.85 - angle);
  const comet = std.pow(std.clamp(1 - behind / std.max(tail, 0.001), 0, 1), 1.4) * 1.1;
  const onTail = std.step(behind, tail);
  const lit = std.mix(0.13, std.max(0.13, comet), onTail);
  return lit * std.step(0.58, radius) * std.step(radius, 1);
});

const dotsTone = tgpu.fn(
  [d.vec2f, d.f32],
  d.f32,
)((uv, t) => {
  "use gpu";
  const index = std.min(2, std.floor(uv.x * 3));
  const dx = (uv.x - (index + 0.5) / 3) * 6;
  const dy = (uv.y - 0.5) * 2;
  const wave = 0.5 + 0.5 * std.sin(t * 6.28318530718 * 0.8 - index * 1.1);
  const disc = std.max(0.13, std.pow(wave, 1.6) * 1.05);
  return disc * std.step(std.length(d.vec2f(dx, dy)), 0.86);
});

const pulseTone = tgpu.fn(
  [d.vec2f, d.f32, d.f32],
  d.f32,
)((p, t, band) => {
  "use gpu";
  const radius = std.length(p);
  const beat = 0.5 - 0.5 * std.cos(t * 6.28318530718 * 0.6);
  const coreR = 0.18 + 0.08 * beat;
  const front0 = 0.25 + 0.75 * std.fract(t * 0.6);
  const front1 = 0.25 + 0.75 * std.fract(t * 0.6 + 0.33333334);
  const front2 = 0.25 + 0.75 * std.fract(t * 0.6 + 0.6666667);
  const r0 = std.pow(1 - front0, 0.6) * 1.3 * std.step(std.abs(radius - front0), band);
  const r1 = std.pow(1 - front1, 0.6) * 1.3 * std.step(std.abs(radius - front1), band);
  const r2 = std.pow(1 - front2, 0.6) * 1.3 * std.step(std.abs(radius - front2), band);
  const body = std.max(std.step(radius, coreR), std.max(r0, std.max(r1, r2)));
  return body * std.step(radius, 1);
});

const barTone = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((u, t) => {
  "use gpu";
  const head = 1.45 * easeInOut(std.fract(t * 0.55));
  const behind = head - u;
  const comet = std.pow(std.clamp(1 - behind / 0.45, 0, 1), 1.1);
  const onTail = std.step(0, behind) * std.step(behind, 0.45);
  return std.mix(0.13, std.max(0.13, comet), onTail);
});

export async function startLoader(
  region: GpuRegion,
  seed: Partial<LoaderParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: LoaderParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds * live.speed : STILL[live.variant],
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    variant: VARIANT[live.variant],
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
      const fit = 0.5 * std.min(aspect, 1);
      const p = d.vec2f((uv.x - 0.5) * aspect, uv.y - 0.5) / fit;
      const t = params.$.time;
      const cols = std.min(res.x, res.y) / cellSize;
      const band = 1.6 / std.max(cols, 1);
      const v = params.$.variant;
      const a = std.select(ringTone(p, t), dotsTone(uv, t), v > 0.5);
      const b = std.select(a, pulseTone(p, t, band), v > 1.5);
      const tone = std.select(b, barTone(uv.x, t), v > 2.5);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-loader",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const variant = str(values, "variant", live.variant);
      live.variant =
        variant === "dots" || variant === "pulse" || variant === "bar" ? variant : "ring";
      live.speed = num(values, "speed", live.speed);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
