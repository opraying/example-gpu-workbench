// Dithercn `DitherGradient` as a TypeGPU field + ordered dither.
//
// The GLSL `field` (linear / radial / conic + fbm drift) and the core's
// Bayer / blue-noise thresholding are the same construction; the host is a
// Holt GPUView instead of a WebGL canvas.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { BLUE_NOISE_64, matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, fbm, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";

export type GradientMode = "linear" | "radial" | "conic";

export type GradientParams = {
  mode: GradientMode;
  angle: number;
  centerX: number;
  centerY: number;
  radius: number;
  from: number;
  to: number;
  noise: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

export const GRADIENT_DEFAULTS: GradientParams = {
  mode: "linear",
  angle: 160,
  centerX: 0.5,
  centerY: 0.5,
  radius: 1,
  from: 0,
  to: 0.85,
  noise: 0.12,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

export interface GradientProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "dither-gradient";
  dispose(): void;
}

const MODE = { linear: 0, radial: 1, conic: 2 } as const;

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  mode: d.f32,
  angle: d.f32,
  radius: d.f32,
  toneFrom: d.f32,
  toneTo: d.f32,
  noise: d.f32,
  levels: d.f32,
  center: d.vec2f,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const Blue = d.arrayOf(d.f32, 64 * 64);

export async function startGradient(
  region: GpuRegion,
  seed: Partial<GradientParams> = {},
): Promise<GradientProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const live: GradientParams = { ...GRADIENT_DEFAULTS, ...seed };
  const paramsBuffer = root
    .createBuffer(Params, {
      time: 0,
      cell: live.cell,
      matrix: matrixIndex(live.matrix),
      mode: MODE[live.mode],
      angle: live.angle,
      radius: live.radius,
      toneFrom: live.from,
      toneTo: live.to,
      noise: live.noise,
      levels: matrixLevels(live.matrix),
      center: d.vec2f(live.centerX, live.centerY),
      res: d.vec2f(Math.max(1, region.width), Math.max(1, region.height)),
      paper: d.vec3f(...PAPER_RGB),
      ink: d.vec3f(...inkRgb(live.ink)),
    })
    .$usage("uniform");
  const params = paramsBuffer.as("uniform");

  const layout = tgpu.bindGroupLayout({
    blue: { storage: Blue },
  });
  const blueBuffer = root.createBuffer(Blue, [...BLUE_NOISE_64.thresholds]).$usage("storage");
  const bindGroup = root.createBindGroup(layout, { blue: blueBuffer });

  const pipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: (input) => {
      "use gpu";
      const res = params.$.res;
      const cellSize = std.max(params.$.cell, 1);
      const pixel = input.uv * res;
      const cell = std.floor(pixel / cellSize);
      const uv = ((cell + 0.5) * cellSize) / res;
      const aspect = res.x / res.y;
      const p = d.vec2f((uv.x - 0.5) * aspect, uv.y - 0.5);
      const c = d.vec2f((params.$.center.x - 0.5) * aspect, 0.5 - params.$.center.y);
      const a = params.$.angle * 0.017453292519943295;
      const dir = d.vec2f(std.sin(a), std.cos(a));
      const extent = std.abs(dir.x) * aspect * 0.5 + std.abs(dir.y) * 0.5;
      const sLinear = d.f32(std.dot(p, dir) / (2 * std.max(extent, 0.0001)) + 0.5);
      const corner = d.vec2f(aspect * 0.5 + std.abs(c.x), 0.5 + std.abs(c.y));
      const sRadial = d.f32(
        std.length(p - c) / std.max(std.length(corner) * params.$.radius, 0.0001),
      );
      const delta = p - c;
      const sConic = d.f32(std.fract((std.atan2(delta.x, delta.y) - a) / 6.28318530718));
      const sMid = std.select(sConic, sRadial, params.$.mode < 1.5);
      const sShape = std.select(sMid, sLinear, params.$.mode < 0.5);
      const drift = fbm(p * 1.8 + d.vec2f(params.$.time * 0.045, -params.$.time * 0.03)) - 0.5;
      const s = std.clamp(sShape + drift * params.$.noise, 0, 1);
      const tone = std.mix(params.$.toneFrom, params.$.toneTo, s);

      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const threshold = pickThreshold(params.$.matrix, mx, my, tBlue);
      const inked = quantise(tone, threshold, params.$.levels);
      const rgb = std.mix(params.$.paper, params.$.ink, inked);
      return d.vec4f(rgb, 1);
    },
    targets: { format },
  });

  let disposed = false;

  const writeParams = (seconds: number, width: number, height: number): void => {
    const rgb = inkRgb(live.ink);
    paramsBuffer.write({
      time: live.animate ? seconds : 4,
      cell: live.cell,
      matrix: matrixIndex(live.matrix),
      mode: MODE[live.mode],
      angle: live.angle,
      radius: Math.max(0.01, live.radius),
      toneFrom: live.from,
      toneTo: live.to,
      noise: live.noise,
      levels: matrixLevels(live.matrix),
      center: d.vec2f(live.centerX, live.centerY),
      res: d.vec2f(Math.max(1, width), Math.max(1, height)),
      paper: d.vec3f(...PAPER_RGB),
      ink: d.vec3f(...rgb),
    });
  };

  return {
    dispose() {
      disposed = true;
      // Shared wgpu device — do not root.destroy().
    },
    kind: "dither-gradient",
    tune(values) {
      const mode = str(values, "mode", live.mode);
      live.mode = mode === "radial" || mode === "conic" ? mode : "linear";
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.cell = num(values, "cell", live.cell);
      live.noise = num(values, "noise", live.noise);
      live.angle = num(values, "angle", live.angle);
      live.radius = num(values, "radius", live.radius);
      live.animate = bool(values, "animate", live.animate);
      const strength = num(values, "strength", live.mode === "radial" ? live.from : live.to);
      if (live.mode === "radial") {
        live.from = strength;
        live.to = 0;
      } else {
        live.from = 0;
        live.to = strength;
      }
    },
    frame(seconds) {
      if (disposed) return;
      writeParams(seconds, region.width, region.height);
      pipeline
        .with(bindGroup)
        .withColorAttachment({
          view: context,
          loadOp: "clear",
          storeOp: "store",
          clearValue: [PAPER_RGB[0], PAPER_RGB[1], PAPER_RGB[2], 1],
        })
        .draw(3);
    },
  };
}
