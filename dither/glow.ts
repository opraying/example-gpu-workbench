import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, fbm, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type GlowParams = {
  centerX: number;
  centerY: number;
  radius: number;
  intensity: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: GlowParams = {
  centerX: 0.5,
  centerY: -0.05,
  radius: 0.7,
  intensity: 0.75,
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
  intensity: d.f32,
  levels: d.f32,
  center: d.vec2f,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startGlow(
  region: GpuRegion,
  seed: Partial<GlowParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: GlowParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    radius: live.radius,
    intensity: live.intensity,
    levels: matrixLevels(live.matrix),
    center: d.vec2f(live.centerX, live.centerY),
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
      const c = d.vec2f(params.$.center.x * aspect, 1 - params.$.center.y);
      const far = d.vec2f(std.max(c.x, aspect - c.x), std.max(c.y, 1 - c.y));
      const reach = std.length(far) * params.$.radius;
      const breathe = 1 + 0.045 * std.sin(params.$.time * 0.32);
      const warpAmt = fbm(p * 1.6 + d.vec2f(params.$.time * 0.035, -params.$.time * 0.025)) - 0.5;
      const dist = std.max(std.length(p - c) / (reach * breathe) + warpAmt * 0.22, 0);
      const core = std.exp(-dist * dist * 4.5);
      const halo = std.exp(-dist * 2.6) * (1 - std.smoothstep(0.55, 1.25, dist));
      const tone = params.$.intensity * (core * 0.6 + halo * 0.4);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-glow",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.radius = num(values, "radius", live.radius);
      live.intensity = num(values, "intensity", live.intensity);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
