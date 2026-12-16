import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import {
  bool,
  fbm,
  matrixLevels,
  num,
  pickThreshold,
  quantise,
  str,
  valueNoise,
} from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type BeamsParams = {
  angle: number;
  spread: number;
  rays: number;
  sweep: number;
  reach: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: BeamsParams = {
  angle: 200,
  spread: 28,
  rays: 8,
  sweep: 6,
  reach: 1,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  angle: d.f32,
  spread: d.f32,
  rays: d.f32,
  sweep: d.f32,
  reach: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startBeams(
  region: GpuRegion,
  seed: Partial<BeamsParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: BeamsParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    angle: live.angle,
    spread: live.spread,
    rays: live.rays,
    sweep: live.sweep,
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
      const p = d.vec2f(uv.x * aspect, uv.y);
      const o = d.vec2f(-0.15 * aspect, 1.15);
      const delta = p - o;
      const dist = std.length(delta);
      const sway = params.$.sweep * 0.017453292519943295 * std.sin(params.$.time * 0.11);
      const axis = params.$.angle * 0.017453292519943295 + sway;
      const wrap = std.atan2(delta.x, delta.y) - axis;
      const a = wrap - 6.28318531 * std.floor(wrap / 6.28318531 + 0.5);
      const halfWidth = params.$.spread * 0.017453292519943295 * 0.5;
      const cone = std.sqrt(std.smoothstep(halfWidth, 0, std.abs(a)));
      const k = params.$.rays / std.max(halfWidth, 0.02);
      const r1 = 0.5 + 0.5 * valueNoise(d.vec2f(a * k * 0.5, params.$.time * 0.05));
      const r2 = 0.5 + 0.5 * valueNoise(d.vec2f(a * k * 1.4 + 7, params.$.time * 0.08 + 3));
      const rays = 0.12 + 1.1 * r1 * r1 + 0.25 * r2 * r2 * r2;
      const dust = 0.88 + 0.12 * fbm(d.vec2f(a * k * 0.3, dist * 3 - params.$.time * 0.06));
      const reach = std.length(d.vec2f(aspect, 1)) * params.$.reach;
      const fall = std.exp((-dist / std.max(reach, 0.0001)) * 2.4);
      const core = std.exp(-dist * 8) * 0.35;
      const tone = std.clamp(cone * (rays * dust * fall * 1.3 + core), 0, 1);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-beams",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.angle = num(values, "angle", live.angle);
      live.spread = num(values, "spread", live.spread);
      live.rays = num(values, "rays", live.rays);
      live.sweep = num(values, "sweep", live.sweep);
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
