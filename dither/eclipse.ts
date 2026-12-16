import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, fbm, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type EclipseParams = {
  size: number;
  corona: number;
  light: number;
  pulse: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: EclipseParams = {
  size: 0.22,
  corona: 1,
  light: 40,
  pulse: 0.4,
  cell: 3,
  matrix: "bayer8",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  size: d.f32,
  corona: d.f32,
  light: d.f32,
  pulse: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startEclipse(
  region: GpuRegion,
  seed: Partial<EclipseParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: EclipseParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    size: live.size,
    corona: live.corona,
    light: live.light,
    pulse: live.pulse,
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
      const c = d.vec2f(0.5 * aspect, 0.5);
      const delta = p - c;
      const r = std.length(delta);
      const e = r - params.$.size;
      const disc = std.step(0, e);
      const around = delta / std.max(r, 0.0001);
      const ang = std.atan2(delta.x, delta.y);
      const facing = 0.5 + 0.5 * std.cos(ang - params.$.light * 0.017453292519943295);
      const breathe = 1 + params.$.pulse * 0.12 * std.sin(params.$.time * 0.6);
      const reach = params.$.size * (0.1 + 0.5 * params.$.corona) * breathe;
      const streak = fbm(around * 2.2 + d.vec2f(params.$.time * 0.02, -params.$.time * 0.015));
      const halo =
        std.exp(-e / std.max(reach, 0.0001)) *
        (1 - std.smoothstep(reach, reach * 3.2, e)) *
        (0.7 + 0.6 * streak);
      const rim = std.exp(-e / (params.$.size * 0.03));
      const glow = halo * (0.3 + 0.6 * facing) + rim * (0.3 + std.pow(facing, 1.5));
      const tone = std.clamp(glow * breathe, 0, 1) * disc;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-eclipse",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer4" || matrix === "blue-noise" ? matrix : "bayer8";
      live.size = num(values, "size", live.size);
      live.corona = num(values, "corona", live.corona);
      live.light = num(values, "light", live.light);
      live.pulse = num(values, "pulse", live.pulse);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
