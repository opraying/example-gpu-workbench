// dithercn gauge as a TypeGPU field: dithered arc blocks, solid head as a needle.

import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type GaugeParams = {
  value: number;
  variant: "half" | "dial" | "ring";
  segments: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: GaugeParams = {
  value: 68,
  variant: "half",
  segments: 28,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  reading: d.f32,
  form: d.f32,
  segments: d.f32,
  motion: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startGauge(
  region: GpuRegion,
  seed: Partial<GaugeParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: GaugeParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    reading: Math.min(1, Math.max(0, live.value / 100)),
    form: live.variant === "ring" ? 2 : live.variant === "dial" ? 1 : 0,
    segments: Math.max(2, live.segments),
    motion: live.animate ? 1 : 0,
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
      const form = params.$.form;
      const cy = std.select(std.select(0.7, 0.56, form > 0.5), 0.5, form > 1.5);
      const start = std.select(std.select(-1.5707964, -2.3561945, form > 0.5), 0, form > 1.5);
      const sweep = std.select(std.select(3.1415927, 4.712389, form > 0.5), 6.2831855, form > 1.5);
      const outer = std.select(0.4, 0.36, form > 1.5);
      const thick = 0.09;
      const inner = outer - thick;
      const p = d.vec2f((uv.x - 0.5) * aspect, uv.y - cy);
      const rad = std.length(p);
      const ang = std.atan2(p.x, -p.y);
      const wrapped = std.fract((ang - start) / 6.2831855 + 1) * 6.2831855;
      const along = wrapped / std.max(sweep, 1e-4);
      const inSweep = std.step(0, along) * std.step(along, 1);
      const segs = std.max(params.$.segments, 2);
      const slot = along * segs;
      const idx = std.floor(slot);
      const local = std.fract(slot);
      const inBlock = std.step(0.12, local) * std.step(local, 0.88);
      const load = std.clamp(
        params.$.reading + 0.03 * params.$.motion * std.sin(params.$.time * 0.65),
        0,
        1,
      );
      const filledN = load * segs;
      const amount = std.clamp(filledN - idx, 0, 1);
      const inHeadSpan = std.step(
        local,
        std.mix(0.88, std.max(amount, 0.04), std.step(amount, 0.999)),
      );
      const active = std.ceil(filledN - 1e-5);
      const fromHead = active - 1 - idx;
      const dens = std.max(0.5625, 1 - fromHead * 0.0625);
      const isHead = std.step(std.abs(fromHead), 0.1);
      const outerNow = outer + (isHead * cellSize) / res.y;
      const inTrack = inSweep * inBlock * std.step(inner, rad) * std.step(rad, outer);
      const inFill =
        inSweep *
        inBlock *
        inHeadSpan *
        std.step(0.001, amount) *
        std.step(inner, rad) *
        std.step(rad, outerNow);
      const track = inTrack * 0.14;
      const fill = inFill * dens;
      const needleAng = start + sweep * load;
      const nDiff = std.abs(ang - needleAng);
      const nWrap = std.min(nDiff, 6.2831855 - nDiff);
      const needle =
        (1 - std.smoothstep(0, 0.01, nWrap * std.max(rad, 0.001))) *
        std.step(inner - 0.015, rad) *
        std.step(rad, outer + 0.05) *
        0.95;
      const tone = std.max(std.max(track, fill), needle);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-gauge",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const variant = str(values, "variant", live.variant);
      live.variant = variant === "dial" || variant === "ring" ? variant : "half";
      live.value = num(values, "value", live.value);
      live.segments = num(values, "segments", live.segments);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
