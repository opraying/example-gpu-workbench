import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { photoLuma } from "./dither-image.ts";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type ScrollRevealParams = {
  progress: number;
  grain: number;
  contrast: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: ScrollRevealParams = {
  progress: 0.35,
  grain: 0.28,
  contrast: 1.15,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  cell: d.f32,
  matrix: d.f32,
  grain: d.f32,
  contrast: d.f32,
  progress: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startScrollReveal(
  region: GpuRegion,
  seed: Partial<ScrollRevealParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: ScrollRevealParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    grain: live.grain,
    contrast: live.contrast,
    progress: live.animate ? 0.5 + 0.5 * Math.sin(seconds * 0.35) : live.progress,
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
      const fine = std.max(params.$.cell, 1);
      const cellSize = std.mix(fine * 12, fine, std.clamp(params.$.progress, 0, 1));
      const cell = std.floor((input.uv * res) / cellSize);
      const uv = ((cell + 0.5) * cellSize) / res;
      const aspect = res.x / res.y;
      const luma = photoLuma(uv, aspect, params.$.grain);
      const tone = std.clamp((luma - 0.5) * params.$.contrast + 0.5, 0, 1);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-scroll-reveal",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.progress = num(values, "progress", live.progress);
      live.grain = num(values, "grain", live.grain);
      live.contrast = num(values, "contrast", live.contrast);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
