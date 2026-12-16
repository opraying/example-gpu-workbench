import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { photoLuma } from "./dither-image.ts";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type ImageCompareParams = {
  split: number;
  grain: number;
  contrast: number;
  cell: number;
  matrix: DitherMatrix;
  ink: string;
};

const DEFAULTS: ImageCompareParams = {
  split: 0.5,
  grain: 0.28,
  contrast: 1.15,
  cell: 3,
  matrix: "bayer4",
  ink: "ink",
};

const Params = d.struct({
  cell: d.f32,
  matrix: d.f32,
  grain: d.f32,
  contrast: d.f32,
  split: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startImageCompare(
  region: GpuRegion,
  seed: Partial<ImageCompareParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: ImageCompareParams = { ...DEFAULTS, ...seed };
  const pack = () => ({
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    grain: live.grain,
    contrast: live.contrast,
    split: live.split,
    levels: matrixLevels(live.matrix),
    res: d.vec2f(Math.max(1, region.width), Math.max(1, region.height)),
    paper: d.vec3f(...PAPER_RGB),
    ink: d.vec3f(...inkRgb(live.ink)),
  });
  const paramsBuffer = host.root.createBuffer(Params, pack()).$usage("uniform");
  const params = paramsBuffer.as("uniform");
  const pipeline = host.root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: (input) => {
      "use gpu";
      const res = params.$.res;
      const cellSize = std.max(params.$.cell, 1);
      const cell = std.floor((input.uv * res) / cellSize);
      const uvCell = ((cell + 0.5) * cellSize) / res;
      const aspect = res.x / res.y;
      const lumaCont = photoLuma(input.uv, aspect, params.$.grain);
      const lumaDith = photoLuma(uvCell, aspect, params.$.grain);
      const toneCont = std.clamp((lumaCont - 0.5) * params.$.contrast + 0.5, 0, 1);
      const toneDith = std.clamp((lumaDith - 0.5) * params.$.contrast + 0.5, 0, 1);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(
        toneDith,
        pickThreshold(params.$.matrix, mx, my, tBlue),
        params.$.levels,
      );
      const contRgb = std.mix(d.vec3f(0.07, 0.08, 0.1), d.vec3f(0.86, 0.84, 0.78), toneCont);
      const dithRgb = std.mix(params.$.paper, params.$.ink, inked);
      const side = std.step(params.$.split, input.uv.x);
      const rgb = std.mix(contRgb, dithRgb, side);
      const seam = std.step(std.abs(input.uv.x - params.$.split), 1.5 / res.x);
      return d.vec4f(std.mix(rgb, d.vec3f(0.94, 0.94, 0.9), seam), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-image-compare",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.split = num(values, "split", live.split);
      live.grain = num(values, "grain", live.grain);
      live.contrast = num(values, "contrast", live.contrast);
      live.cell = num(values, "cell", live.cell);
    },
    frame(_seconds) {
      paramsBuffer.write(pack());
      present(host, pipeline);
    },
  };
}
