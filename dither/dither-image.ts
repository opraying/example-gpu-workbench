import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { fbm, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type DitherImageParams = {
  grain: number;
  contrast: number;
  cell: number;
  matrix: DitherMatrix;
  ink: string;
};

const DEFAULTS: DitherImageParams = {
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
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

/** Sky, ground, ellipse hill, fbm grain — a still “photo” luma, no JPEG. */
export const photoLuma = tgpu.fn(
  [d.vec2f, d.f32, d.f32],
  d.f32,
)((uv, aspect, grain) => {
  "use gpu";
  const p = d.vec2f(uv.x * aspect, uv.y);
  const sky = std.mix(0.9, 0.46, std.smoothstep(0, 0.58, uv.y));
  const ground = std.mix(0.14, 0.3, std.smoothstep(0.6, 1, uv.y));
  const land = std.smoothstep(0.52, 0.66, uv.y);
  const base = std.mix(sky, ground, land);
  const hill = d.vec2f((p.x - 0.5 * aspect) / 0.34, (uv.y - 0.55) / 0.22);
  const hillMask = std.smoothstep(1.05, 0.42, std.length(hill));
  const hillTone = std.mix(0.12, 0.34, std.clamp(0.6 - hill.y, 0, 1));
  const scene = std.mix(base, hillTone, hillMask);
  const sunVec = d.vec2f(p.x - 0.22 * aspect, uv.y - 0.16);
  const sun = std.exp(-std.dot(sunVec, sunVec) * 70);
  const n = fbm(uv * d.vec2f(3.6, 4.4) + d.vec2f(2.1, 0.8));
  const cloud = fbm(uv * d.vec2f(2.1, 3.2) + d.vec2f(9.4, 1.6));
  const skyTex = (cloud - 0.45) * 0.22 * (1 - land);
  const groundTex = (n - 0.42) * 0.2 * land;
  const speck = (n - 0.5) * grain;
  return std.clamp(scene + sun * 0.35 * (1 - land) + skyTex + groundTex + speck, 0, 1);
});

export async function startDitherImage(
  region: GpuRegion,
  seed: Partial<DitherImageParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: DitherImageParams = { ...DEFAULTS, ...seed };
  const pack = () => ({
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    grain: live.grain,
    contrast: live.contrast,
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
    kind: "dither-image",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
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
