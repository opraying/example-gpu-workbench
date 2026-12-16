import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, fbm, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type MeshParams = {
  blobs: number;
  size: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: MeshParams = {
  blobs: 4,
  size: 0.6,
  cell: 3,
  matrix: "blue-noise",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  count: d.f32,
  blobSize: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const meshBlob = tgpu.fn(
  [d.vec2f, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.vec2f,
)((p, t, fi, count, blobSize, aspect) => {
  "use gpu";
  const active = std.step(fi + 0.5, count);
  const sx = 0.045 * (1 + fi * 0.23);
  const sy = 0.038 * (1 + fi * 0.19);
  const centre = d.vec2f(
    (0.5 + 0.38 * std.cos(t * sx + fi * 2.4)) * aspect,
    0.5 + 0.36 * std.sin(t * sy + fi * 1.7),
  );
  const dist = std.length(p - centre) / blobSize;
  const w = std.exp(-dist * dist * 2.2) * active;
  return d.vec2f(w, (w * (fi + 1)) / count);
});

export async function startMesh(
  region: GpuRegion,
  seed: Partial<MeshParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: MeshParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    count: live.blobs,
    blobSize: live.size,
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
      const t = params.$.time;
      const p0 = d.vec2f(uv.x * aspect, uv.y);
      const warpAmt = d.vec2f(
        fbm(p0 * 1.1 + d.vec2f(t * 0.02, 0)),
        fbm(p0 * 1.1 + d.vec2f(7.3, -t * 0.02)),
      );
      const p = p0 + (warpAmt - 0.5) * 0.35;
      const count = params.$.count;
      const blobSize = params.$.blobSize;
      const b0 = meshBlob(p, t, 0, count, blobSize, aspect);
      const b1 = meshBlob(p, t, 1, count, blobSize, aspect);
      const b2 = meshBlob(p, t, 2, count, blobSize, aspect);
      const b3 = meshBlob(p, t, 3, count, blobSize, aspect);
      const b4 = meshBlob(p, t, 4, count, blobSize, aspect);
      const weights = 0.32 + b0.x + b1.x + b2.x + b3.x + b4.x;
      const tones = b0.y + b1.y + b2.y + b3.y + b4.y;
      const tone = tones / weights;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-mesh",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer4" || matrix === "bayer8" ? matrix : "blue-noise";
      live.blobs = num(values, "blobs", live.blobs);
      live.size = num(values, "size", live.size);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
