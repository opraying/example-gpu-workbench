import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, fbm, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type LogoParams = {
  size: number;
  base: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: LogoParams = {
  size: 0.72,
  base: 0.3,
  cell: 2,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  size: d.f32,
  base: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const sdBox = tgpu.fn(
  [d.vec2f, d.vec2f],
  d.f32,
)((pt, half) => {
  "use gpu";
  const qx = std.abs(pt.x) - half.x;
  const qy = std.abs(pt.y) - half.y;
  const outer = std.length(d.vec2f(std.max(qx, 0), std.max(qy, 0)));
  return outer + std.min(std.max(qx, qy), 0);
});

const logoDist = tgpu.fn(
  [d.vec2f],
  d.f32,
)((p) => {
  "use gpu";
  const stem = d.vec2f(0.09, 0.42);
  const left = sdBox(p - d.vec2f(-0.26, 0), stem);
  const right = sdBox(p - d.vec2f(0.26, 0), stem);
  const cross = sdBox(p, d.vec2f(0.26, 0.08));
  return std.min(std.min(left, right), cross);
});

export async function startLogo(
  region: GpuRegion,
  seed: Partial<LogoParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: LogoParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    size: live.size,
    base: live.base,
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
      const fit = std.min(aspect, 1);
      const p = ((uv - 0.5) * d.vec2f(aspect, 1) * 2) / (fit * std.max(params.$.size, 0.05));
      const dist = logoDist(p);
      const edge = ((cellSize / res.y) * 1.4) / std.max(params.$.size, 0.05);
      const inside = std.step(dist, 0);
      const rim = std.step(-edge, dist) * std.step(dist, 0);
      const depth = std.clamp(p.y * 0.5 + 0.5, 0, 1);
      const n = fbm(p * 1.8 + d.vec2f(params.$.time * 0.04, -params.$.time * 0.03));
      const band = std.max(std.sin((p.x + p.y) * 2.4 - params.$.time * 1.35), 0);
      const tone = std.clamp(
        params.$.base + (1 - params.$.base) * (1 - depth) + (n - 0.5) * 0.18 + band * 0.1,
        0,
        1,
      );
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const fill = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      const inked = std.select(inside * fill, 1, rim > 0.5);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-logo",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.size = num(values, "size", live.size);
      live.base = num(values, "base", live.base);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
