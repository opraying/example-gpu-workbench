import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type TunnelParams = {
  rings: number;
  spokes: number;
  sway: number;
  fog: number;
  shape: "circle" | "square";
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: TunnelParams = {
  rings: 1,
  spokes: 12,
  sway: 1,
  fog: 1,
  shape: "circle",
  cell: 3,
  matrix: "bayer8",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  rings: d.f32,
  spokes: d.f32,
  sway: d.f32,
  fog: d.f32,
  shape: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startTunnel(
  region: GpuRegion,
  seed: Partial<TunnelParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: TunnelParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    rings: live.rings,
    spokes: live.spokes,
    sway: live.sway,
    fog: live.fog,
    shape: live.shape === "square" ? 1 : 0,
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
      const o =
        d.vec2f(0.5 * aspect, 0.5) +
        params.$.sway * d.vec2f(std.sin(t * 0.07) * 0.05, std.cos(t * 0.053) * 0.035);
      const c = d.vec2f(uv.x * aspect, uv.y) - o;
      const round = std.length(c);
      const box = std.max(std.abs(c.x), std.abs(c.y));
      const r = std.max(std.select(round, box, params.$.shape > 0.5), (1 / res.y) * 0.5);
      const density = 7 * params.$.rings;
      const depth = 0.32 / r;
      const u = depth * density + t * 0.36;
      const ring = 1 - std.smoothstep(0.2, 0.9, std.abs(std.fract(u + 0.5) - 0.5) * 8);
      const ang = std.atan2(c.x, c.y) / 6.28318531 + t * 0.006;
      const spoke =
        (1 -
          std.smoothstep(0.15, 0.7, std.abs(std.fract(ang * params.$.spokes + 0.5) - 0.5) * 10)) *
        0.8;
      const fog = std.smoothstep(0.04 * params.$.fog, 0.4 * params.$.fog, r);
      const tone = std.clamp(
        std.max(ring * std.mix(0.5, 1, std.smoothstep(0.1, 0.5, r)), spoke) * fog,
        0,
        1,
      );
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-tunnel",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer4" || matrix === "blue-noise" ? matrix : "bayer8";
      const shape = str(values, "shape", live.shape);
      live.shape = shape === "square" ? "square" : "circle";
      live.rings = num(values, "rings", live.rings);
      live.spokes = num(values, "spokes", live.spokes);
      live.sway = num(values, "sway", live.sway);
      live.fog = num(values, "fog", live.fog);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
