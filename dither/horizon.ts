import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import {
  bool,
  hash21,
  matrixLevels,
  num,
  pickThreshold,
  quantise,
  str,
  valueNoise,
} from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type HorizonParams = {
  horizon: number;
  curve: number;
  glow: number;
  aurora: number;
  stars: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: HorizonParams = {
  horizon: 0.28,
  curve: 0.6,
  glow: 1,
  aurora: 1,
  stars: 1,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  horizon: d.f32,
  curve: d.f32,
  glow: d.f32,
  aurora: d.f32,
  stars: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const horizonFbm = tgpu.fn(
  [d.vec2f],
  d.f32,
)((p0) => {
  "use gpu";
  const n0 = 0.5 * valueNoise(p0);
  const p1 = p0 * 2.03 + d.vec2f(17.1, 9.2);
  const n1 = 0.25 * valueNoise(p1);
  const p2 = p1 * 2.03 + d.vec2f(17.1, 9.2);
  const n2 = 0.125 * valueNoise(p2);
  return (n0 + n1 + n2) / 0.875;
});

export async function startHorizon(
  region: GpuRegion,
  seed: Partial<HorizonParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: HorizonParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 14,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    horizon: live.horizon,
    curve: live.curve,
    glow: live.glow,
    aurora: live.aurora,
    stars: live.stars,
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
      const world = d.vec2f(uv.x * aspect, uv.y);
      const p = d.vec2f((uv.x - 0.5) * aspect, uv.y);
      const radius = 0.6 * std.pow(8, 1 - params.$.curve);
      const centre = d.vec2f(0, params.$.horizon - radius);
      const edge = std.length(p - centre) - radius;
      const above = std.max(edge, 0);
      const below = std.max(-edge, 0);
      const warpAmt = d.vec2f(
        horizonFbm(world * 1.3 + d.vec2f(t * 0.021, 0)),
        horizonFbm(world * 1.3 + d.vec2f(5.2, 1.3) - d.vec2f(0, t * 0.017)),
      );
      const n = horizonFbm(world * d.vec2f(1.1, 2.6) + warpAmt * 1.7 + d.vec2f(t * 0.013, 0));
      const curtains = horizonFbm(
        d.vec2f(world.x * 5 + 2 * warpAmt.x - t * 0.03, above * 6 - t * 0.01),
      );
      const drapes = std.mix(0.7, curtains, params.$.aurora);
      const lit = 0.35 + 0.9 * n * drapes + 0.25 * n;
      const sky =
        (1.15 * std.exp(-above * 11) * lit + 0.3 * std.exp(-above * 5) * drapes * drapes) *
        params.$.glow;
      const rim = std.exp(-below * 60) * (0.85 + 0.4 * n) * std.mix(0.6, 1, params.$.glow);
      const planet = std.select(rim, sky, edge > 0);
      const pix = std.floor(uv * res);
      const seed = hash21(d.vec2f(hash21(pix), hash21(pix.yx + 31.7)) * 97);
      const star = std.step(1 - 0.0012 * params.$.stars, seed) * std.smoothstep(0.08, 0.3, above);
      const tone = std.max(planet, star);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-horizon",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.horizon = num(values, "horizon", live.horizon);
      live.curve = num(values, "curve", live.curve);
      live.glow = num(values, "glow", live.glow);
      live.aurora = num(values, "aurora", live.aurora);
      live.stars = num(values, "stars", live.stars);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
