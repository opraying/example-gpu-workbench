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

export type OrbParams = {
  size: number;
  morph: number;
  lean: number;
  glow: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: OrbParams = {
  size: 0.26,
  morph: 1,
  lean: 1,
  glow: 0.5,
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
  morph: d.f32,
  lean: d.f32,
  glow: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startOrb(
  region: GpuRegion,
  seed: Partial<OrbParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: OrbParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    size: live.size,
    morph: live.morph,
    lean: live.lean,
    glow: live.glow,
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
      const t = params.$.time;
      const p = ((uv - 0.5) * d.vec2f(aspect, 1) * 2) / fit;
      const lean = params.$.lean * d.vec2f(std.sin(t * 0.45), std.cos(t * 0.38));
      const q = p - lean * 0.16;
      const r = std.length(q);
      const ang = std.atan2(q.y, q.x);
      const wobble =
        0.045 * std.sin(3 * ang + t * 0.6) +
        0.03 * std.sin(5 * ang - t * 0.8 + 1.3) +
        0.05 * (valueNoise(q * 1.2 + d.vec2f(t * 0.12, -t * 0.09)) - 0.5);
      const breathe = 1 + 0.04 * std.sin(t * 0.32);
      const radius = params.$.size * 2 * breathe * (1 + params.$.morph * wobble);
      const dist = r / std.max(radius, 0.0001);
      const light = std.normalize(d.vec3f(-0.5 + lean.x * 0.35, 0.55 + lean.y * 0.35, 0.8));
      const nxy = q / std.max(radius, 0.0001);
      const n = d.vec3f(nxy.x, nxy.y, std.sqrt(std.max(1 - dist * dist, 0)));
      const diffuse = std.max(std.dot(n, light), 0);
      const spec = std.pow(
        std.max(std.dot(std.reflect(std.neg(light), n), d.vec3f(0, 0, 1)), 0),
        60,
      );
      const rim = std.pow(1 - n.z, 3);
      const swirl = fbm(d.vec2f(n.x, n.y) * 1.8 + d.vec2f(t * 0.05, t * 0.03)) - 0.5;
      const body = std.clamp(
        0.09 + 0.82 * std.pow(diffuse, 1.4) + 0.28 * rim + 0.14 * swirl * diffuse + spec * 0.8,
        0,
        1,
      );
      const litDir = std.normalize(d.vec2f(light.x, light.y) + 0.0001);
      const side = 0.25 + 0.75 * std.smoothstep(-0.2, 1, std.dot(q / std.max(r, 0.0001), litDir));
      const halo = params.$.glow * 0.4 * std.exp(-(dist - 1) * 7) * side;
      const tone = std.select(halo, body, dist < 1);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-orb",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer4" || matrix === "blue-noise" ? matrix : "bayer8";
      live.size = num(values, "size", live.size);
      live.morph = num(values, "morph", live.morph);
      live.lean = num(values, "lean", live.lean);
      live.glow = num(values, "glow", live.glow);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
