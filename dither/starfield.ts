import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, fbm, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type StarParams = {
  density: number;
  twinkle: number;
  angle: number;
  drift: number;
  nebula: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: StarParams = {
  density: 1,
  twinkle: 0.6,
  angle: 270,
  drift: 1.6,
  nebula: 0.5,
  cell: 3,
  matrix: "bayer8",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  density: d.f32,
  twinkle: d.f32,
  angle: d.f32,
  drift: d.f32,
  nebula: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const starLayer = tgpu.fn(
  [d.vec2f, d.f32, d.vec2f, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((cell, grid, offset, density, peak, t, seed, twinkle) => {
  "use gpu";
  const q = cell + offset;
  const id = std.floor(q / grid);
  const local = std.floor(q - id * grid);
  const skip = std.step(density, hash21(id + seed));
  const at = std.floor(d.vec2f(hash21(id + seed + 7.1), hash21(id + seed + 13.7)) * (grid - 2)) + 1;
  const delta = std.abs(local - at);
  const rate = 0.5 + 1.7 * hash21(id + seed + 5.3);
  const pulse = 0.5 + 0.5 * std.sin(t * rate + hash21(id + seed + 2.9) * 40);
  const bright = peak * (0.45 + 0.55 * hash21(id + seed + 3.3)) * std.mix(1, pulse, twinkle);
  const core = std.step(delta.x + delta.y, 0.5) * bright;
  return core * (1 - skip);
});

export async function startStarfield(
  region: GpuRegion,
  seed: Partial<StarParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: StarParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    density: live.density,
    twinkle: live.twinkle,
    angle: live.angle,
    drift: live.drift,
    nebula: live.nebula,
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
      const a = params.$.angle * 0.017453292519943295;
      const dir = d.vec2f(std.sin(a), std.cos(a));
      const travel = dir * -params.$.time * params.$.drift;
      const pix = uv * res;
      const s0 = starLayer(
        pix,
        7,
        travel * 0.3,
        0.32 * params.$.density,
        0.55,
        params.$.time,
        0,
        params.$.twinkle,
      );
      const s1 = starLayer(
        pix,
        13,
        travel * 0.6,
        0.42 * params.$.density,
        0.85,
        params.$.time,
        41,
        params.$.twinkle,
      );
      const s2 = starLayer(
        pix,
        23,
        travel,
        0.5 * params.$.density,
        1,
        params.$.time,
        83,
        params.$.twinkle,
      );
      const stars = std.max(s0, std.max(s1, s2));
      const aspect = res.x / res.y;
      const p = d.vec2f(uv.x * aspect, uv.y) + (travel * 0.15) / res.y;
      const haze =
        std.smoothstep(0.52, 0.95, fbm(p * 1.4 + d.vec2f(2.3, 7.1))) * 0.22 * params.$.nebula;
      const tone = std.max(stars, haze);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-starfield",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer4" || matrix === "blue-noise" ? matrix : "bayer8";
      live.density = num(values, "density", live.density);
      live.twinkle = num(values, "twinkle", live.twinkle);
      live.angle = num(values, "angle", live.angle);
      live.drift = num(values, "drift", live.drift);
      live.nebula = num(values, "nebula", live.nebula);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
