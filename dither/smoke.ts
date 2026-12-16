import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str, valueNoise } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type SmokeParams = {
  scale: number;
  height: number;
  wind: number;
  density: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: SmokeParams = {
  scale: 1,
  height: 0.8,
  wind: 0.2,
  density: 1,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  scale: d.f32,
  height: d.f32,
  wind: d.f32,
  amount: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const smokeDensity = tgpu.fn(
  [d.vec2f, d.f32, d.f32],
  d.f32,
)((p, t, wind) => {
  "use gpu";
  const q = d.vec2f(p.x, p.y * 0.82) - d.vec2f(wind * t * 0.04, t * 0.045);
  const warpAmt = d.vec2f(
    valueNoise(q * 0.45 + d.vec2f(0, t * 0.012)),
    valueNoise(q * 0.45 + d.vec2f(5.2, 1.3) - d.vec2f(t * 0.01, 0)),
  );
  const w = q + warpAmt * 0.6;
  return 0.5 + 0.36 * valueNoise(w * 0.8) + 0.14 * valueNoise(w * 1.9 + 3);
});

export async function startSmoke(
  region: GpuRegion,
  seed: Partial<SmokeParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: SmokeParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 12,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    scale: live.scale,
    height: live.height,
    wind: live.wind,
    amount: live.density,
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
      const p = d.vec2f((uv.x - 0.5) * aspect, uv.y) * 2.2 * params.$.scale;
      const dens = smokeDensity(p, t, params.$.wind);
      const lit = smokeDensity(p + d.vec2f(-0.2, 0.3), t, params.$.wind);
      const light = std.clamp(0.75 + (dens - lit) * 1.6, 0.35, 1);
      const rise = uv.y / std.max(params.$.height, 0.05);
      const body = std.smoothstep(0.3, 0.85, dens - rise * 0.5 + 0.25);
      const cap = 1 - std.smoothstep(0.6, 1.2, rise - (dens - 0.5) * 0.9);
      const tone = std.clamp(body * cap * light * params.$.amount * 0.9, 0, 1);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-smoke",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.scale = num(values, "scale", live.scale);
      live.height = num(values, "height", live.height);
      live.wind = num(values, "wind", live.wind);
      live.density = num(values, "density", live.density);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
