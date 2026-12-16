// dithercn Waves: ocean swells under a glowing horizon, or stacked crest lines.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str, valueNoise } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type WavesVariant = "ocean" | "lines";

export type WavesParams = {
  variant: WavesVariant;
  layers: number;
  amplitude: number;
  horizon: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

export const WAVES_DEFAULTS: WavesParams = {
  variant: "ocean",
  layers: 6,
  amplitude: 1,
  horizon: 0.62,
  cell: 3,
  matrix: "bayer8",
  animate: true,
  ink: "ink",
};

export interface WavesProgram extends DitherProgram {
  readonly kind: "dither-waves";
}

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  layers: d.f32,
  amplitude: d.f32,
  mode: d.f32,
  horizon: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const crest = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.vec2f],
  d.f32,
)((uvY, x, fi, layers, amp, t, res) => {
  "use gpu";
  const active = std.step(fi + 0.5, layers);
  const k = fi / std.max(layers - 1, 1);
  const envelope = std.sin(3.14159265 * std.clamp(x / std.max(res.x / res.y, 0.001), 0, 1));
  const env2 = envelope * envelope;
  const freq = std.mix(7, 2.2, k);
  const roll = std.sin(x * freq + t * (0.32 + 0.22 * k) + fi * 1.9);
  const chop = valueNoise(d.vec2f(x * freq * 0.45 + fi * 5, t * 0.09 + fi));
  const h = roll * 0.62 + chop * 0.38;
  const y = 0.5 + env2 * amp * std.mix(0.3, 0.08, k) * h;
  const dist = std.abs(uvY - y) * res.y;
  const line = 1 - std.smoothstep(0.4, 1.4, dist);
  const glow = std.exp(-dist * 0.18) * 0.22;
  const tone = std.max(line * std.mix(1, 0.45, k), glow * (1 - k * 0.6));
  return tone * active;
});

// dithercn wavesMode<0.5: later swells overwrite, so prev is the far-field tone.
const swell = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.vec4f],
  d.f32,
)((prev, uvY, x, fi, t, glint, pack) => {
  "use gpu";
  const layers = pack.x;
  const amplitude = pack.y;
  const horizon = pack.z;
  const resY = pack.w;
  const active = std.step(fi + 0.5, layers);
  const k = fi / std.max(layers - 1, 1);
  const base = horizon * std.pow(1 - fi / std.max(layers, 1), 1.45);
  const freq = std.mix(7, 2.2, k);
  const roll = std.sin(x * freq + t * (0.32 + 0.22 * k) + fi * 1.9);
  const chop = valueNoise(d.vec2f(x * freq * 0.45 + fi * 5, t * 0.09 + fi));
  const h = roll * 0.62 + chop * 0.38;
  const crestY = base + amplitude * std.mix(0.006, 0.075, k) * h;
  const depth = (crestY - uvY) * resY;
  const body = std.mix(0.2, 0.03, k) + 0.16 * glint * (1 - k);
  const filled = body * (0.4 + 0.6 * std.exp(-depth * std.mix(0.5, 0.06, k)));
  const foam = std.mix(0.95, 0.55, k) * (0.75 + 0.25 * glint);
  const under = std.select(filled, foam, depth < 1.6);
  const hit = std.select(prev, under, depth > 0);
  return std.mix(prev, hit, active);
});

export async function startWaves(
  region: GpuRegion,
  seed: Partial<WavesParams> = {},
): Promise<WavesProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: WavesParams = { ...WAVES_DEFAULTS, ...seed };

  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    layers: live.layers,
    amplitude: live.amplitude,
    mode: live.variant === "lines" ? 1 : 0,
    horizon: live.horizon,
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
      const x = uv.x * aspect;
      const t = params.$.time;
      const t0 = crest(uv.y, x, 0, params.$.layers, params.$.amplitude, t, res);
      const t1 = crest(uv.y, x, 1, params.$.layers, params.$.amplitude, t, res);
      const t2 = crest(uv.y, x, 2, params.$.layers, params.$.amplitude, t, res);
      const t3 = crest(uv.y, x, 3, params.$.layers, params.$.amplitude, t, res);
      const t4 = crest(uv.y, x, 4, params.$.layers, params.$.amplitude, t, res);
      const t5 = crest(uv.y, x, 5, params.$.layers, params.$.amplitude, t, res);
      const lines = std.max(t0, std.max(t1, std.max(t2, std.max(t3, std.max(t4, t5)))));
      const gy = 1 - uv.y;
      const gx = (uv.x - 0.5) * 3.2;
      const glint = std.exp(-gx * gx);
      const above = gy - params.$.horizon;
      const sky = std.select(0, 0.5 * std.exp(-above * 13), above > 0);
      const oceanPack = d.vec4f(params.$.layers, params.$.amplitude, params.$.horizon, res.y);
      const o0 = swell(sky, gy, x, 0, t, glint, oceanPack);
      const o1 = swell(o0, gy, x, 1, t, glint, oceanPack);
      const o2 = swell(o1, gy, x, 2, t, glint, oceanPack);
      const o3 = swell(o2, gy, x, 3, t, glint, oceanPack);
      const o4 = swell(o3, gy, x, 4, t, glint, oceanPack);
      const ocean = swell(o4, gy, x, 5, t, glint, oceanPack);
      const tone = std.select(ocean, lines, params.$.mode > 0.5);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });

  return {
    kind: "dither-waves",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer4" || matrix === "blue-noise" ? matrix : "bayer8";
      const variant = str(values, "variant", live.variant);
      live.variant = variant === "lines" ? "lines" : "ocean";
      live.layers = num(values, "layers", live.layers);
      live.amplitude = num(values, "amplitude", live.amplitude);
      live.horizon = num(values, "horizon", live.horizon);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
