import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str, valueNoise } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type RipplesParams = {
  rings: number;
  decay: number;
  intensity: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: RipplesParams = {
  rings: 12,
  decay: 1,
  intensity: 1,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  rings: d.f32,
  decay: d.f32,
  intensity: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const ring = tgpu.fn(
  [d.vec2f, d.vec2f, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((p, at, aspect, t, phase, rings, decay) => {
  "use gpu";
  const o = d.vec2f(at.x * aspect, 1 - at.y);
  const dist = std.length(p - o);
  const wave = 0.5 + 0.5 * std.cos(dist * rings * 6.2831853 - t * 0.8 + phase);
  const envelope = std.exp(-dist * decay * 3.4) * std.smoothstep(0, 0.05, dist);
  return std.smoothstep(0.72, 0.92, wave) * envelope;
});

export async function startRipples(
  region: GpuRegion,
  seed: Partial<RipplesParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: RipplesParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    rings: live.rings,
    decay: live.decay,
    intensity: live.intensity,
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
      const swell = d.vec2f(
        valueNoise(d.vec2f(uv.x * aspect, uv.y) * 1.4 + d.vec2f(params.$.time * 0.03, 0)),
        valueNoise(d.vec2f(uv.x * aspect, uv.y) * 1.4 + d.vec2f(5.2, params.$.time * 0.025)),
      );
      const p = d.vec2f(uv.x * aspect, uv.y) + swell * 0.01;
      const a = ring(
        p,
        d.vec2f(0.28, 0.38),
        aspect,
        params.$.time,
        0,
        params.$.rings,
        params.$.decay,
      );
      const b = ring(
        p,
        d.vec2f(0.74, 0.66),
        aspect,
        params.$.time,
        2.1,
        params.$.rings,
        params.$.decay,
      );
      const tone = params.$.intensity * std.clamp((a + b) * 0.9, 0, 1);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-ripples",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.rings = num(values, "rings", live.rings);
      live.decay = num(values, "decay", live.decay);
      live.intensity = num(values, "intensity", live.intensity);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
