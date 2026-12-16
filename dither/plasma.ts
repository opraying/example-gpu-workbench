import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, fbm, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type PlasmaParams = {
  scale: number;
  warp: number;
  bands: number;
  intensity: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: PlasmaParams = {
  scale: 1,
  warp: 0.3,
  bands: 1.5,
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
  scale: d.f32,
  warp: d.f32,
  bands: d.f32,
  intensity: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startPlasma(
  region: GpuRegion,
  seed: Partial<PlasmaParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: PlasmaParams = { ...DEFAULTS, ...seed };
  const write = (seconds: number) => {
    paramsBuffer.write({
      time: live.animate ? seconds : 9,
      cell: live.cell,
      matrix: matrixIndex(live.matrix),
      scale: live.scale,
      warp: live.warp,
      bands: live.bands,
      intensity: live.intensity,
      levels: matrixLevels(live.matrix),
      res: d.vec2f(Math.max(1, region.width), Math.max(1, region.height)),
      paper: d.vec3f(...PAPER_RGB),
      ink: d.vec3f(...inkRgb(live.ink)),
    });
  };
  const paramsBuffer = host.root
    .createBuffer(Params, {
      time: 0,
      cell: live.cell,
      matrix: matrixIndex(live.matrix),
      scale: live.scale,
      warp: live.warp,
      bands: live.bands,
      intensity: live.intensity,
      levels: matrixLevels(live.matrix),
      res: d.vec2f(Math.max(1, region.width), Math.max(1, region.height)),
      paper: d.vec3f(...PAPER_RGB),
      ink: d.vec3f(...inkRgb(live.ink)),
    })
    .$usage("uniform");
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
      const p0 = d.vec2f((uv.x - 0.5) * aspect, uv.y - 0.5) * 4.2 * params.$.scale;
      const w =
        d.vec2f(
          fbm(p0 * 0.35 + d.vec2f(t * 0.05, 0)),
          fbm(p0 * 0.35 + d.vec2f(3.7, 1.9) - d.vec2f(0, t * 0.04)),
        ) - 0.5;
      const p = p0 + w * 3 * params.$.warp;
      const v0 = std.sin(p.x * 0.9 + t * 0.31);
      const v1 = std.sin(p.y * 1.1 - t * 0.23);
      const v2 = std.sin((p.x * 0.6 + p.y * 0.8) * 1.2 + t * 0.17);
      const orbit = d.vec2f(std.sin(t * 0.13) * 1.6, std.cos(t * 0.11) * 1.2);
      const v3 = std.sin(std.length(p - orbit) * 1.4 - t * 0.29);
      const v = v0 + v1 + v2 + v3;
      const raw = 0.5 + 0.5 * std.sin(v * 0.785398 * params.$.bands);
      const tone = std.pow(std.smoothstep(0.05, 1, raw), 1.7) * params.$.intensity;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-plasma",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.scale = num(values, "scale", live.scale);
      live.warp = num(values, "warp", live.warp);
      live.bands = num(values, "bands", live.bands);
      live.intensity = num(values, "intensity", live.intensity);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      write(seconds);
      present(host, pipeline);
    },
  };
}
