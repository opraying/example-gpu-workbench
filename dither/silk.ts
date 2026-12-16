import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str, valueNoise } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type SilkParams = {
  folds: number;
  angle: number;
  sheen: number;
  intensity: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: SilkParams = {
  folds: 6,
  angle: 110,
  sheen: 0.6,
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
  folds: d.f32,
  angle: d.f32,
  sheen: d.f32,
  intensity: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const silkHeight = tgpu.fn(
  [d.vec2f, d.f32, d.f32],
  d.f32,
)((p, t, folds) => {
  "use gpu";
  const bend =
    0.55 * std.sin(p.x * 0.9 + t * 0.09) +
    0.3 * std.sin(p.x * 1.7 - p.y * 0.4 + t * 0.06 + 1.3) +
    0.35 * valueNoise(p * 0.35 + d.vec2f(t * 0.015, 0));
  const across =
    (p.y + bend) * folds * 0.9 + 0.6 * std.sin((p.y + bend) * folds * 0.45 + p.x * 0.3 + t * 0.04);
  return std.sin(across + 0.4 * std.sin(p.x * 0.7 - t * 0.05));
});

export async function startSilk(
  region: GpuRegion,
  seed: Partial<SilkParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: SilkParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    folds: live.folds,
    angle: live.angle,
    sheen: live.sheen,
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
      const t = params.$.time;
      const c = d.vec2f((uv.x - 0.5) * aspect, uv.y - 0.5) * 3.2;
      const a = (params.$.angle - 90) * 0.017453292519943295;
      const p = d.vec2f(std.cos(a) * c.x + std.sin(a) * c.y, -std.sin(a) * c.x + std.cos(a) * c.y);
      const h = silkHeight(p, t, params.$.folds);
      const e = 3.2 / std.max(res.y, 1);
      const hx = silkHeight(p + d.vec2f(e, 0), t, params.$.folds);
      const hy = silkHeight(p + d.vec2f(0, e), t, params.$.folds);
      const invE = 1 / std.max(e * std.max(params.$.folds, 0.5), 0.0001);
      const nx = -(hx - h) * invE * 1.4;
      const ny = -(hy - h) * invE * 1.4;
      const nlen = std.sqrt(nx * nx + ny * ny + 1);
      const lx = -0.45;
      const ly = 0.65;
      const lz = 0.6;
      const llen = std.sqrt(lx * lx + ly * ly + lz * lz);
      const ndot = (nx / nlen) * (lx / llen) + (ny / nlen) * (ly / llen) + (1 / nlen) * (lz / llen);
      const diffuse = 0.5 + 0.5 * ndot;
      const hx2 = lx / llen;
      const hy2 = ly / llen;
      const hz2 = lz / llen + 1;
      const hlen = std.sqrt(hx2 * hx2 + hy2 * hy2 + hz2 * hz2);
      const spec =
        (nx / nlen) * (hx2 / hlen) + (ny / nlen) * (hy2 / hlen) + (1 / nlen) * (hz2 / hlen);
      const shine = std.pow(std.max(spec, 0), std.mix(6, 48, params.$.sheen));
      const pool = std.smoothstep(
        -0.6,
        0.9,
        valueNoise(c * 0.3 + d.vec2f(t * 0.012, 0.4)) * 0.6 + 0.3 * c.y,
      );
      const lit =
        std.pow(std.smoothstep(0.25, 1, diffuse), 2) * 0.72 +
        shine * std.mix(0.45, 0.85, params.$.sheen);
      const n = std.clamp(lit * std.mix(0.55, 1, pool), 0, 1) * params.$.intensity;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(n, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-silk",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.folds = num(values, "folds", live.folds);
      live.angle = num(values, "angle", live.angle);
      live.sheen = num(values, "sheen", live.sheen);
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
