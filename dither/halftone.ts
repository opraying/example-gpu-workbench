import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, fbm, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type HalftoneSource = "noise" | "radial" | "linear";

export type HalftoneParams = {
  source: HalftoneSource;
  size: number;
  angle: number;
  intensity: number;
  drift: number;
  scale: number;
  radius: number;
  direction: number;
  centerX: number;
  centerY: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: HalftoneParams = {
  source: "noise",
  size: 10,
  angle: 45,
  intensity: 0.9,
  drift: 1,
  scale: 1,
  radius: 1,
  direction: 0,
  centerX: 0.5,
  centerY: 0.5,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "blue",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  mode: d.f32,
  pitch: d.f32,
  angle: d.f32,
  intensity: d.f32,
  drift: d.f32,
  scale: d.f32,
  radius: d.f32,
  direction: d.f32,
  levels: d.f32,
  center: d.vec2f,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

function sourceIndex(source: HalftoneSource): number {
  if (source === "radial") return 1;
  if (source === "linear") return 2;
  return 0;
}

export async function startHalftone(
  region: GpuRegion,
  seed: Partial<HalftoneParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: HalftoneParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    mode: sourceIndex(live.source),
    pitch: Math.max(3, live.size),
    angle: live.angle,
    intensity: live.intensity,
    drift: live.drift,
    scale: live.scale,
    radius: Math.max(0.01, live.radius),
    direction: live.direction,
    levels: matrixLevels(live.matrix),
    center: d.vec2f(live.centerX, live.centerY),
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
      const px = (cell + 0.5) * cellSize;
      const rad = params.$.angle * 0.017453292519943295;
      const ca = std.cos(rad);
      const sa = std.sin(rad);
      const slideAmt = params.$.time * params.$.drift * 4;
      const slide = d.vec2f(ca * slideAmt, sa * slideAmt);
      const shifted = px + slide;
      const rotated = d.vec2f(ca * shifted.x + sa * shifted.y, -sa * shifted.x + ca * shifted.y);
      const q = rotated / std.max(params.$.pitch, 3);
      const id = std.floor(q) + 0.5;
      const local = q - id;
      const grid = id * std.max(params.$.pitch, 3);
      const world = d.vec2f(ca * grid.x - sa * grid.y, sa * grid.x + ca * grid.y) - slide;
      const uv = world / res;
      const aspect = res.x / res.y;
      const p = d.vec2f((uv.x - 0.5) * aspect, uv.y - 0.5);
      const t = params.$.time;
      const warpAmt = fbm(p * 1.4 + d.vec2f(t * 0.04, -t * 0.03)) - 0.5;
      const drift = warpAmt * 0.22;
      const n = fbm(p * 1.1 * std.max(params.$.scale, 0.05) + d.vec2f(t * 0.05, -t * 0.03));
      const noiseSrc = std.smoothstep(0.12, 0.88, n);
      const c = d.vec2f((params.$.center.x - 0.5) * aspect, 0.5 - params.$.center.y);
      const corner = d.vec2f(aspect * 0.5 + std.abs(c.x), 0.5 + std.abs(c.y));
      const radialSrc = std.clamp(
        1 - std.length(p - c) / (std.length(corner) * params.$.radius) + drift,
        0,
        1,
      );
      const dirRad = params.$.direction * 0.017453292519943295;
      const dir = d.vec2f(std.sin(dirRad), std.cos(dirRad));
      const extent = std.abs(dir.x) * aspect * 0.5 + std.abs(dir.y) * 0.5;
      const linearSrc = std.clamp(
        std.dot(p, dir) / (2 * std.max(extent, 0.0001)) + 0.5 + drift,
        0,
        1,
      );
      const mid = std.select(linearSrc, radialSrc, params.$.mode < 1.5);
      const value = std.select(mid, noiseSrc, params.$.mode < 0.5);
      const radius = 0.5 * std.sqrt(std.max(value, 0)) * params.$.intensity;
      const tone = std.clamp((radius - std.length(local)) * params.$.pitch + 0.5, 0, 1);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-halftone",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const source = str(values, "source", live.source);
      live.source = source === "radial" || source === "linear" ? source : "noise";
      live.size = num(values, "size", live.size);
      live.angle = num(values, "angle", live.angle);
      live.intensity = num(values, "intensity", live.intensity);
      live.drift = num(values, "drift", live.drift);
      live.scale = num(values, "scale", live.scale);
      live.radius = num(values, "radius", live.radius);
      live.direction = num(values, "direction", live.direction);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
