// dithercn empty-state as a TypeGPU field: box / search / folder / planet SDFs.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, hash21, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type EmptyVariant = "box" | "search" | "folder" | "planet";

export type EmptyParams = {
  variant: EmptyVariant;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: EmptyParams = {
  variant: "box",
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  variant: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const VARIANT: Record<EmptyVariant, number> = { box: 0, search: 1, folder: 2, planet: 3 };

const sdBox = tgpu.fn(
  [d.vec2f, d.vec2f],
  d.f32,
)((p, b) => {
  "use gpu";
  const q = d.vec2f(std.abs(p.x) - b.x, std.abs(p.y) - b.y);
  return std.length(d.vec2f(std.max(q.x, 0), std.max(q.y, 0))) + std.min(std.max(q.x, q.y), 0);
});

const sdSeg = tgpu.fn(
  [d.vec2f, d.vec2f, d.vec2f],
  d.f32,
)((p, a, b) => {
  "use gpu";
  const pa = p - a;
  const ba = b - a;
  const h = std.clamp(std.dot(pa, ba) / std.max(std.dot(ba, ba), 1e-6), 0, 1);
  return std.length(pa - ba * h);
});

const boxField = tgpu.fn(
  [d.vec2f],
  d.vec2f,
)((p) => {
  "use gpu";
  const body = sdBox(p - d.vec2f(0, 0.1), d.vec2f(0.3, 0.2));
  const cave = sdBox(p - d.vec2f(0, 0.02), d.vec2f(0.2, 0.16));
  const shell = std.max(body, -cave);
  const flapL = sdBox(p - d.vec2f(-0.17, -0.18), d.vec2f(0.14, 0.07));
  const flapR = sdBox(p - d.vec2f(0.17, -0.18), d.vec2f(0.14, 0.07));
  const inFlap = std.max(std.step(flapL, 0), std.step(flapR, 0));
  const inShell = std.step(shell, 0);
  const inHole = std.step(cave, 0) * std.step(body, 0);
  const inAny = std.max(inShell, std.max(inFlap, inHole));
  const wall = std.mix(0.62, 0.3, std.step(0, p.x)) * (1.08 - 0.35 * (p.y + 0.1));
  const hole = 0.08 + 0.28 * std.pow(std.clamp(1 - (p.y + 0.12) / 0.32, 0, 1), 2);
  const flap = std.mix(0.72, 0.42, std.step(0, p.x));
  const base = std.mix(wall, hole, inHole);
  const shade = std.mix(base, flap, inFlap);
  return d.vec2f(std.min(body, std.min(flapL, flapR)), shade * inAny);
});

const searchField = tgpu.fn(
  [d.vec2f],
  d.vec2f,
)((p) => {
  "use gpu";
  const c = d.vec2f(-0.08, -0.1);
  const delta = p - c;
  const rad = std.length(delta);
  const rim = std.abs(rad - 0.28) - 0.038;
  const glass = rad - 0.242;
  const handle = sdSeg(p, c + d.vec2f(0.2, 0.2), c + d.vec2f(0.4, 0.4)) - 0.048;
  const inRim = std.step(rim, 0);
  const inGlass = std.step(glass, 0) * (1 - inRim);
  const inHandle = std.step(handle, 0) * (1 - inRim) * (1 - inGlass);
  const facing = std.clamp(((-delta.x - delta.y) * 0.7) / std.max(rad, 1e-4), -1, 1);
  const rimTone = std.clamp(0.55 + 0.42 * facing, 0, 1);
  const glint = std.step(std.length(d.vec2f(delta.x + 0.09, (delta.y + 0.09) * 1.6)), 0.07);
  const glassTone = std.mix(0.05 * (1 - rad / 0.24), 0.85, glint);
  const side = (p.x - p.y - (c.x + 0.2 - (c.y + 0.2))) / 0.09;
  const handleTone = std.clamp(
    0.5 - 0.42 * side + 0.15 * (1 - std.clamp(handle / 0.048, 0, 1)),
    0,
    1,
  );
  const shade = inRim * rimTone + inGlass * glassTone + inHandle * handleTone;
  return d.vec2f(std.min(glass, handle), shade);
});

const folderField = tgpu.fn(
  [d.vec2f],
  d.vec2f,
)((p) => {
  "use gpu";
  const t = std.clamp((p.y + 0.22) / 0.44, 0, 1);
  const hw = std.mix(0.24, 0.34, t);
  const front = sdBox(p - d.vec2f(0, 0.04), d.vec2f(hw, 0.2));
  const tab = sdBox(p - d.vec2f(-0.2, -0.22), d.vec2f(0.12, 0.06));
  const paper = sdBox(p - d.vec2f(0.04, -0.18), d.vec2f(0.18, 0.12));
  const inFront = std.step(front, 0);
  const inTab = std.step(tab, 0) * (1 - inFront);
  const inPaper = std.step(paper, 0) * (1 - inFront);
  const line0 = std.step(std.abs(p.y + 0.2), 0.012) * std.step(std.abs(p.x - 0.04), 0.12);
  const line1 = std.step(std.abs(p.y + 0.16), 0.012) * std.step(std.abs(p.x - 0.04), 0.12);
  const paperTone = std.mix(0.95, 0.15, std.max(line0, line1));
  const frontTone = 0.6 * (1.12 - 0.35 * (p.y + 0.16));
  const tabTone = 0.42 * (1.1 - 0.3 * (p.y + 0.28));
  const shade = inFront * frontTone + inTab * tabTone + inPaper * paperTone;
  return d.vec2f(std.min(front, std.min(tab, paper)), shade);
});

const planetField = tgpu.fn(
  [d.vec2f],
  d.vec2f,
)((p) => {
  "use gpu";
  const radius = 0.28;
  const sphere = std.length(p) - radius;
  const inSphere = std.step(sphere, 0);
  const nx = p.x / radius;
  const ny = p.y / radius;
  const nz = std.sqrt(std.max(1 - nx * nx - ny * ny, 0));
  const lit = std.max(-0.55 * nx - 0.6 * ny + 0.58 * nz, 0);
  const body = std.clamp(0.04 + 0.98 * std.pow(lit, 1.2), 0, 1);
  const ringX = p.x * 0.94 + p.y * 0.34;
  const ringY = -p.x * 0.34 + p.y * 0.94;
  const ring = std.length(d.vec2f(ringX / 0.48, ringY / 0.12));
  const onRing = std.step(0.82, ring) * std.step(ring, 1);
  const ringOnly = onRing * std.select(1, 1 - inSphere, ringY < 0);
  const ringDist = std.abs(ring - 0.91) * 0.12 - 0.02;
  const ringShade = 0.42 + 0.4 * (1 - (ringX + 0.48) / 0.96);
  const shade = std.max(inSphere * body, ringOnly * ringShade);
  return d.vec2f(std.mix(sphere, std.min(sphere, ringDist), ringOnly), shade);
});

const pickField = tgpu.fn(
  [d.vec2f, d.f32],
  d.vec2f,
)((p, v) => {
  "use gpu";
  const a = std.select(boxField(p), searchField(p), v > 0.5);
  const b = std.select(a, folderField(p), v > 1.5);
  return std.select(b, planetField(p), v > 2.5);
});

export async function startEmpty(
  region: GpuRegion,
  seed: Partial<EmptyParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: EmptyParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 0,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    variant: VARIANT[live.variant],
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
      const fit = 0.5 * std.min(aspect, 1);
      const p = d.vec2f((uv.x - 0.5) * aspect, uv.y - 0.5) / fit;
      const t = params.$.time;
      const bob = 0.03 * std.sin(t * 1.96);
      const q = p - d.vec2f(0, bob);
      const v = params.$.variant;
      const field = pickField(q, v);
      const halo = 0.12 * std.pow(std.max(1 - std.length(p) / 0.72, 0), 2);
      const floor =
        0.38 * std.pow(std.max(1 - std.length(d.vec2f(p.x / 0.42, (p.y - 0.4) / 0.07)), 0), 0.8);
      const star = 0.65 * std.step(0.988, hash21(std.floor(p * 14 + d.vec2f(20, 20))));
      const glow = std.select(std.max(halo, floor), std.max(halo, star), v > 2.5);
      const clear = std.step(0.055, field.x);
      const tone = std.max(field.y, glow * clear);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-empty",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      const variant = str(values, "variant", live.variant);
      live.variant =
        variant === "search" || variant === "folder" || variant === "planet" ? variant : "box";
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
