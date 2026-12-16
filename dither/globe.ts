import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openLandDither, present, type DitherProgram } from "./host.ts";

export type GlobeParams = {
  speed: number;
  tilt: number;
  light: number;
  ocean: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: GlobeParams = {
  speed: 6,
  tilt: 18,
  light: 300,
  ocean: 0.18,
  cell: 2,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  speed: d.f32,
  tilt: d.f32,
  light: d.f32,
  ocean: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const toWorld = tgpu.fn(
  [d.vec3f, d.f32, d.f32, d.f32, d.f32],
  d.vec3f,
)((view, cosS, sinS, cosT, sinT) => {
  "use gpu";
  const y1 = view.y * cosT - view.z * sinT;
  const z1 = view.y * sinT + view.z * cosT;
  return d.vec3f(view.x * cosS + z1 * sinS, y1, -view.x * sinS + z1 * cosS);
});

const toView = tgpu.fn(
  [d.vec3f, d.f32, d.f32, d.f32, d.f32],
  d.vec3f,
)((world, cosS, sinS, cosT, sinT) => {
  "use gpu";
  const x1 = world.x * cosS - world.z * sinS;
  const z1 = world.x * sinS + world.z * cosS;
  return d.vec3f(x1, world.y * cosT + z1 * sinT, -world.y * sinT + z1 * cosT);
});

const latLon = tgpu.fn(
  [d.f32, d.f32],
  d.vec3f,
)((latDeg, lonDeg) => {
  "use gpu";
  const phi = latDeg * 0.017453292519943295;
  const lambda = lonDeg * 0.017453292519943295;
  return d.vec3f(std.cos(phi) * std.sin(lambda), std.sin(phi), std.cos(phi) * std.cos(lambda));
});

const markerDot = tgpu.fn(
  [d.vec2f, d.vec3f, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((p, world, cosS, sinS, cosT, sinT, radius, size, phase) => {
  "use gpu";
  const view = toView(world, cosS, sinS, cosT, sinT);
  const q = d.vec2f(view.x, view.y) * radius;
  const front = std.step(0.05, view.z);
  const dist = std.length(p - q);
  const core = std.step(dist, size);
  const ringR = size * (2.2 + phase * 5);
  const ring = (1 - phase) * (1 - std.smoothstep(0, size * 0.7, std.abs(dist - ringR)));
  return std.max(core, ring) * front;
});

export async function startGlobe(
  region: GpuRegion,
  seed: Partial<GlobeParams> = {},
): Promise<DitherProgram> {
  const host = await openLandDither(region);
  const layout = host.layout as {
    readonly $: { readonly blue: readonly number[]; readonly land: readonly number[] };
  };
  const live: GlobeParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 0,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    speed: live.speed,
    tilt: live.tilt,
    light: live.light,
    ocean: live.ocean,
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
      const radius = std.min(aspect, 1) * 0.42;
      const p = d.vec2f((uv.x - 0.5) * aspect, 0.5 - uv.y);
      const nx = p.x / radius;
      const ny = p.y / radius;
      const r2 = nx * nx + ny * ny;
      const nz = std.sqrt(std.max(1 - r2, 0));
      const deg = 0.017453292519943295;
      const spin = (params.$.time * params.$.speed + 10) * deg;
      const tilt = -params.$.tilt * deg;
      const cosS = std.cos(spin);
      const sinS = std.sin(spin);
      const cosT = std.cos(tilt);
      const sinT = std.sin(tilt);
      const world = toWorld(d.vec3f(nx, ny, nz), cosS, sinS, cosT, sinT);
      const latDeg = std.degrees(std.asin(std.clamp(world.y, -1, 1)));
      const lonDeg = std.degrees(std.atan2(world.x, world.z));
      const col = d.u32(std.clamp(std.floor(std.fract((lonDeg + 180) / 360) * 480), 0, 479));
      const row = d.u32(
        std.clamp(std.floor(((90 - std.clamp(latDeg, -90, 90)) / 180) * 240), 0, 239),
      );
      const idx = row * d.u32(480) + col;
      const word = layout.$.land[idx / d.u32(32)];
      const on = d.f32((word >> (idx % d.u32(32))) % d.u32(2));
      const la = params.$.light * deg;
      const lx = std.sin(la) * 0.75;
      const ly = std.cos(la) * 0.75;
      const llen = std.sqrt(lx * lx + ly * ly + 0.3844);
      const lit = nx * (lx / llen) + ny * (ly / llen) + nz * (0.62 / llen);
      const shade = std.clamp((lit + 0.08) / 1.08, 0, 1);
      const rim = std.pow(1 - nz, 3);
      const landTone = 0.07 + 0.93 * shade;
      const seaTone = shade * (params.$.ocean * (0.5 + rim) + rim * 0.1);
      const surface = std.select(seaTone, landTone, on > 0.5) * std.step(r2, 1);
      const haloStr = std.clamp(1 - (std.sqrt(r2) - 1) / 0.077, 0, 1);
      const facing = std.max(0, (nx * lx + ny * ly) / (llen * std.max(std.sqrt(r2), 0.0001)));
      const halo = haloStr * haloStr * (0.12 + 0.5 * facing) * std.step(1, r2) * std.step(r2, 1.16);
      const markSize = (1.6 * cellSize) / res.y;
      const phase0 = std.fract(params.$.time / 2.6);
      const phase1 = std.fract(params.$.time / 2.6 + 0.37);
      const m0 = markerDot(p, latLon(40, -74), cosS, sinS, cosT, sinT, radius, markSize, phase0);
      const m1 = markerDot(p, latLon(51, 0), cosS, sinS, cosT, sinT, radius, markSize, phase1);
      const tone = std.max(std.max(surface, halo), std.max(m0, m1));
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-globe",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.speed = num(values, "speed", live.speed);
      live.tilt = num(values, "tilt", live.tilt);
      live.light = num(values, "light", live.light);
      live.ocean = num(values, "ocean", live.ocean);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
