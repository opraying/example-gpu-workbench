import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type ContoursParams = {
  lines: number;
  scale: number;
  indexEvery: number;
  relief: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: ContoursParams = {
  lines: 14,
  scale: 1,
  indexEvery: 5,
  relief: 0.5,
  cell: 3,
  matrix: "bayer4",
  animate: true,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  lines: d.f32,
  scale: d.f32,
  every: d.f32,
  relief: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const permute3 = tgpu.fn(
  [d.vec3f],
  d.vec3f,
)((x) => {
  "use gpu";
  const y = (x * 34 + 1) * x;
  return y - 289 * std.floor(y / 289);
});

const snoise = tgpu.fn(
  [d.vec2f],
  d.f32,
)((v) => {
  "use gpu";
  const Cx = 0.211324865405187;
  const Cy = 0.366025403784439;
  const Cz = -0.577350269189626;
  const Cw = 0.024390243902439;
  const i0 = std.floor(v + std.dot(v, d.vec2f(Cy, Cy)));
  const x0 = v - i0 + std.dot(i0, d.vec2f(Cx, Cx));
  const i1 = std.select(d.vec2f(0, 1), d.vec2f(1, 0), x0.x > x0.y);
  const x12 = x0 + d.vec2f(Cx, Cx) - i1;
  const x12z = x0 + d.vec2f(Cz, Cz);
  const iw = i0 - 289 * std.floor(i0 / 289);
  const p = permute3(
    permute3(d.vec3f(iw.y, iw.y + i1.y, iw.y + 1)) + d.vec3f(iw.x, iw.x + i1.x, iw.x + 1),
  );
  const m0 = std.max(0.5 - std.dot(x0, x0), 0);
  const m1 = std.max(0.5 - std.dot(x12, x12), 0);
  const m2 = std.max(0.5 - std.dot(x12z, x12z), 0);
  const mm = d.vec3f(m0, m1, m2);
  const mSq = mm * mm;
  const m4 = mSq * mSq;
  const xf = std.fract(p * Cw) * 2 - 1;
  const h = std.abs(xf) - 0.5;
  const ox = std.floor(xf + 0.5);
  const a0 = xf - ox;
  const mw = m4 * (1.79284291400159 - 0.85373472095314 * (a0 * a0 + h * h));
  const g = d.vec3f(
    a0.x * x0.x + h.x * x0.y,
    a0.y * x12.x + h.y * x12.y,
    a0.z * x12z.x + h.z * x12z.y,
  );
  return 130 * std.dot(mw, g);
});

const contoursHeight = tgpu.fn(
  [d.vec2f, d.f32],
  d.f32,
)((p, t) => {
  "use gpu";
  const q0 = p + d.vec2f(4.3 + t * 0.008, 2.9 + t * 0.003);
  const warpAmt = d.vec2f(
    snoise(q0 * 0.45 + d.vec2f(1.7, t * 0.008)),
    snoise(q0 * 0.45 + d.vec2f(8.3, -t * 0.006)),
  );
  const q = q0 + warpAmt * 0.3;
  return 0.5 + 0.34 * snoise(q * 0.85) + 0.14 * snoise(q * 1.9 + d.vec2f(4.1, 4.1));
});

const contoursLine = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((h, hx, hy, count, width) => {
  "use gpu";
  const v = h * count;
  const offset = std.abs(std.fract(v + 0.5) - 0.5);
  const perCell = std.max(std.length(d.vec2f(hx - h, hy - h)) * count, 1e-4);
  const dist = offset / perCell;
  const line = 1 - std.smoothstep(width * 0.5 - 0.5, width * 0.5 + 0.5, dist);
  return line * (1 - std.smoothstep(0.08, 0.14, offset));
});

export async function startContours(
  region: GpuRegion,
  seed: Partial<ContoursParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: ContoursParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 6,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    lines: Math.min(32, Math.max(4, live.lines)),
    scale: Math.max(0.1, live.scale),
    every: Math.max(0, Math.round(live.indexEvery)),
    relief: Math.min(1, Math.max(0, live.relief)),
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
      const unit = params.$.scale / 200;
      const t = params.$.time;
      const p = (uv - 0.5) * res * unit;
      const h = contoursHeight(p, t);
      const hx = contoursHeight(p + d.vec2f(unit, 0), t);
      const hy = contoursHeight(p + d.vec2f(0, unit), t);
      const thin = contoursLine(h, hx, hy, params.$.lines, 1.2) * 0.5;
      const nearest = std.floor(h * params.$.lines + 0.5);
      const isIndex = 1 - std.step(0.5, std.mod(nearest, std.max(params.$.every, 1)));
      const heavy = contoursLine(h, hx, hy, params.$.lines, 2);
      const lined = std.select(thin, std.mix(thin, heavy, isIndex), params.$.every > 0.5);
      const grad = d.vec2f(hx - h, hy - h) / unit;
      const n = std.normalize(d.vec3f(-grad.x * 0.9, -grad.y * 0.9, 1));
      const lit = std.dot(n, std.normalize(d.vec3f(-0.6, 0.6, 0.6)));
      const shade = params.$.relief * 0.28 * (1 - std.smoothstep(0.15, 0.6, lit));
      const tone = std.max(lined, shade);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-contours",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.lines = num(values, "lines", live.lines);
      live.scale = num(values, "scale", live.scale);
      live.indexEvery = num(values, "indexEvery", live.indexEvery);
      live.relief = num(values, "relief", live.relief);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
