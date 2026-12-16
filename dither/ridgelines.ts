import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type RidgelinesParams = {
  lines: number;
  amplitude: number;
  spread: number;
  shade: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: RidgelinesParams = {
  lines: 32,
  amplitude: 1,
  spread: 0.5,
  shade: 0.25,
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
  amplitude: d.f32,
  spread: d.f32,
  shade: d.f32,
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

const ridgeHeight = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((x, fi, t, k, spread, amplitude) => {
  "use gpu";
  const centred = (x - 0.5) / spread;
  const envelope = std.exp(-centred * centred * 5.5);
  const n1 = snoise(d.vec2f(x * 7 * k + fi * 0.37, fi * 0.61 + t * 0.05));
  const n2 = snoise(d.vec2f(x * 17 * k - fi * 0.53, fi * 1.3 - t * 0.07));
  const peaks = std.max(n1 * 0.8 + n2 * 0.25 + 0.1, 0);
  const ripple = 0.1 * snoise(d.vec2f(x * 36 * k, fi * 2.1 + t * 0.03));
  return envelope * (peaks * peaks * 4.5 + ripple + 0.25) * amplitude;
});

const ridgeStroke = tgpu.fn(
  [d.f32, d.vec2f, d.f32, d.f32, d.f32, d.f32, d.vec4f, d.vec2f],
  d.f32,
)((prev, uv, fi, count, spacing, t, pack, res) => {
  "use gpu";
  const amplitude = pack.x;
  const spread = pack.y;
  const shadeAmt = pack.z;
  const freq = pack.w;
  const cellX = 1 / res.x;
  const reach = 6.3 * amplitude * spacing + (cellX * res.x) / res.y;
  const base = 0.86 - fi * spacing;
  if (fi + 0.5 > count) {
    return prev;
  }
  if (uv.y > base + reach) {
    return prev;
  }
  if (base - uv.y > 6 * spacing) {
    return 0;
  }
  const h = ridgeHeight(uv.x, fi, t, freq, spread, amplitude);
  const y = base + h * spacing;
  const under = (y - uv.y) / spacing;
  const shade = shadeAmt * std.smoothstep(0.6, 3, h) * std.exp(-under * 0.7);
  if (under > 1) {
    return shade;
  }
  const yNext = base + ridgeHeight(uv.x + cellX, fi, t, freq, spread, amplitude) * spacing;
  const slope = (yNext - y) * res.y;
  const dist = (std.abs(uv.y - y) * res.y) / std.sqrt(1 + slope * slope);
  const line = std.step(dist, 0.5);
  const body = std.select(prev, shade, uv.y < y);
  return std.max(body, line);
});

const ridgeOctet = tgpu.fn(
  [d.f32, d.vec2f, d.f32, d.f32, d.f32, d.f32, d.vec4f, d.vec2f],
  d.f32,
)((prev, uv, start, count, spacing, t, pack, res) => {
  "use gpu";
  const s0 = ridgeStroke(prev, uv, start, count, spacing, t, pack, res);
  const s1 = ridgeStroke(s0, uv, start + 1, count, spacing, t, pack, res);
  const s2 = ridgeStroke(s1, uv, start + 2, count, spacing, t, pack, res);
  const s3 = ridgeStroke(s2, uv, start + 3, count, spacing, t, pack, res);
  const s4 = ridgeStroke(s3, uv, start + 4, count, spacing, t, pack, res);
  const s5 = ridgeStroke(s4, uv, start + 5, count, spacing, t, pack, res);
  const s6 = ridgeStroke(s5, uv, start + 6, count, spacing, t, pack, res);
  return ridgeStroke(s6, uv, start + 7, count, spacing, t, pack, res);
});

export async function startRidgelines(
  region: GpuRegion,
  seed: Partial<RidgelinesParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: RidgelinesParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 8,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    lines: Math.min(56, Math.max(6, live.lines)),
    amplitude: Math.max(0, live.amplitude),
    spread: Math.min(1, Math.max(0.1, live.spread)),
    shade: Math.min(0.5, Math.max(0, live.shade)),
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
      const top = 0.86;
      const bottom = 0.1;
      const count = std.min(params.$.lines, std.floor(((top - bottom) * res.y) / 4.5) + 1);
      const spacing = (top - bottom) / std.max(count - 1, 1);
      const freq = std.clamp(res.x / res.y / 1.3, 0.45, 1.4);
      const pack = d.vec4f(params.$.amplitude, params.$.spread, params.$.shade, freq);
      const t = params.$.time;
      const o0 = ridgeOctet(0, uv, 0, count, spacing, t, pack, res);
      const o1 = ridgeOctet(o0, uv, 8, count, spacing, t, pack, res);
      const o2 = ridgeOctet(o1, uv, 16, count, spacing, t, pack, res);
      const o3 = ridgeOctet(o2, uv, 24, count, spacing, t, pack, res);
      const o4 = ridgeOctet(o3, uv, 32, count, spacing, t, pack, res);
      const o5 = ridgeOctet(o4, uv, 40, count, spacing, t, pack, res);
      const tone = ridgeOctet(o5, uv, 48, count, spacing, t, pack, res);
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-ridgelines",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.lines = num(values, "lines", live.lines);
      live.amplitude = num(values, "amplitude", live.amplitude);
      live.spread = num(values, "spread", live.spread);
      live.shade = num(values, "shade", live.shade);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
