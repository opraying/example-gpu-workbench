import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import {
  bool,
  fbm,
  matrixLevels,
  num,
  pickThreshold,
  quantise,
  str,
  valueNoise,
} from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type AuroraDirection = "up" | "down";
export type AuroraMask = "none" | "top" | "bottom" | "edges";

export type AuroraParams = {
  curtains: number;
  height: number;
  spread: number;
  sway: number;
  turbulence: number;
  rays: number;
  length: number;
  glow: number;
  intensity: number;
  shimmer: number;
  scale: number;
  tilt: number;
  drift: number;
  direction: AuroraDirection;
  mask: AuroraMask;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: AuroraParams = {
  curtains: 3,
  height: 0.42,
  spread: 0.11,
  sway: 1,
  turbulence: 0.6,
  rays: 8,
  length: 0.45,
  glow: 0.9,
  intensity: 0.95,
  shimmer: 0.2,
  scale: 1,
  tilt: 0,
  drift: 0,
  direction: "up",
  mask: "none",
  cell: 3,
  matrix: "bayer8",
  animate: true,
  ink: "ink",
};

const MASK = { none: 0, top: 1, bottom: 2, edges: 3 } as const;

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  curtains: d.f32,
  height: d.f32,
  spread: d.f32,
  sway: d.f32,
  turbulence: d.f32,
  rays: d.f32,
  rayLength: d.f32,
  glow: d.f32,
  intensity: d.f32,
  shimmer: d.f32,
  scale: d.f32,
  tilt: d.f32,
  drift: d.f32,
  flip: d.f32,
  mask: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

const curtainLight = tgpu.fn(
  [d.vec2f, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((p, x, fi, t, curtains, height, spread, sway, turbulence, rays, decayBase, glow) => {
  "use gpu";
  const active = std.step(fi + 0.5, curtains);
  const depth = fi / std.max(curtains - 1, 1);
  const edge =
    height +
    fi * spread +
    sway * 0.11 * valueNoise(d.vec2f(x * 0.55 + fi * 3.1, t * 0.035 + fi * 1.7)) +
    turbulence * 0.05 * valueNoise(d.vec2f(x * 2.1 - fi * 1.3, t * 0.07 + fi));
  const above = p.y - edge;
  const fall = std.exp(-above * decayBase * (1 + fi * 0.4));
  const climb = std.exp(above * 48);
  const sheet = std.select(climb, fall, above > 0);
  const bend = valueNoise(d.vec2f(x * 0.8, t * 0.03 + fi)) * (0.25 + 0.35 * sway);
  const rx = (x + bend) * rays;
  const band = std.mix(
    0.2,
    1,
    std.smoothstep(0.25, 0.75, fbm(d.vec2f(rx + fi * 9, t * 0.045 + fi))),
  );
  const needles = band * (0.75 + 0.25 * valueNoise(d.vec2f(rx * 3.2, fi * 4 + t * 0.02)));
  const patch = std.mix(
    0.3,
    1,
    std.smoothstep(0.25, 0.7, fbm(d.vec2f(x * 0.45 + fi * 5, t * 0.02 + fi * 2))),
  );
  const rim = std.exp(-std.abs(above) * 34) * glow;
  const hazeUp = std.exp(-above * 5) * 0.09;
  const hazeDn = std.exp(above * 14) * 0.05;
  const haze = std.select(hazeDn, hazeUp, above > 0);
  const contrib =
    (sheet * needles + rim * (0.5 + 0.5 * needles) + haze) * patch * std.mix(1, 0.5, depth);
  return contrib * active;
});

export async function startAurora(
  region: GpuRegion,
  seed: Partial<AuroraParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: AuroraParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 4,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    curtains: live.curtains,
    height: live.height,
    spread: live.spread,
    sway: live.sway,
    turbulence: live.turbulence,
    rays: live.rays,
    rayLength: live.length,
    glow: live.glow,
    intensity: live.intensity,
    shimmer: live.shimmer,
    scale: live.scale,
    tilt: (live.tilt * Math.PI) / 180,
    drift: live.drift,
    flip: live.direction === "down" ? 1 : 0,
    mask: MASK[live.mask],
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
      const raw = d.vec2f((uv.x - 0.5) * aspect, uv.y - 0.5);
      const flipped = d.vec2f(raw.x, std.select(raw.y, -raw.y, params.$.flip > 0.5));
      const c = std.cos(params.$.tilt);
      const s = std.sin(params.$.tilt);
      const p =
        d.vec2f(c * flipped.x + s * flipped.y, -s * flipped.x + c * flipped.y) + d.vec2f(0, 0.5);
      const x = p.x * params.$.scale + t * params.$.drift * 0.04;
      const decayBase = std.mix(15, 2.2, params.$.rayLength);
      const curtains = params.$.curtains;
      const height = params.$.height;
      const spread = params.$.spread;
      const sway = params.$.sway;
      const turbulence = params.$.turbulence;
      const rays = params.$.rays;
      const glow = params.$.glow;
      const l0 = curtainLight(
        p,
        x,
        0,
        t,
        curtains,
        height,
        spread,
        sway,
        turbulence,
        rays,
        decayBase,
        glow,
      );
      const l1 = curtainLight(
        p,
        x,
        1,
        t,
        curtains,
        height,
        spread,
        sway,
        turbulence,
        rays,
        decayBase,
        glow,
      );
      const l2 = curtainLight(
        p,
        x,
        2,
        t,
        curtains,
        height,
        spread,
        sway,
        turbulence,
        rays,
        decayBase,
        glow,
      );
      const l3 = curtainLight(
        p,
        x,
        3,
        t,
        curtains,
        height,
        spread,
        sway,
        turbulence,
        rays,
        decayBase,
        glow,
      );
      const l4 = curtainLight(
        p,
        x,
        4,
        t,
        curtains,
        height,
        spread,
        sway,
        turbulence,
        rays,
        decayBase,
        glow,
      );
      const l5 = curtainLight(
        p,
        x,
        5,
        t,
        curtains,
        height,
        spread,
        sway,
        turbulence,
        rays,
        decayBase,
        glow,
      );
      const light = l0 + l1 + l2 + l3 + l4 + l5;
      const ripple =
        0.5 + 0.5 * std.sin(t * 0.8 + p.x * 4 + 2 * valueNoise(d.vec2f(p.x * 2.5, t * 0.15)));
      const rawTone =
        (1 - std.exp(-light * 1.25)) * params.$.intensity * (1 - params.$.shimmer * 0.45 * ripple);
      const keepEdges = std.smoothstep(0, 0.22, uv.x) * std.smoothstep(1, 0.78, uv.x);
      const keepBottom = std.smoothstep(0.02, 0.4, uv.y);
      const keepTop = std.smoothstep(0.98, 0.6, uv.y);
      const keepLow = std.select(1, keepTop, params.$.mask > 0.5);
      const keepMid = std.select(keepLow, keepBottom, params.$.mask > 1.5);
      const keep = std.select(keepMid, keepEdges, params.$.mask > 2.5);
      const tone = rawTone * keep;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-aurora",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer4" || matrix === "blue-noise" ? matrix : "bayer8";
      live.curtains = num(values, "curtains", live.curtains);
      live.height = num(values, "height", live.height);
      live.spread = num(values, "spread", live.spread);
      live.sway = num(values, "sway", live.sway);
      live.turbulence = num(values, "turbulence", live.turbulence);
      live.rays = num(values, "rays", live.rays);
      live.length = num(values, "length", live.length);
      live.glow = num(values, "glow", live.glow);
      live.intensity = num(values, "intensity", live.intensity);
      live.shimmer = num(values, "shimmer", live.shimmer);
      live.scale = num(values, "scale", live.scale);
      live.tilt = num(values, "tilt", live.tilt);
      live.drift = num(values, "drift", live.drift);
      const direction = str(values, "direction", live.direction);
      live.direction = direction === "down" ? "down" : "up";
      const mask = str(values, "mask", live.mask);
      live.mask = mask === "top" || mask === "bottom" || mask === "edges" ? mask : "none";
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
