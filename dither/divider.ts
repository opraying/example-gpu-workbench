import { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { matrixIndex, type DitherMatrix } from "./matrices.ts";
import { inkRgb, PAPER_RGB } from "./palette.ts";
import { bool, matrixLevels, num, pickThreshold, quantise, str } from "./engine.ts";
import { openDither, present, type DitherProgram } from "./host.ts";

export type DividerParams = {
  fade: number;
  strength: number;
  thickness: number;
  cell: number;
  matrix: DitherMatrix;
  animate: boolean;
  ink: string;
};

const DEFAULTS: DividerParams = {
  fade: 0.6,
  strength: 0.6,
  thickness: 10,
  cell: 3,
  matrix: "bayer4",
  animate: false,
  ink: "ink",
};

const Params = d.struct({
  time: d.f32,
  cell: d.f32,
  matrix: d.f32,
  fade: d.f32,
  strength: d.f32,
  thickness: d.f32,
  levels: d.f32,
  res: d.vec2f,
  paper: d.vec3f,
  ink: d.vec3f,
});

export async function startDivider(
  region: GpuRegion,
  seed: Partial<DividerParams> = {},
): Promise<DitherProgram> {
  const host = await openDither(region);
  const layout = host.layout;
  const live: DividerParams = { ...DEFAULTS, ...seed };
  const pack = (seconds: number) => ({
    time: live.animate ? seconds : 0,
    cell: live.cell,
    matrix: matrixIndex(live.matrix),
    fade: live.fade,
    strength: live.strength,
    thickness: live.thickness,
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
      const half = (params.$.thickness * cellSize * 0.5) / res.y;
      const inRule = std.step(std.abs(uv.y - 0.5), half);
      const ramp = std.max(params.$.fade * 0.5, 0.0001);
      const edge = std.min(uv.x / ramp, (1 - uv.x) / ramp);
      const t = std.clamp(edge, 0, 1);
      const faded = params.$.strength * std.pow(t, 1.6);
      const along = std.select(params.$.strength, faded, params.$.fade > 0.001);
      const breathe = 1 + 0.04 * std.sin(params.$.time * 0.45);
      const tone = along * breathe * inRule;
      const mx = d.u32(cell.x);
      const my = d.u32(cell.y);
      const tBlue = layout.$.blue[(my % 64) * 64 + (mx % 64)];
      const inked = quantise(tone, pickThreshold(params.$.matrix, mx, my, tBlue), params.$.levels);
      return d.vec4f(std.mix(params.$.paper, params.$.ink, inked), 1);
    },
    targets: { format: host.format },
  });
  return {
    kind: "dither-divider",
    dispose: () => host.dispose(),
    tune(values) {
      live.ink = str(values, "ink", live.ink);
      const matrix = str(values, "matrix", live.matrix);
      live.matrix =
        matrix === "bayer2" || matrix === "bayer8" || matrix === "blue-noise" ? matrix : "bayer4";
      live.fade = num(values, "fade", live.fade);
      live.strength = num(values, "strength", live.strength);
      live.thickness = num(values, "thickness", live.thickness);
      live.cell = num(values, "cell", live.cell);
      live.animate = bool(values, "animate", live.animate);
    },
    frame(seconds) {
      paramsBuffer.write(pack(seconds));
      present(host, pipeline);
    },
  };
}
