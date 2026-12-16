// Oklab slice, from `simple/oklab`.
//
// A fullscreen triangle. Vertical is lightness, horizontal is chroma along one
// hue. In-gamut pixels are the clipped sRGB color. Out-of-gamut pixels are
// that color times the example's checker (0.9 or 1). The docs page sets this
// from `defineControls`: hue 0, gamut clip "Ad. L 0.5", alpha 0.05, pattern
// "Checker". A CSS probe follows the pointer and does not change the gradient.
// There is no DOM here. Hue is the slider that rotates the slice, so it
// advances across 0..2π with the frame clock. Clip, alpha, and the checker
// stay on the values the page applies at startup.

import {
  oklabGamutClip,
  oklabGamutClipAlphaAccess,
  oklabGamutClipSlot,
  oklabToLinearRgb,
  oklabToRgb,
} from "@typegpu/color";
import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface OklabProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "oklab";
  dispose(): void;
}

const scaleView = (pos: d.v2f): d.v2f => {
  "use gpu";
  return d.vec2f(0.3 * pos.x, (pos.y * 1.2 + 1) * 0.5);
};

const patternFn = tgpu.fn([d.vec2f, d.vec3f], d.f32);

const patternCheckers = patternFn((uv) => {
  "use gpu";
  const suv = std.floor(uv.mul(20));
  return suv.x + suv.y - 2 * std.floor((suv.x + suv.y) * 0.5);
});

const patternSlot = tgpu.slot(patternCheckers);

export async function startOklab(region: GpuRegion): Promise<OklabProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const uniforms = root.createUniform(d.struct({ hue: d.f32, alpha: d.f32 }), {
    hue: 0,
    alpha: 0.05,
  });

  const mainFragment = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    const uv = input.uv.sub(0.5).mul(d.vec2f(2, -2));

    const hue = uniforms.$.hue;
    const pos = scaleView(uv);
    const yzDir = d.vec2f(std.cos(hue), std.sin(hue));
    const lab = d.vec3f(pos.y, yzDir.mul(pos.x));
    const rgb = oklabToLinearRgb(lab);
    const outOfGamut = std.any(std.lt(rgb, d.vec3f(0))) || std.any(std.gt(rgb, d.vec3f(1)));

    const clipLab = oklabGamutClipSlot.$(lab);
    const color = oklabToRgb(lab);

    const patternScaled = patternSlot.$(uv, clipLab) * 0.1 + 0.9;

    return d.vec4f(std.select(color, color.mul(patternScaled), outOfGamut), 1);
  });

  const pipeline = root
    .with(patternSlot, patternCheckers)
    .with(oklabGamutClipSlot, oklabGamutClip.adaptiveL05)
    .with(oklabGamutClipAlphaAccess, () => uniforms.$.alpha)
    .createRenderPipeline({
      vertex: common.fullScreenTriangle,
      fragment: mainFragment,
      targets: { format },
    });

  let disposed = false;
  let hueSpeed = 0.5;
  let alpha = 0.05;
  let autoHue = true;
  let hue = 0;
  const readNum = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: number,
  ): number => {
    const value = values[path];
    return typeof value === "number" && Number.isFinite(value) ? value : fallback;
  };
  const readBool = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: boolean,
  ): boolean => {
    const value = values[path];
    return typeof value === "boolean" ? value : fallback;
  };
  return {
    dispose() {
      if (disposed) return;
      disposed = true;
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "oklab",
    tune(values) {
      hueSpeed = readNum(values, "hueSpeed", 0.5);
      alpha = readNum(values, "alpha", 0.05);
      autoHue = readBool(values, "autoHue", true);
      hue = readNum(values, "hue", 0);
    },
    frame(seconds) {
      if (disposed) return;
      const nextHue = autoHue ? (seconds * hueSpeed) % (Math.PI * 2) : hue;
      uniforms.patch({ hue: nextHue, alpha });
      pipeline
        .withColorAttachment({
          view: context,
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 1],
        })
        .draw(3);
    },
  };
}
