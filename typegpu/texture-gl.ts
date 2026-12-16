// Sampled palette, from the TypeGPU `simple/texture-gl` example.
//
// A 4×4 byte palette is warped into a 128×128 surface, then shown through a
// slight barrel lens. The docs use `initWithGL()` and a DOM canvas. The bytes
// and both shaders are unchanged; the surface is drawn into a Holt region.

import { d, std, tgpu } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface TextureGlProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "texture-gl";
  dispose(): void;
}

export async function startTextureGl(region: GpuRegion): Promise<TextureGlProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const positions = tgpu.const(d.arrayOf(d.vec2f, 3), [
    d.vec2f(-1, -1),
    d.vec2f(3, -1),
    d.vec2f(-1, 3),
  ]);

  const fullscreenVertex = tgpu.vertexFn({
    in: { index: d.builtin.vertexIndex },
    out: { position: d.builtin.position, uv: d.vec2f },
  })((input) => {
    "use gpu";
    const position = positions.$[input.index];
    return {
      position: d.vec4f(position, 0, 1),
      uv: position * 0.5 + 0.5,
    };
  });

  const paletteTexture = root
    .createTexture({ size: [4, 4], format: "rgba8unorm" })
    .$usage("render", "sampled");
  const paletteRenderView = paletteTexture.createView("render");
  const paletteView = paletteTexture.createView();
  // Same 16 texels as the docs `paletteTexture.write`. A tight 16-byte row is
  // rejected by the copy (row stride must be a multiple of 256), which leaves
  // the texture cleared. Paint the texels instead.
  const palette = tgpu.const(d.arrayOf(d.vec4f, 16), [
    d.vec4f(1, 94 / 255, 120 / 255, 1),
    d.vec4f(1, 190 / 255, 92 / 255, 1),
    d.vec4f(80 / 255, 220 / 255, 190 / 255, 1),
    d.vec4f(91 / 255, 132 / 255, 1, 1),
    d.vec4f(1, 190 / 255, 92 / 255, 1),
    d.vec4f(80 / 255, 220 / 255, 190 / 255, 1),
    d.vec4f(91 / 255, 132 / 255, 1, 1),
    d.vec4f(188 / 255, 94 / 255, 1, 1),
    d.vec4f(80 / 255, 220 / 255, 190 / 255, 1),
    d.vec4f(91 / 255, 132 / 255, 1, 1),
    d.vec4f(188 / 255, 94 / 255, 1, 1),
    d.vec4f(1, 94 / 255, 120 / 255, 1),
    d.vec4f(91 / 255, 132 / 255, 1, 1),
    d.vec4f(188 / 255, 94 / 255, 1, 1),
    d.vec4f(1, 94 / 255, 120 / 255, 1),
    d.vec4f(1, 190 / 255, 92 / 255, 1),
  ]);
  const paintPalette = root.createRenderPipeline({
    vertex: fullscreenVertex,
    targets: { format: "rgba8unorm" },
    fragment: (input) => {
      "use gpu";
      const x = d.i32(std.min(input.uv.x, 0.999) * 4);
      const y = d.i32(std.min(input.uv.y, 0.999) * 4);
      return palette.$[y * 4 + x];
    },
  });
  const sampler = root.createSampler({
    addressModeU: "repeat",
    addressModeV: "repeat",
    magFilter: "nearest",
    minFilter: "nearest",
  });

  const warpFreq = root.createUniform(d.f32, 18);
  const warpAmount = root.createUniform(d.f32, 0.12);
  const lensStrength = root.createUniform(d.f32, 0.18);
  const phase = root.createUniform(d.f32, 0);

  const surfaceTexture = root
    .createTexture({ size: [128, 128], format: "rgba8unorm" })
    .$usage("render", "sampled");
  const surfaceRenderView = surfaceTexture.createView("render");
  const surfaceSampledView = surfaceTexture.createView();

  const paintSurface = root.createRenderPipeline({
    vertex: fullscreenVertex,
    targets: { format: "rgba8unorm" },
    fragment: (input) => {
      "use gpu";
      const warpedUv =
        input.uv * 4 +
        d.vec2f(
          std.sin(input.uv.y * warpFreq.$ + phase.$),
          std.cos(input.uv.x * warpFreq.$ + phase.$),
        ) *
          warpAmount.$;
      return std.textureSample(paletteView.$, sampler.$, warpedUv);
    },
  });

  const showSurface = root.createRenderPipeline({
    vertex: fullscreenVertex,
    targets: { format },
    fragment: (input) => {
      "use gpu";
      const centered = input.uv - 0.5;
      const lens = centered * (1 + std.length(centered) * lensStrength.$) + 0.5;
      return std.textureSample(surfaceSampledView.$, sampler.$, lens);
    },
  });

  let disposed = false;
  let speed = 1;
  let warpFreqVal = 18;
  let warpAmountVal = 0.12;
  let lensStrengthVal = 0.18;
  const readNum = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: number,
  ): number => {
    const value = values[path];
    return typeof value === "number" && Number.isFinite(value) ? value : fallback;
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
    kind: "texture-gl",
    tune(values) {
      speed = readNum(values, "speed", 1);
      warpFreqVal = readNum(values, "warpFreq", 18);
      warpAmountVal = readNum(values, "warpAmount", 0.12);
      lensStrengthVal = readNum(values, "lensStrength", 0.18);
    },
    frame(seconds) {
      if (disposed) return;
      phase.write(seconds * speed);
      warpFreq.write(warpFreqVal);
      warpAmount.write(warpAmountVal);
      lensStrength.write(lensStrengthVal);
      paintPalette
        .withColorAttachment({
          view: paletteRenderView,
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 1],
        })
        .draw(3);
      paintSurface
        .withColorAttachment({
          view: surfaceRenderView,
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 1],
        })
        .draw(3);
      showSurface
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
