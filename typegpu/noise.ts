// Perlin field, from `rendering/perlin-noise`.
//
// `@typegpu/noise` keeps a gradient cache on the device. The fragment samples
// `perlin3d` once per pixel. Grid size and sharpness stay fixed; time is the
// only value rewritten each frame. The docs example switches sharpening
// functions from a control panel. This scene uses the exponential one.

import { perlin3d } from "@typegpu/noise";
import tgpu, { common, d } from "@verx/typegpu";
import { abs, mix, mul, pow, sign } from "@verx/typegpu/std";
import type { GpuRegion } from "@verx/webgpu";

export interface NoiseProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "noise";
  dispose(): void;
}

const DEPTH = 10;

const exponentialSharpen = (n: number, sharpness: number): number => {
  "use gpu";
  return sign(n) * pow(abs(n), 1 - sharpness);
};

export async function startNoise(region: GpuRegion): Promise<NoiseProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const perlinCacheConfig = perlin3d.dynamicCacheConfig();
  const dynamicLayout = tgpu.bindGroupLayout({ ...perlinCacheConfig.layout });
  const gridSize = root.createUniform(d.f32, 4);
  const time = root.createUniform(d.f32, 0);
  const sharpness = root.createUniform(d.f32, 0.5);
  const perlinCache = perlinCacheConfig.instance(root, d.vec3u(4, 4, DEPTH));
  const bindGroup = root.createBindGroup(dynamicLayout, perlinCache.bindings);

  const pipeline = root.pipe(perlinCacheConfig.inject(dynamicLayout.$)).createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: (input) => {
      "use gpu";
      const suv = mul(gridSize.$, input.uv);
      const n = perlin3d.sample(d.vec3f(suv, time.$));
      const sharp = exponentialSharpen(n, sharpness.$);
      const n01 = sharp * 0.5 + 0.5;
      const dark = d.vec3f(0, 0.2, 1);
      const light = d.vec3f(1, 0.3, 0.5);
      return d.vec4f(mix(dark, light, n01), 1);
    },
    targets: { format },
  });

  let disposed = false;
  let grid = 4;
  let sharp = 0.5;
  let speed = 0.2;
  const read = (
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
    kind: "noise",
    tune(values) {
      grid = read(values, "gridSize", 4);
      sharp = read(values, "sharpness", 0.5);
      speed = read(values, "speed", 0.2);
    },
    frame(seconds) {
      if (disposed) return;
      gridSize.write(grid);
      sharpness.write(sharp);
      time.write((seconds * speed) % DEPTH);
      pipeline
        .with(bindGroup)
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
