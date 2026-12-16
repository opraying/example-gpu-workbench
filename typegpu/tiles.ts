// Gradient tiles, from the TypeGPU `simple/gradient-tiles` example.
//
// A fullscreen triangle whose fragment color is `floor(uv * span) / span`.
// The span is a uniform rewritten every frame, so the tiles drift without a
// vertex buffer.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface TilesProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "tiles";
  dispose(): void;
}

export async function startTiles(region: GpuRegion): Promise<TilesProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const spanUniform = root.createUniform(d.vec2f, d.vec2f(8, 8));
  const fragment = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    const red = std.floor(input.uv.x * spanUniform.$.x) / spanUniform.$.x;
    const green = std.floor(input.uv.y * spanUniform.$.y) / spanUniform.$.y;
    return d.vec4f(red, green, 0.5, 1);
  });

  const pipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment,
    targets: { format },
  });

  let disposed = false;
  let baseSpan = 4;
  let spanRange = 14;
  let yScale = 0.7;
  let speed = 0.6;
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
    kind: "tiles",
    tune(values) {
      baseSpan = readNum(values, "baseSpan", 4);
      spanRange = readNum(values, "spanRange", 14);
      yScale = readNum(values, "yScale", 0.7);
      speed = readNum(values, "speed", 0.6);
    },
    frame(seconds) {
      if (disposed) return;
      const span = baseSpan + (Math.sin(seconds * speed) * 0.5 + 0.5) * spanRange;
      spanUniform.write(d.vec2f(span, span * yScale));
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
