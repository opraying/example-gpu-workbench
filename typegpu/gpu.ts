// TypeGPU driving one Verx region.
//
// The library is unmodified and knows nothing about Verx: it reaches the
// host through `navigator.gpu` and the region's `getContext("webgpu")`. The
// device it is handed is the one the DrawList compositor also renders through,
// so a region's pixels are on the queue before the UI pass samples them.
//
// The uniform written every frame is the point of the whole path: a JS value
// that changes per tick, uploaded on the existing queue, drawn into the region
// texture, and composited in the same submission.

import tgpu, { common, d } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface TypeGpuProgram {
  /** Advance the dynamic value and record this tick's draw. */
  frame(elapsedSeconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "flat";
  readonly backend: string;
  dispose(): void;
}

/** `navigator.gpu` is installed only when the plan granted `gpu.render`. */
function preferredFormat(): GPUTextureFormat {
  const gpu = (navigator as unknown as { gpu?: { getPreferredCanvasFormat(): GPUTextureFormat } })
    .gpu;
  if (!gpu) throw new Error("navigator.gpu is not installed on this host");
  return gpu.getPreferredCanvasFormat();
}

export async function startTypeGpu(region: GpuRegion): Promise<TypeGpuProgram> {
  const root = await tgpu.init();
  // A region is not a DOM canvas: it exposes `getContext("webgpu")` and hands
  // back a context whose `getCurrentTexture()` is the region's own texture.
  const context = root.configureContext({ canvas: region as never });
  const format = preferredFormat();

  // One vec4 rewritten every frame, so the animation is a JS value crossing
  // `writeBuffer` rather than a shader constant.
  const color = root.createUniform(d.vec4f);

  // TGSL: `"use gpu"` is what `@effect-x/tsc` wraps with `__TYPEGPU_META__`.
  // A tagged template here would be raw WGSL, which could not name the `color` slot.
  const fragment = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })(() => {
    "use gpu";
    return color.$;
  });

  const pipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment,
    targets: { format },
  });

  let disposed = false;
  let speed = 1.1;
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
    kind: "flat",
    backend: format,
    tune(values) {
      speed = readNum(values, "speed", 1.1);
    },
    frame(elapsedSeconds) {
      if (disposed) return;
      const phase = elapsedSeconds * speed;
      color.write(
        d.vec4f(
          0.5 + 0.5 * Math.sin(phase),
          0.5 + 0.5 * Math.sin(phase + 2.094),
          0.5 + 0.5 * Math.sin(phase + 4.189),
          1,
        ),
      );
      pipeline
        .withColorAttachment({
          view: context.getCurrentTexture().createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 1],
        })
        .draw(3);
    },
  };
}
