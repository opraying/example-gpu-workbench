// Shifting gradient, from `react/shifting-gradient`.
//
// The docs example is a React component: `useRoot`, `useUniform`, `useFrame`,
// `useConfigureContext`, and a `<canvas>`. Those hooks are not used here. The
// same fullscreen fragment runs from Holt's frame callback. The four hex
// colors are mixed in Oklab with `@typegpu/color`, then drawn as RGB.

import { hexToOklab, oklabToRgb } from "@typegpu/color";
import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface ShiftProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "shift";
  dispose(): void;
}

export async function startShift(region: GpuRegion): Promise<ShiftProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never, alphaMode: "premultiplied" });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();
  const time = root.createUniform(d.f32, 0);

  const pipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: (input) => {
      "use gpu";
      const fromStart = hexToOklab("#ff0000");
      const fromEnd = hexToOklab("#0000ff");
      const from = std.mix(fromStart, fromEnd, std.sin(time.$) * 0.5 + 0.5);

      const toStart = hexToOklab("#00ff00");
      const toEnd = hexToOklab("#ff00ff");
      const to = std.mix(toStart, toEnd, std.cos(time.$ * 1.5) * 0.5 + 0.5);

      const mixed = std.mix(
        from,
        to,
        (input.uv.x * 2 - 1) * 0.5 + std.sin(time.$ + input.uv.y * 3) * 0.5,
      );

      return d.vec4f(oklabToRgb(mixed), 1);
    },
    targets: { format },
  });

  let disposed = false;
  let speed = 1;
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
    kind: "shift",
    tune(values) {
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      time.write(seconds * speed);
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
