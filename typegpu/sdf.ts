// A disk drawn by a signed distance, using `@typegpu/sdf`.
//
// `sdDisk` returns the distance from a point to the circle's edge. The
// fragment paints the interior. The radius moves with the frame clock so the
// shape is not a still image.

import { sdDisk } from "@typegpu/sdf";
import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface SdfProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "sdf";
  dispose(): void;
}

export async function startSdf(region: GpuRegion): Promise<SdfProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();
  const radius = root.createUniform(d.f32, 0.45);

  const pipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: (input) => {
      "use gpu";
      const p = (input.uv - d.vec2f(0.5)) * 2;
      const dist = sdDisk(p, radius.$);
      const inside = std.smoothstep(0.02, 0, dist);
      return d.vec4f(0.25, 0.55, 0.95, 1) * inside + d.vec4f(0.02, 0.03, 0.06, 1) * (1 - inside);
    },
    targets: { format },
  });

  let disposed = false;
  let baseRadius = 0.35;
  let pulse = 0.12;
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
    kind: "sdf",
    tune(values) {
      baseRadius = readNum(values, "baseRadius", 0.35);
      pulse = readNum(values, "pulse", 0.12);
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      radius.write(baseRadius + pulse * Math.sin(seconds * speed));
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
