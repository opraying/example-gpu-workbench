// Spinning triangle, from `react/spinning-triangle`.
//
// The docs example is a React component: `useRoot`, `useUniform`, `useFrame`,
// and a `<canvas>`. Those hooks are not used here. The same shaders run from
// the Holt frame callback, which the Solid app already drives with `onFrame`.
// Color conversion stays `@typegpu/color`: hex to Oklab at startup, Oklab to
// RGB inside the fragment.

import { hexToOklab, oklabToRgb } from "@typegpu/color";
import tgpu, { d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface SpinProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "spin";
  dispose(): void;
}

const purple = hexToOklab("#c463ff");
const blue = hexToOklab("#22ffff");

function rotate(v: d.v2f, angle: number): d.v2f {
  "use gpu";
  return d.vec2f(
    v.x * std.cos(angle) - v.y * std.sin(angle),
    v.x * std.sin(angle) + v.y * std.cos(angle),
  );
}

function getGradientColor(ratio: number) {
  "use gpu";
  return oklabToRgb(std.mix(purple, blue, ratio));
}

const vertices = tgpu.const(d.arrayOf(d.vec2f, 3), [
  d.vec2f(0, 1),
  rotate(d.vec2f(0, 1), (Math.PI * 2) / 3),
  rotate(d.vec2f(0, 1), (Math.PI * 4) / 3),
]);

export async function startSpin(region: GpuRegion): Promise<SpinProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();
  const time = root.createUniform(d.f32, 0);

  const pipeline = root.createRenderPipeline({
    vertex: (input) => {
      "use gpu";
      const local = vertices.$[input.$vertexIndex];
      const rotated = rotate(local, time.$ * 0.1);
      return {
        $position: d.vec4f(rotated * 0.7, 0, 1),
        dist0: std.length(local - vertices.$[0]),
        dist1: std.length(local - vertices.$[1]),
        dist2: std.length(local - vertices.$[2]),
      };
    },
    fragment: (input) => {
      "use gpu";
      const dist = 1 / (1.4 - std.min(input.dist0, input.dist1, input.dist2));
      const albedo = getGradientColor(std.fract(dist * 2 - time.$) * 2 - 1 + std.cos(time.$));
      return d.vec4f(albedo, 1);
    },
    targets: { format },
  });

  let disposed = false;
  let speed = 1;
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
    kind: "spin",
    tune(values) {
      const value = values.speed;
      speed = typeof value === "number" && Number.isFinite(value) ? value : 1;
    },
    frame(seconds) {
      if (disposed) return;
      time.write(seconds * speed);
      pipeline
        .withColorAttachment({
          view: context,
          clearValue: [0.02, 0.03, 0.06, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .draw(3);
    },
  };
}
