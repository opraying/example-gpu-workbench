// Indexed quad, from the TypeGPU `simple/square` example.
//
// Six indices, four vertices, one color per corner. The original example
// edits those colors from DOM controls. Here one corner walks a hue so the
// quad is not a single static frame.

import tgpu, { d } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface SquareProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "square";
  dispose(): void;
}

export async function startSquare(region: GpuRegion): Promise<SquareProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const colorBuffer = root
    .createBuffer(d.arrayOf(d.vec4f, 4), [
      d.vec4f(1, 0, 0, 1),
      d.vec4f(0, 1, 0, 1),
      d.vec4f(0, 0, 1, 1),
      d.vec4f(1, 1, 0, 1),
    ])
    .$usage("vertex");
  const indexBuffer = root.createBuffer(d.arrayOf(d.u16, 6), [0, 2, 1, 0, 3, 2]).$usage("index");
  const vertexLayout = tgpu.vertexLayout(d.arrayOf(d.vec4f));

  const vertex = tgpu.vertexFn({
    in: { idx: d.builtin.vertexIndex, color: d.vec4f },
    out: { color: d.vec4f, pos: d.builtin.position },
  })((input) => {
    "use gpu";
    const vertices = [
      d.vec2f(-0.8, -0.8),
      d.vec2f(0.8, -0.8),
      d.vec2f(0.8, 0.8),
      d.vec2f(-0.8, 0.8),
    ];
    return { color: input.color, pos: d.vec4f(vertices[input.idx], 0, 1) };
  });

  const fragment = tgpu.fragmentFn({
    in: { color: d.vec4f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    return input.color;
  });

  const pipeline = root
    .createRenderPipeline({
      attribs: { color: vertexLayout.attrib },
      vertex,
      fragment,
      targets: { format },
    })
    .withIndexBuffer(indexBuffer);

  let disposed = false;
  let speed = 0.7;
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
    kind: "square",
    tune(values) {
      speed = readNum(values, "speed", 0.7);
    },
    frame(seconds) {
      if (disposed) return;
      const hue = seconds * speed;
      colorBuffer.write([
        d.vec4f(0.5 + 0.5 * Math.sin(hue), 0.15, 0.2, 1),
        d.vec4f(0.1, 0.5 + 0.5 * Math.sin(hue + 2), 0.25, 1),
        d.vec4f(0.15, 0.25, 0.5 + 0.5 * Math.sin(hue + 4), 1),
        d.vec4f(0.9, 0.85, 0.2, 1),
      ]);
      pipeline
        .with(vertexLayout, colorBuffer)
        .withColorAttachment({
          view: context,
          clearValue: [0.02, 0.03, 0.06, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .drawIndexed(6);
    },
  };
}
