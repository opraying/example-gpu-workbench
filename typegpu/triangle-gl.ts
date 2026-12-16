// Purple-to-blue triangle, from `simple/triangle-gl`.
//
// The docs file forces WebGL with `initWithGL()`. The positions, UVs, and the
// mix are the same. They are a vertex buffer here, because indexing a
// `tgpu.const` array from an inline vertex function does not resolve on this
// host. The picture does not move.

import tgpu, { d, std } from "@verx/typegpu";
import { cos, sin } from "@verx/typegpu/std";
import type { GpuRegion } from "@verx/webgpu";

export interface TriangleGlProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "triangle-gl";
  dispose(): void;
}

const Vertex = d.struct({
  position: d.vec2f,
  uv: d.vec2f,
});

const purple = d.vec4f(0.769, 0.392, 1, 1);
const blue = d.vec4f(0.114, 0.447, 0.941, 1);

export async function startTriangleGl(region: GpuRegion): Promise<TriangleGlProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const corners = [
    { position: d.vec2f(0.0, 0.5), uv: d.vec2f(0.5, 1.0) },
    { position: d.vec2f(-0.5, -0.5), uv: d.vec2f(0.0, 0.0) },
    { position: d.vec2f(0.5, -0.5), uv: d.vec2f(1.0, 0.0) },
  ];
  const buffer = root.createBuffer(d.arrayOf(Vertex, 3), corners).$usage("vertex");
  const layout = tgpu.vertexLayout(d.arrayOf(Vertex));
  const angle = root.createUniform(d.f32, 0);

  const vertex = tgpu.vertexFn({
    in: { position: d.vec2f, uv: d.vec2f },
    out: { position: d.builtin.position, uv: d.vec2f },
  })((input) => {
    "use gpu";
    const turned = d.vec2f(
      input.position.x * cos(angle.$) - input.position.y * sin(angle.$),
      input.position.x * sin(angle.$) + input.position.y * cos(angle.$),
    );
    return {
      position: d.vec4f(turned, 0, 1),
      uv: input.uv,
    };
  });

  const fragment = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    return std.mix(purple, blue, (input.uv.x + input.uv.y) / 2);
  });

  const pipeline = root
    .createRenderPipeline({
      attribs: layout.attrib,
      vertex,
      fragment,
      targets: { format },
    })
    .with(layout, buffer);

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
    kind: "triangle-gl",
    tune(values) {
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      angle.write(seconds * speed);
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
