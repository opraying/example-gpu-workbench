// A single triangle with a color on each vertex.
//
// Smaller than the cube on purpose: no index buffer, no depth, no culling.
// One vertex buffer and one uniform angle, so a resize or a scene switch has
// a path that is only `draw(3)`.

import tgpu, { d } from "@verx/typegpu";
import { cos, sin } from "@verx/typegpu/std";
import type { GpuRegion } from "@verx/webgpu";

export interface TriangleProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "triangle";
  dispose(): void;
}

const Vertex = d.struct({
  position: d.vec2f,
  color: d.vec3f,
});

export async function startTriangle(region: GpuRegion): Promise<TriangleProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const corners = [
    { position: d.vec2f(0, 0.7), color: d.vec3f(0.95, 0.35, 0.3) },
    { position: d.vec2f(-0.7, -0.55), color: d.vec3f(0.25, 0.75, 0.45) },
    { position: d.vec2f(0.7, -0.55), color: d.vec3f(0.3, 0.5, 0.95) },
  ];
  const vertices = root.createBuffer(d.arrayOf(Vertex, 3), corners).$usage("vertex");
  const layout = tgpu.vertexLayout(d.arrayOf(Vertex));
  const angle = root.createUniform(d.f32);

  const vertex = tgpu.vertexFn({
    in: { position: d.vec2f, color: d.vec3f },
    out: { position: d.builtin.position, color: d.vec3f },
  })((input) => {
    "use gpu";
    const turned = d.vec2f(
      input.position.x * cos(angle.$) - input.position.y * sin(angle.$),
      input.position.x * sin(angle.$) + input.position.y * cos(angle.$),
    );
    return { position: d.vec4f(turned, 0, 1), color: input.color };
  });

  const fragment = tgpu.fragmentFn({
    in: { color: d.vec3f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    return d.vec4f(input.color, 1);
  });

  const pipeline = root
    .createRenderPipeline({
      attribs: layout.attrib,
      vertex,
      fragment,
      targets: { format },
      primitive: { topology: "triangle-list" },
    })
    .with(layout, vertices);

  let disposed = false;
  let speed = 0.8;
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
    kind: "triangle",
    tune(values) {
      speed = readNum(values, "speed", 0.8);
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
