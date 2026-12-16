// Stencil mask, from the TypeGPU `simple/stencil` example.
//
// One pass writes a rotating triangle into an `stencil8` texture. The next
// pass draws the same triangle into the region, and the stencil test keeps
// only the texels that match. No color target on the first pass: a stencil
// attachment is not a depth attachment.

import tgpu, { d } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface StencilProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "stencil";
  dispose(): void;
}

export async function startStencil(region: GpuRegion): Promise<StencilProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const triangleData = {
    vertices: tgpu.const(d.arrayOf(d.vec2f, 3), [
      d.vec2f(0, 0.5),
      d.vec2f(-0.5, -0.5),
      d.vec2f(0.5, -0.5),
    ]),
    uvs: tgpu.const(d.arrayOf(d.vec2f, 3), [d.vec2f(0.5, 1), d.vec2f(0, 0), d.vec2f(1, 0)]),
  };

  const rotationUniform = root.createUniform(d.mat2x2f, d.mat2x2f(1, 0, 0, 1));

  const vertexFn = tgpu.vertexFn({
    in: { vid: d.builtin.vertexIndex },
    out: { position: d.builtin.position, uv: d.vec2f },
  })((input) => {
    "use gpu";
    const pos = triangleData.vertices.$[input.vid];
    const uv = triangleData.uvs.$[input.vid];
    const rotatedPos = rotationUniform.$ * pos;
    return { position: d.vec4f(rotatedPos, 0, 1), uv };
  });

  const fragmentFn = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    return d.vec4f(input.uv, 0.35, 1);
  });

  const writeStencilPipeline = root
    .createRenderPipeline({
      vertex: vertexFn,
      depthStencil: {
        format: "stencil8",
        stencilFront: { passOp: "replace" },
      },
    })
    .withStencilReference(1);

  const testStencilPipeline = root
    .createRenderPipeline({
      vertex: vertexFn,
      fragment: fragmentFn,
      targets: { format },
      depthStencil: {
        format: "stencil8",
        stencilFront: { compare: "equal", passOp: "keep" },
      },
    })
    .withStencilReference(1);

  let size = { width: 0, height: 0 };
  const makeStencil = (width: number, height: number) =>
    root.createTexture({ size: [width, height], format: "stencil8" }).$usage("render");
  let stencil = makeStencil(1, 1);

  const rewrite = (): void => {
    const width = Math.max(1, region.pixelWidth);
    const height = Math.max(1, region.pixelHeight);
    if (width === size.width && height === size.height) return;
    stencil.destroy();
    size = { width, height };
    stencil = makeStencil(width, height);
    rotationUniform.write(d.mat2x2f(1, 0, 0, 1));
    writeStencilPipeline
      .withDepthStencilAttachment({
        view: stencil,
        stencilClearValue: 0,
        stencilLoadOp: "clear",
        stencilStoreOp: "store",
      })
      .draw(3);
  };

  let disposed = false;
  let speed = 0.5;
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
        stencil?.destroy?.();
      } catch {
        /* already gone */
      }
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "stencil",
    tune(values) {
      speed = readNum(values, "speed", 0.5);
    },
    frame(seconds) {
      if (disposed) return;
      rewrite();
      const angle = seconds * Math.PI * speed;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      rotationUniform.write(d.mat2x2f(cosA, -sinA, sinA, cosA));
      testStencilPipeline
        .withDepthStencilAttachment({
          view: stencil,
          stencilLoadOp: "load",
          stencilStoreOp: "store",
        })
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
