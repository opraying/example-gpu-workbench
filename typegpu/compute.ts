// A third scene: a compute dispatch whose results are the pixels on screen.
//
// The two halves are the standard pairing. A compute pass fills a storage
// buffer with one `vec4f` per texel; a render pass reads that buffer in its
// fragment stage and writes the region's texture. Both stages are driven by the
// same TypeGPU root, and the buffer between them never leaves the GPU.
//
// This exercises the compute half of the WebGPU surface end to end: a storage
// binding the shader writes through, `dispatchWorkgroups` covering the texel
// count, a read-only storage binding in a fragment shader, and both passes in
// one encoder so they land in one submission.
//
// The library is unmodified: nothing here imports a Holt GPU API.

import tgpu, { common, d } from "@verx/typegpu";
import { cos, sin } from "@verx/typegpu/std";
import type { GpuRegion } from "@verx/webgpu";

export interface ComputeProgram {
  /** Dispatch this tick's wave and draw it. */
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "compute";
  dispose(): void;
}

/** One dispatch call covers an 8x8 tile of texels. */
const WORKGROUP = 8;

export async function startCompute(region: GpuRegion): Promise<ComputeProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  // The texel count is fixed by the region's texture, so the buffer, both
  // pipelines and both bind groups are built once.
  const width = region.pixelWidth;
  const height = region.pixelHeight;
  const texels = width * height;

  // One `vec4f` per texel: the compute stage writes it, the fragment stage
  // reads it, and the stride matches an RGBA texel. The layout's `$` is what a
  // shader names an element through.
  const colors = root.createBuffer(d.arrayOf(d.vec4f, texels)).$usage("storage");
  const computeLayout = tgpu.bindGroupLayout({
    colors: { storage: d.arrayOf(d.vec4f, texels), access: "mutable" },
  });
  const presentLayout = tgpu.bindGroupLayout({
    colors: { storage: d.arrayOf(d.vec4f, texels), access: "readonly" },
  });
  const time = root.createUniform(d.f32);
  // The row stride, so a fragment can turn its normalized position into a
  // storage index. Known when the pipeline is built, but a uniform because the
  // region can be resized after layout settles.
  const frameSize = root.createUniform(d.vec2u);

  const fill = tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [WORKGROUP, WORKGROUP],
  })((input) => {
    "use gpu";
    // The dispatch grid is rounded up, so the tail of the last row and column
    // has to be dropped or the write runs past the buffer.
    if (input.gid.x >= d.u32(width) || input.gid.y >= d.u32(height)) {
      return;
    }
    const column = input.gid.x / d.f32(width);
    const row = input.gid.y / d.f32(height);
    // Two waves crossing at different rates, so the motion reads as motion.
    const wave = 0.5 + 0.5 * sin(time.$ + 6 * (column + row));
    const ring = 0.5 + 0.5 * cos(time.$ * 0.6 + 9 * column);
    // The flat texel index, which is also the storage index.
    computeLayout.$.colors[input.gid.x + input.gid.y * d.u32(width)] = d.vec4f(
      ring,
      wave,
      1 - wave,
      1,
    );
  });

  const computePipeline = root.createComputePipeline({ compute: fill });

  // The fragment stage samples no texture: it looks its own texel up in the
  // buffer the compute pass just filled. `uv` is the varying
  // `common.fullScreenTriangle` already provides.
  const present = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    const x = d.u32(input.uv.x * d.f32(frameSize.$.x));
    const y = d.u32(input.uv.y * d.f32(frameSize.$.y));
    return presentLayout.$.colors[x + y * frameSize.$.x];
  });

  const presentPipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: present,
    targets: { format },
  });

  const computeBindGroup = root.createBindGroup(computeLayout, { colors });
  const presentBindGroup = root.createBindGroup(presentLayout, { colors });

  frameSize.write(d.vec2u(width, height));
  // The storage buffer cannot grow, so the dispatch and the row stride are
  // clamped to the size it was built for even if the region is later resized.
  const size = { width, height };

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
    kind: "compute",
    tune(values) {
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      const columns = Math.min(region.pixelWidth, size.width);
      const rows = Math.min(region.pixelHeight, size.height);
      frameSize.write(d.vec2u(columns, rows));
      time.write(seconds * speed);
      computePipeline
        .with(computeBindGroup)
        .dispatchWorkgroups(Math.ceil(columns / WORKGROUP), Math.ceil(rows / WORKGROUP));
      presentPipeline
        .with(presentBindGroup)
        .withColorAttachment({
          view: context,
          clearValue: [0, 0, 0, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .draw(3);
    },
  };
}
