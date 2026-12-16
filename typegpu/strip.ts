// The second GPU region: a strip below the main scene, cleared to a colour
// that changes every frame. It is driven by `requestAnimationFrame` (the
// deterministic frame loop) through plain WebGPU, not TypeGPU, so the check
// proves two regions, two contexts and the rAF path in one run.

export interface StripProgram {
  readonly frames: () => number;
  stop(): void;
  dispose(): void;
}

export async function startStrip(canvas: {
  getContext(kind: string): unknown;
}): Promise<StripProgram> {
  const gpu = (navigator as unknown as { gpu: GPU }).gpu;
  const adapter = await gpu.requestAdapter();
  if (!adapter) throw new Error("strip: no adapter");
  const device = await adapter.requestDevice();
  const context = canvas.getContext("webgpu") as GPUCanvasContext;
  context.configure({ device, format: gpu.getPreferredCanvasFormat(), alphaMode: "premultiplied" });
  let frames = 0;
  let id = 0;
  const step = (time: number): void => {
    frames += 1;
    const phase = (time / 1000) % 1;
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          loadOp: "clear",
          storeOp: "store",
          // Green stays high so the check can tell the strip from the clear.
          clearValue: { r: 0.1 + 0.4 * phase, g: 0.8, b: 0.3, a: 1 },
        },
      ],
    });
    pass.end();
    device.queue.submit([encoder.finish()]);
    id = requestAnimationFrame(step);
  };
  id = requestAnimationFrame(step);
  let disposed = false;
  return {
    frames: () => frames,
    stop: () => cancelAnimationFrame(id),
    dispose() {
      if (disposed) return;
      disposed = true;
      cancelAnimationFrame(id);
      try {
        device.destroy();
      } catch {
        /* already gone */
      }
    },
  };
}
