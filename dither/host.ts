import tgpu, { d, sharedTgpuRoot } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";
import { BLUE_NOISE_64 } from "./matrices.ts";
import { paperRgb } from "./palette.ts";
import { LAND_WORDS, packLandWords } from "./world-land.ts";

export const Blue = d.arrayOf(d.f32, 64 * 64);
export const Land = d.arrayOf(d.u32, LAND_WORDS);

export type DitherProgram = {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: string;
  dispose(): void;
};

export type DitherHost = {
  readonly root: Awaited<ReturnType<typeof sharedTgpuRoot>>;
  readonly context: unknown;
  readonly format: GPUTextureFormat;
  readonly layout: {
    readonly $: {
      readonly blue: readonly number[];
      readonly land?: readonly number[];
    };
  };
  readonly bindGroup: unknown;
  dispose(): void;
};

function preferredFormat(): GPUTextureFormat {
  const gpu = (navigator as unknown as { gpu?: { getPreferredCanvasFormat(): GPUTextureFormat } })
    .gpu;
  if (!gpu) throw new Error("navigator.gpu is not installed on this host");
  return gpu.getPreferredCanvasFormat();
}

function wrap(
  root: Awaited<ReturnType<typeof sharedTgpuRoot>>,
  context: unknown,
  format: GPUTextureFormat,
  layout: unknown,
  bindGroup: unknown,
): DitherHost {
  return {
    root,
    context,
    format,
    layout: layout as DitherHost["layout"],
    bindGroup,
    dispose() {
      // Shared root outlives this region. Destroying it would drop Holt's one
      // wgpu device and blank every other GPUView on the page.
    },
  };
}

export async function openDither(region: GpuRegion): Promise<DitherHost> {
  const root = await sharedTgpuRoot();
  const context = root.configureContext({ canvas: region as never });
  const format = preferredFormat();
  const layout = tgpu.bindGroupLayout({ blue: { storage: Blue } });
  const bindGroup = root.createBindGroup(layout, {
    blue: root.createBuffer(Blue, [...BLUE_NOISE_64.thresholds]).$usage("storage"),
  });
  return wrap(root, context, format, layout, bindGroup);
}

/** Same host, plus packed Natural Earth land bits at `layout.$.land`. */
export async function openLandDither(region: GpuRegion): Promise<DitherHost> {
  const root = await sharedTgpuRoot();
  const context = root.configureContext({ canvas: region as never });
  const format = preferredFormat();
  const layout = tgpu.bindGroupLayout({
    blue: { storage: Blue },
    land: { storage: Land },
  });
  const bindGroup = root.createBindGroup(layout, {
    blue: root.createBuffer(Blue, [...BLUE_NOISE_64.thresholds]).$usage("storage"),
    land: root.createBuffer(Land, packLandWords()).$usage("storage"),
  });
  return wrap(root, context, format, layout, bindGroup);
}

export function present(host: DitherHost, pipeline: unknown): void {
  const paper = paperRgb();
  const pipe = pipeline as {
    with: (group: unknown) => {
      withColorAttachment: (desc: object) => { draw: (count: number) => void };
    };
  };
  pipe
    .with(host.bindGroup)
    .withColorAttachment({
      view: host.context,
      loadOp: "clear",
      storeOp: "store",
      clearValue: [paper[0], paper[1], paper[2], 1],
    })
    .draw(3);
}
