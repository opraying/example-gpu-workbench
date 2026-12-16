// Bitonic sort, from the TypeGPU docs `algorithms/bitonic-sort` example.
//
// `@typegpu/sort` is not installed here, so the sorter is inlined. A compute
// pass fills a `u32` storage buffer with values in `0..255`, the bitonic
// network sorts that buffer on the GPU, and a fullscreen triangle draws each
// value as a grayscale cell. The control panel's initial choice is kept:
// ascending order, and the third size on the device-limit ladder (index 2).
// There is no DOM. `frame(seconds)` reshuffles, then sorts, on a short cycle
// so the grid is the docs' picture and the network still runs on the GPU.
//
// The kernels keep the original early `return` guards (naga 30 accepts code
// after a `return` in a nested block).

import { randf } from "@typegpu/noise";
import tgpu, { type TgpuRoot, common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface BitonicSortProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "bitonic";
  dispose(): void;
}

const WORKGROUP_SIZE = 256;
/** Ascending bitonic sort. Padding must sort to the end, so it is `0xffffffff`. */
const PADDING_VALUE = 0xffffffff;
/** How long one reshuffle-then-sort cycle lasts. */
const CYCLE_SECONDS = 4;

const sortUniformsType = d.struct({
  k: d.u32,
  jShift: d.u32,
});

const copyParamsType = d.struct({
  srcLength: d.u32,
  dstLength: d.u32,
  paddingValue: d.u32,
});

const renderLayout = tgpu.bindGroupLayout({
  data: {
    storage: d.arrayOf(d.u32),
    access: "readonly",
  },
});

const initLayout = tgpu.bindGroupLayout({
  data: {
    storage: d.arrayOf(d.u32),
    access: "mutable",
  },
});

const sortLayout = tgpu.bindGroupLayout({
  data: {
    storage: d.arrayOf(d.u32),
    access: "mutable",
  },
  uniforms: {
    uniform: sortUniformsType,
  },
});

const copyLayout = tgpu.bindGroupLayout({
  src: {
    storage: d.arrayOf(d.u32),
    access: "readonly",
  },
  dst: {
    storage: d.arrayOf(d.u32),
    access: "mutable",
  },
  params: {
    uniform: copyParamsType,
  },
});

const fragmentFn = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})((input) => {
  "use gpu";
  const data = renderLayout.$.data;
  const arrayLength = data.length;

  const cols = d.u32(std.round(std.sqrt(d.f32(arrayLength))));
  const rows = d.u32(std.round(d.f32(arrayLength) / d.f32(cols)));

  const col = d.u32(std.floor(input.uv.x * d.f32(cols)));
  const row = d.u32(std.floor(input.uv.y * d.f32(rows)));
  const idx = row * cols + col;

  // Out-of-range cells are the example's dark gray.
  if (idx >= arrayLength) {
    return d.vec4f(0.1, 0.1, 0.1, 1);
  }
  const tone = d.f32(data[idx]) / 255;
  return d.vec4f(tone, tone, tone, 1);
});

const copyPadKernel = tgpu.computeFn({
  workgroupSize: [WORKGROUP_SIZE],
  in: {
    gid: d.builtin.globalInvocationId,
    numWorkgroups: d.builtin.numWorkgroups,
  },
})((input) => {
  "use gpu";
  const spanX = input.numWorkgroups.x * WORKGROUP_SIZE;
  const spanY = input.numWorkgroups.y * spanX;
  const idx = input.gid.x + input.gid.y * spanX + input.gid.z * spanY;

  const dstLength = copyLayout.$.params.dstLength;
  const srcLength = copyLayout.$.params.srcLength;
  if (idx >= dstLength) {
    return;
  }
  // `select` evaluates both arms, so the load is clamped into the source.
  const safeIdx = std.min(idx, srcLength - d.u32(1));
  const loaded = copyLayout.$.src[safeIdx];
  copyLayout.$.dst[idx] = std.select(copyLayout.$.params.paddingValue, loaded, idx < srcLength);
});

const copyBackKernel = tgpu.computeFn({
  workgroupSize: [WORKGROUP_SIZE],
  in: {
    gid: d.builtin.globalInvocationId,
    numWorkgroups: d.builtin.numWorkgroups,
  },
})((input) => {
  "use gpu";
  const spanX = input.numWorkgroups.x * WORKGROUP_SIZE;
  const spanY = input.numWorkgroups.y * spanX;
  const idx = input.gid.x + input.gid.y * spanX + input.gid.z * spanY;

  if (idx >= copyLayout.$.params.srcLength) {
    return;
  }
  copyLayout.$.dst[idx] = copyLayout.$.src[idx];
});

const bitonicStepKernel = tgpu.computeFn({
  workgroupSize: [WORKGROUP_SIZE],
  in: {
    gid: d.builtin.globalInvocationId,
    numWorkgroups: d.builtin.numWorkgroups,
  },
})((input) => {
  "use gpu";
  const spanX = input.numWorkgroups.x * WORKGROUP_SIZE;
  const spanY = input.numWorkgroups.y * spanX;
  const tid = input.gid.x + input.gid.y * spanX + input.gid.z * spanY;

  const k = sortLayout.$.uniforms.k;
  const shift = sortLayout.$.uniforms.jShift;
  const dataLength = d.u32(sortLayout.$.data.length);
  const stride = d.u32(1) << shift;

  const maskBelow = stride - d.u32(1);
  const below = tid & maskBelow;
  const above = tid >>> shift;

  const i = below + above * (stride << d.u32(1));
  const ixj = i + stride;

  if (ixj >= dataLength) {
    return;
  }
  const ascending = (i & k) === d.u32(0);
  const left = sortLayout.$.data[i];
  const right = sortLayout.$.data[ixj];
  // `left < right` is the default ascending comparator: left belongs first.
  const leftFirst = left < right;
  const shouldSwap = std.select(leftFirst, !leftFirst, ascending);
  if (shouldSwap) {
    sortLayout.$.data[i] = right;
    sortLayout.$.data[ixj] = left;
  }
});

/** Next power of two greater than or equal to `n`. */
function nextPowerOf2(n: number): number {
  if (n <= 1) return 1;
  if ((n & (n - 1)) === 0) return n;
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

const MAX_WORKGROUPS_PER_DIMENSION = 65535;

/** Split a workgroup count into a dispatch grid that respects the per-axis cap. */
function decomposeWorkgroups(total: number): [number, number, number] {
  if (total <= 0) return [1, 1, 1];
  const x = Math.min(total, MAX_WORKGROUPS_PER_DIMENSION);
  const remainingAfterX = Math.ceil(total / x);
  const y = Math.min(remainingAfterX, MAX_WORKGROUPS_PER_DIMENSION);
  const remainingAfterY = Math.ceil(remainingAfterX / y);
  const z = Math.min(remainingAfterY, MAX_WORKGROUPS_PER_DIMENSION);
  return [x, y, z];
}

/**
 * The docs' size slider. Eight squares between 4² and the largest square that
 * fits in a `u32` storage buffer. The control's `initial` is index 2.
 */
function defaultArraySize(maxBufferSize: number): number {
  const maxSide = Math.max(4, Math.floor(Math.sqrt(maxBufferSize / 4)));
  const minLog = 2;
  const maxLog = Math.max(minLog, Math.floor(Math.log2(maxSide)));
  const side = Math.round(2 ** (minLog + (2 * (maxLog - minLog)) / 7));
  const clamped = Math.min(Math.max(side, 4), maxSide);
  return clamped * clamped;
}

function createBitonicSorter(root: TgpuRoot, originalSize: number) {
  const paddedSize = nextPowerOf2(originalSize);
  const wasPadded = paddedSize !== originalSize;

  const data = root.createBuffer(d.arrayOf(d.u32, originalSize)).$usage("storage");
  const workBuffer = wasPadded
    ? root.createBuffer(d.arrayOf(d.u32, paddedSize)).$usage("storage")
    : data;

  const copyPadParams = root
    .createBuffer(copyParamsType, {
      srcLength: originalSize,
      dstLength: paddedSize,
      paddingValue: PADDING_VALUE,
    })
    .$usage("uniform");

  const copyBackParams = root
    .createBuffer(copyParamsType, {
      srcLength: originalSize,
      dstLength: originalSize,
      paddingValue: 0,
    })
    .$usage("uniform");

  const copyPadBindGroup = root.createBindGroup(copyLayout, {
    src: data,
    dst: workBuffer,
    params: copyPadParams,
  });
  const copyBackBindGroup = root.createBindGroup(copyLayout, {
    src: workBuffer,
    dst: data,
    params: copyBackParams,
  });

  const uniformBuffer = root.createBuffer(sortUniformsType).$usage("uniform");
  const sortBindGroup = root.createBindGroup(sortLayout, {
    data: workBuffer,
    uniforms: uniformBuffer,
  });

  const sortPipeline = root.createComputePipeline({ compute: bitonicStepKernel });
  const copyPadPipeline = root.createComputePipeline({ compute: copyPadKernel });
  const copyBackPipeline = root.createComputePipeline({ compute: copyBackKernel });

  const sortWorkgroupsTotal = Math.ceil(paddedSize / 2 / WORKGROUP_SIZE);
  const [sortX, sortY, sortZ] = decomposeWorkgroups(sortWorkgroupsTotal);
  const [padX, padY, padZ] = decomposeWorkgroups(Math.ceil(paddedSize / WORKGROUP_SIZE));
  const [backX, backY, backZ] = decomposeWorkgroups(Math.ceil(originalSize / WORKGROUP_SIZE));

  return {
    data,
    run() {
      if (wasPadded) {
        copyPadPipeline.with(copyPadBindGroup).dispatchWorkgroups(padX, padY, padZ);
      }
      for (let k = 2; k <= paddedSize; k <<= 1) {
        for (let j = k >> 1; j > 0; j >>= 1) {
          uniformBuffer.write({ k, jShift: 31 - Math.clz32(j) });
          sortPipeline.with(sortBindGroup).dispatchWorkgroups(sortX, sortY, sortZ);
        }
      }
      if (wasPadded) {
        copyBackPipeline.with(copyBackBindGroup).dispatchWorkgroups(backX, backY, backZ);
      }
    },
  };
}

export async function startBitonicSort(region: GpuRegion): Promise<BitonicSortProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const maxBufferSize = Math.min(
    root.device.limits.maxStorageBufferBindingSize,
    root.device.limits.maxBufferSize,
  );
  const arraySize = defaultArraySize(maxBufferSize);
  const sorter = createBitonicSorter(root, arraySize);

  const initSeed = root.createUniform(d.f32, 0);
  const initKernel = tgpu.computeFn({
    workgroupSize: [WORKGROUP_SIZE],
    in: {
      gid: d.builtin.globalInvocationId,
      numWorkgroups: d.builtin.numWorkgroups,
    },
  })((input) => {
    "use gpu";
    const spanX = input.numWorkgroups.x * WORKGROUP_SIZE;
    const spanY = input.numWorkgroups.y * spanX;
    const idx = input.gid.x + input.gid.y * spanX + input.gid.z * spanY;

    if (idx >= initLayout.$.data.length) {
      return;
    }
    randf.seed3(d.vec3f(d.f32(idx & 0xffff), d.f32(idx >>> 16), initSeed.$));
    const n = randf.sample();
    initLayout.$.data[idx] = d.u32(std.floor(n * 256.0));
  });

  const initPipeline = root.createComputePipeline({ compute: initKernel });
  const initBindGroup = root.createBindGroup(initLayout, { data: sorter.data });
  const [initX, initY, initZ] = decomposeWorkgroups(Math.ceil(arraySize / WORKGROUP_SIZE));

  const renderPipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: fragmentFn,
    targets: { format },
  });
  const bindGroup = root.createBindGroup(renderLayout, { data: sorter.data });

  let generation = -1;
  let sorted = false;

  const reshuffle = (seed: number) => {
    "use gpu";
    initSeed.write(seed);
    initPipeline.with(initBindGroup).dispatchWorkgroups(initX, initY, initZ);
  };

  let disposed = false;
  let cycleSeconds = CYCLE_SECONDS;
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
    kind: "bitonic",
    tune(values) {
      cycleSeconds = Math.max(0.5, readNum(values, "cycleSeconds", CYCLE_SECONDS));
    },
    frame(seconds) {
      if (disposed) return;
      const generationNow = Math.floor(seconds / cycleSeconds);
      const local = seconds - generationNow * cycleSeconds;
      if (generationNow !== generation) {
        generation = generationNow;
        sorted = false;
        // The docs seed with `Math.random()`. The frame clock is the seed here.
        reshuffle((generationNow % 997) + 0.5);
      }
      if (!sorted && local >= cycleSeconds * 0.45) {
        sorter.run();
        sorted = true;
      }
      renderPipeline
        .with(bindGroup)
        .withColorAttachment({
          view: context,
          clearValue: [0.1, 0.1, 0.1, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .draw(3);
    },
  };
}
