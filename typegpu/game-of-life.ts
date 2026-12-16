// Conway's Game of Life, from `simulation/game-of-life`, tiled compute.
//
// `index.ts` starts `chosenPipeline` at `"tiled"` and calls `recreateResources(64)`
// before the control panel can apply its dropdowns (those fire only on change;
// the panel's "bitpacked" / "1024" are not the running defaults). Zoom, brush
// drawing, and timestamp queries are left out. One `frame` call is one
// generation, which is what the docs do per animation frame.
//
// Two `r32uint` textures swap each step. The compute pass samples the current
// one (a 16² tile plus a 1-cell halo, gathered into workgroup memory) and
// `textureStore`s the next. The fragment loads that result and colors living
// cells the way the docs' colorful view does.

import { randf } from "@typegpu/noise";
import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface GameOfLifeProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "life";
  dispose(): void;
}

const TILE_SIZE = 16;
const HALO = 1;
const SHARED_SIZE = TILE_SIZE + 2 * HALO;
const GATHER_SIZE = SHARED_SIZE / 2;
/** Grid edge in cells. The example's first `recreateResources` call uses 64. */
const GAME_SIZE = 64;

const computeLayout = tgpu.bindGroupLayout({
  current: { texture: d.texture2d(d.u32) },
  next: { storageTexture: d.textureStorage2d("r32uint") },
  sampler: { sampler: "non-filtering" },
});

// A read-only `r32uint` storage binding makes the pipeline layout invalid on
// this device. The same texture is sampled as `texture_2d<u32>` instead.
const displayLayout = tgpu.bindGroupLayout({
  source: { texture: d.texture2d(d.u32) },
});

const gameSizeAccessor = tgpu.accessor(d.u32, GAME_SIZE);

const sharedTile = tgpu.workgroupVar(d.arrayOf(d.u32, SHARED_SIZE * SHARED_SIZE));

const tileIdx = (x: number, y: number) => {
  "use gpu";
  return y * SHARED_SIZE + x;
};

const readTile = (x: number, y: number): number => {
  "use gpu";
  return sharedTile.$[tileIdx(x, y)];
};

const countNeighborsInTile = (x: number, y: number): number => {
  "use gpu";
  return (
    readTile(x - 1, y - 1) +
    readTile(x, y - 1) +
    readTile(x + 1, y - 1) +
    readTile(x - 1, y) +
    readTile(x + 1, y) +
    readTile(x - 1, y + 1) +
    readTile(x, y + 1) +
    readTile(x + 1, y + 1)
  );
};

const golNextState = (alive: boolean, neighbors: number): boolean => {
  "use gpu";
  return (alive && (neighbors === 2 || neighbors === 3)) || (!alive && neighbors === 3);
};

const tiledCompute = tgpu.computeFn({
  workgroupSize: [TILE_SIZE, TILE_SIZE],
  in: {
    gid: d.builtin.globalInvocationId,
    lid: d.builtin.localInvocationId,
    wgid: d.builtin.workgroupId,
  },
})((input) => {
  "use gpu";
  const gs = d.f32(gameSizeAccessor.$);
  const texelSize = d.vec2f(1).div(gs);

  // Top-left of the tile in global texel coords, one cell back for the halo.
  const tileOrigin = d.vec2f(input.wgid.xy).mul(TILE_SIZE).sub(HALO);
  const linearId = input.lid.y * TILE_SIZE + input.lid.x;

  const numGathers = d.u32(GATHER_SIZE * GATHER_SIZE);
  if (linearId < numGathers) {
    const gx = d.u32(linearId % GATHER_SIZE);
    const gy = d.u32(linearId / GATHER_SIZE);
    const sx = gx * 2;
    const sy = gy * 2;

    // UV sits on the bottom-right cell of the 2×2 block. textureGather then
    // returns .w = (-1,-1), .z = (0,-1), .x = (-1,0), .y = (0,0) relative to it.
    const uv = tileOrigin.add(d.vec2f(sx + 1, sy + 1)).mul(texelSize);
    const gathered = std.textureGather(0, computeLayout.$.current, computeLayout.$.sampler, uv);

    sharedTile.$[tileIdx(sx, sy)] = d.u32(gathered.w);
    sharedTile.$[tileIdx(sx + 1, sy)] = d.u32(gathered.z);
    sharedTile.$[tileIdx(sx, sy + 1)] = d.u32(gathered.x);
    sharedTile.$[tileIdx(sx + 1, sy + 1)] = d.u32(gathered.y);
  }

  std.workgroupBarrier();

  const lx = input.lid.x + HALO;
  const ly = input.lid.y + HALO;
  const current = readTile(lx, ly);
  const neighbors = countNeighborsInTile(lx, ly);
  const nextAlive = golNextState(current !== 0, neighbors);

  std.textureStore(
    computeLayout.$.next,
    input.gid.xy,
    d.vec4u(std.select(0, 1, nextAlive), 0, 0, 0),
  );
});

export async function startGameOfLife(region: GpuRegion): Promise<GameOfLifeProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never, alphaMode: "premultiplied" });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const gameSizeUniform = root.createUniform(d.u32, GAME_SIZE);
  const timeUniform = root.createUniform(d.f32, 0);
  const nearestSampler = root.device.createSampler({
    magFilter: "nearest",
    minFilter: "nearest",
    addressModeU: "repeat",
    addressModeV: "repeat",
  });

  // Same seed the example writes before the random fill: seconds modulo 100.
  const clock = typeof performance !== "undefined" ? performance.now() : Date.now();
  timeUniform.write((clock / 1000) % 100);

  const randomInit = root.createGuardedComputePipeline((x, y) => {
    "use gpu";
    randf.seed2(d.vec2f(x, y).div(d.f32(gameSizeUniform.$)).mul(timeUniform.$));
    std.textureStore(
      computeLayout.$.next,
      d.vec2u(x, y),
      d.vec4u(std.select(0, 1, randf.sample() > 0.5), 0, 0, 0),
    );
  });

  // Colorful view, zoom off: a living cell is the normalized uv tint, a dead
  // cell is transparent black. Classic white-on-black is a control, not the start.
  const displayFragment = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    const value = std.textureLoad(
      displayLayout.$.source,
      d.vec2u(input.uv.mul(d.f32(gameSizeAccessor.$))),
      0,
    ).x;
    const alive = std.normalize(
      d.vec4f(input.uv.x / 1.5, input.uv.y / 1.5, 1 - input.uv.x / 1.5, 1),
    );
    return std.select(d.vec4f(0), alive, value === 1);
  });

  const computePipeline = root
    .with(gameSizeAccessor, gameSizeUniform)
    .createComputePipeline({ compute: tiledCompute });

  const displayPipeline = root.with(gameSizeAccessor, gameSizeUniform).createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: displayFragment,
    targets: { format },
  });

  const dataTextures = [0, 1].map(() =>
    root
      .createTexture({
        size: [GAME_SIZE, GAME_SIZE],
        format: "r32uint",
      })
      .$usage("storage", "sampled"),
  );

  const computeBindGroups = [0, 1].map((index) =>
    root.createBindGroup(computeLayout, {
      current: dataTextures[index]!,
      next: dataTextures[1 - index]!,
      sampler: nearestSampler,
    }),
  );
  const displayBindGroups = [0, 1].map((index) =>
    root.createBindGroup(displayLayout, { source: dataTextures[index]! }),
  );

  // Group 0's `next` is texture 1. `even` starts at 0 and the first step flips
  // it, so that fill is what the first generation reads.
  randomInit.with(computeBindGroups[0]!).dispatchThreads(GAME_SIZE, GAME_SIZE);

  let even = 0;
  const workgroups = Math.max(1, GAME_SIZE / TILE_SIZE);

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
    kind: "life",
    tune(values) {
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      timeUniform.write((seconds * speed) % 100);
      even ^= 1;
      computePipeline.with(computeBindGroups[even]!).dispatchWorkgroups(workgroups, workgroups);
      displayPipeline
        .withColorAttachment({
          view: context,
          clearValue: [0, 0, 0, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .with(displayBindGroups[1 - even]!)
        .draw(3);
    },
  };
}
