// Jump flood Voronoi, from `algorithms/jump-flood-voronoi`.
//
// Random seeds land in one layer of an rgba16float texture array and their
// pixel coordinates in the other. The jump flood is a ping-pong of compute
// dispatches — nearest seed wins — and a fullscreen triangle samples the color
// layer. Slider defaults are the values the page actually runs before a control
// moves: seed threshold 0.999, full range, 50ms between steps. There is no DOM
// and no sleep, so `frame(seconds)` spends that delay and then holds the
// finished diagram. The diagram is never built in JavaScript.
//
// The flood texture is the canvas. Its long edge is capped at 512 and blitted
// onto the region. Vertex UV is 0 at the bottom; the sample flips V so texture
// row 0 stays at the top.

import { randf } from "@typegpu/noise";
import tgpu, { d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface JumpFloodVoronoiProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "voronoi";
  dispose(): void;
}

/** Flood textures above this long edge are scaled down and blitted. */
const LONG_EDGE = 512;
/** Docs default, from the density slider at 0.5: `1 - 10 ** (-5 + 4 * 0.5)`. */
const SEED_THRESHOLD = 0.999;
/** Docs "Step delay (ms)" initial. */
const STEP_SECONDS = 0.05;
/** How long the finished diagram stays up after the flood. */
const HOLD_SECONDS = 4;

const SampleResult = d.struct({
  color: d.vec4f,
  coord: d.vec2f,
});

const initLayout = tgpu.bindGroupLayout({
  writeView: {
    storageTexture: d.textureStorage2dArray("rgba16float", "write-only"),
  },
});

const palette = tgpu.const(d.arrayOf(d.vec4f, 4), [
  d.vec4f(0xeb / 255, 0xcf / 255, 0xff / 255, 1),
  d.vec4f(0xb7 / 255, 0x8b / 255, 0xfa / 255, 1),
  d.vec4f(0x8b / 255, 0x5c / 255, 0xf6 / 255, 1),
  d.vec4f(0x6d / 255, 0x44 / 255, 0xf2 / 255, 1),
]);

// Read-only rgba16float storage compiles on this host but naga's MSL writer
// panics (StorageAccess(0x0)) on first dispatch. Sample the flood layers as
// texture_2d_array instead — same pattern as game-of-life's r32uint read path.
const pingPongLayout = tgpu.bindGroupLayout({
  writeView: {
    storageTexture: d.textureStorage2dArray("rgba16float", "write-only"),
  },
  readView: {
    texture: d.texture2dArray(),
  },
});

const colorSampleLayout = tgpu.bindGroupLayout({
  floodTexture: { texture: d.texture2d() },
  sampler: { sampler: "filtering" },
});

/** UVs are 0 at the bottom of the region. The fragment flips V. */
const blitVertex = tgpu.vertexFn({
  in: { vertexIndex: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})((input) => {
  "use gpu";
  const pos = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];
  const uv = [d.vec2f(0, 0), d.vec2f(2, 0), d.vec2f(0, 2)];

  return {
    pos: d.vec4f(pos[input.vertexIndex], 0, 1),
    uv: uv[input.vertexIndex],
  };
});

const sampleWithOffset = (tex: d.texture2dArray<typeof d.f32>, pos: d.v2i, offset: d.v2i) => {
  "use gpu";
  const dims = std.textureDimensions(tex);
  const samplePos = pos.add(offset);

  const outOfBounds =
    samplePos.x < 0 ||
    samplePos.y < 0 ||
    samplePos.x >= d.i32(dims.x) ||
    samplePos.y >= d.i32(dims.y);

  const safePos = std.clamp(samplePos, d.vec2i(0), d.vec2i(dims.sub(1)));
  // Sampled textureLoad needs an explicit mip level (last arg).
  const loadedColor = std.textureLoad(tex, safePos, 0, 0);
  const loadedCoord = std.textureLoad(tex, safePos, 1, 0).xy;

  return SampleResult({
    color: std.select(loadedColor, d.vec4f(), outOfBounds),
    coord: std.select(loadedCoord, d.vec2f(-1), outOfBounds),
  });
};

function jumpOffsets(width: number, height: number): number[] {
  const maxRange = Math.floor(Math.max(width, height) / 2);
  const offsets: number[] = [];
  let offset = maxRange;
  while (offset >= 1) {
    offsets.push(offset);
    offset = Math.floor(offset / 2);
  }
  return offsets;
}

export async function startJumpFloodVoronoi(region: GpuRegion): Promise<JumpFloodVoronoiProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const seedThresholdUniform = root.createUniform(d.f32, SEED_THRESHOLD);
  const timeUniform = root.createUniform(d.f32, 0);
  const offsetUniform = root.createUniform(d.i32);

  const filteringSampler = root.createSampler({
    magFilter: "linear",
    minFilter: "linear",
  });

  const initializeRandom = root.createGuardedComputePipeline((x, y) => {
    "use gpu";
    const size = std.textureDimensions(initLayout.$.writeView);
    randf.seed2(d.vec2f(x, y).div(d.vec2f(size)).add(timeUniform.$));

    const randomVal = randf.sample();
    const isSeed = randomVal >= seedThresholdUniform.$;

    const paletteColor = palette.$[d.u32(std.floor(randf.sample() * 4))].xyz;
    const variation = d
      .vec3f(randf.sample() - 0.5, randf.sample() - 0.5, randf.sample() - 0.5)
      .mul(0.15);

    const color = std.select(
      d.vec4f(),
      d.vec4f(std.saturate(paletteColor.add(variation)), 1),
      isSeed,
    );
    const coord = std.select(d.vec2f(-1), d.vec2f(x, y).div(d.vec2f(size)), isSeed);

    std.textureStore(initLayout.$.writeView, d.vec2i(x, y), 0, color);
    std.textureStore(initLayout.$.writeView, d.vec2i(x, y), 1, d.vec4f(coord, 0, 0));
  });

  const jumpFlood = root.createGuardedComputePipeline((x, y) => {
    "use gpu";
    const offset = offsetUniform.$;
    const size = std.textureDimensions(pingPongLayout.$.readView);

    let minDist = 1e20;
    let bestSample = SampleResult({ color: d.vec4f(), coord: d.vec2f(-1) });

    for (const dy of tgpu.unroll([-1, 0, 1])) {
      for (const dx of tgpu.unroll([-1, 0, 1])) {
        const sample = sampleWithOffset(
          pingPongLayout.$.readView,
          d.vec2i(x, y),
          d.vec2i(dx * offset, dy * offset),
        );

        if (sample.coord.x >= 0) {
          const dist = std.distance(d.vec2f(x, y), sample.coord.mul(d.vec2f(size)));
          if (dist < minDist) {
            minDist = dist;
            bestSample = SampleResult(sample);
          }
        }
      }
    }

    std.textureStore(pingPongLayout.$.writeView, d.vec2i(x, y), 0, bestSample.color);
    std.textureStore(pingPongLayout.$.writeView, d.vec2i(x, y), 1, d.vec4f(bestSample.coord, 0, 0));
  });

  const present = root.createRenderPipeline({
    vertex: blitVertex,
    fragment: (input) => {
      "use gpu";
      return std.textureSample(
        colorSampleLayout.$.floodTexture,
        colorSampleLayout.$.sampler,
        d.vec2f(input.uv.x, 1 - input.uv.y),
      );
    },
    targets: { format },
  });

  const makeTexture = (width: number, height: number) =>
    root
      .createTexture({
        size: [width, height, 2],
        format: "rgba16float",
      })
      .$usage("sampled", "storage");

  let width = 0;
  let height = 0;
  let textures: ReturnType<typeof makeTexture>[] = [];
  let initBindGroups: ReturnType<typeof root.createBindGroup>[] = [];
  let pingPongBindGroups: ReturnType<typeof root.createBindGroup>[] = [];
  let renderBindGroups: ReturnType<typeof root.createBindGroup>[] = [];
  let offsets: number[] = [];
  let generation = -1;
  let stepsDone = 0;
  let sourceIdx = 0;

  const floodSize = () => {
    const pixelWidth = Math.max(1, region.pixelWidth);
    const pixelHeight = Math.max(1, region.pixelHeight);
    const scale = Math.min(1, LONG_EDGE / Math.max(pixelWidth, pixelHeight));
    return {
      width: Math.max(1, Math.round(pixelWidth * scale)),
      height: Math.max(1, Math.round(pixelHeight * scale)),
    };
  };

  const ensureTextures = () => {
    const next = floodSize();
    if (next.width === width && next.height === height && textures.length === 2) return;
    width = next.width;
    height = next.height;
    offsets = jumpOffsets(width, height);
    generation = -1;

    const previous = textures;
    textures = [0, 1].map(() => makeTexture(width, height));
    for (const texture of previous) texture.destroy();

    initBindGroups = textures.map((tex) => root.createBindGroup(initLayout, { writeView: tex }));
    pingPongBindGroups = [0, 1].map((i) =>
      root.createBindGroup(pingPongLayout, {
        readView: textures[i]!,
        writeView: textures[1 - i]!,
      }),
    );
    renderBindGroups = textures.map((tex) =>
      root.createBindGroup(colorSampleLayout, {
        floodTexture: tex.createView(d.texture2d(), {
          baseArrayLayer: 0,
          arrayLayerCount: 1,
        }),
        sampler: filteringSampler,
      }),
    );
  };

  const reseed = (seed: number) => {
    timeUniform.write(seed);
    initializeRandom.with(initBindGroups[0]!).dispatchThreads(width, height);
    sourceIdx = 0;
    stepsDone = 0;
  };

  ensureTextures();

  let disposed = false;
  let seedThreshold = SEED_THRESHOLD;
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
        for (const texture of textures ?? []) texture.destroy();
      } catch {
        /* already gone */
      }
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "voronoi",
    tune(values) {
      seedThreshold = readNum(values, "seedThreshold", SEED_THRESHOLD);
    },
    frame(seconds) {
      if (disposed) return;
      ensureTextures();
      seedThresholdUniform.write(seedThreshold);
      const cycle = offsets.length * STEP_SECONDS + HOLD_SECONDS;
      const generationNow = Math.floor(seconds / cycle);
      const local = seconds - generationNow * cycle;
      if (generationNow !== generation) {
        generation = generationNow;
        // Same window the docs use for `performance.now() % 10000`.
        reseed((generationNow % 10000) / 10000 - 1);
      }

      const stepsTarget = Math.min(offsets.length, Math.floor(local / STEP_SECONDS));
      while (stepsDone < stepsTarget) {
        offsetUniform.write(offsets[stepsDone]!);
        jumpFlood.with(pingPongBindGroups[sourceIdx]!).dispatchThreads(width, height);
        sourceIdx = 1 - sourceIdx;
        stepsDone += 1;
      }

      present
        .with(renderBindGroups[sourceIdx]!)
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
