// Jump flood signed distance, from `algorithms/jump-flood-distance`.
//
// The docs page draws a mask with the pointer, then a ping-pong of compute
// dispatches builds the nearest inside and outside seeds. A last dispatch
// stores the signed distance and a fullscreen triangle colors it. There is no
// DOM here, so the same brush — control default 0.05 of the short edge, not
// erasing — walks a curve from `frame(seconds)`. The other defaults stay too:
// positive distance on, negative distance off, resolution scale 50%.
//
// The flood textures are not the canvas. After the 50% scale, the long edge is
// capped at 512 and blitted onto the region. Vertex UV is 0 at the bottom; the
// sample flips V so texture row 0 stays at the top.
//
// The mask is `r32uint`. A read-only storage binding of that format is invalid
// on this device, so the init pass samples it. Gradient stops live in storage
// buffers: a `tgpu.const` array is a Metal global constructor, which a compute
// module cannot have, and the index is dynamic. `rgba16float` seeds stay
// storage textures, and the jump flood is still one compute dispatch per step.

import tgpu, { d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface JumpFloodDistanceProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "jfa";
  dispose(): void;
}

/** Docs "Resolution scale" initial, applied by the control runner at startup. */
const RESOLUTION_SCALE = 0.5;
/** Flood textures above this long edge are scaled down and blitted. */
const LONG_EDGE = 512;
/** Docs "Brush size" initial. Radius is `ceil(min(width, height) * this)`. */
const BRUSH_FRACTION = 0.05;
/** Docs toggles: positive distance visible, negative distance hidden. */
const SHOW_INSIDE: number = 0;
const SHOW_OUTSIDE: number = 1;
/** Brush stamps around the curve. Spacing stays under the default radius. */
const STAMP_CAP = 128;
const F32_MAX = 3.40282346e38;

const SampleResult = d.struct({
  inside: d.vec2f,
  outside: d.vec2f,
});

const VisualizationParams = d.struct({
  showInside: d.u32,
  showOutside: d.u32,
});

const paintLayout = tgpu.bindGroupLayout({
  stamps: { storage: d.arrayOf(d.vec2f, STAMP_CAP), access: "readonly" },
  maskTexture: {
    storageTexture: d.textureStorage2d("r32uint", "write-only"),
  },
});

const initFromMaskLayout = tgpu.bindGroupLayout({
  maskTexture: { texture: d.texture2d(d.u32) },
  writeView: {
    storageTexture: d.textureStorage2d("rgba16float", "write-only"),
  },
});

// Read-only rgba16float storage triggers naga MSL StorageAccess(0x0) panics on
// dispatch here; sample as texture_2d (same workaround as game-of-life / voronoi).
const pingPongLayout = tgpu.bindGroupLayout({
  writeView: {
    storageTexture: d.textureStorage2d("rgba16float", "write-only"),
  },
  readView: {
    texture: d.texture2d(),
  },
});

const distWriteLayout = tgpu.bindGroupLayout({
  distTexture: {
    storageTexture: d.textureStorage2d("rgba16float", "write-only"),
  },
});

const distSampleLayout = tgpu.bindGroupLayout({
  distTexture: { texture: d.texture2d() },
  sampler: { sampler: "filtering" },
  outsideGradient: { storage: d.arrayOf(d.vec4f, 5), access: "readonly" },
  insideGradient: { storage: d.arrayOf(d.vec4f, 5), access: "readonly" },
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

const sampleWithOffset = (tex: d.texture2d<typeof d.f32>, pos: d.v2i, offset: d.v2i) => {
  "use gpu";
  const dims = std.textureDimensions(tex);
  const samplePos = pos.add(offset);

  const outOfBounds =
    samplePos.x < 0 ||
    samplePos.y < 0 ||
    samplePos.x >= d.i32(dims.x) ||
    samplePos.y >= d.i32(dims.y);

  const safePos = std.clamp(samplePos, d.vec2i(0), d.vec2i(dims.sub(1)));
  const loaded = std.textureLoad(tex, safePos, 0);

  const inside = loaded.xy;
  const outside = loaded.zw;

  return SampleResult({
    inside: std.select(inside, d.vec2f(-1), outOfBounds),
    outside: std.select(outside, d.vec2f(-1), outOfBounds),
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

/** Default-radius stamps along a figure-eight, in flood-texture pixels. */
function stampPositions(seconds: number, width: number, height: number) {
  const minSide = Math.min(width, height);
  const cx = width * 0.5;
  const cy = height * 0.5;
  const radius = minSide * 0.28;
  const phase = seconds * 0.45;
  return Array.from({ length: STAMP_CAP }, (_, index) => {
    const t = (index / STAMP_CAP) * Math.PI * 2;
    const wobble = 1 + 0.18 * Math.sin(3 * t + seconds * 0.8);
    return d.vec2f(
      cx + Math.cos(t + phase) * radius * wobble,
      cy + Math.sin(2 * t + phase) * radius * 0.72,
    );
  });
}

export async function startJumpFloodDistance(region: GpuRegion): Promise<JumpFloodDistanceProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const radiusUniform = root.createUniform(d.f32, 1);
  const offsetUniform = root.createUniform(d.i32);
  const paramsUniform = root.createUniform(VisualizationParams, {
    showInside: SHOW_INSIDE,
    showOutside: SHOW_OUTSIDE,
  });

  const stampBuffer = root
    .createBuffer(
      d.arrayOf(d.vec2f, STAMP_CAP),
      Array.from({ length: STAMP_CAP }, () => d.vec2f()),
    )
    .$usage("storage");

  const outsideGradient = root
    .createBuffer(d.arrayOf(d.vec4f, 5), [
      d.vec4f(0.05, 0.05, 0.15, 1),
      d.vec4f(0.2, 0.1, 0.4, 1),
      d.vec4f(0.6, 0.2, 0.5, 1),
      d.vec4f(0.95, 0.5, 0.3, 1),
      d.vec4f(1.0, 0.95, 0.8, 1),
    ])
    .$usage("storage");

  const insideGradient = root
    .createBuffer(d.arrayOf(d.vec4f, 5), [
      d.vec4f(0.05, 0.05, 0.15, 1),
      d.vec4f(0.1, 0.2, 0.3, 1),
      d.vec4f(0.2, 0.45, 0.55, 1),
      d.vec4f(0.4, 0.75, 0.7, 1),
      d.vec4f(0.9, 1.0, 0.95, 1),
    ])
    .$usage("storage");

  const filteringSampler = root.createSampler({
    magFilter: "linear",
    minFilter: "linear",
  });

  const paintMask = root.createGuardedComputePipeline((x, y) => {
    "use gpu";
    const pos = d.vec2f(x, y);
    let covered = false;

    for (let i = d.u32(0); i < STAMP_CAP; i += 1) {
      const hit = std.distance(pos, paintLayout.$.stamps[i]) <= radiusUniform.$;
      if (hit) {
        covered = true;
      }
    }

    std.textureStore(
      paintLayout.$.maskTexture,
      d.vec2u(x, y),
      d.vec4u(std.select(d.u32(0), d.u32(1), covered), 0, 0, 0),
    );
  });

  const initFromMask = root.createGuardedComputePipeline((x, y) => {
    "use gpu";
    const size = std.textureDimensions(initFromMaskLayout.$.writeView);
    const pos = d.vec2f(x, y);
    const uv = pos.div(d.vec2f(size));

    const mask = std.textureLoad(initFromMaskLayout.$.maskTexture, d.vec2u(x, y), 0).x;

    const inside = mask > 0;
    const invalid = d.vec2f(-1);

    const insideCoord = std.select(invalid, uv, inside);
    const outsideCoord = std.select(uv, invalid, inside);

    std.textureStore(
      initFromMaskLayout.$.writeView,
      d.vec2i(x, y),
      d.vec4f(insideCoord, outsideCoord),
    );
  });

  const jumpFlood = root.createGuardedComputePipeline((x, y) => {
    "use gpu";
    const offset = offsetUniform.$;
    const size = std.textureDimensions(pingPongLayout.$.readView);
    const pos = d.vec2f(x, y);

    let bestInsideCoord = d.vec2f(-1);
    let bestOutsideCoord = d.vec2f(-1);
    let bestInsideDist = d.f32(F32_MAX);
    let bestOutsideDist = d.f32(F32_MAX);

    for (const dx of tgpu.unroll([-1, 0, 1])) {
      for (const dy of tgpu.unroll([-1, 0, 1])) {
        const sample = sampleWithOffset(
          pingPongLayout.$.readView,
          d.vec2i(x, y),
          d.vec2i(dx * offset, dy * offset),
        );

        if (sample.inside.x >= 0) {
          const dInside = std.distance(pos, sample.inside.mul(d.vec2f(size)));
          if (dInside < bestInsideDist) {
            bestInsideDist = dInside;
            bestInsideCoord = d.vec2f(sample.inside);
          }
        }

        if (sample.outside.x >= 0) {
          const dOutside = std.distance(pos, sample.outside.mul(d.vec2f(size)));
          if (dOutside < bestOutsideDist) {
            bestOutsideDist = dOutside;
            bestOutsideCoord = d.vec2f(sample.outside);
          }
        }
      }
    }

    std.textureStore(
      pingPongLayout.$.writeView,
      d.vec2i(x, y),
      d.vec4f(bestInsideCoord, bestOutsideCoord),
    );
  });

  const createDistanceField = root.createGuardedComputePipeline((x, y) => {
    "use gpu";
    const pos = d.vec2f(x, y);
    const size = std.textureDimensions(pingPongLayout.$.readView);
    const texel = std.textureLoad(pingPongLayout.$.readView, d.vec2i(x, y), 0);

    const insideCoord = texel.xy;
    const outsideCoord = texel.zw;

    let insideDist = d.f32(F32_MAX);
    let outsideDist = d.f32(F32_MAX);

    if (insideCoord.x >= 0) {
      insideDist = std.distance(pos, insideCoord.mul(d.vec2f(size)));
    }

    if (outsideCoord.x >= 0) {
      outsideDist = std.distance(pos, outsideCoord.mul(d.vec2f(size)));
    }

    const signedDist = insideDist - outsideDist;

    std.textureStore(distWriteLayout.$.distTexture, d.vec2i(x, y), d.vec4f(signedDist, 0, 0, 0));
  });

  const present = root.createRenderPipeline({
    vertex: blitVertex,
    fragment: (input) => {
      "use gpu";
      const size = std.textureDimensions(distSampleLayout.$.distTexture);
      let dist = std.textureSample(
        distSampleLayout.$.distTexture,
        distSampleLayout.$.sampler,
        d.vec2f(input.uv.x, 1 - input.uv.y),
      ).x;

      if (paramsUniform.$.showInside === 0 && dist < 0) {
        dist = 0;
      }
      if (paramsUniform.$.showOutside === 0 && dist > 0) {
        dist = 0;
      }

      const unsigned = std.abs(dist);

      const maxDist = d.f32(std.max(size.x, size.y)) * 0.25;
      const t = std.saturate(unsigned / maxDist);

      const gradientPos = t * 4.0;
      const idx = d.u32(gradientPos);
      const frac = std.fract(gradientPos);
      const clamped = std.min(idx, d.u32(4));
      const next = std.min(idx + d.u32(1), d.u32(4));

      const outsideBase = std.mix(
        distSampleLayout.$.outsideGradient[clamped].xyz,
        distSampleLayout.$.outsideGradient[next].xyz,
        frac,
      );

      const insideBase = std.mix(
        distSampleLayout.$.insideGradient[clamped].xyz,
        distSampleLayout.$.insideGradient[next].xyz,
        frac,
      );

      let baseColor = d.vec3f(outsideBase);
      if (dist < 0.0) {
        baseColor = d.vec3f(insideBase);
      }

      const contourFreq = maxDist / 12.0;
      const contour = std.smoothstep(0.0, 0.15, std.abs(std.fract(unsigned / contourFreq) - 0.5));

      const color = baseColor.mul(0.7 + 0.3 * contour);
      return d.vec4f(color, 1.0);
    },
    targets: { format },
  });

  const makeFlood = (floodWidth: number, floodHeight: number) =>
    root
      .createTexture({
        size: [floodWidth, floodHeight],
        format: "rgba16float",
      })
      .$usage("storage", "sampled");

  const makeMask = (floodWidth: number, floodHeight: number) =>
    root
      .createTexture({
        size: [floodWidth, floodHeight],
        format: "r32uint",
      })
      .$usage("storage", "sampled");

  const makeDistance = (floodWidth: number, floodHeight: number) =>
    root
      .createTexture({
        size: [floodWidth, floodHeight],
        format: "rgba16float",
      })
      .$usage("storage", "sampled");

  let width = 0;
  let height = 0;
  let textures: ReturnType<typeof makeFlood>[] = [];
  let maskTexture: ReturnType<typeof makeMask> | null = null;
  let distanceTexture: ReturnType<typeof makeDistance> | null = null;
  let paintBindGroup: ReturnType<typeof root.createBindGroup> | null = null;
  let initBindGroup: ReturnType<typeof root.createBindGroup> | null = null;
  let pingPongBindGroups: ReturnType<typeof root.createBindGroup>[] = [];
  let distWriteBindGroup: ReturnType<typeof root.createBindGroup> | null = null;
  let renderBindGroup: ReturnType<typeof root.createBindGroup> | null = null;
  let offsets: number[] = [];

  const floodSize = () => {
    const scaledWidth = Math.max(1, Math.floor(region.pixelWidth * RESOLUTION_SCALE));
    const scaledHeight = Math.max(1, Math.floor(region.pixelHeight * RESOLUTION_SCALE));
    const scale = Math.min(1, LONG_EDGE / Math.max(scaledWidth, scaledHeight));
    return {
      width: Math.max(1, Math.round(scaledWidth * scale)),
      height: Math.max(1, Math.round(scaledHeight * scale)),
    };
  };

  const ensureTextures = () => {
    const next = floodSize();
    if (next.width === width && next.height === height && textures.length === 2 && maskTexture) {
      return;
    }
    width = next.width;
    height = next.height;
    offsets = jumpOffsets(width, height);
    radiusUniform.write(Math.ceil(Math.min(width, height) * BRUSH_FRACTION));

    const previousTextures = textures;
    const previousMask = maskTexture;
    const previousDistance = distanceTexture;

    textures = [0, 1].map(() => makeFlood(width, height));
    maskTexture = makeMask(width, height);
    distanceTexture = makeDistance(width, height);

    for (const texture of previousTextures) texture.destroy();
    previousMask?.destroy();
    previousDistance?.destroy();

    paintBindGroup = root.createBindGroup(paintLayout, {
      stamps: stampBuffer,
      maskTexture,
    });
    initBindGroup = root.createBindGroup(initFromMaskLayout, {
      maskTexture,
      writeView: textures[0]!,
    });
    pingPongBindGroups = [0, 1].map((i) =>
      root.createBindGroup(pingPongLayout, {
        readView: textures[i]!,
        writeView: textures[1 - i]!,
      }),
    );
    distWriteBindGroup = root.createBindGroup(distWriteLayout, {
      distTexture: distanceTexture,
    });
    renderBindGroup = root.createBindGroup(distSampleLayout, {
      distTexture: distanceTexture.createView(),
      sampler: filteringSampler,
      outsideGradient,
      insideGradient,
    });
  };

  ensureTextures();

  let disposed = false;
  let showInside = SHOW_INSIDE === 1;
  let showOutside = SHOW_OUTSIDE === 1;
  const readBool = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: boolean,
  ): boolean => {
    const value = values[path];
    return typeof value === "boolean" ? value : fallback;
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
        maskTexture?.destroy?.();
      } catch {
        /* already gone */
      }
      try {
        distanceTexture?.destroy?.();
      } catch {
        /* already gone */
      }
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "jfa",
    tune(values) {
      showInside = readBool(values, "showInside", SHOW_INSIDE === 1);
      showOutside = readBool(values, "showOutside", SHOW_OUTSIDE === 1);
    },
    frame(seconds) {
      if (disposed) return;
      ensureTextures();
      paramsUniform.write({ showInside: showInside ? 1 : 0, showOutside: showOutside ? 1 : 0 });
      stampBuffer.write(stampPositions(seconds, width, height));

      paintMask.with(paintBindGroup!).dispatchThreads(width, height);
      initFromMask.with(initBindGroup!).dispatchThreads(width, height);

      let sourceIdx = 0;
      for (const offset of offsets) {
        offsetUniform.write(offset);
        jumpFlood.with(pingPongBindGroups[sourceIdx]!).dispatchThreads(width, height);
        sourceIdx ^= 1;
      }

      createDistanceField
        .with(pingPongBindGroups[sourceIdx]!)
        .with(distWriteBindGroup!)
        .dispatchThreads(width, height);

      present
        .with(renderBindGroup!)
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
