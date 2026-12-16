// Disco lights, from `rendering/disco`.
//
// The docs page starts on Pattern "pattern1". The other six shaders exist only
// as control options, so this scene draws the default one. Time is the same
// seconds the original `requestAnimationFrame` clock wrote into the uniform.
// Aspect comes from the region each frame, the way the example read the canvas.

import tgpu, { d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface DiscoProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "disco";
  dispose(): void;
}

const timeAccess = tgpu.accessor(d.f32);
const resolutionAccess = tgpu.accessor(d.vec2f);

const palette = (t: number): d.v3f => {
  "use gpu";
  const a = d.vec3f(0.5, 0.59, 0.85);
  const b = d.vec3f(0.18, 0.42, 0.4);
  const c = d.vec3f(0.18, 0.48, 0.41);
  const e = d.vec3f(0.35, 0.13, 0.32);

  const expr = std.cos(std.mul(6.28318, c.mul(t).add(e)));
  return a.add(b.mul(expr));
};

const aspectCorrected = (uv: d.v2f): d.v2f => {
  "use gpu";
  const v = uv.sub(0.5).mul(2);
  const aspect = resolutionAccess.$.x / resolutionAccess.$.y;
  if (aspect > 1) {
    v.x *= aspect;
  } else {
    v.y /= aspect;
  }
  return v;
};

const accumulate = tgpu.fn(
  [d.vec3f, d.vec3f, d.f32],
  d.vec3f,
)((acc, col, weight) => {
  "use gpu";
  return acc.add(col.mul(weight));
});

const mainVertex = tgpu.vertexFn({
  in: { vertexIndex: d.builtin.vertexIndex },
  out: { outPos: d.builtin.position, uv: d.vec2f },
})((input) => {
  "use gpu";
  const pos = [
    d.vec2f(-1.0, 1.0),
    d.vec2f(-1.0, -1.0),
    d.vec2f(1.0, -1.0),
    d.vec2f(-1.0, 1.0),
    d.vec2f(1.0, -1.0),
    d.vec2f(1.0, 1.0),
  ];
  const uv = [
    d.vec2f(0.0, 1.0),
    d.vec2f(0.0, 0.0),
    d.vec2f(1.0, 0.0),
    d.vec2f(0.0, 1.0),
    d.vec2f(1.0, 0.0),
    d.vec2f(1.0, 1.0),
  ];
  return { outPos: d.vec4f(pos[input.vertexIndex], 0.0, 1.0), uv: uv[input.vertexIndex] };
});

const mainFragment = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})((input) => {
  "use gpu";
  const originalUv = aspectCorrected(input.uv);

  // Chain consts instead of reassigning `let`s — TGSL can drop the store and
  // leave bare expression statements that WGSL rejects.
  let aspectUv = d.vec2f(originalUv);
  let accumulatedColor = d.vec3f();
  for (let iteration = 0.0; iteration < 5.0; iteration++) {
    aspectUv = std.fract(aspectUv.mul(1.3 * std.sin(timeAccess.$))).sub(0.5);
    const radialBase = std.length(aspectUv) * std.exp(-std.length(originalUv) * 2);
    const radialWaved = std.sin(radialBase * 8 + timeAccess.$) / 8;
    const radialAbs = std.abs(radialWaved);
    const radialSmooth = std.smoothstep(0.0, 0.1, radialAbs);
    const radialLength = 0.06 / radialSmooth;

    const paletteColor = palette(std.length(originalUv) + timeAccess.$ * 0.9);
    accumulatedColor = accumulate(accumulatedColor, paletteColor, radialLength);
  }
  return d.vec4f(accumulatedColor, 1.0);
});

export async function startDisco(region: GpuRegion): Promise<DiscoProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const time = root.createUniform(d.f32, 0);
  const resolutionUniform = root.createUniform(d.vec2f, d.vec2f(region.width, region.height));

  const pipeline = root
    .with(timeAccess, time)
    .with(resolutionAccess, resolutionUniform)
    .createRenderPipeline({
      vertex: mainVertex,
      fragment: mainFragment,
      targets: { format },
    });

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
    kind: "disco",
    tune(values) {
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      time.write(seconds * speed);
      resolutionUniform.write(d.vec2f(region.width, Math.max(1, region.height)));
      pipeline
        .withColorAttachment({
          view: context,
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 1],
        })
        .draw(6);
    },
  };
}
