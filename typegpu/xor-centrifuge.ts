// Centrifuge 2, from `rendering/xor-dev-centrifuge-2`.
//
// XorDev's volumetric tunnel, ported as a TypeGPU fragment. The docs page
// drives time from `requestAnimationFrame` and exposes sliders. Here the same
// march and the control defaults run from `frame(seconds)`. Aspect comes from
// the region's pixel size. Fifty steps is short enough to draw straight into
// the region.

import tgpu, { d } from "@verx/typegpu";
import { abs, atan2, cos, gt, length, normalize, select, sign, tanh } from "@verx/typegpu/std";
import type { GpuRegion } from "@verx/webgpu";

export interface XorCentrifugeProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "xor";
  dispose(): void;
}

/**
 * For some reason, tanh in WebGPU breaks down hard outside
 * of the <10, -10> range.
 */
const safeTanh = (v: d.v3f) => {
  "use gpu";
  return select(tanh(v), sign(v), gt(abs(v), d.vec3f(10)));
};

const Params = d.struct({
  time: d.f32,
  aspectRatio: d.f32,
  cameraPos: d.vec2f,
  tunnelDepth: d.i32,
  bigStrips: d.f32,
  smallStrips: d.f32,
  dollyZoom: d.f32,
  color: d.vec3f,
});

const tunnelRadius = 11;
const moveSpeed = 5;

const vertexMain = tgpu.vertexFn({
  in: { vertexIndex: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})((input) => {
  "use gpu";
  const pos = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];

  return {
    pos: d.vec4f(pos[input.vertexIndex]!, 0, 1),
    uv: pos[input.vertexIndex]!,
  };
});

export async function startXorCentrifuge(region: GpuRegion): Promise<XorCentrifugeProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const paramsUniform = root.createUniform(Params, {
    time: 0,
    aspectRatio: 1,
    cameraPos: d.vec2f(0, -7),
    tunnelDepth: 50,
    bigStrips: 10,
    smallStrips: 5,
    dollyZoom: 0.2,
    color: d.vec3f(0.2, 0, 0.3),
  });

  const fragmentMain = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    const params = paramsUniform.$;
    const ratio = d.vec2f(params.aspectRatio, 1);
    const dir = normalize(d.vec3f(input.uv * ratio, -1));

    let z = d.f32(0);
    let acc = d.vec3f();
    for (let i = 0; i < params.tunnelDepth; i++) {
      const p = dir * z;
      p.x += params.cameraPos.x;
      p.y += params.cameraPos.y;

      const coords = d.vec3f(
        atan2(p.y, p.x) * params.bigStrips + params.time,
        p.z * params.dollyZoom - moveSpeed * params.time,
        length(p.xy) - tunnelRadius,
      );

      const coords2 = cos(coords + cos(coords * params.smallStrips)) - 1;
      const dd = length(d.vec4f(coords.z, coords2)) * 0.5 - 0.1;

      acc += (1.2 - cos(params.color * p.z)) / dd;
      z += dd;
    }

    acc = safeTanh(acc * 0.005);

    return d.vec4f(acc, 1);
  });

  const pipeline = root.createRenderPipeline({
    vertex: vertexMain,
    fragment: fragmentMain,
    targets: { format },
  });

  let disposed = false;
  let bigStrips = 10;
  let smallStrips = 5;
  let dollyZoom = 0.2;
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
    kind: "xor",
    tune(values) {
      bigStrips = readNum(values, "bigStrips", 10);
      smallStrips = readNum(values, "smallStrips", 5);
      dollyZoom = readNum(values, "dollyZoom", 0.2);
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      const width = Math.max(1, region.width);
      const height = Math.max(1, region.height);
      paramsUniform.patch({
        aspectRatio: width / height,
        time: (seconds * speed) % 1000,
        bigStrips,
        smallStrips,
        dollyZoom,
      });
      pipeline
        .withColorAttachment({
          view: context,
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 1],
        })
        .draw(3);
    },
  };
}
