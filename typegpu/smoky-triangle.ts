// Smoky triangle, from the TypeGPU `rendering/smoky-triangle` example.
//
// A three-vertex triangle. Perlin noise offsets the gradient sample, then
// grain is another Perlin sample. Control defaults are the docs "clouds"
// preset: HDR stays off, so the target is the preferred canvas format.

import { perlin3d } from "@typegpu/noise";
import tgpu, { d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface SmokyTriangleProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "smoky";
  dispose(): void;
}

const Params = d.struct({
  fromColor: d.vec3f,
  toColor: d.vec3f,
  intensity: d.f32,
  polarCoords: d.u32,
  squashed: d.u32,
  sharpness: d.f32,
  distortion: d.f32,
  time: d.f32,
  grainSeed: d.f32,
});

export async function startSmokyTriangle(region: GpuRegion): Promise<SmokyTriangleProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({
    canvas: region as never,
    alphaMode: "premultiplied",
  });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const paramsUniform = root.createUniform(Params, {
    fromColor: d.vec3f(0.0285, 0.11175, 0.23525),
    toColor: d.vec3f(0.769, 0.392, 1.0),
    intensity: 2,
    polarCoords: 0,
    squashed: 1,
    sharpness: 4.5 ** 2,
    distortion: 0.05,
    time: 0,
    grainSeed: 0,
  });

  const getGradientColor = (ratio: number) => {
    "use gpu";
    const p = paramsUniform.$;
    const fromColor = p.fromColor * p.intensity;
    const toColor = p.toColor * p.intensity;

    if (p.squashed === 1) {
      return std.mix(fromColor, toColor, std.smoothstep(0.1, 0.9, ratio));
    }
    return std.mix(fromColor, toColor, ratio);
  };

  const tanhVec = (v: d.v2f): d.v2f => {
    "use gpu";
    const len = std.length(v);
    const tanh = std.tanh(len);
    return v.div(len).mul(tanh);
  };

  const grain = (color: d.v3f, uv: d.v2f) => {
    "use gpu";
    return color.add(perlin3d.sample(d.vec3f(uv.mul(200), paramsUniform.$.grainSeed)) * 0.1);
  };

  const positions = tgpu.const(d.arrayOf(d.vec2f, 3), [
    d.vec2f(0, 0.8),
    d.vec2f(-0.8, -0.8),
    d.vec2f(0.8, -0.8),
  ]);

  const uvs = tgpu.const(d.arrayOf(d.vec2f, 3), [d.vec2f(0.5, 1), d.vec2f(0, 0), d.vec2f(1, 0)]);

  const vertex = tgpu.vertexFn({
    in: { vertexIndex: d.builtin.vertexIndex },
    out: { position: d.builtin.position, uv: d.vec2f },
  })((input) => {
    "use gpu";
    return {
      position: d.vec4f(positions.$[input.vertexIndex], 0, 1),
      uv: uvs.$[input.vertexIndex],
    };
  });

  const fragment = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    const params = paramsUniform.$;
    const t = params.time * 0.1;
    const ouv = input.uv.mul(5).add(d.vec2f(0, -t));
    const offRaw = d
      .vec2f(perlin3d.sample(d.vec3f(ouv, t)), perlin3d.sample(d.vec3f(ouv.mul(2), t + 10)) * 0.5)
      .add(-0.1);
    const off = tanhVec(offRaw.mul(params.sharpness));
    const p = input.uv.add(off.mul(params.distortion));

    // Avoid `let` + reassignment: TGSL can emit the RHS as a bare expression
    // statement ("(p.x + p.y) * 0.7;") and fail WGSL resolution.
    const factor =
      params.polarCoords === 1 ? std.length(p.sub(d.vec2f(0.5, 0.3)).mul(2)) : (p.x + p.y) * 0.7;
    return d.vec4f(grain(getGradientColor(factor), input.uv), 1);
  });

  const perlinCache = perlin3d.staticCache({ root, size: d.vec3u(32, 32, 32) });

  const pipeline = root.pipe(perlinCache.inject()).createRenderPipeline({
    vertex,
    fragment,
    targets: { format },
  });

  let disposed = false;
  let intensity = 2;
  let sharpness = 4.5 ** 2;
  let distortion = 0.05;
  let polarCoords = false;
  let speed = 1;
  const readNum = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: number,
  ): number => {
    const value = values[path];
    return typeof value === "number" && Number.isFinite(value) ? value : fallback;
  };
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
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "smoky",
    tune(values) {
      intensity = readNum(values, "intensity", 2);
      sharpness = readNum(values, "sharpness", 4.5) ** 2;
      distortion = readNum(values, "distortion", 0.05);
      polarCoords = readBool(values, "polarCoords", false);
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      paramsUniform.patch({
        time: seconds * speed,
        grainSeed: Math.floor(Math.random() * 100),
        intensity,
        sharpness,
        distortion,
        polarCoords: polarCoords ? 1 : 0,
      });

      pipeline.withColorAttachment({ view: context }).draw(3);
    },
  };
}
