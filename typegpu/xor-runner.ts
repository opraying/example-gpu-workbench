// XorDev runner, from `rendering/xor-dev-runner`.
//
// A first-person fractal raymarch: thirty steps, and inside each step a
// folded domain (GLSL `mod`, rotated in XZ) whose distance tints a gold
// fog. The docs page drives that walk from `requestAnimationFrame` (0.01
// on x and z per paint) and a pointer-locked camera. Here the same march
// runs from `frame(seconds)` at the default camera (origin, looking +Z)
// and the default controls (offset 2, shift 155°, color `(1, 0.7, 0)`).
// The march keeps the window aspect and caps the long edge at 480, then a
// blit samples it into the region.

import tgpu, { d, std } from "@verx/typegpu";
import { abs, add, cos, max, min, mul, select, sign, sin, sub, tanh } from "@verx/typegpu/std";
import * as m from "wgpu-matrix";
import type { GpuRegion } from "@verx/webgpu";

export interface XorRunnerProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "runner";
  dispose(): void;
}

/**
 * For some reason, tanh in WebGPU breaks down hard outside
 * of the <10, -10> range.
 */
const safeTanh = (v: number) => {
  "use gpu";
  return select(tanh(v), sign(v), abs(v) > 10);
};

/**
 * A modulo that replicates the behavior of GLSL's `mod` function.
 */
const mod = tgpu.fn([d.vec3f, d.f32], d.vec3f)`(v, a) {
  return fract(v / a) * a;
}`;

/**
 * Returns a transformation matrix that represents an `angle` rotation
 * in the XZ plane (around the Y axis)
 */
const rotateXZ = tgpu.fn(
  [d.f32],
  d.mat3x3f,
)((angle) => {
  "use gpu";
  return d.mat3x3f(
    /* right   */ d.vec3f(cos(angle), 0, sin(angle)),
    /* up      */ d.vec3f(0, 1, 0),
    /* forward */ d.vec3f(-sin(angle), 0, cos(angle)),
  );
});

const Ray = d.struct({
  origin: d.vec4f,
  direction: d.vec4f,
});

const Camera = d.struct({
  pos: d.vec4f,
  targetPos: d.vec4f,
  view: d.mat4x4f,
  projection: d.mat4x4f,
  viewInverse: d.mat4x4f,
  projectionInverse: d.mat4x4f,
});

/**
 * A full-screen triangle. UV is clip space, which is what the march consumes.
 */
const vertexMain = tgpu.vertexFn({
  in: { vertexIndex: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})((input) => {
  "use gpu";
  const pos = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];

  return {
    pos: d.vec4f(pos[input.vertexIndex], 0, 1),
    uv: pos[input.vertexIndex],
  };
});

/** Same triangle, with UVs in 0..1 so the blit can sample the march texture. */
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

export async function startXorRunner(region: GpuRegion): Promise<XorRunnerProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  // Docs defaults: auto-move from the origin, slider offset 2, pattern shift
  // 155°, gold `(1, 0.7, 0)`.
  const autoMoveOffsetUniform = root.createUniform(d.vec3f, d.vec3f(0, 0, 0));
  const controlsOffsetUniform = root.createUniform(d.f32, 2);
  const colorUniform = root.createUniform(d.vec3f, d.vec3f(1, 0.7, 0));
  const shiftUniform = root.createUniform(d.f32, (155 / 180) * Math.PI);
  const cameraUniform = root.createUniform(Camera);

  /**
   * Returns a ray direction and ray origin for given uv,
   * in accordance to camera.
   */
  const getRayForUV = (uv: d.v2f) => {
    "use gpu";
    const camera = cameraUniform.$;
    const farView = camera.projectionInverse.mul(d.vec4f(uv, 1, 1));
    const farWorld = camera.viewInverse.mul(d.vec4f(farView.xyz.div(farView.w), 1));
    const direction = std.normalize(farWorld.xyz.sub(camera.pos.xyz));
    return Ray({ origin: camera.pos, direction: d.vec4f(direction, 0) });
  };

  const fragmentMain = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    // Increasing the color intensity
    const icolor = mul(colorUniform.$, 4);

    // Calculate ray direction based on UV and camera orientation
    const ray = getRayForUV(input.uv);

    let acc = d.vec3f();
    let z = d.f32(0);
    for (let l = 0; l < 30; l++) {
      const p = d
        .vec3f(3, 0, 3)
        .add(controlsOffsetUniform.$)
        .add(autoMoveOffsetUniform.$)
        .add(ray.origin.xyz)
        .add(mul(ray.direction.xyz, z));
      let q = d.vec3f(p);
      let prox = p.y;
      for (let i = 40.1; i > 0.01; i *= 0.2) {
        q = sub(i * 0.9, abs(sub(mod(q, i + i), i)));
        const minQ = min(min(q.x, q.y), q.z);
        prox = max(prox, minQ);
        q = mul(q, rotateXZ(shiftUniform.$));
      }
      z += prox;
      acc = add(acc, mul(sub(icolor, safeTanh(p.y + 4)), (0.1 * prox) / (1 + z)));
    }

    // Tone mapping
    acc = tanh(mul(acc, acc));

    return d.vec4f(acc, 1);
  });

  const renderPipeline = root.createRenderPipeline({
    vertex: vertexMain,
    fragment: fragmentMain,
    targets: { format },
  });

  // Thirty outer steps, each folding the domain about six times, at device
  // pixels stalls the window. The march keeps the logical aspect and a 480
  // long edge. The blit flips V: vertex UV is 0 at the bottom, texture v is
  // 0 at the top.
  const marchLimit = 480;
  const marchSize = () => {
    const width = Math.max(1, region.width);
    const height = Math.max(1, region.height);
    const scale = Math.min(1, marchLimit / Math.max(width, height));
    return {
      width: Math.max(1, Math.round(width * scale)),
      height: Math.max(1, Math.round(height * scale)),
    };
  };
  let size = { width: 0, height: 0 };
  const makeMarch = (width: number, height: number) =>
    root.createTexture({ size: [width, height], format }).$usage("render", "sampled");
  let march = makeMarch(1, 1);
  let marchView = march.createView("render");
  let sampleView = march.createView();
  const sampler = root.createSampler({ magFilter: "linear", minFilter: "linear" });
  const makeBlit = (sample: typeof sampleView) =>
    root.createRenderPipeline({
      vertex: blitVertex,
      fragment: (input) => {
        "use gpu";
        return std.textureSample(sample.$, sampler.$, d.vec2f(input.uv.x, 1 - input.uv.y));
      },
      targets: { format },
    });
  let blit = makeBlit(sampleView);

  const writeCamera = (aspect: number) => {
    const position = d.vec3f(0, 0, 0);
    const target = d.vec3f(0, 0, 1);
    const view = m.mat4.lookAt(position, target, d.vec3f(0, 1, 0), d.mat4x4f());
    const projection = m.mat4.perspective(Math.PI / 4, aspect, 0.1, 1000, d.mat4x4f());
    cameraUniform.write({
      pos: d.vec4f(position, 1),
      targetPos: d.vec4f(target, 1),
      view,
      projection,
      viewInverse: m.mat4.inverse(view, d.mat4x4f()),
      projectionInverse: m.mat4.inverse(projection, d.mat4x4f()),
    });
  };

  // One docs frame adds `(0.01, 0, 0.01)`. At 60 paints per second that is
  // 0.6 units along x and z.
  let origin = Number.NaN;

  let disposed = false;
  let travelSpeed = 0.6;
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
        march?.destroy?.();
      } catch {
        /* already gone */
      }
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "runner",
    tune(values) {
      travelSpeed = readNum(values, "travelSpeed", 0.6);
    },
    frame(seconds) {
      if (disposed) return;
      const next = marchSize();
      if (next.width !== size.width || next.height !== size.height) {
        size = next;
        march = makeMarch(size.width, size.height);
        marchView = march.createView("render");
        sampleView = march.createView();
        blit = makeBlit(sampleView);
        writeCamera(Math.max(1, region.width) / Math.max(1, region.height));
      }
      if (!Number.isFinite(origin)) origin = seconds;
      const traveled = Math.max(0, seconds - origin) * travelSpeed;
      autoMoveOffsetUniform.write(d.vec3f(traveled, 0, traveled));
      renderPipeline
        .withColorAttachment({
          view: marchView,
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 1],
        })
        .draw(3);
      blit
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
