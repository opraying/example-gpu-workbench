// Ray marching, from `rendering/ray-marching`.
//
// A lit signed-distance scene: a morphing pair of spheres blended into a
// rotating box frame, a checker floor, an orbiting light, and soft shadows.
// The docs page drives time from `requestAnimationFrame`. Here the same
// geometry, colors, and march run from `frame(seconds)`. The march target
// keeps the logical aspect and caps the long edge at 480, then a blit
// samples it into the region.

import { sdBoxFrame3d, sdPlane, sdSphere } from "@typegpu/sdf";
import tgpu, { d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface RayMarchingProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "ray-march";
  dispose(): void;
}

const MAX_STEPS = 1000;
const MAX_DIST = 30;
const SURF_DIST = 0.001;

const skyColor = d.vec4f(0.7, 0.8, 0.9, 1);

// Structure to hold both distance and color
type Shape = d.Infer<typeof Shape>;
const Shape = d.struct({
  color: d.vec3f,
  dist: d.f32,
});

const checkerBoard = (uv: d.v2f): number => {
  "use gpu";
  const fuv = std.floor(uv);
  return std.abs(fuv.x + fuv.y) % 2;
};

const smoothShapeUnion = (a: Shape, b: Shape, k: number): Shape => {
  "use gpu";
  const h = std.max(k - std.abs(a.dist - b.dist), 0) / k;
  const m = h * h;

  // Smooth min for distance
  const dist = std.min(a.dist, b.dist) - m * k * (1 / d.f32(4));

  // Blend colors based on relative distances and smoothing
  const weight = m + std.select(0, 1 - m, a.dist > b.dist);
  const color = std.mix(a.color, b.color, weight);

  return Shape({ dist, color });
};

const shapeUnion = (a: Shape, b: Shape) => {
  "use gpu";
  return Shape({
    color: std.select(a.color, b.color, a.dist > b.dist),
    dist: std.min(a.dist, b.dist),
  });
};

const getMorphingShape = (p: d.v3f, t: number): Shape => {
  "use gpu";
  // Center position
  const center = d.vec3f(0, 2, 6);
  const localP = std.sub(p, center);
  const rotMatZ = d.mat4x4f.rotationZ(-t);
  const rotMatX = d.mat4x4f.rotationX(-t * 0.6);
  const rotatedP = std.mul(rotMatZ, std.mul(rotMatX, d.vec4f(localP, 1))).xyz;

  // Animate shapes
  const boxSize = d.vec3f(0.7);

  // Create two spheres that move in a circular pattern
  const sphere1Offset = d.vec3f(std.cos(t * 2) * 0.8, std.sin(t * 3) * 0.3, std.sin(t * 2) * 0.8);
  const sphere2Offset = d.vec3f(
    std.cos(t * 2 + 3.14) * 0.8,
    std.sin(t * 3 + 1.57) * 0.3,
    std.sin(t * 2 + 3.14) * 0.8,
  );

  // Calculate distances and assign colors
  const sphere1 = Shape({
    dist: sdSphere(std.sub(localP, sphere1Offset), 0.5),
    color: d.vec3f(0.4, 0.5, 1),
  });
  const sphere2 = Shape({
    dist: sdSphere(std.sub(localP, sphere2Offset), 0.3),
    color: d.vec3f(1, 0.8, 0.2),
  });
  const box = Shape({
    dist: sdBoxFrame3d(rotatedP, boxSize, 0.1),
    color: d.vec3f(1.0, 0.3, 0.3),
  });

  // Smoothly blend shapes and colors
  const spheres = smoothShapeUnion(sphere1, sphere2, 0.1);
  return smoothShapeUnion(spheres, box, 0.2);
};

const getOrbitingLightPos = (t: number): d.v3f => {
  "use gpu";
  const radius = d.f32(3);
  const height = d.f32(6);
  const speed = d.f32(1);

  return d.vec3f(std.cos(t * speed) * radius, height + std.sin(t * speed) * radius, 4);
};

const vertexMain = tgpu.vertexFn({
  in: { idx: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})((input) => {
  "use gpu";
  const pos = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];
  const uv = [d.vec2f(0, 0), d.vec2f(2, 0), d.vec2f(0, 2)];

  return {
    pos: d.vec4f(pos[input.idx]!, 0.0, 1.0),
    uv: uv[input.idx]!,
  };
});

export async function startRayMarching(region: GpuRegion): Promise<RayMarchingProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const time = root.createUniform(d.f32);
  const resolution = root.createUniform(d.vec2f);

  const getSceneDist = (p: d.v3f): Shape => {
    "use gpu";
    const shape = getMorphingShape(p, time.$);
    const floor = Shape({
      color: std.mix(d.vec3f(1), d.vec3f(0.2), checkerBoard(std.mul(p.xz, 2))),
      dist: sdPlane(p, d.vec3f(0, 1, 0), 0),
    });

    return shapeUnion(shape, floor);
  };

  const rayMarch = (ro: d.v3f, rd: d.v3f): Shape => {
    "use gpu";
    let dO = d.f32(0);
    const result = Shape({
      dist: d.f32(MAX_DIST),
      color: d.vec3f(0, 0, 0),
    });

    for (let i = 0; i < MAX_STEPS; i++) {
      const p = ro.add(rd.mul(dO));
      const scene = getSceneDist(p);
      dO += scene.dist;

      if (dO > MAX_DIST || scene.dist < SURF_DIST) {
        result.dist = dO;
        result.color = d.vec3f(scene.color);
        break;
      }
    }

    return result;
  };

  const softShadow = (ro: d.v3f, rd: d.v3f, minT: number, maxT: number, k: number): number => {
    "use gpu";
    let res = d.f32(1);
    let t = minT;

    for (let i = 0; i < 100; i++) {
      if (t >= maxT) break;
      const h = getSceneDist(ro.add(rd.mul(t))).dist;
      if (h < 0.001) return d.f32(0);
      res = std.min(res, (k * h) / t);
      t += std.max(h, 0.001);
    }

    return res;
  };

  const getNormal = (p: d.v3f): d.v3f => {
    "use gpu";
    const dist = getSceneDist(p).dist;
    const e = 0.01;

    const n = d.vec3f(
      getSceneDist(p.add(d.vec3f(e, 0, 0))).dist - dist,
      getSceneDist(p.add(d.vec3f(0, e, 0))).dist - dist,
      getSceneDist(p.add(d.vec3f(0, 0, e))).dist - dist,
    );

    return std.normalize(n);
  };

  const fragmentMain = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    const uv = std.sub(std.mul(input.uv, 2), 1);
    uv.x *= resolution.$.x / resolution.$.y;

    // Ray origin and direction
    const ro = d.vec3f(0, 2, 3);
    const rd = std.normalize(d.vec3f(uv.x, uv.y, 1));

    const march = rayMarch(ro, rd);

    const fog = std.pow(std.min(march.dist / MAX_DIST, 1), 0.7);

    const p = std.add(ro, std.mul(rd, march.dist));
    const n = getNormal(p);

    // Lighting with orbiting light
    const lightPos = getOrbitingLightPos(time.$);
    const l = std.normalize(lightPos.sub(p));
    const diff = std.max(std.dot(n, l), 0);

    // Soft shadows. Pass fresh vectors: aliasing the `var` hit position
    // makes this TypeGPU build emit `&p`, which is not WGSL.
    const shadowDist = std.length(lightPos.sub(p));
    const shadow = softShadow(
      std.add(ro, std.mul(rd, march.dist)),
      std.normalize(std.sub(lightPos, p)),
      0.1,
      shadowDist,
      d.f32(16),
    );

    // Combine lighting with shadows and color
    const litColor = march.color.mul(diff);
    const finalColor = std.mix(
      std.mul(litColor, 0.5), // Shadow color
      litColor, // Lit color
      shadow,
    );

    return std.mix(d.vec4f(finalColor, 1), skyColor, fog);
  });

  const renderPipeline = root.createRenderPipeline({
    vertex: vertexMain,
    fragment: fragmentMain,
    targets: { format },
  });

  // 1000 march steps times 100 shadow steps at device-pixel resolution stalls
  // the window. The march keeps the logical aspect and a 480 long edge. The
  // blit flips V: vertex UV is 0 at the bottom, texture v is 0 at the top.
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
      vertex: vertexMain,
      fragment: (input) => {
        "use gpu";
        return std.textureSample(sample.$, sampler.$, d.vec2f(input.uv.x, 1 - input.uv.y));
      },
      targets: { format },
    });
  let blit = makeBlit(sampleView);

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
    kind: "ray-march",
    tune(values) {
      speed = readNum(values, "speed", 1);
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
      }
      time.write((seconds * speed) % 1000);
      resolution.write(d.vec2f(size.width, size.height));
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
