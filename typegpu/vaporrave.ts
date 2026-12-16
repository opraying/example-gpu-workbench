// Vaporrave, from `simple/vaporrave`.
//
// A full-screen raymarch: a patterned floor, a noisy breathing sphere, a
// purple sky, and a glow mixed in by a fixed intensity. The docs page drives
// the angles from `requestAnimationFrame` and exposes sliders. Here the same
// default speeds, colors, and circle floor run from `frame(seconds)`. Aspect
// comes from the region's pixel size. Nothing is loaded from the network.

import { perlin3d } from "@typegpu/noise";
import { sdSphere } from "@typegpu/sdf";
import tgpu, { d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface VaporraveProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "vaporrave";
  dispose(): void;
}

const MAX_DIST = 19;
const GRID_SEP = 1.2;
const SURF_DIST = 0.001;
const CIRCLE_FLOOR_MASS = 5;
const PERIOD = 7;
const NUM_CYCLES = 5000;
const PLANE_OFFSET = 1;
const SPHERE_RADIUS = 3;
const INITIAL_GLOW_INTENSITY = 0.14;
const FLOOR_SPEED = 0.25;
const SPHERE_SPEED = 1;

const skyColor1 = d.vec4f(0.1, 0, 0.2, 1);
const skyColor2 = d.vec4f(0.28, 0, 0.54, 1);
const gridColor = d.vec3f(0.92, 0.21, 0.96);
const gridInnerColor = d.vec3f();
const sphereCenter = d.vec3f(0, 6, 12);
const initialSphereColor = d.vec3f(0, 0.25, 1);

const Ray = d.struct({
  color: d.vec3f,
  dist: d.f32,
  // Distance to the sphere only. The docs sample this a second time for the
  // glow; keeping it on the hit avoids that second Perlin evaluation.
  sphereDist: d.f32,
});

const LightRay = d.struct({
  ray: Ray,
  glow: d.vec3f,
});

/** Rotation in the XY plane (around the imaginary Z axis). */
const rotateXY = tgpu.fn(
  [d.f32],
  d.mat2x2f,
)((angle) => {
  "use gpu";
  return d.mat2x2f(
    d.vec2f(std.cos(angle), std.sin(angle)),
    d.vec2f(-std.sin(angle), std.cos(angle)),
  );
});

/** Default floor: circles that spin around the sphere's ground position. */
const circles = tgpu.fn(
  [d.vec2f, d.f32],
  d.vec3f,
)((uv, angle) => {
  "use gpu";
  const uvRotated = rotateXY(angle) * d.vec2f(uv.x, uv.y - sphereCenter.z);
  const uvNormalized = std.fract(d.vec2f(uvRotated.x, uvRotated.y) / GRID_SEP);
  // Distance from the cell center. The docs write this as pow(delta, 2).
  // A cell coordinate is negative on two sides, and pow of a negative base
  // is NaN on this Metal path, so each cell kept only a wedge instead of a dot.
  const delta = uvNormalized - d.vec2f(0.5, 0.5);
  const distO = std.sqrt(delta.x * delta.x + delta.y * delta.y);
  return std.mix(gridInnerColor, gridColor, std.exp(-CIRCLE_FLOOR_MASS * distO));
});

/** Rotation in the XY plane (around the Z axis). */
const rotateAroundZ = tgpu.fn(
  [d.f32],
  d.mat3x3f,
)((angle) => {
  "use gpu";
  return d.mat3x3f(
    d.vec3f(std.cos(angle), std.sin(angle), 0),
    d.vec3f(-std.sin(angle), std.cos(angle), 0),
    d.vec3f(0, 0, 1),
  );
});

/** Rotation in the YZ plane (around the X axis). */
const rotateAroundX = tgpu.fn(
  [d.f32],
  d.mat3x3f,
)((angle) => {
  "use gpu";
  return d.mat3x3f(
    d.vec3f(1, 0, 0),
    d.vec3f(0, std.cos(angle), std.sin(angle)),
    d.vec3f(0, -std.sin(angle), std.cos(angle)),
  );
});

const getSphere = tgpu.fn(
  [d.vec3f, d.vec3f, d.vec3f, d.f32],
  Ray,
)((p, sphereColor, center, angle) => {
  "use gpu";
  const localP = p - center;
  const rotMatZ = rotateAroundZ(-angle * 0.3);
  const rotMatX = rotateAroundX(-angle * 0.7);
  const rotatedP = localP * rotMatZ * rotMatX;

  const radius = d.f32(SPHERE_RADIUS) + std.sin(angle);
  const rawDist = sdSphere(rotatedP, radius);
  let noise = d.f32(0);
  if (rawDist < d.f32(1)) {
    noise += perlin3d.sample(rotatedP + angle);
  }

  const dist = rawDist + noise;
  return {
    dist,
    color: sphereColor,
    sphereDist: dist,
  };
});

export async function startVaporrave(region: GpuRegion): Promise<VaporraveProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const floorAngleUniform = root.createUniform(d.f32);
  const sphereAngleUniform = root.createUniform(d.f32);
  const glowIntensityUniform = root.createUniform(d.f32, INITIAL_GLOW_INTENSITY);
  const resolutionUniform = root.createUniform(d.vec2f);
  // Padded to vec4f on purpose. A bare vec3f uniform triggers a WebKit
  // WGSL->Metal codegen bug (missing `__unpack` for `packed_float3`).
  const sphereColorUniform = root.createUniform(d.vec4f, d.vec4f(initialSphereColor, 1));
  const floorPatternSlot = tgpu.slot(circles);

  const rayMarch = (ro: d.v3f, rd: d.v3f) => {
    "use gpu";
    // The floor is an infinite plane, so its hit is exact. Sphere tracing it
    // with a short loop misses the shallow rays, and those pixels stay black.
    let floorT = d.f32(MAX_DIST);
    let floorColor = d.vec3f();
    if (rd.y < -0.0001) {
      const t = (-PLANE_OFFSET - ro.y) / rd.y;
      if (t > 0 && t < MAX_DIST) {
        floorT = t;
        const hit = ro + rd * t;
        floorColor = floorPatternSlot.$(d.vec2f(hit.x, hit.z), floorAngleUniform.$);
      }
    }

    let distOrigin = d.f32(0);
    const result = Ray({
      dist: floorT,
      color: floorColor,
      sphereDist: 1e3,
    });
    let glow = d.vec3f();
    let marching = 1;
    for (let i = 0; i < 64; i++) {
      if (marching === 1) {
        const p = ro + rd * distOrigin;
        const sphere = getSphere(p, sphereColorUniform.$.rgb, sphereCenter, sphereAngleUniform.$);
        const step = std.max(sphere.dist, 0.02);
        // Weight by the step so a coarse march does not draw the halo as rings.
        glow += sphereColorUniform.$.rgb * std.exp(-sphere.dist) * step;
        if (sphere.dist < SURF_DIST && distOrigin < floorT) {
          result.dist = distOrigin;
          result.color = d.vec3f(sphere.color);
          marching = 0;
        } else {
          distOrigin += step;
          if (distOrigin >= floorT || distOrigin > MAX_DIST) marching = 0;
        }
      }
    }

    return LightRay({ ray: result, glow });
  };

  const vertexMain = tgpu.vertexFn({
    in: { idx: d.builtin.vertexIndex },
    out: { pos: d.builtin.position, uv: d.vec2f },
  })((input) => {
    "use gpu";
    const pos = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];
    const uv = [d.vec2f(0, 0), d.vec2f(2, 0), d.vec2f(0, 2)];
    return {
      pos: d.vec4f(pos[input.idx]!, 0, 1),
      uv: uv[input.idx]!,
    };
  });

  const fragmentMain = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    // Same mapping as the docs shader: the big triangle's UVs cover the
    // window as 0..1, then become a -1..1 ray with the window's aspect.
    const uv = input.uv * 2 - 1;
    uv.x *= resolutionUniform.$.x / resolutionUniform.$.y;

    const ro = d.vec3f(0, 2, -1);
    const rd = std.normalize(d.vec3f(uv.x, uv.y, 1));
    const march = rayMarch(ro, rd);

    const y = rd.y * march.ray.dist + ro.y - 2;
    const sky = std.mix(skyColor1, skyColor2, y / MAX_DIST);
    const fog = std.min(march.ray.dist / MAX_DIST, 1);

    return std.mix(
      std.mix(d.vec4f(march.ray.color, 1), sky, fog),
      d.vec4f(march.glow, 1),
      glowIntensityUniform.$,
    );
  });

  const perlinCache = perlin3d.staticCache({
    root,
    size: d.vec3u(7),
  });

  const renderPipeline = root
    .with(floorPatternSlot, circles)
    .pipe(perlinCache.inject())
    .createRenderPipeline({
      vertex: vertexMain,
      fragment: fragmentMain,
      targets: { format },
    });

  // March at the window's logical size, not its device-pixel size, and cap
  // the long edge. A 480-pixel texture stretched over the retina buffer turned
  // the circle floor into mush and the noisy sphere into a smooth disc.
  const marchLimit = 800;
  const marchSize = (): { width: number; height: number } => {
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
        // Vertex UVs are 0 at the bottom of the window. Texture v is 0 at
        // the top. Sampling with the raw UV flips the march, which put the
        // sphere under the horizon.
        return std.textureSample(sample.$, sampler.$, d.vec2f(input.uv.x, 1 - input.uv.y));
      },
      targets: { format },
    });
  let blit = makeBlit(sampleView);

  let floorAngle = 0;
  let sphereAngle = 0;
  let prevAngle = 0;

  let disposed = false;
  let glowIntensity = INITIAL_GLOW_INTENSITY;
  let floorSpeed = FLOOR_SPEED;
  let sphereSpeed = SPHERE_SPEED;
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
    kind: "vaporrave",
    tune(values) {
      glowIntensity = readNum(values, "glowIntensity", INITIAL_GLOW_INTENSITY);
      floorSpeed = readNum(values, "floorSpeed", FLOOR_SPEED);
      sphereSpeed = readNum(values, "sphereSpeed", SPHERE_SPEED);
    },
    frame(seconds) {
      if (disposed) return;
      const next = marchSize();
      if (next.width !== size.width || next.height !== size.height) {
        size = next;
        const prior = march;
        march = makeMarch(size.width, size.height);
        marchView = march.createView("render");
        sampleView = march.createView();
        blit = makeBlit(sampleView);
        try {
          prior.destroy?.();
        } catch {
          /* already gone */
        }
      }

      const curAngle = ((seconds % PERIOD) / PERIOD) * 2 * Math.PI;
      const delta = (curAngle + 2 * Math.PI - prevAngle) % (2 * Math.PI);
      prevAngle = curAngle;

      floorAngle += delta * floorSpeed;
      floorAngle %= NUM_CYCLES * Math.PI * 2;
      sphereAngle += delta * sphereSpeed;
      sphereAngle %= NUM_CYCLES * Math.PI * 2;

      floorAngleUniform.write(floorAngle);
      sphereAngleUniform.write(sphereAngle);
      resolutionUniform.write(d.vec2f(size.width, size.height));
      glowIntensityUniform.write(glowIntensity);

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
