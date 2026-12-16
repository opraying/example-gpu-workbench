// Box raytracing, from `rendering/box-raytracing`.
//
// A 7³ lattice of semi-translucent boxes. Each ray walks the lattice in the
// fragment shader, accumulates density, and inverts the weighted albedo. The
// docs page orbits from `requestAnimationFrame` with the default sliders
// (rotation 1.2, distance 16, box size 1, density 2). Here that orbit is
// `frame(seconds)`. The march keeps the region's aspect and a 480 long edge,
// then a blit samples it. Misses stay transparent so the page shows through.

import { linearToSrgb } from "@typegpu/color";
import tgpu, { d, std } from "@verx/typegpu";
import { mat4 } from "wgpu-matrix";
import type { GpuRegion } from "@verx/webgpu";

export interface BoxRaytracingProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "box-rt";
  dispose(): void;
}

const X = 7;
const Y = 7;
const Z = 7;

const cubeSize = d.vec3f(X, Y, Z);
const cameraAnchor = std.mul(0.5, std.sub(cubeSize, d.vec3f(1)));
const rotationSpeed = 1.2;
const cameraDistance = 16;

const Uniforms = d.struct({
  canvasDims: d.vec2f,
  invViewMatrix: d.mat4x4f,
  materialDensity: d.f32,
  boxSize: d.f32,
});

const BoxStruct = d.struct({
  isActive: d.u32,
  albedo: d.vec3f,
});

const AxisAlignedBounds = d.struct({
  min: d.vec3f,
  max: d.vec3f,
});

const Ray = d.struct({
  origin: d.vec3f,
  direction: d.vec3f,
});

const IntersectionStruct = d.struct({
  intersects: d.bool,
  tMin: d.f32,
  tMax: d.f32,
});

/** Same curve as `@typegpu/color`'s `srgbToLinear`, which is GPU-only here. */
function srgbChannelToLinear(channel: number): number {
  return channel > 0.04045 ? ((channel + 0.055) / 1.055) ** 2.4 : channel / 12.92;
}

const boxData = Array.from({ length: X }, (_, i) =>
  Array.from({ length: Y }, (_, j) =>
    Array.from({ length: Z }, (_, k) => ({
      isActive: X - i + j + (Z - k) > 6 ? 1 : 0,
      albedo: d.vec3f(
        srgbChannelToLinear(i / X),
        srgbChannelToLinear(j / Y),
        srgbChannelToLinear((k / Z) * 0.8 + 0.1 + ((X - i) / X) * 0.6),
      ),
    })),
  ),
);

const getBoxIntersection = tgpu.fn(
  [AxisAlignedBounds, Ray],
  IntersectionStruct,
)((bounds, ray) => {
  "use gpu";
  // Const slab method — avoid `let` reassignment (TGSL drops the store).
  const tX0 = (bounds.min.x - ray.origin.x) / ray.direction.x;
  const tX1 = (bounds.max.x - ray.origin.x) / ray.direction.x;
  const tY0 = (bounds.min.y - ray.origin.y) / ray.direction.y;
  const tY1 = (bounds.max.y - ray.origin.y) / ray.direction.y;
  const tZ0 = (bounds.min.z - ray.origin.z) / ray.direction.z;
  const tZ1 = (bounds.max.z - ray.origin.z) / ray.direction.z;
  const tMinX = std.min(tX0, tX1);
  const tMaxX = std.max(tX0, tX1);
  const tMinY = std.min(tY0, tY1);
  const tMaxY = std.max(tY0, tY1);
  const tMinZ = std.min(tZ0, tZ1);
  const tMaxZ = std.max(tZ0, tZ1);
  const tMinXY = std.max(tMinX, tMinY);
  const tMaxXY = std.min(tMaxX, tMaxY);
  if (tMinXY > tMaxXY) {
    return IntersectionStruct();
  }
  const tMin = std.max(tMinXY, tMinZ);
  const tMax = std.min(tMaxXY, tMaxZ);
  if (tMin > tMax) {
    return IntersectionStruct();
  }
  return IntersectionStruct({
    intersects: tMin > 0 && tMax > 0,
    tMin,
    tMax,
  });
});

const blitVertex = tgpu.vertexFn({
  in: { idx: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})((input) => {
  "use gpu";
  const pos = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];
  const uv = [d.vec2f(0, 0), d.vec2f(2, 0), d.vec2f(0, 2)];
  return { pos: d.vec4f(pos[input.idx]!, 0, 1), uv: uv[input.idx]! };
});

export async function startBoxRaytracing(region: GpuRegion): Promise<BoxRaytracingProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never, alphaMode: "premultiplied" });
  const format = navigator.gpu.getPreferredCanvasFormat() as "bgra8unorm" | "rgba8unorm";

  const boxMatrix = root.createReadonly(
    d.arrayOf(d.arrayOf(d.arrayOf(BoxStruct, Z), Y), X),
    boxData,
  );
  const uniforms = root.createUniform(Uniforms, {
    canvasDims: d.vec2f(1, 1),
    invViewMatrix: mat4.identity(d.mat4x4f()),
    materialDensity: 2,
    boxSize: 1,
  });

  const mainVertex = tgpu.vertexFn({
    in: { vid: d.builtin.vertexIndex },
    out: { pos: d.builtin.position, rayWorldOrigin: d.vec3f },
  })((input) => {
    "use gpu";
    const pos = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];
    const rayWorldOrigin = std.mul(uniforms.$.invViewMatrix, d.vec4f(0, 0, 0, 1)).xyz;
    return {
      pos: d.vec4f(pos[input.vid]!, 0, 1),
      rayWorldOrigin,
    };
  });

  const fragmentFunction = tgpu.fragmentFn({
    in: { fragPos: d.builtin.position, rayWorldOrigin: d.vec3f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    const boxSize3 = d.vec3f(uniforms.$.boxSize);
    const halfBoxSize3 = std.mul(0.5, boxSize3);
    const halfCanvasDims = std.mul(0.5, uniforms.$.canvasDims);

    const minDim = std.min(uniforms.$.canvasDims.x, uniforms.$.canvasDims.y);
    const viewCoords = std.div(std.sub(input.fragPos.xy, halfCanvasDims), minDim);

    const ray = Ray({
      origin: input.rayWorldOrigin,
      direction: std.mul(
        uniforms.$.invViewMatrix,
        d.vec4f(std.normalize(d.vec3f(viewCoords, 1)), 0),
      ).xyz,
    });

    const bigBoxIntersection = getBoxIntersection(
      AxisAlignedBounds({
        min: std.mul(-1, halfBoxSize3),
        max: std.add(cubeSize, halfBoxSize3),
      }),
      ray,
    );

    let density = d.f32(0);
    let invColor = d.vec3f();
    let intersectionFound = false;

    for (let i = 0; i < X; i++) {
      for (let j = 0; j < Y; j++) {
        for (let k = 0; k < Z; k++) {
          if (boxMatrix.$[i]![j]![k]!.isActive === 0) {
            continue;
          }

          const ijkScaled = d.vec3f(d.f32(i), d.f32(j), d.f32(k));
          const intersection = getBoxIntersection(
            AxisAlignedBounds({
              min: std.sub(ijkScaled, halfBoxSize3),
              max: std.add(ijkScaled, halfBoxSize3),
            }),
            ray,
          );

          if (intersection.intersects) {
            const boxDensity = std.mul(
              std.max(0, std.sub(intersection.tMax, intersection.tMin)),
              std.pow(uniforms.$.materialDensity, 2),
            );
            density += boxDensity;
            invColor += std.mul(boxDensity, std.div(1, boxMatrix.$[i]![j]![k]!.albedo));
            intersectionFound = true;
          }
        }
      }
    }

    const linear = std.div(1, invColor);
    const srgb = linearToSrgb(linear);
    const gamma = 2.2;
    const corrected = std.pow(srgb, d.vec3f(1 / gamma));

    // A `return` that is not the last statement of its block is rejected
    // (`instructions after return`). Misses discard; a hit is the only return.
    if (!bigBoxIntersection.intersects || !intersectionFound) {
      std.discard();
    }
    return std.mul(std.min(density, 1), d.vec4f(std.min(corrected, d.vec3f(1)), 1));
  });

  const pipeline = root.createRenderPipeline({
    primitive: { topology: "triangle-strip" },
    vertex: mainVertex,
    fragment: fragmentFunction,
    targets: { format },
  });

  const marchSize = () => ({
    width: Math.max(1, region.width),
    height: Math.max(1, region.height),
  });

  let size = { width: 0, height: 0 };
  const makeTarget = (width: number, height: number) =>
    root.createTexture({ size: [width, height], format }).$usage("render", "sampled");
  let march = makeTarget(1, 1);
  let marchView = march.createView("render");
  let sampleView = march.createView();
  const sampler = root.createSampler({ magFilter: "linear", minFilter: "linear" });
  const makeBlit = (view: typeof sampleView) =>
    root.createRenderPipeline({
      vertex: blitVertex,
      fragment: (input) => {
        "use gpu";
        return std.textureSample(view.$, sampler.$, d.vec2f(input.uv.x, 1 - input.uv.y));
      },
      targets: { format },
    });
  let blit = makeBlit(sampleView);

  let disposed = false;
  let rotSpeed = rotationSpeed;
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
    kind: "box-rt",
    tune(values) {
      rotSpeed = readNum(values, "rotationSpeed", rotationSpeed);
    },
    frame(seconds) {
      if (disposed) return;
      const next = marchSize();
      if (next.width !== size.width || next.height !== size.height) {
        if (size.width !== 0) march.destroy();
        size = next;
        march = makeTarget(size.width, size.height);
        marchView = march.createView("render");
        sampleView = march.createView();
        blit = makeBlit(sampleView);
      }

      const angle = rotSpeed * seconds;
      const cameraPosition = d.vec3f(
        Math.cos(angle) * cameraDistance + cameraAnchor.x,
        cameraAnchor.y - 5,
        Math.sin(angle) * cameraDistance + cameraAnchor.z,
      );
      uniforms.patch({
        canvasDims: d.vec2f(size.width, size.height),
        invViewMatrix: mat4.aim(cameraPosition, cameraAnchor, d.vec3f(0, 1, 0), d.mat4x4f()),
      });

      pipeline
        .withColorAttachment({
          view: marchView,
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 0],
        })
        .draw(3);
      blit
        .withColorAttachment({
          view: context,
          loadOp: "clear",
          storeOp: "store",
          clearValue: [0, 0, 0, 0],
        })
        .draw(3);
    },
  };
}
