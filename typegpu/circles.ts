// Instanced circles, from `geometry/circles`.
//
// `@typegpu/geometry` is not installed, so the max-area circle triangulation
// (`circle` / `circleVertexCount`) is inlined. One thousand random disks, each
// a triangle list at subdivision 4. Colors come from the instance index. The
// docs example draws once; this scene repeats that draw every frame. There is
// no time input in the original shader.

import tgpu, { d } from "@verx/typegpu";
import { clamp, cos, length, mix, select, sin } from "@verx/typegpu/std";
import type { GpuRegion } from "@verx/webgpu";

export interface CirclesProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "circles";
  dispose(): void;
}

const PI = tgpu.const(d.f32, Math.PI);

const SubdivLevelResult = d.struct({
  level: d.u32,
  pointCount: d.u32,
  vertexCountInLevel: d.u32,
  vertexIndexInLevel: d.u32,
});

const getSubdivLevel = tgpu.fn(
  [d.u32],
  SubdivLevelResult,
)((vertexIndex) => {
  "use gpu";
  let totalVertexCount = d.u32(0);
  for (let level = d.u32(0); level < 8; level += 1) {
    const pointCount = d.u32(3) * (d.u32(1) << level);
    const triangleCount = select(d.u32(1), d.u32(3 * (1 << (level - 1))), level > 0);
    const vertexCountInLevel = 3 * triangleCount;
    const newVertexCount = totalVertexCount + vertexCountInLevel;

    if (vertexIndex < newVertexCount) {
      return SubdivLevelResult({
        level,
        pointCount,
        vertexCountInLevel,
        vertexIndexInLevel: vertexIndex - totalVertexCount,
      });
    }
    totalVertexCount = newVertexCount;
  }
  return SubdivLevelResult({
    level: 0,
    pointCount: 0,
    vertexCountInLevel: 0,
    vertexIndexInLevel: 0,
  });
});

const consecutiveTriangleVertexIndex = tgpu.fn(
  [d.u32],
  d.u32,
)((i) => {
  "use gpu";
  return d.u32((2 * (i + 1)) / 3);
});

/** Unit vector for a triangle-list circle. Scale by radius and add the center. */
const circle = tgpu.fn(
  [d.u32],
  d.vec2f,
)((vertexIndex) => {
  "use gpu";
  const subdiv = getSubdivLevel(vertexIndex);
  const i = consecutiveTriangleVertexIndex(subdiv.vertexIndexInLevel);
  const pointCount = subdiv.pointCount;
  const angle = (2 * PI.$ * d.f32(i)) / d.f32(pointCount);
  return d.vec2f(cos(angle), sin(angle));
});

function circleVertexCount(subdivLevel: number): number {
  let totalVertexCount = 3;
  for (let level = 0; level < subdivLevel; level += 1) {
    totalVertexCount += 9 * (1 << level);
  }
  return totalVertexCount;
}

const Circle = d.struct({
  position: d.vec2f,
  radius: d.f32,
});

const circleCount = 1000;
const vertexCount = circleVertexCount(4);

const bindGroupLayout = tgpu.bindGroupLayout({
  circles: {
    storage: (n: number) => d.arrayOf(Circle, n),
  },
});

export async function startCircles(region: GpuRegion): Promise<CirclesProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never, alphaMode: "premultiplied" });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const circles = root
    .createBuffer(
      d.arrayOf(Circle, circleCount),
      Array.from({ length: circleCount }).map(() =>
        Circle({
          position: d.vec2f(Math.random() * 2 - 1, Math.random() * 2 - 1),
          radius: 0.05 * Math.random() + 0.01,
        }),
      ),
    )
    .$usage("storage");

  const uniformsBindGroup = root.createBindGroup(bindGroupLayout, { circles });
  const angle = root.createUniform(d.f32, 0);

  const mainVertex = tgpu.vertexFn({
    in: {
      instanceIndex: d.builtin.instanceIndex,
      vertexIndex: d.builtin.vertexIndex,
    },
    out: {
      outPos: d.builtin.position,
      uv: d.vec2f,
      instanceIndex: d.interpolate("flat", d.u32),
    },
  })((input) => {
    "use gpu";
    const C = bindGroupLayout.$.circles[input.instanceIndex];
    const unit = circle(input.vertexIndex);
    const pos = C.position + unit * C.radius;
    const turned = d.vec2f(
      pos.x * cos(angle.$) - pos.y * sin(angle.$),
      pos.x * sin(angle.$) + pos.y * cos(angle.$),
    );
    return {
      outPos: d.vec4f(turned, 0.0, 1.0),
      uv: unit,
      instanceIndex: input.instanceIndex,
    };
  });

  const mainFragment = tgpu.fragmentFn({
    in: {
      uv: d.vec2f,
      instanceIndex: d.interpolate("flat", d.u32),
    },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    const color = d.vec3f(1, cos(d.f32(input.instanceIndex)), sin(5 * d.f32(input.instanceIndex)));
    const r = length(input.uv);
    return d.vec4f(mix(color, d.vec3f(), clamp((r - 0.9) * 20, 0, 0.5)), 1);
  });

  const pipeline = root.createRenderPipeline({
    vertex: mainVertex,
    fragment: mainFragment,
    targets: { format },
    multisample: { count: 4 },
  });

  let size = { width: 0, height: 0 };
  const makeMsaa = (width: number, height: number) =>
    root.createTexture({ size: [width, height], format, sampleCount: 4 }).$usage("render");
  let msaa = makeMsaa(1, 1);

  const fitTargets = (): void => {
    const width = Math.max(1, region.pixelWidth);
    const height = Math.max(1, region.pixelHeight);
    if (width === size.width && height === size.height) return;
    msaa.destroy();
    size = { width, height };
    msaa = makeMsaa(width, height);
  };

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
        msaa?.destroy?.();
      } catch {
        /* already gone */
      }
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "circles",
    tune(values) {
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      angle.write(seconds * speed);
      fitTargets();
      pipeline
        .with(uniformsBindGroup)
        .withColorAttachment({
          view: msaa,
          resolveTarget: context,
          clearValue: [0, 0, 0, 0],
          loadOp: "clear",
          storeOp: "store",
        })
        .draw(vertexCount, circleCount);
    },
  };
}
