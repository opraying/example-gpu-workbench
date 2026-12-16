// Function visualizer, from `rendering/function-visualizer`.
//
// Three plots — `x`, `cos(x*5)/3-x`, and `x*sin(log(abs(x)))` — sampled by a
// compute pass into line strips, with gray axes on a white field. The docs
// page starts from an identity camera and, every animation frame, rescales X
// so the visible range matches the canvas aspect. Drag and wheel use the
// host pointer on this region's node. The plot itself does not depend on time.

import tgpu, { d, std, type TgpuRawCodeSnippet } from "@verx/typegpu";
import { mat4 } from "wgpu-matrix";
import type { GpuRegion } from "@verx/webgpu";
import { onWheel } from "verx/lifecycle";

export interface FunctionVisualizerProgram {
  frame(seconds: number): void;
  /** Compositor node for this region. Pointer drags and wheel zooms use it. */
  bindSurface(id: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "fn-viz";
  dispose(): void;
}

const INTERPOLATION_POINTS = 256;
const LINE_WIDTH = 0.01;

const functions: readonly { color: d.v4f; code: string }[] = [
  { color: fromHex("#1D72F0"), code: "x" },
  { color: fromHex("#3CB371"), code: "cos(x*5)/3-x" },
  { color: fromHex("#C464FF"), code: "x*sin(log(abs(x)))" },
];

const Properties = d.struct({
  transformation: d.mat4x4f,
  inverseTransformation: d.mat4x4f,
  interpolationPoints: d.u32,
  lineWidth: d.f32,
});

function fromHex(hex: string): d.v4f {
  const r = Number.parseInt(hex.slice(1, 3), 16);
  const g = Number.parseInt(hex.slice(3, 5), 16);
  const b = Number.parseInt(hex.slice(5, 7), 16);
  return d.vec4f(r / 255, g / 255, b / 255, 1);
}

export async function startFunctionVisualizer(
  region: GpuRegion,
): Promise<FunctionVisualizerProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const properties = Properties({
    transformation: mat4.identity(d.mat4x4f()),
    inverseTransformation: mat4.identity(d.mat4x4f()),
    interpolationPoints: INTERPOLATION_POINTS,
    lineWidth: LINE_WIDTH,
  });
  const propertiesUniform = root.createUniform(Properties);

  const lineSchema = d.arrayOf(d.vec2f, INTERPOLATION_POINTS);
  const lineVerticesBuffers = functions.map(() => root.createBuffer(lineSchema).$usage("storage"));
  const drawColorBuffers = functions.map((fn) => root.createUniform(d.vec4f, fn.color));

  const computeLayout = tgpu.bindGroupLayout({
    lineVertices: { storage: d.arrayOf(d.vec2f), access: "mutable" },
  });
  const renderLayout = tgpu.bindGroupLayout({
    lineVertices: { storage: d.arrayOf(d.vec2f) },
    color: { uniform: d.vec4f },
  });

  const functionExprSlot = tgpu.slot<TgpuRawCodeSnippet<d.F32>>();
  const interpolatedFunction = tgpu.fn([d.f32], d.f32)`(x) {
    return EXPR;
  }`.$uses({ EXPR: functionExprSlot });

  const computePointsFn = (x: number): void => {
    "use gpu";
    const camera = propertiesUniform.$;
    const start = camera.transformation.mul(d.vec4f(-1, 0, 0, 1)).x;
    const end = camera.transformation.mul(d.vec4f(1, 0, 0, 1)).x;
    const pointX = start + ((end - start) / (d.f32(camera.interpolationPoints) - 1)) * d.f32(x);
    const pointY = interpolatedFunction(pointX);
    const result = camera.inverseTransformation.mul(d.vec4f(pointX, pointY, 0, 1));
    computeLayout.$.lineVertices[x] = result.xy;
  };

  const computePipelines = functions.map((fn) =>
    root
      .with(functionExprSlot, tgpu["~unstable"].rawCodeSnippet(fn.code, d.f32, "runtime"))
      .createGuardedComputePipeline(computePointsFn),
  );

  const backgroundVertex = tgpu.vertexFn({
    in: { vid: d.builtin.vertexIndex, iid: d.builtin.instanceIndex },
    out: { pos: d.builtin.position },
  })((input) => {
    "use gpu";
    const camera = propertiesUniform.$;
    const leftBot = camera.transformation.mul(d.vec4f(-1, -1, 0, 1));
    const rightTop = camera.transformation.mul(d.vec4f(1, 1, 0, 1));
    const aspectRatio = (rightTop.x - leftBot.x) / (rightTop.y - leftBot.y);

    const transformedPoints = [
      d.vec2f(leftBot.x, 0),
      d.vec2f(rightTop.x, 0),
      d.vec2f(0, leftBot.y),
      d.vec2f(0, rightTop.y),
    ];
    const currentPoint = camera.inverseTransformation.mul(
      d.vec4f(transformedPoints[2 * input.iid + d.u32(input.vid / 2)].xy, 0, 1),
    );

    return {
      pos: d.vec4f(
        currentPoint.x +
          (d.f32(input.iid) * std.select(d.f32(-1), 1, input.vid % 2 === 0) * 0.005) / aspectRatio,
        currentPoint.y +
          d.f32(1 - input.iid) * std.select(d.f32(-1), 1, input.vid % 2 === 0) * 0.005,
        currentPoint.zw,
      ),
    };
  });

  const backgroundFragment = tgpu.fragmentFn({ out: d.vec4f })(() => {
    "use gpu";
    return d.vec4f(0.9, 0.9, 0.9, 1);
  });

  const orthonormalForLine = (p1: d.v2f, p2: d.v2f): d.v2f => {
    "use gpu";
    const line = p2.sub(p1);
    return std.normalize(d.vec2f(-line.y, line.x));
  };

  // Endpoints use a vertical normal. The example bakes the initial point
  // count into this check (the uniform is not what the comparison reads).
  const orthonormalForVertex = (index: number): d.v2f => {
    "use gpu";
    if (index === 0 || index === INTERPOLATION_POINTS - 1) return d.vec2f(0, 1);
    const lineVertices = renderLayout.$.lineVertices;
    const previous = lineVertices[index - 1];
    const current = lineVertices[index];
    const next = lineVertices[index + 1];
    return std.normalize(
      orthonormalForLine(previous, current).add(orthonormalForLine(current, next)).div(2),
    );
  };

  const vertex = tgpu.vertexFn({
    in: { vid: d.builtin.vertexIndex },
    out: { pos: d.builtin.position },
  })((input) => {
    "use gpu";
    const camera = propertiesUniform.$;
    const lineVertices = renderLayout.$.lineVertices;
    const currentVertex = input.vid / 2;
    const offset = orthonormalForVertex(currentVertex)
      .mul(camera.lineWidth)
      .mul(std.select(d.f32(-1), 1, input.vid % 2 === 0));
    const leftBot = camera.transformation.mul(d.vec4f(-1, -1, 0, 1));
    const rightTop = camera.transformation.mul(d.vec4f(1, 1, 0, 1));
    const canvasRatio = (rightTop.x - leftBot.x) / (rightTop.y - leftBot.y);
    const adjustedOffset = d.vec2f(offset.x / canvasRatio, offset.y);
    return { pos: d.vec4f(lineVertices[currentVertex].add(adjustedOffset), 0, 1) };
  });

  const fragment = tgpu.fragmentFn({ out: d.vec4f })(() => {
    "use gpu";
    return renderLayout.$.color;
  });

  const renderBackgroundPipeline = root.createRenderPipeline({
    vertex: backgroundVertex,
    fragment: backgroundFragment,
    targets: { format },
    primitive: { topology: "triangle-strip" },
    multisample: { count: 4 },
  });
  const renderPipeline = root.createRenderPipeline({
    vertex,
    fragment,
    targets: { format },
    primitive: { topology: "triangle-strip" },
    multisample: { count: 4 },
  });

  const computeBindGroups = lineVerticesBuffers.map((buffer) =>
    root.createBindGroup(computeLayout, { lineVertices: buffer }),
  );
  const renderBindGroups = lineVerticesBuffers.map((buffer, index) =>
    root.createBindGroup(renderLayout, {
      lineVertices: buffer,
      color: drawColorBuffers[index]!.buffer,
    }),
  );

  let msaaSize = { width: 0, height: 0 };
  const createMsaa = (width: number, height: number) =>
    root
      .createTexture({ size: [width, height] as [number, number], format, sampleCount: 4 })
      .$usage("render");
  let msaa = createMsaa(1, 1);

  const ensureMsaa = (): void => {
    const width = Math.max(1, region.pixelWidth);
    const height = Math.max(1, region.pixelHeight);
    if (width === msaaSize.width && height === msaaSize.height) return;
    msaa.destroy();
    msaaSize = { width, height };
    msaa = createMsaa(width, height);
  };

  // Same correction the example runs every frame: scale X until the camera's
  // visible aspect matches the region, then store the inverse for the plot.
  const syncCamera = (): void => {
    const leftBot = properties.transformation.mul(d.vec4f(-1, -1, 0, 1));
    const rightTop = properties.transformation.mul(d.vec4f(1, 1, 0, 1));
    const currentCanvasRatio = (rightTop.x - leftBot.x) / (rightTop.y - leftBot.y);
    const desiredCanvasRatio = region.width / Math.max(1, region.height);
    const rescaleMatrix = mat4.scaling(
      [desiredCanvasRatio / currentCanvasRatio, 1, 1],
      d.mat4x4f(),
    );
    properties.transformation = std.mul(properties.transformation, rescaleMatrix);
    properties.inverseTransformation = mat4.inverse(properties.transformation, d.mat4x4f());
    propertiesUniform.write(properties);
  };

  let surfaceId = 0;
  let last: { x: number; y: number } | null = null;
  const stopWheel = onWheel(
    (_dx, dy) => {
      if (surfaceId === 0) return;
      const delta = Math.abs(dy) / 1000 + 1;
      const scale = dy > 0 ? delta : 1 / delta;
      mat4.scale(properties.transformation, [scale, scale, 1], properties.transformation);
      return true;
    },
    (hitId) => (surfaceId !== 0 && hitId === surfaceId ? 0 : null),
  );

  let disposed = false;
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
    kind: "fn-viz",
    bindSurface(id) {
      surfaceId = id;
    },
    tune(values) {
      properties.lineWidth = readNum(values, "lineWidth", LINE_WIDTH);
    },
    frame(seconds) {
      if (disposed) return;
      void seconds;
      const pointer = (
        globalThis as { __holtPointer?: { x: number; y: number; down: number; hit: number } }
      ).__holtPointer;
      if (pointer && pointer.hit === surfaceId && pointer.down) {
        if (last) {
          const dx = pointer.x - last.x;
          const dy = pointer.y - last.y;
          mat4.translate(
            properties.transformation,
            [(-dx / Math.max(1, region.width)) * 2, (dy / Math.max(1, region.height)) * 2, 0],
            properties.transformation,
          );
        }
        last = { x: pointer.x, y: pointer.y };
      } else {
        last = null;
      }
      ensureMsaa();
      syncCamera();
      void stopWheel;
      for (let index = 0; index < functions.length; index++) {
        computePipelines[index]!.with(computeBindGroups[index]!).dispatchThreads(
          INTERPOLATION_POINTS,
        );
      }
      renderBackgroundPipeline
        .withColorAttachment({
          view: msaa,
          resolveTarget: context,
          clearValue: [1, 1, 1, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .draw(4, 2);
      for (let index = 0; index < functions.length; index++) {
        renderPipeline
          .with(renderBindGroups[index]!)
          .withColorAttachment({
            view: msaa,
            resolveTarget: context,
            clearValue: [0.3, 0.3, 0.3, 1],
            loadOp: "load",
            storeOp: "store",
          })
          .draw(INTERPOLATION_POINTS * 2);
      }
    },
  };
}
