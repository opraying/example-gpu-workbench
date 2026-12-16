// Two Boxes, from `rendering/two-boxes`.
//
// The official example is this scene: two cubes at x = -2 and x = 2, a plane
// under them, per-vertex colors, a perspective camera from `wgpu-matrix`,
// depth testing, and a 4× MSAA color target resolved into the canvas.
// The docs site rotates the camera and the cubes from the mouse. There is no
// pointer on this region, so the same orbit and the same cube yaw run from
// the frame clock. The meshes, the matrices, and the passes are the example's.

import tgpu, { d, std } from "@verx/typegpu";
import * as m from "wgpu-matrix";
import type { GpuRegion } from "@verx/webgpu";

export interface TwoBoxesProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "boxes";
  dispose(): void;
}

const Vertex = d.struct({
  position: d.vec4f,
  color: d.vec4f,
});

const Camera = d.struct({
  view: d.mat4x4f,
  projection: d.mat4x4f,
});

const Transform = d.struct({
  model: d.mat4x4f,
});

function createFace(vertices: number[][]) {
  return vertices.map((pos) => ({
    position: d.vec4f(...(pos as [number, number, number, number])),
    color: d.vec4f(Math.random(), Math.random(), Math.random(), 1),
  }));
}

function createCube() {
  const front = createFace([
    [-1, -1, 1, 1],
    [1, -1, 1, 1],
    [1, 1, 1, 1],
    [-1, -1, 1, 1],
    [1, 1, 1, 1],
    [-1, 1, 1, 1],
  ]);
  const back = createFace([
    [-1, -1, -1, 1],
    [-1, 1, -1, 1],
    [1, -1, -1, 1],
    [1, -1, -1, 1],
    [-1, 1, -1, 1],
    [1, 1, -1, 1],
  ]);
  const top = createFace([
    [-1, 1, -1, 1],
    [-1, 1, 1, 1],
    [1, 1, -1, 1],
    [1, 1, -1, 1],
    [-1, 1, 1, 1],
    [1, 1, 1, 1],
  ]);
  const bottom = createFace([
    [-1, -1, -1, 1],
    [1, -1, -1, 1],
    [-1, -1, 1, 1],
    [1, -1, -1, 1],
    [1, -1, 1, 1],
    [-1, -1, 1, 1],
  ]);
  const right = createFace([
    [1, -1, -1, 1],
    [1, 1, -1, 1],
    [1, -1, 1, 1],
    [1, -1, 1, 1],
    [1, 1, -1, 1],
    [1, 1, 1, 1],
  ]);
  const left = createFace([
    [-1, -1, -1, 1],
    [-1, -1, 1, 1],
    [-1, 1, -1, 1],
    [-1, -1, 1, 1],
    [-1, 1, 1, 1],
    [-1, 1, -1, 1],
  ]);
  return [...front, ...back, ...top, ...bottom, ...right, ...left];
}

function createPlane() {
  return createFace([
    [-1, 0, 1, 1],
    [1, 0, 1, 1],
    [1, 0, -1, 1],
    [-1, 0, 1, 1],
    [1, 0, -1, 1],
    [-1, 0, -1, 1],
  ]);
}

export async function startTwoBoxes(region: GpuRegion): Promise<TwoBoxesProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const presentationFormat = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const vertexLayout = tgpu.vertexLayout(d.arrayOf(Vertex));
  const aspect = region.width / Math.max(1, region.height);
  const target = d.vec3f(0, 0, 0);
  const cameraInitialPos = d.vec4f(12, 5, 12, 1);
  const cameraInitial = {
    view: m.mat4.lookAt(cameraInitialPos, target, d.vec3f(0, 1, 0), d.mat4x4f()),
    projection: m.mat4.perspective(Math.PI / 4, aspect, 0.1, 1000, d.mat4x4f()),
  };

  const cameraBuffer = root.createBuffer(Camera, cameraInitial).$usage("uniform");
  const [cubeBuffer, secondCubeBuffer] = [createCube(), createCube()].map((cube) =>
    root.createBuffer(vertexLayout.schemaForCount(36), cube).$usage("vertex"),
  );
  const cubeAt = (translation: d.v3f) =>
    root
      .createBuffer(Transform, {
        model: m.mat4.mul(
          m.mat4.translate(m.mat4.identity(d.mat4x4f()), translation, d.mat4x4f()),
          m.mat4.identity(d.mat4x4f()),
          d.mat4x4f(),
        ),
      })
      .$usage("uniform");
  const transformBuffer = cubeAt(d.vec3f(-2, 0, 0));
  const secondTransformBuffer = cubeAt(d.vec3f(2, 0, 0));
  const planeBuffer = root
    .createBuffer(vertexLayout.schemaForCount(6), createPlane())
    .$usage("vertex");
  const planeTransformBuffer = root
    .createBuffer(Transform, {
      model: m.mat4.scale(
        m.mat4.translate(m.mat4.identity(d.mat4x4f()), d.vec3f(0, -2, 0), d.mat4x4f()),
        d.vec3f(5, 1, 5),
        d.mat4x4f(),
      ),
    })
    .$usage("uniform");

  const layout = tgpu.bindGroupLayout({
    camera: { uniform: Camera },
    transform: { uniform: Transform },
  });
  const bindGroup = root.createBindGroup(layout, {
    camera: cameraBuffer,
    transform: transformBuffer,
  });
  const secondBindGroup = root.createBindGroup(layout, {
    camera: cameraBuffer,
    transform: secondTransformBuffer,
  });
  const planeBindGroup = root.createBindGroup(layout, {
    camera: cameraBuffer,
    transform: planeTransformBuffer,
  });

  const vertex = tgpu.vertexFn({
    in: { position: d.vec4f, color: d.vec4f },
    out: { pos: d.builtin.position, color: d.vec4f },
  })((input) => {
    "use gpu";
    const pos = std.mul(
      layout.$.camera.projection,
      std.mul(layout.$.camera.view, std.mul(layout.$.transform.model, input.position)),
    );
    return { pos, color: input.color };
  });
  const fragment = tgpu.fragmentFn({
    in: { color: d.vec4f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    return input.color;
  });

  const pipeline = root.createRenderPipeline({
    attribs: vertexLayout.attrib,
    vertex,
    fragment,
    targets: { format: presentationFormat },
    depthStencil: {
      format: "depth24plus",
      depthWriteEnabled: true,
      depthCompare: "less",
    },
    multisample: { count: 4 },
  });

  let size = { width: 0, height: 0 };
  const makeDepth = (width: number, height: number) =>
    root
      .createTexture({ size: [width, height], format: "depth24plus", sampleCount: 4 })
      .$usage("render");
  const makeMsaa = (width: number, height: number) =>
    root
      .createTexture({ size: [width, height], format: presentationFormat, sampleCount: 4 })
      .$usage("render");
  let depth = makeDepth(1, 1);
  let msaa = makeMsaa(1, 1);

  const fitTargets = (): void => {
    const width = Math.max(1, region.pixelWidth);
    const height = Math.max(1, region.pixelHeight);
    if (width === size.width && height === size.height) return;
    depth.destroy();
    msaa.destroy();
    size = { width, height };
    depth = makeDepth(width, height);
    msaa = makeMsaa(width, height);
    const nextAspect = region.width / Math.max(1, region.height);
    cameraInitial.projection = m.mat4.perspective(Math.PI / 4, nextAspect, 0.1, 1000, d.mat4x4f());
  };

  const orbitRadius = Math.hypot(cameraInitialPos.x, cameraInitialPos.y, cameraInitialPos.z);
  let cubeSpin = m.mat4.identity(d.mat4x4f());

  let disposed = false;

  let orbitSpeed = 0.35;
  let spinSpeed = 0.6;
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
        depth?.destroy?.();
      } catch {
        /* already gone */
      }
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
    kind: "boxes",
    tune(values) {
      orbitSpeed = readNum(values, "orbitSpeed", 0.35);
      spinSpeed = readNum(values, "spinSpeed", 0.6);
    },
    frame(seconds) {
      if (disposed) return;
      fitTargets();
      const yaw = seconds * orbitSpeed;
      const pitch = 0.4;
      const eye = d.vec4f(
        orbitRadius * Math.sin(yaw) * Math.cos(pitch),
        orbitRadius * Math.sin(pitch),
        orbitRadius * Math.cos(yaw) * Math.cos(pitch),
        1,
      );
      cameraBuffer.write({
        view: m.mat4.lookAt(eye, target, d.vec3f(0, 1, 0), d.mat4x4f()),
        projection: cameraInitial.projection,
      });
      cubeSpin = m.mat4.rotateY(m.mat4.identity(d.mat4x4f()), seconds * spinSpeed, d.mat4x4f());
      const place = (translation: d.v3f) =>
        m.mat4.mul(
          m.mat4.translate(m.mat4.identity(d.mat4x4f()), translation, d.mat4x4f()),
          cubeSpin,
          d.mat4x4f(),
        );
      transformBuffer.write({ model: place(d.vec3f(-2, 0, 0)) });
      secondTransformBuffer.write({ model: place(d.vec3f(2, 0, 0)) });

      const draw = (
        buffer: typeof cubeBuffer | typeof planeBuffer,
        group: typeof bindGroup,
        count: number,
        loadOp: "clear" | "load",
      ): void => {
        pipeline
          .withColorAttachment({
            view: msaa,
            resolveTarget: context,
            loadOp,
            storeOp: "store",
          })
          .withDepthStencilAttachment({
            view: depth,
            depthClearValue: 1,
            depthLoadOp: loadOp,
            depthStoreOp: "store",
          })
          .with(vertexLayout, buffer)
          .with(group)
          .draw(count);
      };
      draw(cubeBuffer, bindGroup, 36, "clear");
      draw(secondCubeBuffer, secondBindGroup, 36, "load");
      draw(planeBuffer, planeBindGroup, 6, "load");
    },
  };
}
