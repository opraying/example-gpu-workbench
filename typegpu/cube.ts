// A second, harder scene: indexed geometry, a depth buffer, back-face culling,
// and a matrix rewritten into a uniform every frame.
//
// It keeps the advanced half of the WebGPU surface exercised by a real
// application rather than only by unit tests: `setIndexBuffer` +
// `drawIndexed`, a `depthStencilAttachment` with `depthClearValue`, a pipeline
// `depthStencil` state with `cullMode`, and a `mat4x4f` uniform whose contents
// change per tick.
//
// The library is unmodified. Nothing here imports a Holt GPU API; the host
// reaches the region through `navigator.gpu` and `getContext("webgpu")`, the
// same as the flat scene.

import tgpu, { d } from "@verx/typegpu";
import { dot, max as gpuMax, mul } from "@verx/typegpu/std";
import type { GpuRegion } from "@verx/webgpu";

export interface CubeProgram {
  /** Record this tick's draw for `seconds` of elapsed time. */
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "cube";
  dispose(): void;
}

/** One cube vertex: a position and the face normal that shares it. */
const Vertex = d.struct({
  position: d.vec3f,
  normal: d.vec3f,
});

/** A unit cube as six faces of four vertices, plus its index list. */
function cubeGeometry(): { vertices: { position: d.v3f; normal: d.v3f }[]; indices: number[] } {
  const faces: readonly { normal: d.v3f; corners: readonly d.v3f[] }[] = [
    {
      normal: d.vec3f(1, 0, 0),
      corners: [d.vec3f(1, -1, 1), d.vec3f(1, -1, -1), d.vec3f(1, 1, -1), d.vec3f(1, 1, 1)],
    },
    {
      normal: d.vec3f(-1, 0, 0),
      corners: [d.vec3f(-1, -1, -1), d.vec3f(-1, -1, 1), d.vec3f(-1, 1, 1), d.vec3f(-1, 1, -1)],
    },
    {
      normal: d.vec3f(0, 1, 0),
      corners: [d.vec3f(-1, 1, 1), d.vec3f(1, 1, 1), d.vec3f(1, 1, -1), d.vec3f(-1, 1, -1)],
    },
    {
      normal: d.vec3f(0, -1, 0),
      corners: [d.vec3f(-1, -1, -1), d.vec3f(1, -1, -1), d.vec3f(1, -1, 1), d.vec3f(-1, -1, 1)],
    },
    {
      normal: d.vec3f(0, 0, 1),
      corners: [d.vec3f(-1, -1, 1), d.vec3f(1, -1, 1), d.vec3f(1, 1, 1), d.vec3f(-1, 1, 1)],
    },
    {
      normal: d.vec3f(0, 0, -1),
      corners: [d.vec3f(1, -1, -1), d.vec3f(-1, -1, -1), d.vec3f(-1, 1, -1), d.vec3f(1, 1, -1)],
    },
  ];
  const vertices: { position: d.v3f; normal: d.v3f }[] = [];
  const indices: number[] = [];
  for (const face of faces) {
    const base = vertices.length;
    for (const corner of face.corners) {
      vertices.push({ position: corner, normal: face.normal });
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return { vertices, indices };
}

/// A 4x4 matrix in column-major order, the layout WGSL and WebGPU share.
type Mat4 = number[];

/** `a * b`, so a chain composes right to left the way the math reads. */
function multiply(a: Mat4, b: Mat4): Mat4 {
  const out: Mat4 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let column = 0; column < 4; column++) {
    for (let row = 0; row < 4; row++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        sum += a[k * 4 + row]! * b[column * 4 + k]!;
      }
      out[column * 4 + row] = sum;
    }
  }
  return out;
}

/**
 * A perspective view-projection for a camera on +Z looking at the origin.
 *
 * The camera distance lives in the `w` row. Leaving it out is the mistake that
 * makes this silently draw nothing: every vertex ends up with `w <= 0`, the
 * divide puts it behind the eye, and the cube is clipped away without an error.
 */
function viewProjection(seconds: number): d.v4f[] {
  const spin = seconds * 0.9;
  const tilt = Math.sin(seconds * 0.45) * 0.6;
  const cy = Math.cos(spin);
  const sy = Math.sin(spin);
  const cx = Math.cos(tilt);
  const sx = Math.sin(tilt);
  // rotY(spin) * rotX(tilt), column-major.
  const rotY: Mat4 = [cy, 0, -sy, 0, 0, 1, 0, 0, sy, 0, cy, 0, 0, 0, 0, 1];
  const rotX: Mat4 = [1, 0, 0, 0, 0, cx, sx, 0, 0, -sx, cx, 0, 0, 0, 0, 1];
  const model = multiply(rotY, rotX);
  const distance = 3.4;
  const near = 0.1;
  const far = 100;
  // Right-handed, mapping z onto WebGPU's 0..1 clip range.
  const f = 1 / Math.tan(1.05 / 2);
  const proj: Mat4 = [
    f,
    0,
    0,
    0,
    0,
    f,
    0,
    0,
    0,
    0,
    far / (near - far),
    -1,
    0,
    0,
    (far * near) / (near - far),
    0,
  ];
  const view: Mat4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -distance, 1];
  const mvp = multiply(proj, multiply(view, model));
  const out: d.v4f[] = [];
  for (let column = 0; column < 4; column++) {
    out.push(
      d.vec4f(mvp[column * 4]!, mvp[column * 4 + 1]!, mvp[column * 4 + 2]!, mvp[column * 4 + 3]!),
    );
  }
  return out;
}

export async function startCube(region: GpuRegion): Promise<CubeProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const { vertices, indices } = cubeGeometry();
  // Vertex buffer, index buffer and transform are all built once; only the
  // matrix's contents change per frame.
  const vertexBuffer = root
    .createBuffer(d.arrayOf(Vertex, vertices.length), vertices)
    .$usage("vertex");
  const indexBuffer = root.createBuffer(d.arrayOf(d.u16, indices.length), indices).$usage("index");
  const vertexLayout = tgpu.vertexLayout(d.arrayOf(Vertex));
  const transform = root.createUniform(d.mat4x4f);

  // The depth buffer has to match the color attachment's texel size, and the
  // region is resized after layout settles, so it is created for the size that
  // is current and rebuilt whenever that changes.
  let depthSize = { width: region.pixelWidth, height: region.pixelHeight };
  let depth = root
    .createTexture({ size: [depthSize.width, depthSize.height], format: "depth24plus" })
    .$usage("render");

  const fitDepth = (): void => {
    const width = region.pixelWidth;
    const height = region.pixelHeight;
    if (width === depthSize.width && height === depthSize.height) return;
    depth.destroy();
    depthSize = { width, height };
    depth = root.createTexture({ size: [width, height], format: "depth24plus" }).$usage("render");
  };

  const vertex = tgpu.vertexFn({
    in: {
      // Names match `vertexLayout.attrib`'s keys, which is how TypeGPU assigns
      // vertex locations: the layout is keyed by the struct's field names.
      position: d.vec3f,
      normal: d.vec3f,
    },
    out: {
      position: d.builtin.position,
      normal: d.vec3f,
    },
  })((input) => {
    "use gpu";
    return {
      position: mul(transform.$, d.vec4f(input.position, 1)),
      normal: input.normal,
    };
  });

  const fragment = tgpu.fragmentFn({
    in: { normal: d.vec3f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    // A fixed key light, so the faces are distinguishable without any texture.
    const light = d.vec3f(0.4, 0.8, 0.45);
    const lit = gpuMax(0.15, dot(input.normal, light));
    return d.vec4f(0.25 + 0.75 * lit, 0.55 + 0.45 * lit, lit, 1);
  });

  const pipeline = root
    .createRenderPipeline({
      attribs: vertexLayout.attrib,
      vertex,
      fragment,
      targets: { format },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less",
      },
      // Back-face culling is what the index winding order is for: each face is
      // listed counter-clockwise seen from outside, so only the faces pointing
      // away are removed.
      primitive: { topology: "triangle-list", cullMode: "back" },
    })
    .withIndexBuffer(indexBuffer);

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
        depth?.destroy?.();
      } catch {
        /* already gone */
      }
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "cube",
    tune(values) {
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      fitDepth();
      const [c0, c1, c2, c3] = viewProjection(seconds * speed);
      transform.write(d.mat4x4f(c0!, c1!, c2!, c3!));
      pipeline
        .with(vertexLayout, vertexBuffer)
        .withDepthStencilAttachment({
          view: depth,
          depthClearValue: 1,
          depthLoadOp: "clear",
          depthStoreOp: "store",
        })
        .withColorAttachment({
          view: context,
          clearValue: [0.02, 0.03, 0.06, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .drawIndexed(indices.length);
    },
  };
}
