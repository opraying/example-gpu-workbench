// Boids, from the TypeGPU docs simulation example, without the DOM controls.
//
// One thousand triangles. A compute pass updates a storage buffer of position
// and velocity; a render pass draws that buffer as an instance step. The two
// buffers swap each frame. This is the instancing path and a mutable storage
// buffer in the same submission.

import tgpu, { d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface BoidsProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "boids";
  dispose(): void;
}

const triangleAmount = 1000;
const triangleSize = 0.03;

const presets = {
  separationDistance: 0.05,
  separationStrength: 0.001,
  alignmentDistance: 0.3,
  alignmentStrength: 0.01,
  cohesionDistance: 0.3,
  cohesionStrength: 0.001,
};

const rotate = (v: d.v2f, angle: number) => {
  "use gpu";
  const cos = std.cos(angle);
  const sin = std.sin(angle);
  return d.vec2f(v.x * cos - v.y * sin, v.x * sin + v.y * cos);
};

const getRotationFromVelocity = (velocity: d.v2f) => {
  "use gpu";
  return -std.atan2(velocity.x, velocity.y);
};

const Params = d.struct({
  separationDistance: d.f32,
  separationStrength: d.f32,
  alignmentDistance: d.f32,
  alignmentStrength: d.f32,
  cohesionDistance: d.f32,
  cohesionStrength: d.f32,
});

const TriangleData = d.struct({
  position: d.vec2f,
  velocity: d.vec2f,
});

export async function startBoids(region: GpuRegion): Promise<BoidsProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const colorPalette = root.createUniform(d.vec3f, d.vec3f(1, 2, 1));
  const VertexOutput = { position: d.builtin.position, color: d.vec4f };

  const mainVert = tgpu.vertexFn({
    in: { v: d.vec2f, center: d.vec2f, velocity: d.vec2f },
    out: VertexOutput,
  })((input) => {
    "use gpu";
    const angle = getRotationFromVelocity(input.velocity);
    const rotated = rotate(input.v, angle);
    const pos = d.vec4f(rotated + input.center, 0, 1);
    const color = d.vec4f(std.sin(colorPalette.$ + angle) * 0.45 + 0.45, 1);
    return { position: pos, color };
  });

  const mainFrag = tgpu.fragmentFn({
    in: VertexOutput,
    out: d.vec4f,
  })((input) => {
    "use gpu";
    return input.color;
  });

  const paramsBuffer = root.createBuffer(Params, presets).$usage("uniform");
  const params = paramsBuffer.as("uniform");

  const triangleVertexBuffer = root
    .createBuffer(d.arrayOf(d.vec2f, 3), [
      d.vec2f(0.0, triangleSize),
      d.vec2f(-triangleSize / 2, -triangleSize / 2),
      d.vec2f(triangleSize / 2, -triangleSize / 2),
    ])
    .$usage("vertex");

  const trianglePosBuffers = Array.from({ length: 2 }, () =>
    root.createBuffer(d.arrayOf(TriangleData, triangleAmount)).$usage("storage", "vertex"),
  );

  const positions = Array.from({ length: triangleAmount }, () => ({
    position: d.vec2f(Math.random() * 2 - 1, Math.random() * 2 - 1),
    velocity: d.vec2f(Math.random() * 0.1 - 0.05, Math.random() * 0.1 - 0.05),
  }));
  trianglePosBuffers[0]!.write(positions);
  trianglePosBuffers[1]!.write(positions);

  const TriangleDataArray = d.arrayOf(TriangleData);
  const vertexLayout = tgpu.vertexLayout(d.arrayOf(d.vec2f));
  const instanceLayout = tgpu.vertexLayout(TriangleDataArray, "instance");

  const renderPipeline = root
    .createRenderPipeline({
      attribs: {
        v: vertexLayout.attrib,
        center: instanceLayout.attrib.position,
        velocity: instanceLayout.attrib.velocity,
      },
      vertex: mainVert,
      fragment: mainFrag,
      targets: { format },
    })
    .with(vertexLayout, triangleVertexBuffer);

  const layout = tgpu.bindGroupLayout({
    currentTrianglePos: { storage: TriangleDataArray },
    nextTrianglePos: { storage: TriangleDataArray, access: "mutable" },
  });

  const simulate = (index: number) => {
    "use gpu";
    const self = TriangleData(layout.$.currentTrianglePos[index]);
    let separation = d.vec2f();
    let alignment = d.vec2f();
    let cohesion = d.vec2f();
    let alignmentCount = 0;
    let cohesionCount = 0;

    for (const other of layout.$.currentTrianglePos) {
      const dist = std.distance(self.position, other.position);
      if (dist < params.$.separationDistance) {
        separation += self.position - other.position;
      }
      if (dist < params.$.alignmentDistance) {
        alignment += other.velocity;
        alignmentCount++;
      }
      if (dist < params.$.cohesionDistance) {
        cohesion += other.position;
        cohesionCount++;
      }
    }
    if (alignmentCount > 0) alignment /= d.f32(alignmentCount);
    if (cohesionCount > 0) {
      cohesion /= d.f32(cohesionCount);
      cohesion -= self.position;
    }

    const velocity =
      params.$.separationStrength * separation +
      params.$.alignmentStrength * alignment +
      params.$.cohesionStrength * cohesion;

    self.velocity += velocity;
    // Local first: assigning clamp*normalize straight onto a struct field was
    // lowered as a discarded WGSL expression statement ("forbidden in WGSL").
    // Then wrap with d.vec2f(...): plain `self.velocity = limited` fails with
    // "references cannot be assigned" — TypeGPU wants an explicit value copy.
    const speed = std.clamp(std.length(self.velocity), 0, 0.01);
    const limited = speed * std.normalize(self.velocity);
    self.velocity = d.vec2f(limited);
    self.position += self.velocity;

    const domain = (1 + triangleSize) * 2;
    self.position = d.vec2f((std.fract(self.position / domain + 0.5) - 0.5) * domain);
    layout.$.nextTrianglePos[index] = TriangleData(self);
  };

  const simulatePipeline = root.createGuardedComputePipeline(simulate);
  const computeBindGroups = [0, 1].map((idx) =>
    root.createBindGroup(layout, {
      currentTrianglePos: trianglePosBuffers[idx],
      nextTrianglePos: trianglePosBuffers[1 - idx],
    }),
  );

  let even = false;
  let disposed = false;
  const live = { ...presets };
  const read = (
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
    kind: "boids",
    tune(values) {
      live.separationDistance = read(
        values,
        "flock.separationDistance",
        presets.separationDistance,
      );
      live.separationStrength = read(
        values,
        "flock.separationStrength",
        presets.separationStrength,
      );
      live.alignmentDistance = read(values, "flock.alignmentDistance", presets.alignmentDistance);
      live.alignmentStrength = read(values, "flock.alignmentStrength", presets.alignmentStrength);
      live.cohesionDistance = read(values, "flock.cohesionDistance", presets.cohesionDistance);
      live.cohesionStrength = read(values, "flock.cohesionStrength", presets.cohesionStrength);
    },
    frame(_seconds) {
      if (disposed) return;
      paramsBuffer.write(live);
      even = !even;
      simulatePipeline.with(computeBindGroups[even ? 0 : 1]!).dispatchThreads(triangleAmount);
      renderPipeline
        .withColorAttachment({
          view: context,
          clearValue: [0.04, 0.05, 0.08, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .with(instanceLayout, trianglePosBuffers[even ? 1 : 0]!)
        .draw(3, triangleAmount);
    },
  };
}
