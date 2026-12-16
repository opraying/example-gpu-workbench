// Confetti, from the TypeGPU `simulation/confetti` example.
//
// Two hundred quads. A compute pass steps position and velocity in a storage
// buffer; the render pass draws that buffer as an instance step, with a
// triangle strip of four vertices per particle. Time is the guest clock in
// milliseconds, the same unit the original `requestAnimationFrame` stamp used.

import tgpu, { d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface ConfettiProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "confetti";
  dispose(): void;
}

const PARTICLE_AMOUNT = 200;
const COLOR_PALETTE = [
  [255, 190, 11],
  [251, 86, 7],
  [255, 0, 110],
  [131, 56, 236],
  [58, 134, 255],
].map(([r, g, b]) => d.vec4f(r! / 255, g! / 255, b! / 255, 1));

const ParticleGeometry = d.struct({
  color: d.vec4f,
  tilt: d.f32,
  angle: d.f32,
});

const ParticleData = d.struct({
  position: d.vec2f,
  velocity: d.vec2f,
  seed: d.f32,
});

export async function startConfetti(region: GpuRegion): Promise<ConfettiProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });

  const particleGeometryBuffer = root
    .createBuffer(
      d.arrayOf(ParticleGeometry, PARTICLE_AMOUNT),
      Array.from({ length: PARTICLE_AMOUNT }, () => ({
        color: COLOR_PALETTE[Math.floor(Math.random() * COLOR_PALETTE.length)]!,
        tilt: Math.floor(Math.random() * 10) - 10 - 10,
        angle: Math.floor(Math.random() * 50) - 10,
      })),
    )
    .$usage("vertex");

  const particleDataBuffer = root
    .createBuffer(d.arrayOf(ParticleData, PARTICLE_AMOUNT))
    .$usage("storage", "vertex");

  const aspectRatio = root.createUniform(d.f32, region.width / Math.max(1, region.height));
  const deltaTime = root.createUniform(d.f32, 0);
  const time = root.createUniform(d.f32, 0);
  const particleDataStorage = particleDataBuffer.as("mutable");

  const geometryLayout = tgpu.vertexLayout(d.arrayOf(ParticleGeometry), "instance");
  const dataLayout = tgpu.vertexLayout(d.arrayOf(ParticleData), "instance");

  const rotate = (v: d.v2f, angle: number) => {
    "use gpu";
    return d.vec2f(
      v.x * std.cos(angle) - v.y * std.sin(angle),
      v.x * std.sin(angle) + v.y * std.cos(angle),
    );
  };

  const renderPipeline = root
    .createRenderPipeline({
      attribs: {
        ...geometryLayout.attrib,
        center: dataLayout.attrib.position,
      },
      vertex: (input) => {
        "use gpu";
        const width = input.tilt / 350;
        const height = width / 2;
        const local = [
          d.vec2f(0, 0),
          d.vec2f(width, 0),
          d.vec2f(0, height),
          d.vec2f(width, height),
        ];
        const pos = rotate(local[input.$vertexIndex], input.angle) + input.center;
        if (aspectRatio.$ < 1) pos.x /= aspectRatio.$;
        else pos.y *= aspectRatio.$;
        return { $position: d.vec4f(pos, 0, 1), color: input.color };
      },
      fragment: (input) => {
        "use gpu";
        return input.color;
      },
      primitive: { topology: "triangle-strip" },
    })
    .with(geometryLayout, particleGeometryBuffer)
    .with(dataLayout, particleDataBuffer);

  const computePipeline = root.createGuardedComputePipeline((index) => {
    "use gpu";
    const phase = time.$ / 300 + particleDataStorage.$[index].seed;
    particleDataStorage.$[index].position +=
      (particleDataStorage.$[index].velocity * deltaTime.$) / 20 +
      d.vec2f(std.sin(phase) / 600, std.cos(phase) / 500);
  });

  particleDataBuffer.write(
    Array.from({ length: PARTICLE_AMOUNT }, () => ({
      position: d.vec2f(Math.random() * 2 - 1, Math.random() * 2 + 1),
      velocity: d.vec2f((Math.random() * 2 - 1) / 50, -(Math.random() / 25 + 0.01)),
      seed: Math.random(),
    })),
  );

  let previousMs = 0;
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
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "confetti",
    tune(values) {
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      const now = seconds * 1000 * speed;
      const dt = previousMs === 0 ? 16 : now - previousMs;
      previousMs = now;
      time.write(now);
      deltaTime.write(dt);
      aspectRatio.write(region.width / Math.max(1, region.height));
      computePipeline.dispatchThreads(PARTICLE_AMOUNT);
      renderPipeline
        .withColorAttachment({
          view: context,
          clearValue: [0.04, 0.05, 0.08, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .draw(4, PARTICLE_AMOUNT);
    },
  };
}
