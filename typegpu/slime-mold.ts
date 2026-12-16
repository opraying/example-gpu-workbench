// Slime mold, from `simulation/slime-mold`, without the control panel.
//
// Two hundred thousand agents stay in a storage buffer. Each frame blurs and
// evaporates the trail, then one compute dispatch senses, turns, and deposits.
// That is one step, the same as one animation frame in the docs — a large
// `seconds` delta is clamped, not replayed. Slider values are the docs defaults.
//
// The docs size the trail to the canvas. A full-window region is too many
// storage texels, so the long edge is capped at 512 and the fragment blits
// that texture onto the region. Vertex UV is 0 at the bottom; the sample flips
// V so texture row 0 stays at the top of the picture.

import { randf } from "@typegpu/noise";
import tgpu, { d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface SlimeMoldProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "slime";
  dispose(): void;
}

const NUM_AGENTS = 200_000;
/** Trail textures above this long edge are scaled down and blitted. */
const SIM_LONG_EDGE = 512;

const Agent = d.struct({
  position: d.vec2f,
  angle: d.f32,
});

const Params = d.struct({
  moveSpeed: d.f32,
  sensorAngle: d.f32,
  sensorDistance: d.f32,
  turnSpeed: d.f32,
  evaporationRate: d.f32,
});

const defaultParams = {
  moveSpeed: 50.0,
  sensorAngle: 0.5,
  sensorDistance: 15.0,
  turnSpeed: 2.0,
  evaporationRate: 0.05,
};

const computeLayout = tgpu.bindGroupLayout({
  oldState: { storageTexture: d.textureStorage2d("rgba8unorm", "read-only") },
  newState: { storageTexture: d.textureStorage2d("rgba8unorm", "write-only") },
});

const renderLayout = tgpu.bindGroupLayout({
  state: { texture: d.texture2d() },
});

/** UVs are 0 at the bottom of the region. The fragment flips V. */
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

export async function startSlimeMold(region: GpuRegion): Promise<SlimeMoldProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never, alphaMode: "premultiplied" });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const params = root.createUniform(Params, defaultParams);
  const deltaTime = root.createUniform(d.f32, 0);
  const simSize = root.createUniform(d.vec2f, d.vec2f(1, 1));
  const agentsData = root.createMutable(d.arrayOf(Agent, NUM_AGENTS));

  const filteringSampler = root.createSampler({
    magFilter: "linear",
    minFilter: "linear",
  });

  const initAgents = root.createGuardedComputePipeline((x) => {
    "use gpu";
    randf.seed(x / NUM_AGENTS + 0.1);
    const pos = randf.inUnitCircle() * (simSize.$.x / 2 - 10) + simSize.$ / 2;
    const angle = std.atan2(simSize.$.y / 2 - pos.y, simSize.$.x / 2 - pos.x);
    agentsData.$[x] = Agent({
      position: pos,
      angle,
    });
  });

  const sense = (pos: d.v2f, angle: number, sensorAngleOffset: number) => {
    "use gpu";
    const sensorAngle = angle + sensorAngleOffset;
    const sensorDir = d.vec2f(std.cos(sensorAngle), std.sin(sensorAngle));
    const sensorPos = pos + sensorDir * params.$.sensorDistance;
    const dims = std.textureDimensions(computeLayout.$.oldState);
    const dimsf = d.vec2f(dims);

    const sensorPosInt = d.vec2u(std.clamp(sensorPos, d.vec2f(0), dimsf - 1));
    const color = std.textureLoad(computeLayout.$.oldState, sensorPosInt).rgb;

    return color.x + color.y + color.z;
  };

  const updateAgents = tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [64],
  })((input) => {
    "use gpu";
    if (input.gid.x >= NUM_AGENTS) {
      return;
    }

    randf.seed(input.gid.x / NUM_AGENTS + 0.1);

    const dims = std.textureDimensions(computeLayout.$.oldState);

    const agent = agentsData.$[input.gid.x];
    const random = randf.sample();

    const weightForward = sense(agent.position, agent.angle, d.f32(0));
    const weightLeft = sense(agent.position, agent.angle, params.$.sensorAngle);
    const weightRight = sense(agent.position, agent.angle, -params.$.sensorAngle);

    // Const-only angle/pos updates — TGSL drops `let` reassignment stores.
    const pi = 3.141592653589793;
    const turnRandom = (random * 2 - 1) * params.$.turnSpeed * deltaTime.$;
    const turnRight = -params.$.turnSpeed * deltaTime.$;
    const turnLeft = params.$.turnSpeed * deltaTime.$;
    const goStraight = weightForward > weightLeft && weightForward > weightRight;
    const turnRand = weightForward < weightLeft && weightForward < weightRight;
    const turnR = weightRight > weightLeft;
    // Nested/call ternaries are invalid in TGSL — use std.select (f, t, cond).
    const turnPick = std.select(turnLeft, turnRight, turnR);
    const turnPick2 = std.select(turnPick, turnRandom, turnRand);
    const deltaAngle = std.select(turnPick2, d.f32(0), goStraight);
    const angle0 = agent.angle + deltaAngle;

    const dir = d.vec2f(std.cos(angle0), std.sin(angle0));
    const proposed = agent.position + dir * params.$.moveSpeed * deltaTime.$;
    const dimsf = d.vec2f(dims);
    const outOfBounds =
      proposed.x < 0 || proposed.x > dimsf.x || proposed.y < 0 || proposed.y > dimsf.y;
    const clamped = std.clamp(proposed, d.vec2f(0), dimsf - 1);
    const newPos = std.select(proposed, clamped, outOfBounds);
    const hitX = outOfBounds && (newPos.x <= 0 || newPos.x >= dimsf.x - 1);
    const hitY = outOfBounds && (newPos.y <= 0 || newPos.y >= dimsf.y - 1);
    const angle1 = std.select(angle0, pi - angle0, hitX);
    const angle2 = std.select(angle1, -angle1, hitY);
    const angle = std.select(angle2, angle2 + (random - 0.5) * 0.1, outOfBounds);

    agentsData.$[input.gid.x] = Agent({
      position: newPos,
      angle,
    });

    const oldState = std.textureLoad(computeLayout.$.oldState, d.vec2u(newPos)).rgb;
    const newState = oldState + 1;
    std.textureStore(computeLayout.$.newState, d.vec2u(newPos), d.vec4f(newState, 1));
  });

  const blur = tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [16, 16],
  })((input) => {
    "use gpu";
    const dims = std.textureDimensions(computeLayout.$.oldState);
    if (input.gid.x >= dims.x || input.gid.y >= dims.y) {
      return;
    }

    let sum = d.vec3f();
    let count = d.f32();

    // 3x3 blur kernel
    for (const offsetY of tgpu.unroll([-1, 0, 1])) {
      for (const offsetX of tgpu.unroll([-1, 0, 1])) {
        const samplePos = d.vec2i(input.gid.xy) + d.vec2i(offsetX, offsetY);
        const dimsi = d.vec2i(dims);

        if (
          samplePos.x >= 0 &&
          samplePos.x < dimsi.x &&
          samplePos.y >= 0 &&
          samplePos.y < dimsi.y
        ) {
          const color = std.textureLoad(computeLayout.$.oldState, d.vec2u(samplePos)).rgb;
          sum += color;
          count += 1;
        }
      }
    }

    const blurred = sum / count;
    const newColor = std.saturate(blurred - params.$.evaporationRate);
    std.textureStore(computeLayout.$.newState, input.gid.xy, d.vec4f(newColor, 1));
  });

  const fragmentShader = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    return std.textureSample(
      renderLayout.$.state,
      filteringSampler.$,
      d.vec2f(input.uv.x, 1 - input.uv.y),
    );
  });

  const computePipeline = root.createComputePipeline({ compute: updateAgents });
  const blurPipeline = root.createComputePipeline({ compute: blur });
  const renderPipeline = root.createRenderPipeline({
    vertex: blitVertex,
    fragment: fragmentShader,
    targets: { format },
  });

  const makeTexture = (width: number, height: number) =>
    root
      .createTexture({
        size: [width, height],
        format: "rgba8unorm",
        mipLevelCount: 1,
      })
      .$usage("sampled", "storage");

  let width = 0;
  let height = 0;
  let currentTexture = 0;
  let textures: ReturnType<typeof makeTexture>[] = [];
  let bindGroups: ReturnType<typeof root.createBindGroup>[] = [];
  let renderBindGroups: ReturnType<typeof root.createBindGroup>[] = [];

  const simResolution = () => {
    const pixelWidth = Math.max(1, region.pixelWidth);
    const pixelHeight = Math.max(1, region.pixelHeight);
    const scale = Math.min(1, SIM_LONG_EDGE / Math.max(pixelWidth, pixelHeight));
    return {
      width: Math.max(1, Math.round(pixelWidth * scale)),
      height: Math.max(1, Math.round(pixelHeight * scale)),
    };
  };

  const ensureSim = () => {
    const next = simResolution();
    if (next.width === width && next.height === height && textures.length === 2) return;
    width = next.width;
    height = next.height;
    simSize.write(d.vec2f(width, height));

    const previous = textures;
    textures = [0, 1].map(() => {
      const texture = makeTexture(width, height);
      texture.clear();
      return texture;
    });
    for (const texture of previous) texture.destroy();

    bindGroups = [0, 1].map((i) =>
      root.createBindGroup(computeLayout, {
        oldState: textures[i]!,
        newState: textures[1 - i]!,
      }),
    );
    renderBindGroups = [0, 1].map((i) =>
      root.createBindGroup(renderLayout, {
        state: textures[i]!,
      }),
    );
    currentTexture = 0;
    initAgents.dispatchThreads(NUM_AGENTS);
  };

  ensureSim();

  let lastTime: number | null = null;

  let disposed = false;
  const live = { ...defaultParams };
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
        for (const texture of textures ?? []) texture.destroy();
      } catch {
        /* already gone */
      }
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "slime",
    tune(values) {
      live.moveSpeed = readNum(values, "moveSpeed", defaultParams.moveSpeed);
      live.sensorAngle = readNum(values, "sensorAngle", defaultParams.sensorAngle);
      live.sensorDistance = readNum(values, "sensorDistance", defaultParams.sensorDistance);
      live.turnSpeed = readNum(values, "turnSpeed", defaultParams.turnSpeed);
      live.evaporationRate = readNum(values, "evaporationRate", defaultParams.evaporationRate);
    },
    frame(seconds) {
      if (disposed) return;
      ensureSim();
      params.write(live);
      const deltaTimeValue = Math.min(lastTime !== null ? Math.max(0, seconds - lastTime) : 0, 0.1);
      lastTime = seconds;
      deltaTime.write(deltaTimeValue);

      blurPipeline
        .with(bindGroups[currentTexture]!)
        .dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16));

      computePipeline
        .with(bindGroups[currentTexture]!)
        .dispatchWorkgroups(Math.ceil(NUM_AGENTS / 64));

      renderPipeline
        .withColorAttachment({
          view: context,
          clearValue: [0, 0, 0, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .with(renderBindGroups[1 - currentTexture]!)
        .draw(3);

      currentTexture = 1 - currentTexture;
    },
  };
}
