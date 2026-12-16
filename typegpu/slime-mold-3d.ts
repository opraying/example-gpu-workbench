// 3D slime mold, from `simulation/slime-mold-3d`, without the control panel.
//
// Eight hundred thousand agents stay in a storage buffer. Each frame blurs and
// evaporates a 256³ trail, then one compute dispatch senses, turns, and
// deposits. That is one step, the same as one animation frame in the docs — a
// large `seconds` delta is clamped, not replayed. Slider values are the docs
// defaults, and the camera stays at the docs' initial angle.
//
// The trail is a pair of r32float 3D textures. The ray march writes a color
// target whose long edge is at most 480, then a blit samples it. Vertex UV is
// 0 at the bottom; the sample flips V so texture row 0 stays at the top.

import { randf } from "@typegpu/noise";
import { fullScreenTriangle } from "@verx/typegpu/common";
import tgpu, { d, std } from "@verx/typegpu";
import * as m from "wgpu-matrix";
import type { GpuRegion } from "@verx/webgpu";

export interface SlimeMold3dProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "slime3d";
  dispose(): void;
}

const VOLUME_SIZE = 256;
const NUM_AGENTS = 800_000;
const AGENT_WORKGROUP_SIZE = 64;
const BLUR_WORKGROUP_SIZE = [4, 4, 4];

const CAMERA_FOV_DEGREES = 60;
const CAMERA_DISTANCE_MULTIPLIER = 1.5;
const CAMERA_INITIAL_ANGLE = Math.PI / 4;

const RAYMARCH_STEPS = 48;
const DENSITY_MULTIPLIER = 0.1;

const RANDOM_DIRECTION_WEIGHT = 0.3;
const CENTER_BIAS_WEIGHT = 0.7;

const DEFAULT_MOVE_SPEED = 30.0;
const DEFAULT_SENSOR_ANGLE = 0.5;
const DEFAULT_SENSOR_DISTANCE = 9.0;
const DEFAULT_TURN_SPEED = 10.0;
const DEFAULT_EVAPORATION_RATE = 0.05;

/** March targets above this long edge are scaled down and blitted. */
const MARCH_LONG_EDGE = 480;

const resolution = d.vec3f(VOLUME_SIZE);

const Camera = d.struct({
  viewProj: d.mat4x4f,
  invViewProj: d.mat4x4f,
  position: d.vec3f,
});

const Agent = d.struct({
  position: d.vec3f,
  direction: d.vec3f,
});

const Params = d.struct({
  deltaTime: d.f32,
  moveSpeed: d.f32,
  sensorAngle: d.f32,
  sensorDistance: d.f32,
  turnSpeed: d.f32,
  evaporationRate: d.f32,
});

const SenseResult = d.struct({
  weightedDir: d.vec3f,
  totalWeight: d.f32,
});

const RayBoxResult = d.struct({
  tNear: d.f32,
  tFar: d.f32,
  hit: d.bool,
});

const computeLayout = tgpu.bindGroupLayout({
  oldAgents: { storage: d.arrayOf(Agent), access: "readonly" },
  oldState: { storageTexture: d.textureStorage3d("r32float", "read-only") },
  newAgents: { storage: d.arrayOf(Agent), access: "mutable" },
  newState: { storageTexture: d.textureStorage3d("r32float", "write-only") },
});

// r32float is unfilterable unless float32-filterable is enabled. init() does
// not turn that feature on, so both samplers are nearest.
const blurLayout = tgpu.bindGroupLayout({
  oldState: { texture: d.texture3d(), sampleType: "unfilterable-float" },
  newState: { storageTexture: d.textureStorage3d("r32float", "write-only") },
  sampler: { sampler: "non-filtering" },
});

const renderLayout = tgpu.bindGroupLayout({
  state: { texture: d.texture3d(), sampleType: "unfilterable-float" },
});

/** UVs are 0 at the bottom of the region. The blit fragment flips V. */
const blitVertex = tgpu.vertexFn({
  in: { vertexIndex: d.builtin.vertexIndex },
  out: { pos: d.builtin.position, uv: d.vec2f },
})((input) => {
  "use gpu";
  const pos = [d.vec2f(-1, -1), d.vec2f(3, -1), d.vec2f(-1, 3)];
  const uv = [d.vec2f(0, 0), d.vec2f(2, 0), d.vec2f(0, 2)];

  return {
    pos: d.vec4f(pos[input.vertexIndex]!, 0, 1),
    uv: uv[input.vertexIndex]!,
  };
});

export async function startSlimeMold3d(region: GpuRegion): Promise<SlimeMold3dProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const cameraData = root.createUniform(Camera, {
    viewProj: d.mat4x4f.identity(),
    invViewProj: d.mat4x4f.identity(),
    position: d.vec3f(),
  });

  const fov = (CAMERA_FOV_DEGREES * Math.PI) / 180;
  const cameraDistance = VOLUME_SIZE * CAMERA_DISTANCE_MULTIPLIER;
  const cameraTheta = CAMERA_INITIAL_ANGLE;
  const cameraPhi = CAMERA_INITIAL_ANGLE;
  const cameraTarget = [VOLUME_SIZE / 2, VOLUME_SIZE / 2, VOLUME_SIZE / 2];

  const writeCamera = (aspect: number) => {
    const cameraPos = d.vec3f(
      cameraTarget[0]! + cameraDistance * Math.sin(cameraPhi) * Math.cos(cameraTheta),
      cameraTarget[1]! + cameraDistance * Math.cos(cameraPhi),
      cameraTarget[2]! + cameraDistance * Math.sin(cameraPhi) * Math.sin(cameraTheta),
    );
    const view = m.mat4.lookAt(cameraPos, cameraTarget, d.vec3f(0, 1, 0), d.mat4x4f());
    const proj = m.mat4.perspective(fov, aspect, 0.1, 1000, d.mat4x4f());
    const viewProj = m.mat4.mul(proj, view, d.mat4x4f());
    cameraData.write({
      viewProj,
      invViewProj: m.mat4.inverse(viewProj, d.mat4x4f()),
      position: cameraPos,
    });
  };

  const params = root.createUniform(Params, {
    deltaTime: 0,
    moveSpeed: DEFAULT_MOVE_SPEED,
    sensorAngle: DEFAULT_SENSOR_ANGLE,
    sensorDistance: DEFAULT_SENSOR_DISTANCE,
    turnSpeed: DEFAULT_TURN_SPEED,
    evaporationRate: DEFAULT_EVAPORATION_RATE,
  });

  const agentsDataBuffers = [0, 1].map(() =>
    root.createBuffer(d.arrayOf(Agent, NUM_AGENTS)).$usage("storage"),
  );
  const agents0 = agentsDataBuffers[0]!.as("mutable");
  const agents1 = agentsDataBuffers[1]!.as("mutable");

  // Third component is GPUExtent3D depthOrArrayLayers. The volume stays 3D.
  const textures = [0, 1].map(() =>
    root
      .createTexture({
        size: [VOLUME_SIZE, VOLUME_SIZE, VOLUME_SIZE],
        format: "r32float",
        dimension: "3d",
      })
      .$usage("sampled", "storage"),
  );
  for (const texture of textures) texture.clear();

  root
    .createGuardedComputePipeline((x) => {
      "use gpu";
      randf.seed(x / NUM_AGENTS);
      const pos = randf.inUnitSphere() * (resolution.x / 4) + resolution / 2;
      const center = resolution / 2;
      const dir = std.normalize(center - pos);
      agents0.$[x] = Agent({ position: pos, direction: dir });
      agents1.$[x] = Agent({ position: pos, direction: dir });
    })
    .dispatchThreads(NUM_AGENTS);

  const volumeSampler = root.createSampler({
    magFilter: "nearest",
    minFilter: "nearest",
    mipmapFilter: "nearest",
  });

  const getPerpendicular = (dir: d.v3f) => {
    "use gpu";
    let axis = d.vec3f(1, 0, 0);

    const absX = std.abs(dir.x);
    const absY = std.abs(dir.y);
    const absZ = std.abs(dir.z);

    if (absY <= absX && absY <= absZ) {
      axis = d.vec3f(0, 1, 0);
    } else if (absZ <= absX && absZ <= absY) {
      axis = d.vec3f(0, 0, 1);
    }

    return std.normalize(std.cross(dir, axis));
  };

  const numSamples = 8;
  const sense3D = (pos: d.v3f, direction: d.v3f) => {
    "use gpu";
    const dims = std.textureDimensions(computeLayout.$.oldState);
    const dimsf = d.vec3f(dims);

    let weightedDir = d.vec3f();
    let totalWeight = d.f32();

    const perp1 = getPerpendicular(direction);
    const perp2 = std.cross(direction, perp1);

    for (const i of tgpu.unroll(std.range(numSamples))) {
      const pi = 3.141592653589793;
      const theta = (i / numSamples) * 2 * pi;

      const coneOffset = perp1 * std.cos(theta) + perp2 * std.sin(theta);
      const sensorDir = std.normalize(direction + coneOffset * std.sin(params.$.sensorAngle));

      const sensorPos = pos + sensorDir * params.$.sensorDistance;
      const sensorPosInt = d.vec3u(std.clamp(sensorPos, d.vec3f(), dimsf - 1));

      const weight = std.textureLoad(computeLayout.$.oldState, sensorPosInt).x;

      weightedDir = weightedDir + sensorDir * weight;
      totalWeight = totalWeight + weight;
    }

    return SenseResult({ weightedDir, totalWeight });
  };

  const updateAgents = tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [AGENT_WORKGROUP_SIZE],
  })((input) => {
    "use gpu";
    if (input.gid.x < NUM_AGENTS) {
      randf.seed(input.gid.x / NUM_AGENTS + 0.1);

      const dims = std.textureDimensions(computeLayout.$.oldState);
      const dimsf = d.vec3f(dims);

      const agent = computeLayout.$.oldAgents[input.gid.x];

      let direction = std.normalize(agent.direction);
      const senseResult = sense3D(agent.position, direction);
      const targetDirection = std.select(
        randf.onHemisphere(direction),
        std.normalize(senseResult.weightedDir),
        senseResult.totalWeight > 0.01,
      );
      direction = std.normalize(
        direction + targetDirection * params.$.turnSpeed * params.$.deltaTime,
      );

      let newPos = agent.position + direction * params.$.moveSpeed * params.$.deltaTime;

      const center = dimsf / 2;

      if (newPos.x < 0 || newPos.x >= dimsf.x) {
        newPos.x = std.clamp(newPos.x, 0, dimsf.x - 1);
        let normal = d.vec3f(1, 0, 0);
        if (newPos.x > 1) {
          normal = d.vec3f(-1, 0, 0);
        }
        const randomDir = randf.inHemisphere(normal);
        const toCenter = std.normalize(center - newPos);

        direction = std.normalize(
          randomDir * RANDOM_DIRECTION_WEIGHT + toCenter * CENTER_BIAS_WEIGHT,
        );
      }
      if (newPos.y < 0 || newPos.y >= dimsf.y) {
        newPos.y = std.clamp(newPos.y, 0, dimsf.y - 1);
        let normal = d.vec3f(0, 1, 0);
        if (newPos.y > 1) {
          normal = d.vec3f(0, -1, 0);
        }
        const randomDir = randf.inHemisphere(normal);
        const toCenter = std.normalize(center - newPos);
        direction = std.normalize(
          randomDir * RANDOM_DIRECTION_WEIGHT + toCenter * CENTER_BIAS_WEIGHT,
        );
      }
      if (newPos.z < 0 || newPos.z >= dimsf.z) {
        newPos.z = std.clamp(newPos.z, 0, dimsf.z - 1);
        let normal = d.vec3f(0, 0, 1);
        if (newPos.z > 1) {
          normal = d.vec3f(0, 0, -1);
        }
        const randomDir = randf.inHemisphere(normal);
        const toCenter = std.normalize(center - newPos);
        direction = std.normalize(
          randomDir * RANDOM_DIRECTION_WEIGHT + toCenter * CENTER_BIAS_WEIGHT,
        );
      }

      computeLayout.$.newAgents[input.gid.x] = Agent({
        position: newPos,
        direction,
      });

      const oldState = std.textureLoad(computeLayout.$.oldState, d.vec3u(newPos)).x;
      const newState = oldState + 1;
      std.textureStore(computeLayout.$.newState, d.vec3u(newPos), d.vec4f(newState, 0, 0, 1));
    }
  });

  const getSummand = (uv: d.v3f, offset: d.v3f) => {
    "use gpu";
    return std.textureSampleLevel(
      blurLayout.$.oldState,
      blurLayout.$.sampler,
      uv.add(offset),
      d.f32(0),
    ).x;
  };

  const blur = tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: BLUR_WORKGROUP_SIZE,
  })((input) => {
    "use gpu";
    const dims = d.vec3u(std.textureDimensions(blurLayout.$.oldState));
    if (input.gid.x < dims.x && input.gid.y < dims.y && input.gid.z < dims.z) {
      const uv = (d.vec3f(input.gid) + 0.5) / d.vec3f(dims);

      let sum = d.f32();

      sum += getSummand(uv, d.vec3f(-1, 0, 0) / d.vec3f(dims));
      sum += getSummand(uv, d.vec3f(1, 0, 0) / d.vec3f(dims));
      sum += getSummand(uv, d.vec3f(0, -1, 0) / d.vec3f(dims));
      sum += getSummand(uv, d.vec3f(0, 1, 0) / d.vec3f(dims));
      sum += getSummand(uv, d.vec3f(0, 0, -1) / d.vec3f(dims));
      sum += getSummand(uv, d.vec3f(0, 0, 1) / d.vec3f(dims));

      const blurred = sum / 6;
      const newValue = std.saturate(blurred - params.$.evaporationRate);
      std.textureStore(blurLayout.$.newState, input.gid.xyz, d.vec4f(newValue, 0, 0, 1));
    }
  });

  const rayBoxIntersection = (rayOrigin: d.v3f, rayDir: d.v3f, boxMin: d.v3f, boxMax: d.v3f) => {
    "use gpu";
    const invDir = 1 / rayDir;
    const t0 = (boxMin - rayOrigin) * invDir;
    const t1 = (boxMax - rayOrigin) * invDir;
    const tmin = std.min(t0, t1);
    const tmax = std.max(t0, t1);
    const tNear = std.max(tmin.x, tmin.y, tmin.z);
    const tFar = std.min(tmax.x, tmax.y, tmax.z);
    return RayBoxResult({ tNear, tFar, hit: tFar >= tNear && tFar >= 0 });
  };

  // fullScreenTriangle's uv.y is 0 at the top, matching the docs' NDC rebuild.
  const fragmentShader = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })((input) => {
    "use gpu";
    randf.seed2(input.uv);
    const ndc = d.vec2f(input.uv.x * 2 - 1, 1 - input.uv.y * 2);
    const ndcNear = d.vec4f(ndc, -1, 1);
    const ndcFar = d.vec4f(ndc, 1, 1);

    const worldNear = cameraData.$.invViewProj * ndcNear;
    const worldFar = cameraData.$.invViewProj * ndcFar;

    const rayOrigin = worldNear.xyz / worldNear.w;
    const rayEnd = worldFar.xyz / worldFar.w;
    const rayDir = std.normalize(rayEnd - rayOrigin);

    const isect = rayBoxIntersection(rayOrigin, rayDir, d.vec3f(), resolution);
    let color = d.vec4f();

    if (isect.hit) {
      const jitter = randf.sample() * 20;
      const tStart = std.max(isect.tNear + jitter, jitter);
      const tEnd = isect.tFar;

      const intersectionLength = tEnd - tStart;
      const baseStepsPerUnit = d.f32(0.3);
      const minSteps = d.i32(8);
      const maxSteps = d.i32(RAYMARCH_STEPS);

      const adaptiveSteps = std.clamp(
        d.i32(intersectionLength * baseStepsPerUnit),
        minSteps,
        maxSteps,
      );

      const numSteps = adaptiveSteps;
      const stepSize = intersectionLength / d.f32(numSteps);

      const thresholdLo = d.f32(0.06);
      const thresholdHi = d.f32(0.25);
      const gamma = d.f32(1.4);
      const sigmaT = d.f32(DENSITY_MULTIPLIER);

      const albedo = d.vec3f(0.57, 0.44, 0.96);

      let transmittance = d.f32(1);
      let accum = d.vec3f();

      const tMin = d.f32(1e-3);

      let i = d.i32(0);
      while (i < numSteps && transmittance > tMin) {
        const t = tStart + (d.f32(i) + 0.5) * stepSize;
        const pos = rayOrigin + rayDir * t;
        const texCoord = pos / resolution;

        const sampleValue = std.textureSampleLevel(
          renderLayout.$.state,
          volumeSampler.$,
          texCoord,
          d.f32(0),
        ).x;

        const d0 = std.smoothstep(thresholdLo, thresholdHi, sampleValue);
        const density = d0 ** gamma;

        const alphaSrc = 1 - std.exp(-sigmaT * density * stepSize);
        const contrib = albedo * alphaSrc;

        accum += contrib * transmittance;
        transmittance = transmittance * (1 - alphaSrc);

        i += 1;
      }

      color = d.vec4f(accum, 1 - transmittance);
    }

    return color;
  });

  const renderPipeline = root.createRenderPipeline({
    vertex: fullScreenTriangle,
    fragment: fragmentShader,
    targets: { format },
  });

  const computePipeline = root.createComputePipeline({ compute: updateAgents });
  const blurPipeline = root.createComputePipeline({ compute: blur });

  const computeBindGroups = [0, 1].map((i) =>
    root.createBindGroup(computeLayout, {
      oldAgents: agentsDataBuffers[i]!,
      oldState: textures[i]!,
      newAgents: agentsDataBuffers[1 - i]!,
      newState: textures[1 - i]!,
    }),
  );

  const blurBindGroups = [0, 1].map((i) =>
    root.createBindGroup(blurLayout, {
      oldState: textures[i]!,
      newState: textures[1 - i]!,
      sampler: volumeSampler,
    }),
  );

  const renderBindGroups = [0, 1].map((i) =>
    root.createBindGroup(renderLayout, {
      state: textures[i]!,
    }),
  );

  const marchSize = () => {
    const width = Math.max(1, region.width);
    const height = Math.max(1, region.height);
    const scale = Math.min(1, MARCH_LONG_EDGE / Math.max(width, height));
    return {
      width: Math.max(1, Math.round(width * scale)),
      height: Math.max(1, Math.round(height * scale)),
    };
  };

  let marchExtent = { width: 0, height: 0 };
  const makeMarch = (width: number, height: number) =>
    root.createTexture({ size: [width, height], format }).$usage("render", "sampled");
  let march = makeMarch(1, 1);
  let marchView = march.createView("render");
  let sampleView = march.createView();
  const blitSampler = root.createSampler({ magFilter: "linear", minFilter: "linear" });
  const makeBlit = (sample: typeof sampleView) =>
    root.createRenderPipeline({
      vertex: blitVertex,
      fragment: (input) => {
        "use gpu";
        return std.textureSample(sample.$, blitSampler.$, d.vec2f(input.uv.x, 1 - input.uv.y));
      },
      targets: { format },
    });
  let blit = makeBlit(sampleView);

  let lastTime: number | null = null;
  let currentTexture = 0;

  let disposed = false;
  const live3d = {
    moveSpeed: DEFAULT_MOVE_SPEED,
    sensorAngle: DEFAULT_SENSOR_ANGLE,
    sensorDistance: DEFAULT_SENSOR_DISTANCE,
    turnSpeed: DEFAULT_TURN_SPEED,
    evaporationRate: DEFAULT_EVAPORATION_RATE,
  };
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
    kind: "slime3d",
    tune(values) {
      live3d.moveSpeed = readNum(values, "moveSpeed", DEFAULT_MOVE_SPEED);
      live3d.sensorAngle = readNum(values, "sensorAngle", DEFAULT_SENSOR_ANGLE);
      live3d.sensorDistance = readNum(values, "sensorDistance", DEFAULT_SENSOR_DISTANCE);
      live3d.turnSpeed = readNum(values, "turnSpeed", DEFAULT_TURN_SPEED);
      live3d.evaporationRate = readNum(values, "evaporationRate", DEFAULT_EVAPORATION_RATE);
    },
    frame(seconds) {
      if (disposed) return;
      const next = marchSize();
      if (next.width !== marchExtent.width || next.height !== marchExtent.height) {
        marchExtent = next;
        march = makeMarch(marchExtent.width, marchExtent.height);
        marchView = march.createView("render");
        sampleView = march.createView();
        blit = makeBlit(sampleView);
        writeCamera(marchExtent.width / marchExtent.height);
      }

      const deltaTime = Math.min(lastTime !== null ? Math.max(0, seconds - lastTime) : 0, 0.1);
      lastTime = seconds;
      params.patch({ deltaTime, ...live3d });

      blurPipeline
        .with(blurBindGroups[currentTexture]!)
        .dispatchWorkgroups(
          Math.ceil(VOLUME_SIZE / BLUR_WORKGROUP_SIZE[0]!),
          Math.ceil(VOLUME_SIZE / BLUR_WORKGROUP_SIZE[1]!),
          Math.ceil(VOLUME_SIZE / BLUR_WORKGROUP_SIZE[2]!),
        );

      computePipeline
        .with(computeBindGroups[currentTexture]!)
        .dispatchWorkgroups(Math.ceil(NUM_AGENTS / AGENT_WORKGROUP_SIZE));

      renderPipeline
        .withColorAttachment({
          view: marchView,
          clearValue: [0, 0, 0, 0],
          loadOp: "clear",
          storeOp: "store",
        })
        .with(renderBindGroups[1 - currentTexture]!)
        .draw(3);

      blit
        .withColorAttachment({
          view: context,
          clearValue: [0, 0, 0, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .draw(3);

      currentTexture = 1 - currentTexture;
    },
  };
}
