// Wind map, from `simulation/wind-map`.
//
// One thousand particles advect through a circular field, `normalize(-y, x)`,
// with a short RK2 step. Each particle keeps a 20-point trail and is drawn as
// a variable-width polyline: arrow at the head, butt at the tail, round joins.
// Color runs from purple `(0.77, 0.39, 1)` to blue `(0.11, 0.44, 0.94)` by x,
// and the tail fades. The background is white.
//
// The docs example imports this polyline from `@typegpu/geometry`, which is
// not installed here. The helpers it actually calls are inlined below. The
// docs loop is `requestAnimationFrame`, one step of size `0.008` per paint.
// Holt calls `frame(seconds)`; an accumulator turns that clock into the same
// 60 steps per second.

import tgpu from "@verx/typegpu";
import type { Infer, v2f } from "@verx/typegpu/data";
import {
  arrayOf,
  builtin,
  bool,
  f32,
  i32,
  struct,
  u16,
  u32,
  vec2f,
  vec4f,
} from "@verx/typegpu/data";
import { clamp, dot, max, mix, neg, normalize, select, sqrt } from "@verx/typegpu/std";
import type { GpuRegion } from "@verx/webgpu";

export interface WindProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "wind";
  dispose(): void;
}

/** Miter limit from `@typegpu/geometry`. Almost-straight joins skip the fan. */
const MITER_DOT_PRODUCT_LIMIT = 0.99;

const rot90ccw = tgpu.fn(
  [vec2f],
  vec2f,
)((v) => {
  "use gpu";
  return vec2f(-v.y, v.x);
});

const rot90cw = tgpu.fn(
  [vec2f],
  vec2f,
)((v) => {
  "use gpu";
  return vec2f(v.y, -v.x);
});

const cross2d = tgpu.fn(
  [vec2f, vec2f],
  f32,
)((a, b) => {
  "use gpu";
  return a.x * b.y - a.y * b.x;
});

const bisectCcw = tgpu.fn(
  [vec2f, vec2f],
  vec2f,
)((a, b) => {
  "use gpu";
  const sin = cross2d(a, b);
  const sinSign = select(f32(-1), f32(1), sin >= 0);
  const orthoA = rot90ccw(a);
  const orthoB = rot90cw(b);
  const dir = select((a + b) * sinSign, orthoA + orthoB, dot(a, b) < 0);
  return normalize(dir);
});

const miterPointNoCheck = tgpu.fn(
  [vec2f, vec2f],
  vec2f,
)((a, b) => {
  "use gpu";
  const ab = a + b;
  return ab * (2 / dot(ab, ab));
});

const bisectNoCheck = tgpu.fn(
  [vec2f, vec2f],
  vec2f,
)((a, b) => {
  "use gpu";
  return normalize(a + b);
});

const slerpApprox = tgpu.fn(
  [vec2f, vec2f, f32],
  vec2f,
)((a, b, t) => {
  "use gpu";
  const mid = bisectNoCheck(a, b);
  let a_ = vec2f(a);
  let b_ = vec2f(mid);
  let t_ = 2 * t;
  if (t > 0.5) {
    a_ = vec2f(mid);
    b_ = vec2f(b);
    t_ -= 1;
  }
  return normalize(mix(a_, b_, t_));
});

const Intersection = struct({
  valid: bool,
  t: f32,
  point: vec2f,
});

const intersectLines = tgpu.fn(
  [vec2f, vec2f, vec2f, vec2f],
  Intersection,
)((A1, A2, B1, B2) => {
  "use gpu";
  const a = A2 - A1;
  const b = B2 - B1;
  const axb = cross2d(a, b);
  const AB = B1 - A1;
  const t = cross2d(AB, b) / axb;
  return {
    valid: axb !== 0 && t >= 0 && t <= 1,
    t,
    point: A1 + a * t,
  };
});

const LineControlPoint = struct({
  position: vec2f,
  radius: f32,
});

const LineSegmentOutput = struct({
  vertexPosition: vec2f,
  w: f32,
});

type JoinInput = Infer<typeof JoinInput>;
const JoinInput = struct({
  C: LineControlPoint,
  v: vec2f,
  d: vec2f,
  fw: vec2f,
  cross: vec2f,
  start: vec2f,
  end: vec2f,
});

type ExternalNormals = Infer<typeof ExternalNormals>;
const ExternalNormals = struct({
  nL: vec2f,
  nR: vec2f,
});

const externalNormals = tgpu.fn(
  [vec2f, f32, f32],
  ExternalNormals,
)((distance, r1, r2) => {
  "use gpu";
  const dist2Inv = 1 / dot(distance, distance);
  const cosMulLen = r1 - r2;
  const cosDivLen = cosMulLen * dist2Inv;
  const sinDivLen = sqrt(max(0, 1 - cosMulLen * cosDivLen) * dist2Inv);
  const a = distance.x * cosDivLen;
  const b = distance.y * sinDivLen;
  const c = distance.x * sinDivLen;
  const d = distance.y * cosDivLen;
  return ExternalNormals({ nL: vec2f(a - b, c + d), nR: vec2f(a + b, -c + d) });
});

const JoinResult = struct({
  dL: vec2f,
  dR: vec2f,
  shouldJoinL: bool,
  shouldJoinR: bool,
  isHairpin: bool,
});

function solveJoin(
  AB: v2f,
  BC: v2f,
  eAB: ExternalNormals,
  eBC: ExternalNormals,
  joinLimit: number,
  isCap: boolean,
) {
  "use gpu";
  const underLimitL = dot(eAB.nL, BC) < joinLimit;
  const underLimitR = dot(eAB.nR, BC) < joinLimit;
  const isHairpin =
    (dot(AB, BC) < 0 && underLimitL === underLimitR) ||
    dot(normalize(AB), normalize(BC)) < -MITER_DOT_PRODUCT_LIMIT;
  const tooCloseToJoinL = dot(eAB.nL, eBC.nL) > MITER_DOT_PRODUCT_LIMIT;
  const tooCloseToJoinR = dot(eAB.nR, eBC.nR) > MITER_DOT_PRODUCT_LIMIT;
  const shouldJoinL = isHairpin || (underLimitL && !tooCloseToJoinL);
  const shouldJoinR = isHairpin || (underLimitR && !tooCloseToJoinR);
  const dLMiter = miterPointNoCheck(eAB.nL, eBC.nL);
  const dRMiter = miterPointNoCheck(eBC.nR, eAB.nR);
  const dL = select(eBC.nL, dLMiter, !isCap && !shouldJoinL);
  const dR = select(eBC.nR, dRMiter, !isCap && !shouldJoinR);
  return JoinResult({ dL, dR, shouldJoinL, shouldJoinR, isHairpin });
}

function roundJoin(join: JoinInput, joinVertexIndex: number, maxJoinCount: number) {
  "use gpu";
  if (joinVertexIndex === 0) {
    return vec2f(join.v);
  }
  const dir = slerpApprox(join.d, bisectCcw(join.start, join.end), joinVertexIndex / maxJoinCount);
  return join.C.position + dir * join.C.radius;
}

const arrowCapParamsSlot = tgpu.slot({
  length: 7.5,
  width: 1.5,
  slant: 0.8,
});

function arrowCap(join: JoinInput, joinVertexIndex: number, _maxJoinCount: number) {
  "use gpu";
  const v0 = join.cross - join.fw * arrowCapParamsSlot.$.length;
  const v1 = v0 + (join.cross - join.fw * arrowCapParamsSlot.$.slant) * arrowCapParamsSlot.$.width;
  if (joinVertexIndex === 0) {
    return join.C.position + v0 * join.C.radius;
  }
  if (joinVertexIndex === 1) {
    return join.C.position + v1 * join.C.radius;
  }
  return vec2f(join.C.position);
}

function buttCap(join: JoinInput, _joinVertexIndex: number, _maxJoinCount: number) {
  "use gpu";
  return join.C.position + join.cross * join.C.radius;
}

const joinSlot = tgpu.slot(roundJoin);
const startCapSlot = tgpu.slot(roundJoin);
const endCapSlot = tgpu.slot(roundJoin);

const polylineVariableWidth = tgpu.fn(
  [LineControlPoint, LineControlPoint, LineControlPoint, LineControlPoint, u32, u32],
  LineSegmentOutput,
)((A, B, C, D, vertexIndex, maxJoinCount) => {
  "use gpu";
  const AB = B.position - A.position;
  const BC = C.position - B.position;
  const DC = C.position - D.position;
  const CB = neg(BC);

  const radiusABDelta = A.radius - B.radius;
  const radiusBCDelta = B.radius - C.radius;
  const radiusCDDelta = C.radius - D.radius;

  if (dot(BC, BC) <= radiusBCDelta * radiusBCDelta) {
    return { vertexPosition: vec2f(0, 0), w: 1 };
  }

  const isCapB = dot(AB, AB) <= radiusABDelta * radiusABDelta;
  const isCapC = dot(DC, DC) <= radiusCDDelta * radiusCDDelta;

  const eAB = externalNormals(AB, A.radius, B.radius);
  const eBC = externalNormals(BC, B.radius, C.radius);
  const eCB = ExternalNormals({ nL: eBC.nR, nR: eBC.nL });
  const eDC = externalNormals(DC, D.radius, C.radius);

  const joinLimit = dot(eBC.nL, BC);
  const joinB = solveJoin(AB, BC, eAB, eBC, joinLimit, isCapB);
  const joinC = solveJoin(DC, CB, eDC, eCB, -joinLimit, isCapC);
  const d2 = joinB.dL;
  const d3 = joinB.dR;
  const d4 = joinC.dL;
  const d5 = joinC.dR;

  const v2orig = B.position + d2 * B.radius;
  const v3orig = B.position + d3 * B.radius;
  const v4orig = C.position + d4 * C.radius;
  const v5orig = C.position + d5 * C.radius;

  const limL = intersectLines(B.position, v2orig, C.position, v5orig);
  const limR = intersectLines(B.position, v3orig, C.position, v4orig);

  const v2 = select(v2orig, limL.point, limL.valid);
  const v5 = select(v5orig, limL.point, limL.valid);
  const v3 = select(v3orig, limR.point, limR.valid);
  const v4 = select(v4orig, limR.point, limR.valid);

  if (vertexIndex === 0) {
    return { vertexPosition: B.position, w: 1 / B.radius };
  }
  if (vertexIndex === 1) {
    return { vertexPosition: C.position, w: 1 / C.radius };
  }

  const coreVertexIndex = (vertexIndex - 2) & 0b11;
  const joinVertexIndex = (vertexIndex - 2) >>> 2;
  let join = JoinInput();
  let isCap = false;
  let shouldJoin = false;

  const normBC = normalize(BC);
  const normCB = neg(normBC);
  const crossL = rot90ccw(normBC);
  const crossR = rot90cw(normBC);

  if (coreVertexIndex === 0) {
    isCap = isCapB;
    shouldJoin = joinB.shouldJoinL;
    join = JoinInput({
      C: B,
      v: v2,
      d: d2,
      fw: normCB,
      cross: crossL,
      start: d2,
      end: select(eAB.nL, d3, joinB.isHairpin || isCapB),
    });
  } else if (coreVertexIndex === 1) {
    isCap = isCapB;
    shouldJoin = joinB.shouldJoinR;
    join = JoinInput({
      C: B,
      v: v3,
      d: d3,
      fw: normCB,
      cross: crossR,
      start: select(eAB.nR, d2, joinB.isHairpin || isCapB),
      end: d3,
    });
  } else if (coreVertexIndex === 2) {
    isCap = isCapC;
    shouldJoin = joinC.shouldJoinL;
    join = JoinInput({
      C: C,
      v: v4,
      d: d4,
      fw: normBC,
      cross: crossR,
      start: d4,
      end: select(eDC.nL, d5, joinC.isHairpin || isCapC),
    });
  } else {
    isCap = isCapC;
    shouldJoin = joinC.shouldJoinR;
    join = JoinInput({
      C: C,
      v: v5,
      d: d5,
      fw: normBC,
      cross: crossL,
      start: select(eDC.nR, d4, joinC.isHairpin || isCapC),
      end: d5,
    });
  }

  let vertexPosition = vec2f(join.v);
  if (isCap) {
    if (coreVertexIndex < 2) {
      vertexPosition = startCapSlot.$(join, joinVertexIndex, maxJoinCount);
    } else {
      vertexPosition = endCapSlot.$(join, joinVertexIndex, maxJoinCount);
    }
  } else if (shouldJoin) {
    vertexPosition = joinSlot.$(join, joinVertexIndex, maxJoinCount);
  }

  const w = select(1 / B.radius, 1 / C.radius, coreVertexIndex >= 2);
  return { vertexPosition, w };
});

// Core quad, then one triangle per join corner. `MAX_JOIN_COUNT` is 3.
const lineSegmentIndicesBase = [0, 5, 2, 0, 3, 1, 1, 3, 4, 1, 5, 0];

function lineSegmentIndices(joinTriangleCount: number) {
  const indices = [...lineSegmentIndicesBase];
  for (let i = 0; i < joinTriangleCount; ++i) {
    for (let j = 0; j < 4; ++j) {
      const vertexIndex = i * 4 + j + 6;
      const end = j < 2 ? 0 : 1;
      const a = j % 2 === 0 ? end : vertexIndex - 4;
      const b = j % 2 === 0 ? vertexIndex - 4 : end;
      indices.push(vertexIndex, a, b);
    }
  }
  return indices;
}

const PARTICLE_COUNT = 1000;
const TRAIL_LENGTH = 20;
const MAX_JOIN_COUNT = 3;
const WORKGROUP_SIZE = 64;
const STEP_SIZE = 0.008;

const Uniforms = struct({
  stepSize: f32,
  frameCount: u32,
});

const ParticleTrail = struct({
  positions: arrayOf(vec2f, TRAIL_LENGTH),
});

const bindGroupLayout = tgpu.bindGroupLayout({
  uniforms: { uniform: Uniforms },
  particles: { storage: arrayOf(ParticleTrail, PARTICLE_COUNT) },
});

const bindGroupLayoutWritable = tgpu.bindGroupLayout({
  uniforms: { uniform: Uniforms },
  particles: { storage: arrayOf(ParticleTrail, PARTICLE_COUNT), access: "mutable" },
});

const vectorField = tgpu.fn(
  [vec2f],
  vec2f,
)((pos) => {
  "use gpu";
  return normalize(vec2f(-pos.y, pos.x));
});

const advectCompute = tgpu.computeFn({
  in: { globalInvocationId: builtin.globalInvocationId },
  workgroupSize: [WORKGROUP_SIZE],
})((input) => {
  "use gpu";
  const particleIndex = input.globalInvocationId.x;
  if (particleIndex >= u32(PARTICLE_COUNT)) {
    return;
  }
  const stepSize = bindGroupLayoutWritable.$.uniforms.stepSize;
  const frameCount = bindGroupLayoutWritable.$.uniforms.frameCount;
  const particle = bindGroupLayoutWritable.$.particles[particleIndex];
  const currentPosIndex = frameCount % TRAIL_LENGTH;
  const prevPosIndex = (TRAIL_LENGTH + frameCount - 1) % TRAIL_LENGTH;
  const pos = particle.positions[prevPosIndex];
  const v0 = vectorField(pos);
  const v1 = vectorField(pos + v0 * (0.5 * stepSize));
  const newPos = pos + v1 * stepSize;
  particle.positions[currentPosIndex] = vec2f(newPos);
  bindGroupLayoutWritable.$.particles[particleIndex] = ParticleTrail(particle);
});

const lineWidth = tgpu.fn(
  [f32],
  f32,
)((x) => {
  "use gpu";
  return 0.004 * (1 - x);
});

const mainVertex = tgpu.vertexFn({
  in: {
    instanceIndex: builtin.instanceIndex,
    vertexIndex: builtin.vertexIndex,
  },
  out: {
    outPos: builtin.position,
    position: vec2f,
    trailPosition: f32,
  },
})((input) => {
  "use gpu";
  const frameCount = bindGroupLayout.$.uniforms.frameCount;
  const particleIndex = u32(input.instanceIndex / TRAIL_LENGTH);
  const trailIndexOriginal = input.instanceIndex % TRAIL_LENGTH;
  const currentPosIndex = frameCount % TRAIL_LENGTH;
  const trailIndex = i32(TRAIL_LENGTH + currentPosIndex - trailIndexOriginal) % TRAIL_LENGTH;

  if (trailIndexOriginal === TRAIL_LENGTH - 1) {
    return { outPos: vec4f(), position: vec2f(), trailPosition: 0 };
  }

  const particle = bindGroupLayout.$.particles[particleIndex];
  const iA = select((trailIndex + 1) % TRAIL_LENGTH, trailIndex, trailIndexOriginal === 0);
  const iB = trailIndex;
  const iC = (TRAIL_LENGTH + trailIndex - 1) % TRAIL_LENGTH;
  const iD = (TRAIL_LENGTH + trailIndex - 2) % TRAIL_LENGTH;
  const along = f32(TRAIL_LENGTH - 1);
  const A = LineControlPoint({
    position: particle.positions[iA],
    radius: lineWidth(f32(trailIndexOriginal) / along),
  });
  const B = LineControlPoint({
    position: particle.positions[iB],
    radius: lineWidth(f32(trailIndexOriginal + 1) / along),
  });
  const C = LineControlPoint({
    position: particle.positions[iC],
    radius: lineWidth(f32(trailIndexOriginal + 2) / along),
  });
  const D = LineControlPoint({
    position: particle.positions[iD],
    radius: lineWidth(f32(trailIndexOriginal + 3) / along),
  });

  const result = polylineVariableWidth(A, B, C, D, input.vertexIndex, MAX_JOIN_COUNT);
  return {
    outPos: vec4f(result.vertexPosition, 0, 1),
    position: result.vertexPosition,
    trailPosition: f32(trailIndexOriginal) / along,
  };
});

const mainFragment = tgpu.fragmentFn({
  in: { position: vec2f, trailPosition: f32 },
  out: vec4f,
})((input) => {
  "use gpu";
  const opacity = clamp(f32(3) * (1 - input.trailPosition), 0, 1);
  return mix(
    vec4f(0.77, 0.39, 1, opacity),
    vec4f(0.11, 0.44, 0.94, opacity),
    input.position.x * 0.5 + 0.5,
  );
});

const alphaBlend: GPUBlendState = {
  color: { operation: "add", srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" },
  alpha: { operation: "add", srcFactor: "one", dstFactor: "one" },
};

export async function startWind(region: GpuRegion): Promise<WindProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never, alphaMode: "premultiplied" });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const uniformsBuffer = root
    .createBuffer(Uniforms, { stepSize: STEP_SIZE, frameCount: 0 })
    .$usage("uniform");
  const particleTrailsBuffer = root
    .createBuffer(
      arrayOf(ParticleTrail, PARTICLE_COUNT),
      Array.from({ length: PARTICLE_COUNT }, () => {
        const x = 0.8 * (2 * Math.random() - 1);
        const y = 0.8 * (2 * Math.random() - 1);
        return {
          positions: Array.from({ length: TRAIL_LENGTH }, () => vec2f(x, y)),
        };
      }),
    )
    .$usage("storage");

  const bindGroup = root.createBindGroup(bindGroupLayout, {
    uniforms: uniformsBuffer,
    particles: particleTrailsBuffer,
  });
  const bindGroupWritable = root.createBindGroup(bindGroupLayoutWritable, {
    uniforms: uniformsBuffer,
    particles: particleTrailsBuffer,
  });

  const indices = lineSegmentIndices(MAX_JOIN_COUNT);
  const indexBuffer = root.createBuffer(arrayOf(u16, indices.length), indices).$usage("index");

  const advect = root.createComputePipeline({ compute: advectCompute });
  const fill = root
    .with(startCapSlot, arrowCap)
    .with(endCapSlot, buttCap)
    .createRenderPipeline({
      vertex: mainVertex,
      fragment: mainFragment,
      targets: { format, blend: alphaBlend },
    })
    .withIndexBuffer(indexBuffer);

  let frameCount = 0;
  let stepSize = STEP_SIZE;
  const readNum = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: number,
  ): number => {
    const value = values[path];
    return typeof value === "number" && Number.isFinite(value) ? value : fallback;
  };

  const step = () => {
    uniformsBuffer.patch({ stepSize, frameCount });
    advect.with(bindGroupWritable).dispatchWorkgroups(Math.ceil(PARTICLE_COUNT / WORKGROUP_SIZE));
    frameCount = (frameCount + 1) >>> 0;
  };

  let disposed = false;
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
    kind: "wind",
    tune(values) {
      stepSize = readNum(values, "stepSize", STEP_SIZE);
    },
    frame(_seconds) {
      if (disposed) return;
      // The docs example takes one fixed step per animation frame. Catching
      // up a variable number of steps, then dropping the remainder, makes the
      // trail jump and the same segment flash again.
      step();

      fill
        .with(bindGroup)
        .withColorAttachment({
          view: context,
          clearValue: [1, 1, 1, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .drawIndexed(indices.length, PARTICLE_COUNT * TRAIL_LENGTH);
    },
  };
}
