// Line combinations, from `geometry/lines-combinations`.
//
// `@typegpu/geometry` is not installed, so the polyline triangulation it
// imports is inlined. The docs page opens on the first test case
// (`animateWidth`), round caps, round joins, and a solid gradient fill.
// Wireframe, one-sided, and radius overlays stay off. `frame(seconds)` is the
// clock the polyline's width wave reads; there is no control panel and no rAF.

import tgpu from "@verx/typegpu";
import type { Infer, v2f } from "@verx/typegpu/data";
import {
  arrayOf,
  builtin,
  bool,
  f32,
  struct,
  u16,
  u32,
  vec2f,
  vec3f,
  vec4f,
} from "@verx/typegpu/data";
import {
  clamp,
  cos,
  dot,
  max,
  mix,
  neg,
  normalize,
  select,
  sin,
  smoothstep,
  sqrt,
} from "@verx/typegpu/std";
import type { GpuRegion } from "@verx/webgpu";

export interface LinesCombinationsProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "lines";
  dispose(): void;
}

/** Miter limit from `@typegpu/geometry`. Almost-straight joins skip the fan. */
const MITER_DOT_PRODUCT_LIMIT = 0.99;
const MAX_JOIN_COUNT = 6;
const TEST_SEGMENT_COUNT = 2000;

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

function squareCap(join: JoinInput, joinVertexIndex: number, _maxJoinCount: number) {
  "use gpu";
  if (joinVertexIndex === 0) {
    return vec2f(join.v);
  }
  return (
    join.C.position + select(join.fw + join.cross, join.fw, joinVertexIndex > 1) * join.C.radius
  );
}

function triangleCap(join: JoinInput, joinVertexIndex: number, _maxJoinCount: number) {
  "use gpu";
  if (joinVertexIndex === 0) {
    return vec2f(join.v);
  }
  return join.C.position + join.fw * join.C.radius;
}

function wedgeCap(join: JoinInput, joinVertexIndex: number, _maxJoinCount: number) {
  "use gpu";
  if (joinVertexIndex === 0) {
    return vec2f(join.v);
  }
  return join.C.position + (join.fw + join.cross) * join.C.radius;
}

function miterPointBisectorWhenClockwise(a: v2f, b: v2f) {
  "use gpu";
  const sin_ = cross2d(a, b);
  if (sin_ <= 0) {
    return bisectCcw(a, b);
  }
  return miterPointNoCheck(a, b);
}

function miterPoint(a: v2f, b: v2f) {
  "use gpu";
  const sin_ = cross2d(a, b);
  const b2 = dot(b, b);
  const cos_ = dot(a, b);
  const diff = b2 - cos_;
  const t = diff / sin_;
  return a + rot90ccw(a) * t;
}

function miterLimit(miter: v2f, limitRatio: number) {
  "use gpu";
  const m2 = dot(miter, miter);
  const l2 = limitRatio * limitRatio;
  if (m2 > l2) {
    return normalize(miter) * (((limitRatio - 1) * (l2 - 1)) / (m2 - 1) + 1);
  }
  return vec2f(miter);
}

const miterJoinLimitSlot = tgpu.slot(2);

function miterJoin(join: JoinInput, joinVertexIndex: number, _maxJoinCount: number) {
  "use gpu";
  if (joinVertexIndex === 0) {
    return vec2f(join.v);
  }
  const miter = miterLimit(
    miterPointBisectorWhenClockwise(join.start, join.end),
    miterJoinLimitSlot.$,
  );
  const dir = select(miterPoint(join.d, miter), miter, joinVertexIndex > 1);
  return join.C.position + dir * join.C.radius;
}

const caps = {
  arrow: arrowCap,
  butt: buttCap,
  round: roundJoin,
  square: squareCap,
  triangle: triangleCap,
  wedge: wedgeCap,
};

const joins = { miter: miterJoin, round: roundJoin };

const joinSlot = tgpu.slot(joins.round);
const startCapSlot = tgpu.slot(caps.round);
const endCapSlot = tgpu.slot(caps.round);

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

const lineSegmentIndicesBase = [0, 5, 2, 0, 3, 1, 1, 3, 4, 1, 5, 0];

const lineSegmentWireframeIndicesBase = [0, 1, 0, 2, 0, 3, 0, 5, 1, 3, 1, 4, 1, 5, 2, 5, 3, 4];

const lineSegmentLeftIndicesBase = [0, 3, 1, 1, 3, 4];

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

function lineSegmentWireframeIndices(joinTriangleCount: number) {
  const wireframeIndices = [...lineSegmentWireframeIndicesBase];
  for (let i = 0; i < joinTriangleCount; ++i) {
    for (let j = 0; j < 4; ++j) {
      const vertexIndex = i * 4 + j + 6;
      const end = j < 2 ? 0 : 1;
      const a = j % 2 === 0 ? end : vertexIndex - 4;
      const b = j % 2 === 0 ? vertexIndex - 4 : end;
      wireframeIndices.push(vertexIndex, a);
      wireframeIndices.push(vertexIndex, b);
    }
  }
  return wireframeIndices;
}

function lineSegmentLeftIndices(joinTriangleCount: number) {
  const indices = [...lineSegmentLeftIndicesBase];
  for (let i = 0; i < joinTriangleCount; ++i) {
    for (let j = 1; j < 3; ++j) {
      const vertexIndex = i * 4 + j + 6;
      const end = j < 2 ? 0 : 1;
      const a = j % 2 === 0 ? end : vertexIndex - 4;
      const b = j % 2 === 0 ? vertexIndex - 4 : end;
      indices.push(vertexIndex, a, b);
    }
  }
  return indices;
}

const segmentIndices = {
  fill: lineSegmentIndices(MAX_JOIN_COUNT),
  left: lineSegmentLeftIndices(MAX_JOIN_COUNT),
  wire: lineSegmentWireframeIndices(MAX_JOIN_COUNT),
};

const Uniforms = struct({
  time: f32,
});

const bindGroupLayout = tgpu.bindGroupLayout({
  uniforms: { uniform: Uniforms },
});

/** First key of the docs' `testCases` object. Width pulses along a Lissajous curve. */
const animateWidth = tgpu.fn(
  [u32, f32],
  LineControlPoint,
)((vertexIndex, time) => {
  "use gpu";
  const i = (f32(vertexIndex) % TEST_SEGMENT_COUNT) / TEST_SEGMENT_COUNT;
  const pi = 3.141592653589793;
  const x = cos(4 * 2 * pi * i + pi / 2);
  const y = cos(5 * 2 * pi * i);
  return LineControlPoint({
    position: vec2f(0.8 * x, 0.8 * y),
    radius: 0.05 * clamp(sin(8 * pi * i - 3 * time), 0.1, 1),
  });
});

const mainVertex = tgpu.vertexFn({
  in: {
    instanceIndex: builtin.instanceIndex,
    vertexIndex: builtin.vertexIndex,
  },
  out: {
    outPos: builtin.position,
    position: vec2f,
    uv: vec2f,
  },
})((input) => {
  "use gpu";
  const t = bindGroupLayout.$.uniforms.time;
  const A = animateWidth(input.instanceIndex, t);
  const B = animateWidth(input.instanceIndex + 1, t);
  const C = animateWidth(input.instanceIndex + 2, t);
  const D = animateWidth(input.instanceIndex + 3, t);

  if (A.radius < 0 || B.radius < 0 || C.radius < 0 || D.radius < 0) {
    return { outPos: vec4f(), position: vec2f(), uv: vec2f() };
  }

  const result = polylineVariableWidth(A, B, C, D, input.vertexIndex, MAX_JOIN_COUNT);
  return {
    outPos: vec4f(result.vertexPosition * result.w, 0, result.w),
    position: result.vertexPosition,
    uv: vec2f(0, select(f32(0), f32(1), input.vertexIndex > 1)),
  };
});

const mainFragment = tgpu.fragmentFn({
  in: {
    frontFacing: builtin.frontFacing,
    screenPosition: builtin.position,
    position: vec2f,
    uv: vec2f,
  },
  out: vec4f,
})((input) => {
  "use gpu";
  // Solid fill (the docs' initial "solid" choice): purple-to-blue by x.
  let color = mix(vec3f(0.77, 0.39, 1), vec3f(0.11, 0.44, 0.94), input.position.x * 0.5 + 0.5);
  color = color * (0.8 + 0.2 * smoothstep(1, 0.5, input.uv.y));
  const checker =
    (u32(input.screenPosition.x) >>> 3) % 2 !== (u32(input.screenPosition.y) >>> 3) % 2;
  const alpha = select(select(f32(0), f32(1), checker), f32(0.5), input.frontFacing);
  return vec4f(color, alpha);
});

const alphaBlend: GPUBlendState = {
  color: { operation: "add", srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" },
  alpha: { operation: "add", srcFactor: "one", dstFactor: "one" },
};

export async function startLinesCombinations(region: GpuRegion): Promise<LinesCombinationsProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never, alphaMode: "premultiplied" });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const uniformsBuffer = root.createBuffer(Uniforms, { time: 0 }).$usage("uniform");
  const uniformsBindGroup = root.createBindGroup(bindGroupLayout, { uniforms: uniformsBuffer });
  const indexBuffer = root
    .createBuffer(arrayOf(u16, segmentIndices.fill.length), segmentIndices.fill)
    .$usage("index");

  const pipeline = root
    .with(joinSlot, joins.round)
    .with(startCapSlot, caps.round)
    .with(endCapSlot, caps.round)
    .with(arrowCapParamsSlot, { length: 7.5, width: 1.75, slant: -0.8 })
    .createRenderPipeline({
      vertex: mainVertex,
      fragment: mainFragment,
      targets: { format, blend: alphaBlend },
      multisample: { count: 4 },
    })
    .withIndexBuffer(indexBuffer);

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
    kind: "lines",
    tune(values) {
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      fitTargets();
      uniformsBuffer.patch({ time: seconds * speed });
      pipeline
        .with(uniformsBindGroup)
        .withColorAttachment({
          view: msaa,
          resolveTarget: context,
          clearValue: [1, 1, 1, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .drawIndexed(segmentIndices.fill.length, TEST_SEGMENT_COUNT);
    },
  };
}
