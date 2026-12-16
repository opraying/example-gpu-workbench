// Concurrent chart, from `algorithms/concurrent-chart`.
//
// The docs page is a CSS bar chart. It times an exclusive prefix sum in JS
// against the same sum on the GPU, for five input sizes, and paints three
// capsules per size: JS, total GPU, and GPU shader. There is no shader picture
// to copy, so the chart itself is drawn here: axes, pills, and the labels the
// page prints (Time [ms], 0.0-style ticks, Nx speedup, 21K…8M).
//
// The scan is the work-efficient Blelloch scan `@typegpu/sort` runs for this
// page (256-wide workgroups, 8 elements each, block sums scanned and added
// back). That package is not a dependency of this app, so the passes live
// here. The summed buffer is never read back — a read of that size is past
// the host's readback cap, and the chart does not need the values.
//
// Pass timestamp queries are not available: compute passes are replayed with
// no timestamp writes, and `queue.submit` only queues until a buffer is
// destroyed (that flushes the deferred list). Shader time is the wait after
// that flush. Total GPU time includes recording the dispatches. JS time is
// the same exclusive prefix sum as the example, around `performance.now`.
// Bar height eases in from the first `frame(seconds)`.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface ConcurrentChartProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "chart";
  dispose(): void;
}

const SIZES = [21037, 131072, 1048576, 4194304, 8388608] as const;
const X_LABELS = ["21K", "131K", "1M", "4M", "8M"] as const;

const WORKGROUP_SIZE = 256;
const CHUNK = 8;
const SCAN_STEPS = 8;

const CHART_W = 1000;
const CHART_H = 430;
const AXIS_X = 156;
const AXIS_Y = 304;
const BARS_TOP = 36;
const BARS_X0 = 186;
const BARS_X1 = 968;
const BAR_W = 20;
const BAR_GAP = 8;
const FONT = 2;

const BG = d.vec4f(0.933, 0.941, 0.965, 1);
const AXIS = d.vec4f(0.835, 0.839, 0.886, 1);
const INK = d.vec4f(0.2, 0.2, 0.2, 1);
const MUTED = d.vec4f(0.4, 0.4, 0.4, 1);
const PURPLE = d.vec4f(196 / 255, 100 / 255, 1, 1);
const BLUE = d.vec4f(29 / 255, 114 / 255, 240 / 255, 1);
const CYAN = d.vec4f(24 / 255, 182 / 255, 213 / 255, 1);
const YELLOW = d.vec4f(1, 213 / 255, 74 / 255, 1);

const TICK_AT = 0;
const SPEED_AT = 40;
const TITLE_AT = 80;
const X_AT = 96;
const SLOT = 8;

const dataLayout = tgpu.bindGroupLayout({
  data: { storage: d.arrayOf(d.f32), access: "mutable" },
});

const scanLayout = tgpu.bindGroupLayout({
  input: { storage: d.arrayOf(d.f32), access: "mutable" },
  sums: { storage: d.arrayOf(d.f32), access: "mutable" },
});

const applyLayout = tgpu.bindGroupLayout({
  input: { storage: d.arrayOf(d.f32), access: "mutable" },
  sums: { storage: d.arrayOf(d.f32), access: "readonly" },
});

const viewLayout = tgpu.bindGroupLayout({
  heights: { storage: d.arrayOf(d.vec4f, 5), access: "readonly" },
  chars: { storage: d.arrayOf(d.u32, 160), access: "readonly" },
  glyphs: { storage: d.arrayOf(d.u32, 128), access: "readonly" },
  frame: { uniform: d.vec4f },
});

const mem = tgpu.workgroupVar(d.arrayOf(d.f32, WORKGROUP_SIZE));

const fillOnes = tgpu.computeFn({
  in: { gid: d.builtin.globalInvocationId },
  workgroupSize: [WORKGROUP_SIZE],
})((input) => {
  "use gpu";
  const data = dataLayout.$.data;
  if (input.gid.x < std.arrayLength(data)) {
    data[input.gid.x] = 1;
  }
});

const scanBlock = tgpu.computeFn({
  in: {
    gid: d.builtin.globalInvocationId,
    lid: d.builtin.localInvocationId,
    wid: d.builtin.workgroupId,
  },
  workgroupSize: [WORKGROUP_SIZE],
})((input) => {
  "use gpu";
  const localIdx = input.lid.x;
  const base = input.gid.x * CHUNK;
  const inputArr = scanLayout.$.input;
  const sumsArr = scanLayout.$.sums;
  const len = std.arrayLength(inputArr);
  // Unrolled chunk prefix — avoids `let` reassignment stores TGSL drops.
  const i0 = base;
  const i1 = base + 1;
  const i2 = base + 2;
  const i3 = base + 3;
  const i4 = base + 4;
  const i5 = base + 5;
  const i6 = base + 6;
  const i7 = base + 7;
  const v0 = std.select(d.f32(0), inputArr[i0], i0 < len);
  const v1 = std.select(d.f32(0), inputArr[i1], i1 < len);
  const v2 = std.select(d.f32(0), inputArr[i2], i2 < len);
  const v3 = std.select(d.f32(0), inputArr[i3], i3 < len);
  const v4 = std.select(d.f32(0), inputArr[i4], i4 < len);
  const v5 = std.select(d.f32(0), inputArr[i5], i5 < len);
  const v6 = std.select(d.f32(0), inputArr[i6], i6 < len);
  const v7 = std.select(d.f32(0), inputArr[i7], i7 < len);
  const p0 = v0;
  const p1 = p0 + v1;
  const p2 = p1 + v2;
  const p3 = p2 + v3;
  const p4 = p3 + v4;
  const p5 = p4 + v5;
  const p6 = p5 + v6;
  const p7 = p6 + v7;
  // Last in-bounds partial for this thread's chunk.
  const lastPartial = std.select(
    std.select(
      std.select(
        std.select(
          std.select(std.select(std.select(p0, p1, i1 < len), p2, i2 < len), p3, i3 < len),
          p4,
          i4 < len,
        ),
        p5,
        i5 < len,
      ),
      p6,
      i6 < len,
    ),
    p7,
    i7 < len,
  );
  mem.$[localIdx] = lastPartial;

  for (let step = d.u32(0); step < SCAN_STEPS; step++) {
    const offset = d.u32(1) << step;
    const span = d.u32(WORKGROUP_SIZE / 2) >> step;
    std.workgroupBarrier();
    if (localIdx < span) {
      const ai = d.u32(offset * (2 * localIdx + 1) - 1);
      const bi = d.u32(offset * (2 * localIdx + 2) - 1);
      const a = mem.$[ai];
      const b = mem.$[bi];
      const sum = a + b;
      mem.$[bi] = sum;
    }
  }

  if (localIdx === 0) {
    sumsArr[input.wid.x] = mem.$[d.u32(WORKGROUP_SIZE - 1)];
    mem.$[d.u32(WORKGROUP_SIZE - 1)] = 0;
  }

  for (let step = d.u32(0); step < SCAN_STEPS; step++) {
    const offset = d.u32(WORKGROUP_SIZE) >> (step + 1);
    const span = d.u32(1) << step;
    std.workgroupBarrier();
    if (localIdx < span) {
      const ai = d.u32(offset * (2 * localIdx + 1) - 1);
      const bi = d.u32(offset * (2 * localIdx + 2) - 1);
      const a = mem.$[ai];
      const b = mem.$[bi];
      mem.$[ai] = b;
      const next = b + a;
      mem.$[bi] = next;
    }
  }
  std.workgroupBarrier();
  const scanned = mem.$[localIdx];
  // Exclusive: element i gets scanned + sum of earlier chunk elems.
  // Assign named values — TGSL drops `arr[i] = a + b` to a bare add.
  const o0 = scanned;
  const o1 = scanned + p0;
  const o2 = scanned + p1;
  const o3 = scanned + p2;
  const o4 = scanned + p3;
  const o5 = scanned + p4;
  const o6 = scanned + p5;
  const o7 = scanned + p6;
  if (i0 < len) {
    inputArr[i0] = o0;
  }
  if (i1 < len) {
    inputArr[i1] = o1;
  }
  if (i2 < len) {
    inputArr[i2] = o2;
  }
  if (i3 < len) {
    inputArr[i3] = o3;
  }
  if (i4 < len) {
    inputArr[i4] = o4;
  }
  if (i5 < len) {
    inputArr[i5] = o5;
  }
  if (i6 < len) {
    inputArr[i6] = o6;
  }
  if (i7 < len) {
    inputArr[i7] = o7;
  }
});

const applySums = tgpu.computeFn({
  in: {
    gid: d.builtin.globalInvocationId,
    wid: d.builtin.workgroupId,
  },
  workgroupSize: [WORKGROUP_SIZE],
})((input) => {
  "use gpu";
  const base = input.gid.x * CHUNK;
  const inputArr = applyLayout.$.input;
  const len = std.arrayLength(inputArr);
  const add = applyLayout.$.sums[input.wid.x];
  const i0 = base;
  const i1 = base + 1;
  const i2 = base + 2;
  const i3 = base + 3;
  const i4 = base + 4;
  const i5 = base + 5;
  const i6 = base + 6;
  const i7 = base + 7;
  if (i0 < len) {
    const value = inputArr[i0];
    const out = value + add;
    inputArr[i0] = out;
  }
  if (i1 < len) {
    const value = inputArr[i1];
    const out = value + add;
    inputArr[i1] = out;
  }
  if (i2 < len) {
    const value = inputArr[i2];
    const out = value + add;
    inputArr[i2] = out;
  }
  if (i3 < len) {
    const value = inputArr[i3];
    const out = value + add;
    inputArr[i3] = out;
  }
  if (i4 < len) {
    const value = inputArr[i4];
    const out = value + add;
    inputArr[i4] = out;
  }
  if (i5 < len) {
    const value = inputArr[i5];
    const out = value + add;
    inputArr[i5] = out;
  }
  if (i6 < len) {
    const value = inputArr[i6];
    const out = value + add;
    inputArr[i6] = out;
  }
  if (i7 < len) {
    const value = inputArr[i7];
    const out = value + add;
    inputArr[i7] = out;
  }
});

const glyphOn = (code: number, cell: d.v2f): number => {
  "use gpu";
  const col = d.u32(cell.x);
  const row = d.u32(cell.y);
  let on = d.f32(0);
  if (col < 5 && row < 7 && code < 128) {
    const bits = viewLayout.$.glyphs[code];
    const bit = row * 5 + col;
    if ((bits & (d.u32(1) << bit)) !== 0) {
      on = 1;
    }
  }
  return on;
};

const strlen = (start: number, max: number): number => {
  "use gpu";
  let count = d.u32(0);
  for (let i = d.u32(0); i < max; i++) {
    if (viewLayout.$.chars[start + i] !== 0) {
      count = count + 1;
    }
  }
  return count;
};

const textMask = (p: d.v2f, origin: d.v2f, start: number, max: number): number => {
  "use gpu";
  const local = std.sub(p, origin).div(d.f32(FONT));
  const advance = 6;
  let mask = d.f32(0);
  if (local.x >= 0 && local.y >= 0 && local.y < 7) {
    const cx = d.u32(local.x / advance);
    if (cx < strlen(start, max)) {
      const code = viewLayout.$.chars[start + cx];
      mask = glyphOn(code, d.vec2f(local.x - d.f32(cx) * advance, local.y));
    }
  }
  return mask;
};

const cover = (sd: number): number => {
  "use gpu";
  return 1 - std.smoothstep(0, 1.15, sd);
};

const roundBox = (p: d.v2f, half: d.v2f, radius: number): number => {
  "use gpu";
  const q = std.abs(p).sub(half).add(d.vec2f(radius));
  return std.length(std.max(q, d.vec2f(0))) + std.min(std.max(q.x, q.y), 0) - radius;
};

const insideTri = (p: d.v2f, a: d.v2f, b: d.v2f, c: d.v2f): number => {
  "use gpu";
  const v0 = std.sub(c, a);
  const v1 = std.sub(b, a);
  const v2 = std.sub(p, a);
  const dot00 = std.dot(v0, v0);
  const dot01 = std.dot(v0, v1);
  const dot02 = std.dot(v0, v2);
  const dot11 = std.dot(v1, v1);
  const dot12 = std.dot(v1, v2);
  const inv = 1 / (dot00 * dot11 - dot01 * dot01);
  const u = (dot11 * dot02 - dot01 * dot12) * inv;
  const v = (dot00 * dot12 - dot01 * dot02) * inv;
  let on = d.f32(0);
  if (u >= 0 && v >= 0 && u + v <= 1) {
    on = 1;
  }
  return on;
};

const present = tgpu.fragmentFn({
  in: { pos: d.builtin.position },
  out: d.vec4f,
})((input) => {
  "use gpu";
  const frame = viewLayout.$.frame;
  const size = frame.xy;
  const grow = std.smoothstep(0, 0.45, frame.z);
  const fit = std.min(size.x / d.f32(CHART_W), size.y / d.f32(CHART_H));
  const origin = std.sub(size, d.vec2f(CHART_W, CHART_H).mul(std.max(fit, 0.0001))).mul(0.5);
  const p = std.sub(input.pos.xy, origin).div(std.max(fit, 0.0001));

  let color = BG;

  const onAxisX =
    std.abs(p.x - d.f32(AXIS_X)) <= 1.15 && p.y >= d.f32(BARS_TOP) - 4 && p.y <= d.f32(AXIS_Y);
  const onAxisY =
    std.abs(p.y - d.f32(AXIS_Y)) <= 1.15 && p.x >= d.f32(AXIS_X) && p.x <= d.f32(BARS_X1) + 4;
  if (onAxisX || onAxisY) {
    color = AXIS;
  }
  const up = insideTri(
    p,
    d.vec2f(d.f32(AXIS_X), d.f32(BARS_TOP) - 16),
    d.vec2f(d.f32(AXIS_X) - 6.5, d.f32(BARS_TOP) - 3),
    d.vec2f(d.f32(AXIS_X) + 6.5, d.f32(BARS_TOP) - 3),
  );
  const right = insideTri(
    p,
    d.vec2f(d.f32(BARS_X1) + 18, d.f32(AXIS_Y)),
    d.vec2f(d.f32(BARS_X1) + 5, d.f32(AXIS_Y) - 6.5),
    d.vec2f(d.f32(BARS_X1) + 5, d.f32(AXIS_Y) + 6.5),
  );
  if (up > 0 || right > 0) {
    color = AXIS;
  }

  const spanY = d.f32(AXIS_Y - BARS_TOP);
  const groupW = d.f32(BARS_X1 - BARS_X0) / 5;
  for (let group = d.u32(0); group < 5; group++) {
    const row = viewLayout.$.heights[group];
    const cx = d.f32(BARS_X0) + (d.f32(group) + 0.5) * groupW;
    const totalW = d.f32(3 * BAR_W + 2 * BAR_GAP);
    const left = cx - totalW * 0.5;
    for (let bar = d.u32(0); bar < 3; bar++) {
      const bx0 = left + d.f32(bar) * d.f32(BAR_W + BAR_GAP);
      const midX = bx0 + d.f32(BAR_W) * 0.5;
      const trackHalf = d.vec2f(d.f32(BAR_W) * 0.5, spanY * 0.5);
      const trackSd = roundBox(
        std.sub(p, d.vec2f(midX, d.f32(BARS_TOP + AXIS_Y) * 0.5)),
        trackHalf,
        d.f32(BAR_W) * 0.5,
      );
      const across = std.clamp((p.x - bx0) / d.f32(BAR_W), 0, 1);
      const track = std.mix(BG, AXIS, across);
      color = std.mix(color, track, cover(trackSd));

      let raw = row.z;
      if (bar === 0) {
        raw = row.x;
      }
      if (bar === 1) {
        raw = row.y;
      }
      const fillH = std.max(0, raw * grow) * spanY;
      if (fillH > 0.5) {
        const halfY = fillH * 0.5;
        const radius = std.min(d.f32(BAR_W) * 0.5, halfY);
        const fillSd = roundBox(
          std.sub(p, d.vec2f(midX, d.f32(AXIS_Y) - halfY)),
          d.vec2f(d.f32(BAR_W) * 0.5, halfY),
          radius,
        );
        let fill = CYAN;
        if (bar === 0) {
          fill = std.mix(PURPLE, BLUE, across);
        }
        if (bar === 2) {
          fill = YELLOW;
        }
        color = std.mix(color, fill, cover(fillSd));
      }
    }

    const speedStart = d.u32(SPEED_AT) + group * d.u32(SLOT);
    const speedCount = strlen(speedStart, d.u32(SLOT));
    const speedOrigin = d.vec2f(cx - d.f32(speedCount) * 6 * d.f32(FONT) * 0.5, d.f32(AXIS_Y) + 16);
    const speed = std.max(
      textMask(p, speedOrigin, speedStart, SLOT),
      textMask(p, std.add(speedOrigin, d.vec2f(0.7, 0)), speedStart, SLOT),
    );
    color = std.mix(color, INK, speed);

    const xStart = d.u32(X_AT) + group * d.u32(SLOT);
    const xCount = strlen(xStart, d.u32(SLOT));
    const xOrigin = d.vec2f(cx - d.f32(xCount) * 6 * d.f32(FONT) * 0.5, d.f32(AXIS_Y) + 46);
    color = std.mix(color, MUTED, textMask(p, xOrigin, xStart, SLOT));
  }

  for (let tick = d.u32(0); tick < 5; tick++) {
    const start = d.u32(TICK_AT) + tick * d.u32(SLOT);
    const count = strlen(start, d.u32(SLOT));
    const y = d.f32(AXIS_Y) - (d.f32(tick) / 4) * spanY;
    const origin = d.vec2f(
      d.f32(AXIS_X) - 12 - d.f32(count) * 6 * d.f32(FONT),
      y - 3.5 * d.f32(FONT),
    );
    color = std.mix(color, MUTED, textMask(p, origin, start, SLOT));
  }

  const titleCount = strlen(d.u32(TITLE_AT), 16);
  const stack = d.f32(titleCount) * 8 * d.f32(FONT);
  const stackTop = d.f32(BARS_TOP + AXIS_Y) * 0.5 - stack * 0.5;
  for (let i = d.u32(0); i < 16; i++) {
    if (i < titleCount) {
      const top = stackTop + d.f32(titleCount - 1 - i) * 8 * d.f32(FONT);
      const local = std.sub(p, d.vec2f(28, top)).div(d.f32(FONT));
      if (local.x >= 0 && local.x < 5 && local.y >= 0 && local.y < 7) {
        const on = glyphOn(viewLayout.$.chars[d.u32(TITLE_AT) + i], local);
        color = std.mix(color, INK, on);
      }
    }
  }

  return color;
});

function glyphBits(rows: readonly string[]): number {
  let bits = 0;
  for (let y = 0; y < rows.length; y++) {
    const row = rows[y] ?? "";
    for (let x = 0; x < row.length; x++) {
      if (row[x] === "#") bits |= 1 << (y * 5 + x);
    }
  }
  return bits >>> 0;
}

function buildGlyphs(): number[] {
  const glyphs = Array.from({ length: 128 }, () => 0);
  const put = (char: string, rows: readonly string[]) => {
    glyphs[char.charCodeAt(0)] = glyphBits(rows);
  };
  put("0", [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."]);
  put("1", ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."]);
  put("2", [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"]);
  put("3", [".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."]);
  put("4", ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."]);
  put("5", ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."]);
  put("6", [".##..", "#....", "#....", "####.", "#...#", "#...#", ".###."]);
  put("7", ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."]);
  put("8", [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."]);
  put("9", [".###.", "#...#", "#...#", ".####", "....#", "....#", "..##."]);
  put(".", [".....", ".....", ".....", ".....", ".....", ".##..", ".##.."]);
  put("-", [".....", ".....", ".....", "#####", ".....", ".....", "....."]);
  put("x", ["#...#", ".#.#.", "..#..", "..#..", ".#.#.", "#...#", "....."]);
  put("K", ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"]);
  put("M", ["#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"]);
  put("T", ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."]);
  put("i", ["..#..", ".....", "..#..", "..#..", "..#..", "..#..", "..#.."]);
  put("m", [".....", ".....", "##.#.", "#.#.#", "#...#", "#...#", "#...#"]);
  put("e", [".....", ".....", ".###.", "#...#", "#####", "#....", ".###."]);
  put("s", [".....", ".....", ".###.", "#....", ".###.", "....#", "###.."]);
  put("[", ["..##.", "..#..", "..#..", "..#..", "..#..", "..#..", "..##."]);
  put("]", [".##..", "..#..", "..#..", "..#..", "..#..", "..#..", ".##.."]);
  return glyphs;
}

function writeSlot(target: number[], offset: number, text: string): void {
  for (let i = 0; i < SLOT; i++) target[offset + i] = i < text.length ? text.charCodeAt(i) : 0;
}

function prefixSumOnJS(values: number[]): void {
  for (let i = 1; i < values.length; i++) values[i] = values[i]! + values[i - 1]!;
  values.unshift(0);
  values.pop();
}

interface Timing {
  jsTime: number;
  gpuTime: number;
  gpuShaderTime: number;
}

export async function startConcurrentChart(region: GpuRegion): Promise<ConcurrentChartProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  const fillPipeline = root.createComputePipeline({ compute: fillOnes });
  const scanPipeline = root.createComputePipeline({ compute: scanBlock });
  const applyPipeline = root.createComputePipeline({ compute: applySums });
  const presentPipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: present,
    targets: { format },
  });

  // mapAsync(READ) requires MAP_READ|COPY_DST (0x1|0x8). COPY_SRC|COPY_DST
  // alone fails guest validation: "buffer was not created with MAP_READ".
  const flushBuffer = root.device.createBuffer({
    size: 4,
    usage: 0x1 | 0x8,
  });

  const settle = async (): Promise<void> => {
    // Destroying a buffer submits every deferred command first. The following
    // read waits until that submission is idle, which is the GPU's clock.
    const anchor = root.createBuffer(d.arrayOf(d.u32, 1)).$usage("storage");
    anchor.destroy();
    await flushBuffer.mapAsync(1);
    flushBuffer.unmap();
  };

  const kept: { destroy(): void }[] = [];
  const alloc = (count: number) => {
    const buffer = root.createBuffer(d.arrayOf(d.f32, Math.max(1, count))).$usage("storage");
    kept.push(buffer);
    return buffer;
  };

  const release = (): void => {
    for (const buffer of kept) buffer.destroy();
    kept.length = 0;
  };

  const scanInPlace = (buffer: ReturnType<typeof alloc>, length: number): void => {
    const groups = Math.max(1, Math.ceil(length / (WORKGROUP_SIZE * CHUNK)));
    const sums = alloc(groups);
    scanPipeline
      .with(root.createBindGroup(scanLayout, { input: buffer, sums }))
      .dispatchWorkgroups(groups);
    if (groups > 1) {
      scanInPlace(sums, groups);
      applyPipeline
        .with(root.createBindGroup(applyLayout, { input: buffer, sums }))
        .dispatchWorkgroups(groups);
    }
  };

  const timeGpu = async (length: number): Promise<Pick<Timing, "gpuTime" | "gpuShaderTime">> => {
    const input = alloc(length);
    fillPipeline
      .with(root.createBindGroup(dataLayout, { data: input }))
      .dispatchWorkgroups(Math.ceil(length / WORKGROUP_SIZE));
    await settle();

    const encodeStart = performance.now();
    scanInPlace(input, length);
    const anchor = root.createBuffer(d.arrayOf(d.u32, 1)).$usage("storage");
    anchor.destroy();
    const submitted = performance.now();
    await flushBuffer.mapAsync(1);
    flushBuffer.unmap();
    const done = performance.now();
    release();

    const gpuShaderTime = Math.max(0, done - submitted);
    const gpuTime = Math.max(gpuShaderTime, done - encodeStart);
    return { gpuTime, gpuShaderTime };
  };

  const results: Timing[] = SIZES.map(() => ({ jsTime: 0, gpuTime: 0, gpuShaderTime: 0 }));
  try {
    await timeGpu(2048);
  } catch (error) {
    console.error(
      `[concurrent-chart] warmup failed: ${error instanceof Error ? error.message : String(error)}`,
    );
    release();
  }

  for (let index = 0; index < SIZES.length; index++) {
    const size = SIZES[index]!;
    try {
      const values = Array.from<number>({ length: size });
      for (let i = 0; i < size; i++) values[i] = 1;
      const jsStart = performance.now();
      prefixSumOnJS(values);
      const jsTime = performance.now() - jsStart;
      const gpu = await timeGpu(size);
      results[index] = { jsTime, ...gpu };
    } catch (error) {
      release();
      console.error(
        `[concurrent-chart] size ${size} failed: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
  }

  let overall = 0;
  for (const row of results) {
    overall = Math.max(overall, row.jsTime, row.gpuTime, row.gpuShaderTime);
  }
  const norm = (value: number) => (overall > 0 ? value / overall : 0);

  const heights = root.createBuffer(d.arrayOf(d.vec4f, 5)).$usage("storage");
  heights.write(
    results.map((row) => d.vec4f(norm(row.jsTime), norm(row.gpuTime), norm(row.gpuShaderTime), 0)),
  );

  const chars = Array.from({ length: 160 }, () => 0);
  for (let i = 0; i < 5; i++) {
    writeSlot(chars, TICK_AT + i * SLOT, ((i / 4) * overall).toFixed(1));
    const row = results[i]!;
    const speed = row.gpuShaderTime > 0 ? `${(row.jsTime / row.gpuShaderTime).toFixed(1)}x` : "-";
    writeSlot(chars, SPEED_AT + i * SLOT, speed);
    writeSlot(chars, X_AT + i * SLOT, X_LABELS[i]!);
  }
  const title = "Time [ms]";
  for (let i = 0; i < title.length; i++) chars[TITLE_AT + i] = title.charCodeAt(i);

  const charsBuffer = root.createBuffer(d.arrayOf(d.u32, 160)).$usage("storage");
  charsBuffer.write(chars);
  const glyphs = root.createBuffer(d.arrayOf(d.u32, 128)).$usage("storage");
  glyphs.write(buildGlyphs());
  const frame = root.createUniform(d.vec4f);

  const view = root.createBindGroup(viewLayout, {
    heights,
    chars: charsBuffer,
    glyphs,
    frame,
  });

  let originSeconds = -1;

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
        for (const buffer of kept ?? []) buffer.destroy();
      } catch {
        /* already gone */
      }
      try {
        root.destroy();
      } catch {
        /* already gone */
      }
    },
    kind: "chart",
    tune(values) {
      speed = readNum(values, "speed", 1);
    },
    frame(seconds) {
      if (disposed) return;
      if (originSeconds < 0) originSeconds = seconds;
      const width = Math.max(1, region.pixelWidth);
      const height = Math.max(1, region.pixelHeight);
      frame.write(d.vec4f(width, height, Math.max(0, seconds - originSeconds) * speed, 0));
      presentPipeline
        .with(view)
        .withColorAttachment({
          view: context,
          clearValue: [BG.x, BG.y, BG.z, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .draw(3);
    },
  };
}
