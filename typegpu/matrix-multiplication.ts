// Matrix multiplication, from `algorithms/matrix-multiplication`.
//
// The docs page fills two integer matrices (3×4 and 4×2, the control
// defaults) and multiplies them in a compute shader, then shows both inputs
// and the product. There is no DOM here, so those three grids are drawn into
// the region instead of HTML tables. JavaScript only writes the inputs. The
// product, including its size, is the compute dispatch.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface MatrixMultiplicationProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "matmul";
  dispose(): void;
}

const WORKGROUP_SIZE = 8;
const MAX_MATRIX_SIZE = 6;
const CELLS = MAX_MATRIX_SIZE ** 2;
const GLYPH_COUNT = 26;
const GLYPH_ROWS = 7;

const MatrixStruct = d.struct({
  size: d.vec2f,
  numbers: d.arrayOf(d.f32, CELLS),
});

// Bitmap font and the three labels. Storage, not `tgpu.const`: a const
// array is lowered to a Metal global constructor, which a compute module
// cannot have. The multiply shader does not bind this. Each glyph texel is
// its own element — integer division was being lowered to a float remainder,
// which does not extract bits.
const TextStruct = d.struct({
  lengths: d.arrayOf(d.u32, 3),
  labels: d.arrayOf(d.u32, 39),
  rows: d.arrayOf(d.u32, GLYPH_COUNT * GLYPH_ROWS * 5),
});

const computeLayout = tgpu.bindGroupLayout({
  firstMatrix: { storage: MatrixStruct, access: "readonly" },
  secondMatrix: { storage: MatrixStruct, access: "readonly" },
  resultMatrix: { storage: MatrixStruct, access: "mutable" },
});

const presentLayout = tgpu.bindGroupLayout({
  firstMatrix: { storage: MatrixStruct, access: "readonly" },
  secondMatrix: { storage: MatrixStruct, access: "readonly" },
  resultMatrix: { storage: MatrixStruct, access: "readonly" },
  text: { storage: TextStruct, access: "readonly" },
  frameSize: { uniform: d.vec2f },
});

// 5×7 glyphs, row-major, leftmost bit is the high bit of each row.
// 0-9, then a c d e f i l m n o r s t u x, then space.
const FONT = [
  "01110 10001 10011 10101 11001 10001 01110",
  "00100 01100 00100 00100 00100 00100 01110",
  "01110 10001 00001 00010 00100 01000 11111",
  "01110 10001 00001 00110 00001 10001 01110",
  "00010 00110 01010 10010 11111 00010 00010",
  "11111 10000 11110 00001 00001 10001 01110",
  "01110 10000 11110 10001 10001 10001 01110",
  "11111 00001 00010 00100 01000 01000 01000",
  "01110 10001 10001 01110 10001 10001 01110",
  "01110 10001 10001 01111 00001 00010 01100",
  "00000 00000 01110 00001 01111 10001 01111",
  "00000 00000 01110 10000 10000 10001 01110",
  "00001 00001 01111 10001 10001 10001 01111",
  "00000 00000 01110 10001 11111 10000 01110",
  "00110 01001 01000 11100 01000 01000 01000",
  "00100 00000 01100 00100 00100 00100 01110",
  "01100 00100 00100 00100 00100 00100 01110",
  "00000 00000 11010 10101 10101 10001 10001",
  "00000 00000 10110 11001 10001 10001 10001",
  "00000 00000 01110 10001 10001 10001 01110",
  "00000 00000 10110 11001 10000 10000 10000",
  "00000 00000 01111 10000 01110 00001 11110",
  "01000 01000 11100 01000 01000 01001 00110",
  "00000 00000 10001 10001 10001 10011 01101",
  "00000 00000 10001 01010 00100 01010 10001",
  "00000 00000 00000 00000 00000 00000 00000",
];

// "first matrix", "second matrix", "result matrix" — glyph ids, 13 slots each.
const LABELS = [
  14, 15, 20, 21, 22, 25, 17, 10, 22, 20, 15, 24, 25, 21, 13, 11, 19, 18, 12, 25, 17, 10, 22, 20,
  15, 24, 20, 13, 21, 23, 16, 22, 25, 17, 10, 22, 20, 15, 24,
];

function fontRows(glyphs: readonly string[]): number[] {
  const rows: number[] = [];
  for (const glyph of glyphs) {
    const bits = glyph.replaceAll(" ", "");
    if (bits.length !== GLYPH_ROWS * 5) {
      throw new Error(`glyph must be ${GLYPH_ROWS * 5} bits, got ${bits.length}`);
    }
    for (const bit of bits) rows.push(bit === "1" ? 1 : 0);
  }
  return rows;
}

const rowOn = tgpu.fn(
  [d.u32, d.u32, d.u32],
  d.bool,
)((glyph, row, col) => {
  "use gpu";
  const index = (std.min(glyph, d.u32(GLYPH_COUNT - 1)) * d.u32(GLYPH_ROWS) + row) * d.u32(5) + col;
  return presentLayout.$.text.rows[index] === d.u32(1);
});

const inRoundRect = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.bool,
)((px, py, x, y, w, h, radius) => {
  "use gpu";
  const qx = std.abs(px - (x + w * 0.5)) - (w * 0.5 - radius);
  const qy = std.abs(py - (y + h * 0.5)) - (h * 0.5 - radius);
  const dist =
    std.length(d.vec2f(std.max(qx, 0), std.max(qy, 0))) + std.min(std.max(qx, qy), 0) - radius;
  return dist < 0;
});

// One integer, centered in the cell. Inputs are a single digit; the product
// of the default matrices fits in three.
const digitInk = tgpu.fn(
  [d.u32, d.f32, d.f32, d.f32, d.f32],
  d.bool,
)((n, lx, ly, cellW, cellH) => {
  "use gpu";
  let places = d.u32(1);
  if (n >= d.u32(100)) {
    places = d.u32(3);
  } else if (n >= d.u32(10)) {
    places = d.u32(2);
  }
  const block = d.f32(places) * 6 - 1;
  const scale = std.min((cellW * 0.8) / block, (cellH * 0.68) / 7);
  const totalW = block * scale;
  const totalH = 7 * scale;
  const x = lx - (cellW - totalW) * 0.5;
  const y = ly - (cellH - totalH) * 0.5;
  let on = false;
  if (scale > 0 && x >= 0 && y >= 0 && x < totalW && y < totalH) {
    const slot = d.u32(x / (scale * 6));
    const slotX = x - d.f32(slot) * scale * 6;
    if (slot < places && slotX < scale * 5) {
      const hundreds = n / d.u32(100);
      const tens = (n / d.u32(10)) % d.u32(10);
      const ones = n % d.u32(10);
      let glyph = ones;
      if (places === d.u32(3)) {
        if (slot === d.u32(0)) glyph = hundreds;
        else if (slot === d.u32(1)) glyph = tens;
      } else if (places === d.u32(2) && slot === d.u32(0)) {
        glyph = tens;
      }
      on = rowOn(
        glyph,
        std.min(d.u32(y / scale), d.u32(GLYPH_ROWS - 1)),
        std.min(d.u32(slotX / scale), d.u32(4)),
      );
    }
  }
  return on;
});

// Same indexing as the docs shader: size.x is rows, size.y is columns,
// numbers are row-major, and the result size is written by invocation (0, 0).
const multiply = tgpu.computeFn({
  in: { gid: d.builtin.globalInvocationId },
  workgroupSize: [WORKGROUP_SIZE, WORKGROUP_SIZE],
})((input) => {
  "use gpu";
  const rows = d.u32(computeLayout.$.firstMatrix.size.x);
  const shared = d.u32(computeLayout.$.firstMatrix.size.y);
  const cols = d.u32(computeLayout.$.secondMatrix.size.y);
  if (input.gid.x < rows && input.gid.y < cols) {
    if (input.gid.x + input.gid.y === d.u32(0)) {
      computeLayout.$.resultMatrix.size = d.vec2f(
        computeLayout.$.firstMatrix.size.x,
        computeLayout.$.secondMatrix.size.y,
      );
    }
    let result = d.f32(0);
    for (let i = d.u32(0); i < shared; i++) {
      const a = i + input.gid.x * shared;
      const b = input.gid.y + i * cols;
      result =
        result + computeLayout.$.firstMatrix.numbers[a] * computeLayout.$.secondMatrix.numbers[b];
    }
    computeLayout.$.resultMatrix.numbers[input.gid.y + input.gid.x * cols] = result;
  }
});

const present = tgpu.fragmentFn({
  in: { uv: d.vec2f },
  out: d.vec4f,
})((input) => {
  "use gpu";
  const width = presentLayout.$.frameSize.x;
  const height = presentLayout.$.frameSize.y;
  const px = input.uv.x * width;
  const py = input.uv.y * height;
  let color = d.vec3f(1, 1, 1);

  const pad = std.min(width, height) * 0.05;
  const contentW = width - pad * 2;
  const contentH = height - pad * 2;
  const sectionGap = contentH * 0.04;
  const sectionH = (contentH - sectionGap * 2) / 3;
  const titleH = sectionH * 0.26;
  const boxH = sectionH - titleH;
  const yIn = py - pad;
  if (yIn >= 0 && yIn < contentH && contentW > 0 && sectionH > 0) {
    const sectionSpan = sectionH + sectionGap;
    const sectionF = std.floor(yIn / sectionSpan);
    const section = std.min(d.u32(sectionF), d.u32(2));
    const localY = yIn - sectionF * sectionSpan;
    const boxX = pad;
    const boxY = pad + sectionF * sectionSpan + titleH;
    const radius = std.min(contentW, boxH) * 0.06;

    if (localY < titleH) {
      const len = presentLayout.$.text.lengths[section];
      const scale = std.min((contentW * 0.72) / (d.f32(len) * 6), titleH * 0.62);
      const totalW = (d.f32(len) * 6 - 1) * scale;
      const totalH = 7 * scale;
      const x = px - (width - totalW) * 0.5;
      const y = py - (boxY - titleH + (titleH - totalH) * 0.5);
      if (scale > 0 && x >= 0 && y >= 0 && x < totalW && y < totalH) {
        const slot = d.u32(x / (scale * 6));
        const slotX = x - d.f32(slot) * scale * 6;
        if (slot < len && slotX < scale * 5) {
          const glyph = presentLayout.$.text.labels[section * d.u32(13) + slot];
          if (
            rowOn(
              glyph,
              std.min(d.u32(y / scale), d.u32(GLYPH_ROWS - 1)),
              std.min(d.u32(slotX / scale), d.u32(4)),
            )
          ) {
            color = d.vec3f(0.12, 0.13, 0.2);
          }
        }
      }
    } else if (localY <= sectionH && inRoundRect(px, py, boxX, boxY, contentW, boxH, radius)) {
      color = d.vec3f(0.922, 0.922, 0.973);
      let rows = presentLayout.$.firstMatrix.size.x;
      let cols = presentLayout.$.firstMatrix.size.y;
      if (section === d.u32(1)) {
        rows = presentLayout.$.secondMatrix.size.x;
        cols = presentLayout.$.secondMatrix.size.y;
      } else if (section === d.u32(2)) {
        rows = presentLayout.$.resultMatrix.size.x;
        cols = presentLayout.$.resultMatrix.size.y;
      }
      const inset = std.min(contentW, boxH) * 0.1;
      const gridW = contentW - inset * 2;
      const gridH = boxH - inset * 2;
      if (rows >= 1 && cols >= 1 && gridW > 0 && gridH > 0) {
        const gap = std.min(gridW, gridH) * 0.045;
        const cellW = (gridW - gap * (cols - 1)) / cols;
        const cellH = (gridH - gap * (rows - 1)) / rows;
        const gx = px - (boxX + inset);
        const gy = py - (boxY + inset);
        if (gx >= 0 && gy >= 0) {
          const strideX = cellW + gap;
          const strideY = cellH + gap;
          const colF = std.floor(gx / strideX);
          const rowF = std.floor(gy / strideY);
          const colLocal = gx - colF * strideX;
          const rowLocal = gy - rowF * strideY;
          if (colF < cols && rowF < rows && colLocal <= cellW && rowLocal <= cellH) {
            const index = d.u32(rowF) * d.u32(cols) + d.u32(colF);
            let value = d.f32(0);
            if (section === d.u32(0)) value = presentLayout.$.firstMatrix.numbers[index];
            else if (section === d.u32(1)) value = presentLayout.$.secondMatrix.numbers[index];
            else value = presentLayout.$.resultMatrix.numbers[index];
            if (digitInk(d.u32(value + 0.5), colLocal, rowLocal, cellW, cellH)) {
              color = d.vec3f(0.12, 0.13, 0.2);
            }
          }
        }
      }
    }
  }

  return d.vec4f(color, 1);
});

function createMatrix(rows: number, cols: number): number[] {
  return Array.from({ length: rows * cols }, () => Math.floor(Math.random() * 10));
}

function asMatrix(rows: number, cols: number, values: readonly number[]) {
  return {
    size: d.vec2f(rows, cols),
    numbers: Array.from({ length: CELLS }, (_, index) => values[index] ?? 0),
  };
}

export async function startMatrixMultiplication(
  region: GpuRegion,
): Promise<MatrixMultiplicationProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  // Control defaults from the docs page: a 3×4 matrix times a 4×2 matrix.
  const DEFAULT_ROWS = 3;
  const DEFAULT_SHARED = 4;
  const DEFAULT_COLS = 2;
  let liveRows = DEFAULT_ROWS;
  let liveShared = DEFAULT_SHARED;
  let liveCols = DEFAULT_COLS;
  const firstMatrix = root
    .createBuffer(MatrixStruct, asMatrix(liveRows, liveShared, createMatrix(liveRows, liveShared)))
    .$usage("storage");
  const secondMatrix = root
    .createBuffer(MatrixStruct, asMatrix(liveShared, liveCols, createMatrix(liveShared, liveCols)))
    .$usage("storage");
  const resultMatrix = root.createBuffer(MatrixStruct, asMatrix(0, 0, [])).$usage("storage");
  const text = root
    .createBuffer(TextStruct, {
      lengths: [12, 13, 13],
      labels: LABELS,
      rows: fontRows(FONT),
    })
    .$usage("storage");
  const frameSize = root.createUniform(d.vec2f);

  const computePipeline = root.createComputePipeline({ compute: multiply });
  const presentPipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: present,
    targets: { format },
  });
  const computeBindGroup = root.createBindGroup(computeLayout, {
    firstMatrix,
    secondMatrix,
    resultMatrix,
  });
  const presentBindGroup = root.createBindGroup(presentLayout, {
    firstMatrix,
    secondMatrix,
    resultMatrix,
    text,
    frameSize: frameSize.buffer,
  });

  let disposed = false;
  let appliedSeed = -1;
  let appliedRows = liveRows;
  let appliedShared = liveShared;
  let appliedCols = liveCols;
  const readNum = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: number,
  ): number => {
    const value = values[path];
    return typeof value === "number" && Number.isFinite(value) ? value : fallback;
  };
  const refreshInputs = (): void => {
    firstMatrix.write(asMatrix(liveRows, liveShared, createMatrix(liveRows, liveShared)));
    secondMatrix.write(asMatrix(liveShared, liveCols, createMatrix(liveShared, liveCols)));
    resultMatrix.write(asMatrix(liveRows, liveCols, []));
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
    kind: "matmul",
    tune(values) {
      liveRows = Math.max(
        1,
        Math.min(MAX_MATRIX_SIZE, Math.round(readNum(values, "firstRows", DEFAULT_ROWS))),
      );
      liveShared = Math.max(
        1,
        Math.min(MAX_MATRIX_SIZE, Math.round(readNum(values, "innerCols", DEFAULT_SHARED))),
      );
      liveCols = Math.max(
        1,
        Math.min(MAX_MATRIX_SIZE, Math.round(readNum(values, "secondCols", DEFAULT_COLS))),
      );
      const seed = Math.round(readNum(values, "seed", 0));
      if (
        seed !== appliedSeed ||
        liveRows !== appliedRows ||
        liveShared !== appliedShared ||
        liveCols !== appliedCols
      ) {
        appliedSeed = seed;
        appliedRows = liveRows;
        appliedShared = liveShared;
        appliedCols = liveCols;
        refreshInputs();
      }
    },
    frame(seconds) {
      if (disposed) return;
      void seconds;
      const width = Math.max(1, region.pixelWidth);
      const height = Math.max(1, region.pixelHeight);
      frameSize.write(d.vec2f(width, height));
      computePipeline
        .with(computeBindGroup)
        .dispatchWorkgroups(
          Math.ceil(liveRows / WORKGROUP_SIZE),
          Math.ceil(liveCols / WORKGROUP_SIZE),
        );
      presentPipeline
        .with(presentBindGroup)
        .withColorAttachment({
          view: context,
          clearValue: [1, 1, 1, 1],
          loadOp: "clear",
          storeOp: "store",
        })
        .draw(3);
    },
  };
}
