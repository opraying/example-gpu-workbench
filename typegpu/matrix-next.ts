// Tiled matrix multiplication, from `algorithms/matrix-next`.
//
// The docs page multiplies two integer matrices and paints them as three HTML
// grids. The control defaults are a 3×4 matrix times a 4×2 matrix, strategy
// `gpu-optimized` (16×16 tiles in workgroup memory). There is no DOM here, so
// those grids are drawn into the region: side by side when the region is wide,
// stacked when it is tall, matching the page's responsive layout. JavaScript
// only uploads the same random 0–9 inputs. The product is the compute dispatch.

import tgpu, { common, d, std } from "@verx/typegpu";
import type { GpuRegion } from "@verx/webgpu";

export interface MatrixNextProgram {
  frame(seconds: number): void;
  tune(values: Readonly<Record<string, unknown>>): void;
  readonly kind: "matmul-next";
  dispose(): void;
}

const TILE_SIZE = 16;
const CAPACITY = TILE_SIZE * TILE_SIZE;
const GLYPH_COUNT = 26;
const GLYPH_ROWS = 7;

/** Control defaults: `#1 rows`, `#1 columns`, `#2 columns`. */
const FIRST_ROWS = 3;
const FIRST_COLS = 4;
const SECOND_COLS = 2;

const MatrixInfo = d.struct({
  firstRowCount: d.u32,
  firstColumnCount: d.u32,
  secondColumnCount: d.u32,
});

const MatrixData = d.arrayOf(d.i32, CAPACITY);

const computeLayout = tgpu.bindGroupLayout({
  firstMatrix: { storage: MatrixData, access: "readonly" },
  secondMatrix: { storage: MatrixData, access: "readonly" },
  resultMatrix: { storage: MatrixData, access: "mutable" },
  dimensions: { uniform: MatrixInfo },
});

// Bitmap font for the three labels and the cell digits. Storage, not
// `tgpu.const`: a const array is lowered to a Metal global constructor, which
// a compute module cannot have. The multiply shader does not bind this.
const TextStruct = d.struct({
  lengths: d.arrayOf(d.u32, 3),
  labels: d.arrayOf(d.u32, 39),
  rows: d.arrayOf(d.u32, GLYPH_COUNT * GLYPH_ROWS * 5),
});

const presentLayout = tgpu.bindGroupLayout({
  firstMatrix: { storage: MatrixData, access: "readonly" },
  secondMatrix: { storage: MatrixData, access: "readonly" },
  resultMatrix: { storage: MatrixData, access: "readonly" },
  dimensions: { uniform: MatrixInfo },
  text: { storage: TextStruct, access: "readonly" },
  frameSize: { uniform: d.vec2f },
});

const tileA = tgpu.workgroupVar(d.arrayOf(d.i32, TILE_SIZE ** 2));
const tileB = tgpu.workgroupVar(d.arrayOf(d.i32, TILE_SIZE ** 2));

const getIndex = tgpu.fn(
  [d.u32, d.u32, d.u32],
  d.u32,
)((row, col, columns) => {
  "use gpu";
  return col + row * columns;
});

const getTileIndex = tgpu.fn(
  [d.u32, d.u32],
  d.u32,
)((row, col) => {
  "use gpu";
  return col + row * TILE_SIZE;
});

// Shared-memory tiled multiply. Same kernel as the docs' `gpu-optimized` path.
const computeSharedMemory = tgpu.computeFn({
  workgroupSize: [TILE_SIZE, TILE_SIZE],
  in: {
    lid: d.builtin.localInvocationId,
    wid: d.builtin.workgroupId,
  },
})((input) => {
  "use gpu";
  const dimensions = computeLayout.$.dimensions;
  const numTiles = d.u32((dimensions.firstColumnCount + TILE_SIZE - 1) / TILE_SIZE);

  const globalRow = input.wid.x * TILE_SIZE + input.lid.x;
  const globalCol = input.wid.y * TILE_SIZE + input.lid.y;
  const localRow = input.lid.x;
  const localCol = input.lid.y;
  const tileIdx = getTileIndex(localRow, localCol);

  let accumulatedResult = d.i32(0);

  for (let tileIndex = d.u32(0); tileIndex < numTiles; tileIndex++) {
    const matrixACol = tileIndex * TILE_SIZE + localCol;
    let valueA = d.i32(0);

    if (globalRow < dimensions.firstRowCount && matrixACol < dimensions.firstColumnCount) {
      const indexA = getIndex(globalRow, matrixACol, dimensions.firstColumnCount);
      valueA = computeLayout.$.firstMatrix[indexA];
    }
    tileA.$[tileIdx] = valueA;

    const matrixBRow = tileIndex * TILE_SIZE + localRow;
    let valueB = d.i32(0);

    if (matrixBRow < dimensions.firstColumnCount && globalCol < dimensions.secondColumnCount) {
      const indexB = getIndex(matrixBRow, globalCol, dimensions.secondColumnCount);
      valueB = computeLayout.$.secondMatrix[indexB];
    }
    tileB.$[tileIdx] = valueB;

    std.workgroupBarrier();

    const effectiveTileSize = std.min(
      TILE_SIZE,
      dimensions.firstColumnCount - tileIndex * TILE_SIZE,
    );

    for (let k = d.u32(0); k < effectiveTileSize; k++) {
      const tileAElement = tileA.$[getTileIndex(localRow, k)];
      const tileBElement = tileB.$[getTileIndex(k, localCol)];
      accumulatedResult += tileAElement * tileBElement;
    }

    std.workgroupBarrier();
  }

  if (globalRow < dimensions.firstRowCount && globalCol < dimensions.secondColumnCount) {
    const outputIndex = getIndex(globalRow, globalCol, dimensions.secondColumnCount);
    computeLayout.$.resultMatrix[outputIndex] = accumulatedResult;
  }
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

// "first matrix", "second matrix", "result matrix". 13 slots each; the first
// label is 12 glyphs and the last slot is padding.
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
// of the default matrices fits in three (at most 4 × 9 × 9).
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
  // The docs grid is three columns until the page gets narrow, then one.
  const wide = width >= height;
  const panelCols = std.select(d.f32(1), d.f32(3), wide);
  const panelRows = std.select(d.f32(3), d.f32(1), wide);
  const gap = std.min(contentW, contentH) * 0.045;
  const panelW = (contentW - gap * (panelCols - 1)) / panelCols;
  const panelH = (contentH - gap * (panelRows - 1)) / panelRows;
  const xIn = px - pad;
  const yIn = py - pad;

  if (xIn >= 0 && yIn >= 0 && xIn < contentW && yIn < contentH && panelW > 1 && panelH > 1) {
    const spanX = panelW + gap;
    const spanY = panelH + gap;
    const panelColF = std.floor(xIn / spanX);
    const panelRowF = std.floor(yIn / spanY);
    const localX = xIn - panelColF * spanX;
    const localY = yIn - panelRowF * spanY;
    if (panelColF < panelCols && panelRowF < panelRows && localX <= panelW && localY <= panelH) {
      const section = d.u32(panelRowF) * d.u32(panelCols) + d.u32(panelColF);
      const originX = pad + panelColF * spanX;
      const originY = pad + panelRowF * spanY;
      const titleH = panelH * 0.2;
      const boxH = panelH - titleH;
      const boxY = originY + titleH;
      const radius = std.min(panelW, boxH) * 0.06;

      if (localY < titleH) {
        const len = presentLayout.$.text.lengths[section];
        const scale = std.min((panelW * 0.9) / (d.f32(len) * 6 - 1), titleH * 0.62);
        const totalW = (d.f32(len) * 6 - 1) * scale;
        const totalH = 7 * scale;
        const x = px - (originX + (panelW - totalW) * 0.5);
        const y = py - (originY + (titleH - totalH) * 0.5);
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
              color = d.vec3f(0.129, 0.145, 0.161);
            }
          }
        }
      } else if (inRoundRect(px, py, originX, boxY, panelW, boxH, radius)) {
        color = d.vec3f(0.973, 0.976, 0.98);
        const dims = presentLayout.$.dimensions;
        let rowsU = dims.firstRowCount;
        let colsU = dims.firstColumnCount;
        if (section === d.u32(1)) {
          rowsU = dims.firstColumnCount;
          colsU = dims.secondColumnCount;
        } else if (section === d.u32(2)) {
          rowsU = dims.firstRowCount;
          colsU = dims.secondColumnCount;
        }
        const rows = d.f32(rowsU);
        const cols = d.f32(colsU);
        const inset = std.min(panelW, boxH) * 0.1;
        const gridW = panelW - inset * 2;
        const gridH = boxH - inset * 2;
        if (rows >= 1 && cols >= 1 && gridW > 0 && gridH > 0) {
          const cellGap = std.min(gridW, gridH) * 0.045;
          const cellW = (gridW - cellGap * (cols - 1)) / cols;
          const cellH = (gridH - cellGap * (rows - 1)) / rows;
          const gx = px - (originX + inset);
          const gy = py - (boxY + inset);
          if (gx >= 0 && gy >= 0) {
            const strideX = cellW + cellGap;
            const strideY = cellH + cellGap;
            const colF = std.floor(gx / strideX);
            const rowF = std.floor(gy / strideY);
            const colLocal = gx - colF * strideX;
            const rowLocal = gy - rowF * strideY;
            if (colF < cols && rowF < rows && colLocal <= cellW && rowLocal <= cellH) {
              color = d.vec3f(1, 1, 1);
              let stride = dims.firstColumnCount;
              if (section !== d.u32(0)) stride = dims.secondColumnCount;
              const index = d.u32(rowF) * stride + d.u32(colF);
              let value = presentLayout.$.firstMatrix[index];
              if (section === d.u32(1)) value = presentLayout.$.secondMatrix[index];
              else if (section === d.u32(2)) value = presentLayout.$.resultMatrix[index];
              if (digitInk(d.u32(value), colLocal, rowLocal, cellW, cellH)) {
                color = d.vec3f(0.129, 0.145, 0.161);
              }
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

function pack(values: readonly number[]): number[] {
  return Array.from({ length: CAPACITY }, (_, index) => values[index] ?? 0);
}

export async function startMatrixNext(region: GpuRegion): Promise<MatrixNextProgram> {
  const root = await tgpu.init();
  const context = root.configureContext({ canvas: region as never });
  const format = (
    navigator as unknown as { gpu: { getPreferredCanvasFormat(): GPUTextureFormat } }
  ).gpu.getPreferredCanvasFormat();

  let liveRows = FIRST_ROWS;
  let liveCols = FIRST_COLS;
  let liveSecondCols = SECOND_COLS;
  const dimensions = root
    .createBuffer(MatrixInfo, {
      firstRowCount: liveRows,
      firstColumnCount: liveCols,
      secondColumnCount: liveSecondCols,
    })
    .$usage("uniform");
  const firstMatrix = root
    .createBuffer(MatrixData, pack(createMatrix(liveRows, liveCols)))
    .$usage("storage");
  const secondMatrix = root
    .createBuffer(MatrixData, pack(createMatrix(liveCols, liveSecondCols)))
    .$usage("storage");
  const resultMatrix = root.createBuffer(MatrixData, pack([])).$usage("storage");
  const text = root
    .createBuffer(TextStruct, {
      lengths: [12, 13, 13],
      labels: LABELS,
      rows: fontRows(FONT),
    })
    .$usage("storage");
  const frameSize = root.createUniform(d.vec2f);

  const computePipeline = root.createComputePipeline({ compute: computeSharedMemory });
  const presentPipeline = root.createRenderPipeline({
    vertex: common.fullScreenTriangle,
    fragment: present,
    targets: { format },
  });
  const computeBindGroup = root.createBindGroup(computeLayout, {
    firstMatrix,
    secondMatrix,
    resultMatrix,
    dimensions,
  });
  const presentBindGroup = root.createBindGroup(presentLayout, {
    firstMatrix,
    secondMatrix,
    resultMatrix,
    dimensions,
    text,
    frameSize: frameSize.buffer,
  });

  let disposed = false;
  let appliedSeed = -1;
  let appliedRows = liveRows;
  let appliedCols = liveCols;
  let appliedSecondCols = liveSecondCols;
  const MAX_DIM = 6;
  const readNum = (
    values: Readonly<Record<string, unknown>>,
    path: string,
    fallback: number,
  ): number => {
    const value = values[path];
    return typeof value === "number" && Number.isFinite(value) ? value : fallback;
  };
  const refreshInputs = (): void => {
    dimensions.write({
      firstRowCount: liveRows,
      firstColumnCount: liveCols,
      secondColumnCount: liveSecondCols,
    });
    firstMatrix.write(pack(createMatrix(liveRows, liveCols)));
    secondMatrix.write(pack(createMatrix(liveCols, liveSecondCols)));
    resultMatrix.write(pack([]));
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
    kind: "matmul-next",
    tune(values) {
      liveRows = Math.max(
        1,
        Math.min(MAX_DIM, Math.round(readNum(values, "firstRows", FIRST_ROWS))),
      );
      liveCols = Math.max(
        1,
        Math.min(MAX_DIM, Math.round(readNum(values, "firstCols", FIRST_COLS))),
      );
      liveSecondCols = Math.max(
        1,
        Math.min(MAX_DIM, Math.round(readNum(values, "secondCols", SECOND_COLS))),
      );
      const seed = Math.round(readNum(values, "seed", 0));
      if (
        seed !== appliedSeed ||
        liveRows !== appliedRows ||
        liveCols !== appliedCols ||
        liveSecondCols !== appliedSecondCols
      ) {
        appliedSeed = seed;
        appliedRows = liveRows;
        appliedCols = liveCols;
        appliedSecondCols = liveSecondCols;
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
        .dispatchWorkgroups(Math.ceil(liveRows / TILE_SIZE), Math.ceil(liveSecondCols / TILE_SIZE));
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
