// 5x7 bitmap glyphs for dither text fields. ASCII codes in 8 slots.
// TGSL: no `let` stores — TypeGPU drops the assignment and emits a forbidden statement.

import tgpu, { d, std } from "@verx/typegpu";

export const COPY_SLOTS = 8;
const SPACE = 32;

export function encodeCopy(text: string): number[] {
  const codes = [SPACE, SPACE, SPACE, SPACE, SPACE, SPACE, SPACE, SPACE];
  const n = Math.min(text.length, COPY_SLOTS);
  for (let i = 0; i < n; i++) {
    const c = text.charCodeAt(i);
    if (c >= 97 && c <= 122) codes[i] = c - 32;
    else if ((c >= 48 && c <= 57) || (c >= 65 && c <= 90) || c === SPACE) codes[i] = c;
    else codes[i] = SPACE;
  }
  return codes;
}

export function packCodes(text: string): number[] {
  return encodeCopy(text);
}

const span = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((a, lo, hi) => {
  "use gpu";
  return std.step(lo, a) * std.step(a, hi);
});

const pickRow = tgpu.fn(
  [d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32, d.f32],
  d.f32,
)((r0, r1, r2, r3, r4, r5, r6, gy) => {
  "use gpu";
  const a = std.select(r0, r1, gy > 0.5);
  const b = std.select(a, r2, gy > 1.5);
  const c = std.select(b, r3, gy > 2.5);
  const e = std.select(c, r4, gy > 3.5);
  const f = std.select(e, r5, gy > 4.5);
  return std.select(f, r6, gy > 5.5);
});

const digitRow = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((digit, gy) => {
  "use gpu";
  const row0 = pickRow(14, 17, 17, 17, 17, 17, 14, gy);
  const row1 = pickRow(4, 12, 4, 4, 4, 4, 14, gy);
  const row2 = pickRow(14, 17, 1, 6, 8, 16, 31, gy);
  const row3 = pickRow(14, 17, 1, 14, 1, 17, 14, gy);
  const row4 = pickRow(17, 17, 17, 31, 1, 1, 1, gy);
  const row5 = pickRow(31, 16, 16, 30, 1, 17, 14, gy);
  const row6 = pickRow(14, 16, 16, 30, 17, 17, 14, gy);
  const row7 = pickRow(31, 1, 2, 4, 8, 8, 8, gy);
  const row8 = pickRow(14, 17, 17, 14, 17, 17, 14, gy);
  const row9 = pickRow(14, 17, 17, 15, 1, 17, 14, gy);
  const a = std.select(row0, row1, digit > 0.5);
  const b = std.select(a, row2, digit > 1.5);
  const c = std.select(b, row3, digit > 2.5);
  const e = std.select(c, row4, digit > 3.5);
  const f = std.select(e, row5, digit > 4.5);
  const g = std.select(f, row6, digit > 5.5);
  const h = std.select(g, row7, digit > 6.5);
  const i = std.select(h, row8, digit > 7.5);
  return std.select(i, row9, digit > 8.5);
});

const letterRowLow = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((letter, gy) => {
  "use gpu";
  const rowA = pickRow(14, 17, 17, 31, 17, 17, 17, gy);
  const rowB = pickRow(30, 17, 17, 30, 17, 17, 30, gy);
  const rowC = pickRow(14, 17, 16, 16, 16, 17, 14, gy);
  const rowD = pickRow(30, 17, 17, 17, 17, 17, 30, gy);
  const rowE = pickRow(31, 16, 16, 30, 16, 16, 31, gy);
  const rowF = pickRow(31, 16, 16, 30, 16, 16, 16, gy);
  const rowG = pickRow(14, 17, 16, 23, 17, 17, 14, gy);
  const rowH = pickRow(17, 17, 17, 31, 17, 17, 17, gy);
  const rowI = pickRow(14, 4, 4, 4, 4, 4, 14, gy);
  const rowJ = pickRow(7, 2, 2, 2, 2, 18, 12, gy);
  const rowK = pickRow(17, 18, 20, 24, 20, 18, 17, gy);
  const rowL = pickRow(16, 16, 16, 16, 16, 16, 31, gy);
  const rowM = pickRow(17, 27, 21, 21, 17, 17, 17, gy);
  const a = std.select(rowA, rowB, letter > 0.5);
  const b = std.select(a, rowC, letter > 1.5);
  const c = std.select(b, rowD, letter > 2.5);
  const e = std.select(c, rowE, letter > 3.5);
  const f = std.select(e, rowF, letter > 4.5);
  const g = std.select(f, rowG, letter > 5.5);
  const h = std.select(g, rowH, letter > 6.5);
  const i = std.select(h, rowI, letter > 7.5);
  const j = std.select(i, rowJ, letter > 8.5);
  const k = std.select(j, rowK, letter > 9.5);
  const l = std.select(k, rowL, letter > 10.5);
  return std.select(l, rowM, letter > 11.5);
});

const letterRowHigh = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((letter, gy) => {
  "use gpu";
  const rowN = pickRow(17, 25, 21, 19, 17, 17, 17, gy);
  const rowO = pickRow(14, 17, 17, 17, 17, 17, 14, gy);
  const rowP = pickRow(30, 17, 17, 30, 16, 16, 16, gy);
  const rowQ = pickRow(14, 17, 17, 17, 21, 18, 13, gy);
  const rowR = pickRow(30, 17, 17, 30, 20, 18, 17, gy);
  const rowS = pickRow(14, 17, 16, 14, 1, 17, 14, gy);
  const rowT = pickRow(31, 4, 4, 4, 4, 4, 4, gy);
  const rowU = pickRow(17, 17, 17, 17, 17, 17, 14, gy);
  const rowV = pickRow(17, 17, 17, 17, 17, 10, 4, gy);
  const rowW = pickRow(17, 17, 17, 21, 21, 21, 10, gy);
  const rowX = pickRow(17, 17, 10, 4, 10, 17, 17, gy);
  const rowY = pickRow(17, 17, 10, 4, 4, 4, 4, gy);
  const rowZ = pickRow(31, 1, 2, 4, 8, 16, 31, gy);
  const a = std.select(rowN, rowO, letter > 0.5);
  const b = std.select(a, rowP, letter > 1.5);
  const c = std.select(b, rowQ, letter > 2.5);
  const e = std.select(c, rowR, letter > 3.5);
  const f = std.select(e, rowS, letter > 4.5);
  const g = std.select(f, rowT, letter > 5.5);
  const h = std.select(g, rowU, letter > 6.5);
  const i = std.select(h, rowV, letter > 7.5);
  const j = std.select(i, rowW, letter > 8.5);
  const k = std.select(j, rowX, letter > 9.5);
  const l = std.select(k, rowY, letter > 10.5);
  return std.select(l, rowZ, letter > 11.5);
});

const glyphRow = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((code, gy) => {
  "use gpu";
  const digits = digitRow(code - 48, gy);
  const low = letterRowLow(code - 65, gy);
  const high = letterRowHigh(code - 78, gy);
  const letters = std.select(low, high, code > 77.5);
  const fromDigit = std.select(0, digits, code > 47.5);
  const clippedDigit = std.select(fromDigit, 0, code > 57.5);
  const fromLetter = std.select(0, letters, code > 64.5);
  const clippedLetter = std.select(fromLetter, 0, code > 90.5);
  return std.max(clippedDigit, clippedLetter);
});

const rowBit = tgpu.fn(
  [d.f32, d.f32],
  d.f32,
)((row, gx) => {
  "use gpu";
  const shift = std.pow(d.f32(2), d.f32(4) - gx);
  return std.step(0.5, std.mod(std.floor(row / shift + 0.001), 2));
});

export const glyphBit = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((code, gx, gy) => {
  "use gpu";
  const ix = std.floor(gx + 0.0001);
  const iy = std.floor(gy + 0.0001);
  return rowBit(glyphRow(code, iy), ix) * span(ix, 0, 4) * span(iy, 0, 6);
});
