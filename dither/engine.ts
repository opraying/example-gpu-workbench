// Shared TGSL helpers for dithercn field ports.
//
// TGSL: do not reassign `let` inside `"use gpu"` — TypeGPU drops the store
// and emits the RHS as a forbidden WGSL expression statement. Unroll into consts.

import tgpu, { d, std } from "@verx/typegpu";
import { getThresholdMap, type DitherMatrix } from "./matrices.ts";

export const hash21 = tgpu.fn(
  [d.vec2f],
  d.f32,
)((p) => {
  "use gpu";
  const q = std.fract(p * d.vec2f(123.34, 456.21));
  const h = std.dot(q, q + 45.32);
  const n = q + h;
  return std.fract(n.x * n.y);
});

export const valueNoise = tgpu.fn(
  [d.vec2f],
  d.f32,
)((p) => {
  "use gpu";
  const i = std.floor(p);
  const f = std.fract(p);
  const u = f * f * (3 - f * 2);
  const a = hash21(i);
  const b = hash21(i + d.vec2f(1, 0));
  const c = hash21(i + d.vec2f(0, 1));
  const e = hash21(i + d.vec2f(1, 1));
  return std.mix(std.mix(a, b, u.x), std.mix(c, e, u.x), u.y);
});

export const warp = tgpu.fn(
  [d.vec2f],
  d.vec2f,
)((p) => {
  "use gpu";
  return d.vec2f(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8) * 2.02 + d.vec2f(11.3, 4.7);
});

export const fbm = tgpu.fn(
  [d.vec2f],
  d.f32,
)((p0) => {
  "use gpu";
  const n0 = 0.5 * valueNoise(p0);
  const p1 = warp(p0);
  const n1 = 0.25 * valueNoise(p1);
  const p2 = warp(p1);
  const n2 = 0.125 * valueNoise(p2);
  const p3 = warp(p2);
  const n3 = 0.0625 * valueNoise(p3);
  return std.clamp(n0 + n1 + n2 + n3, 0, 1);
});

const bayerStep = tgpu.fn(
  [d.u32, d.u32, d.u32, d.u32, d.u32],
  d.u32,
)((size, x, y, rank, bit) => {
  "use gpu";
  const xBit = (x / bit) % d.u32(2);
  const yBit = (y / bit) % d.u32(2);
  const grown = rank * 4 + 2 * ((xBit + yBit) % 2) + yBit;
  return std.select(rank, grown, bit < size);
});

export const bayerThreshold = tgpu.fn(
  [d.u32, d.u32, d.u32],
  d.f32,
)((size, x, y) => {
  "use gpu";
  const r0 = bayerStep(size, x, y, 0, 1);
  const r1 = bayerStep(size, x, y, r0, 2);
  const r2 = bayerStep(size, x, y, r1, 4);
  const steps = size * size;
  return (d.f32(r2) + 0.5) / d.f32(steps);
});

export const pickThreshold = tgpu.fn(
  [d.f32, d.u32, d.u32, d.f32],
  d.f32,
)((matrix, mx, my, blueSample) => {
  "use gpu";
  const t2 = bayerThreshold(2, mx, my);
  const t4 = bayerThreshold(4, mx, my);
  const t8 = bayerThreshold(8, mx, my);
  const tMid = std.select(blueSample, t8, matrix < 2.5);
  const tLow = std.select(t4, t2, matrix < 0.5);
  return std.select(tMid, tLow, matrix < 1.5);
});

export const quantise = tgpu.fn(
  [d.f32, d.f32, d.f32],
  d.f32,
)((tone, threshold, levels) => {
  "use gpu";
  const steps = std.max(levels, 2) - 1;
  const quant = std.floor(std.clamp(tone, 0, 1) * steps + 0.5) / steps;
  return std.step(threshold, quant);
});

export function matrixLevels(matrix: DitherMatrix): number {
  return getThresholdMap(matrix).steps;
}

export function num(
  values: Readonly<Record<string, unknown>>,
  path: string,
  fallback: number,
): number {
  const value = values[path];
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

export function str(
  values: Readonly<Record<string, unknown>>,
  path: string,
  fallback: string,
): string {
  const value = values[path];
  return typeof value === "string" ? value : fallback;
}

export function bool(
  values: Readonly<Record<string, unknown>>,
  path: string,
  fallback: boolean,
): boolean {
  const value = values[path];
  return typeof value === "boolean" ? value : fallback;
}
