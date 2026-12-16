// Ordered-dither threshold maps, same construction as dithercn `lib/dither/matrices.ts`.
import { BLUE_NOISE_64_BASE64 } from "./blue-noise.ts";

export type DitherMatrix = "bayer2" | "bayer4" | "bayer8" | "blue-noise";

export const DITHER_MATRICES: readonly DitherMatrix[] = [
  "bayer2",
  "bayer4",
  "bayer8",
  "blue-noise",
];

export type ThresholdMap = {
  readonly size: number;
  readonly steps: number;
  readonly ranks: Uint8Array;
  readonly thresholds: Float32Array;
};

const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

export function decodeBase64(ascii: string): Uint8Array {
  const clean = ascii.replace(/[^A-Za-z0-9+/=]/g, "");
  const digit = (ch: string): number => (ch === "=" ? 0 : Math.max(0, ALPHABET.indexOf(ch)));
  const out = new Uint8Array((clean.length * 3) >> 2);
  let o = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const n =
      (digit(clean[i] ?? "=") << 18) |
      (digit(clean[i + 1] ?? "=") << 12) |
      (digit(clean[i + 2] ?? "=") << 6) |
      digit(clean[i + 3] ?? "=");
    out[o++] = (n >> 16) & 255;
    if ((clean[i + 2] ?? "=") !== "=") out[o++] = (n >> 8) & 255;
    if ((clean[i + 3] ?? "=") !== "=") out[o++] = n & 255;
  }
  return out.subarray(0, o);
}

function fromRanks(size: number, ranks: Uint8Array, steps: number): ThresholdMap {
  return {
    size,
    steps,
    ranks,
    thresholds: Float32Array.from(ranks, (rank) => (rank + 0.5) / steps),
  };
}

/** Bayer ranks: interleave bits of (x xor y) and y, least significant first. */
export function bayerRanks(size: number): Uint8Array {
  const ranks = new Uint8Array(size * size);
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      let rank = 0;
      for (let bit = 1; bit < size; bit *= 2) {
        const xBit = Math.floor(x / bit) % 2;
        const yBit = Math.floor(y / bit) % 2;
        rank = rank * 4 + 2 * ((xBit + yBit) % 2) + yBit;
      }
      ranks[y * size + x] = rank;
    }
  }
  return ranks;
}

export const BAYER_2: ThresholdMap = fromRanks(2, bayerRanks(2), 4);
export const BAYER_4: ThresholdMap = fromRanks(4, bayerRanks(4), 16);
export const BAYER_8: ThresholdMap = fromRanks(8, bayerRanks(8), 64);
export const BLUE_NOISE_64: ThresholdMap = fromRanks(64, decodeBase64(BLUE_NOISE_64_BASE64), 256);

export function getThresholdMap(matrix: DitherMatrix): ThresholdMap {
  switch (matrix) {
    case "bayer2":
      return BAYER_2;
    case "bayer4":
      return BAYER_4;
    case "bayer8":
      return BAYER_8;
    case "blue-noise":
      return BLUE_NOISE_64;
  }
}

export function matrixIndex(matrix: DitherMatrix): number {
  switch (matrix) {
    case "bayer2":
      return 0;
    case "bayer4":
      return 1;
    case "bayer8":
      return 2;
    case "blue-noise":
      return 3;
  }
}
