import { describe, expect, it } from "@effect/vitest";
import { bayerRanks, BLUE_NOISE_64, decodeBase64, getThresholdMap } from "../dither/matrices.ts";
import { BLUE_NOISE_64_BASE64 } from "../dither/blue-noise.ts";

describe("dither matrices", () => {
  it("matches dithercn Bayer 2×2 ranks", () => {
    expect([...bayerRanks(2)]).toEqual([0, 2, 3, 1]);
  });

  it("puts thresholds halfway between steps", () => {
    const map = getThresholdMap("bayer4");
    expect(map.size).toBe(4);
    expect(map.steps).toBe(16);
    expect(map.thresholds[0]).toBeCloseTo(0.5 / 16);
    expect(map.thresholds[map.ranks.indexOf(15)]).toBeCloseTo(15.5 / 16);
  });

  it("decodes the 64×64 blue-noise map", () => {
    const ranks = decodeBase64(BLUE_NOISE_64_BASE64);
    expect(ranks.length).toBe(64 * 64);
    expect(BLUE_NOISE_64.size).toBe(64);
    expect(BLUE_NOISE_64.steps).toBe(256);
    expect(BLUE_NOISE_64.ranks.length).toBe(64 * 64);
  });
});
