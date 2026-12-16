import { describe, expect, test } from "@effect/vitest";
import { createImageBitmap } from "@verx/webgpu";
import { CHECKER_PNG_BASE64, checkerPngBytes } from "../three/checker-bytes.ts";
import { loadPakImage, pakAvailable } from "../three/pak-image.ts";

const RGBA = Symbol.for("holt.imageBitmap.rgba");

describe("embedded checker PNG", () => {
  test("the base64 is the 64x64 checker and decodes to two colours", async () => {
    const bytes = checkerPngBytes();
    expect(bytes.length).toBeGreaterThan(8);
    expect(Array.from(bytes.slice(0, 8))).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
    expect(btoa(String.fromCharCode(...bytes))).toBe(CHECKER_PNG_BASE64);

    const bitmap = await createImageBitmap(bytes);
    expect([bitmap.width, bitmap.height]).toEqual([64, 64]);
    const rgba = (bitmap as unknown as { [RGBA]?: Uint8Array })[RGBA];
    expect(rgba).toBeInstanceOf(Uint8Array);
    const at = (x: number, y: number): number[] =>
      Array.from(rgba!.slice((y * 64 + x) * 4, (y * 64 + x) * 4 + 3));
    const red = at(16, 16);
    const green = at(48, 16);
    const blue = at(16, 48);
    const yellow = at(48, 48);
    expect(new Set([red, green, blue, yellow].map((c) => c.join(","))).size).toBe(4);
    expect(at(0, 0)).toEqual([255, 255, 255]);
    bitmap.close();
  });

  test("without a pak the loader decodes the embedded bytes", async () => {
    expect(pakAvailable()).toBe(false);
    const image = await loadPakImage("image:checker");
    expect([image.width, image.height]).toEqual([64, 64]);
    image.close();
    await expect(loadPakImage("image:other")).rejects.toThrow(/no embedded bytes/);
  });
});
