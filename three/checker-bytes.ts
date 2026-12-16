// The 64×64 checker PNG, embedded so a native guest can decode it.
//
// The host loads a pak into the surface (`host_native_load_pak`) but never
// publishes `globalThis.__pak`, so `createImageBitmap({ pak })` throws
// "pak: missing key". The web build imports `checker.png`; this copy is
// what the native path decodes.

export const CHECKER_PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAe0lEQVR42u3boREAIRAEQSJZTf5RoNFo0vg35HDieqsmgfY7vuYbAN5OUlLWLAkAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAegJknpLuTkkAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA0BPAe7zpfnJTufKkWXT6AAAAAElFTkSuQmCC";

export function checkerPngBytes(): Uint8Array {
  const raw = globalThis.atob(CHECKER_PNG_BASE64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
  return bytes;
}
