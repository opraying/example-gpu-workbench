// A three.js image source.
//
// three.js uploads a texture by calling `queue.copyExternalImageToTexture`
// with `texture.image`. `createImageBitmap` decodes a PNG into the bitmap
// shape that copy accepts, so the upload never goes through a DOM image
// element.
//
// On the web the PNG is the pak entry `image:checker`. A native host loads
// that pak into the surface (`host_native_load_pak`) but never sets
// `globalThis.__pak`, so the pak read throws "pak: missing key". The native
// path decodes the same PNG from the bytes embedded in `checker-bytes.ts`.

import { createImageBitmap } from "@verx/webgpu";
import { checkerPngBytes } from "./checker-bytes.ts";

export interface PakImage {
  readonly width: number;
  readonly height: number;
  close(): void;
}

/** True when this guest has no pack to read (`globalThis.__pak` is unset). */
export function pakAvailable(): boolean {
  return (globalThis as { __pak?: ArrayBuffer | undefined }).__pak !== undefined;
}

/** Decode the checker PNG. Resolves in the same turn. */
export function loadPakImage(key: string): Promise<PakImage> {
  if (key !== "image:checker") {
    return Promise.reject(new Error(`pak-image: no embedded bytes for ${key}`));
  }
  if (pakAvailable()) return createImageBitmap({ pak: key }) as Promise<PakImage>;
  return createImageBitmap(checkerPngBytes()) as Promise<PakImage>;
}
