// Effects this app mounts. Generated from the vendored shader directories,
// minus the ones that need a capability the guest does not have:
//
//   VideoTexture, WebcamTexture — HTMLVideoElement / importExternalTexture
//   HTMLInCanvas — a 2D canvas capturing DOM
//   Ascii, Text — a 2D canvas measuring and rasterizing glyphs
//   the rest — an rgba16float storage or data texture (ChromaFlow, CursorTrail,
//   CompressionArtifacts, Fog, and the feedback / agent simulations)
//
// `rgba16float` is refused by `context.configure` in guest/webgpu.
// That file is not edited here; these effects stay off the list.

import * as Effects from "@verx/typegpu/shaders/solid";

export interface EffectModule {
  readonly name: string;
  readonly Component: (props: { children?: JSX.Element }) => JSX.Element;
}

const EXCLUDED = new Set<string>([
  "Ascii",
  "Boids",
  "ChromaFlow",
  "CompressionArtifacts",
  "CursorTrail",
  "DataMosh",
  "FloatingParticles",
  "Fog",
  "HTMLInCanvas",
  "InkFlow",
  "MagneticFilings",
  "ParticleField",
  "ParticleFlow",
  "Particles",
  "PixelSort",
  "PixelThrow",
  "ReactionDiffusion",
  "Smoke",
  "SmokeFill",
  "SmokeFlow",
  "Text",
  "TimeTrail",
  "VideoTexture",
  "WebcamTexture",
]);

const modules = Effects as unknown as Record<string, unknown>;

export const ALLOWED: readonly EffectModule[] = Object.keys(modules)
  .filter((name) => name !== "Shader" && name !== "EXCLUDED" && !EXCLUDED.has(name))
  .sort()
  .map((name) => ({
    name,
    Component: modules[name] as EffectModule["Component"],
  }));
