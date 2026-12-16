import type { TrackId } from "./tracks.ts";

/** Fixed gradient classes — no arbitrary CSS, stays inside the utility set. */
const SWATCHES = [
  "bg-gradient-to-br from-sky-700 to-slate-950",
  "bg-gradient-to-br from-cyan-700 to-slate-950",
  "bg-gradient-to-br from-violet-700 to-slate-950",
  "bg-gradient-to-br from-fuchsia-700 to-slate-950",
  "bg-gradient-to-br from-emerald-700 to-slate-950",
  "bg-gradient-to-br from-teal-700 to-slate-950",
  "bg-gradient-to-br from-amber-700 to-slate-950",
  "bg-gradient-to-br from-orange-700 to-slate-950",
  "bg-gradient-to-br from-rose-700 to-slate-950",
  "bg-gradient-to-br from-indigo-700 to-slate-950",
  "bg-gradient-to-br from-blue-800 to-slate-950",
  "bg-gradient-to-br from-purple-800 to-slate-950",
] as const;

type TrackCover = {
  readonly swatch: string;
  readonly badge: string;
  readonly pitch: string;
  readonly bullets: readonly string[];
};

export const TRACK_COVERS: Record<TrackId, TrackCover> = {
  typegpu: {
    swatch: "bg-gradient-to-br from-sky-600 via-sky-900 to-slate-950",
    badge: "PIPELINES",
    pitch: "Author compute and render graphs in TypeScript, then present them in a GPUView region.",
    bullets: [
      "40+ scene ports from TypeGPU docs and lab samples",
      "Grouped by basics, rendering, simulation, geometry, algorithms",
      "Fullscreen stage with L/R to walk the catalog",
    ],
  },
  shaders: {
    swatch: "bg-gradient-to-br from-violet-600 via-violet-900 to-slate-950",
    badge: "COMPONENTS",
    pitch: "Drop declarative @holt/shaders effects into a Solid tree — filters, shapes, materials.",
    bullets: [
      "Allowlisted effects that run on the Holt WebGPU host",
      "Registry categories drive the native sidebar",
      "Each card opens a live Shader preview",
    ],
  },
  dither: {
    swatch: "bg-gradient-to-br from-amber-600 via-stone-900 to-slate-950",
    badge: "FIELDS",
    pitch: "dithercn fields on TypeGPU: ordered dither, live DialStore knobs, same GPUView host.",
    bullets: [
      "Start with DitherGradient — linear, radial, conic",
      "Bayer 2/4/8 and 64×64 blue-noise maps",
      "In-app controls hide when Studio WatchDials is attached",
    ],
  },
  compose: {
    swatch: "bg-gradient-to-br from-emerald-600 via-emerald-900 to-slate-950",
    badge: "STACKS",
    pitch: "Nested shader layers show how generators, filters, and shapes blend together.",
    bullets: [
      "Hand-authored presets, not cloud Preview",
      "Noise over gradient, soft blur, shape glow",
      "Same fullscreen chrome as the other workspaces",
    ],
  },
  three: {
    swatch: "bg-gradient-to-br from-cyan-600 via-cyan-900 to-slate-950",
    badge: "THREE.JS",
    pitch: "Three.js WebGPU renderer, TSL node shaders, and @typegpu/three on the shared device.",
    bullets: [
      "5 Three.js WebGPU scenes sharing Holt's GPUView surface",
      "Lit mesh cube, TSL nodes, Pak & TextureLoader planes",
      "@typegpu/three toTSL + fromTSL interoperability",
    ],
  },
};

export function coverSwatch(key: string): string {
  let hash = 0;
  for (let i = 0; i < key.length; i += 1) {
    hash = (hash + key.charCodeAt(i) * (i + 17)) % SWATCHES.length;
  }
  return SWATCHES[hash]!;
}

export function categorySwatch(track: TrackId, category: string): string {
  if (track === "typegpu") {
    const fixed: Record<string, string> = {
      Basics: "bg-gradient-to-br from-sky-700 to-slate-950",
      Simple: "bg-gradient-to-br from-cyan-700 to-slate-950",
      Packages: "bg-gradient-to-br from-blue-700 to-slate-950",
      React: "bg-gradient-to-br from-indigo-700 to-slate-950",
      Rendering: "bg-gradient-to-br from-violet-700 to-slate-950",
      Simulation: "bg-gradient-to-br from-fuchsia-700 to-slate-950",
      Geometry: "bg-gradient-to-br from-emerald-700 to-slate-950",
      Algorithms: "bg-gradient-to-br from-amber-700 to-slate-950",
    };
    return fixed[category] ?? coverSwatch(`typegpu:${category}`);
  }
  if (track === "shaders") {
    const fixed: Record<string, string> = {
      Adjustments: "bg-gradient-to-br from-slate-600 to-slate-950",
      Blurs: "bg-gradient-to-br from-sky-800 to-slate-950",
      Distortions: "bg-gradient-to-br from-rose-700 to-slate-950",
      Interactive: "bg-gradient-to-br from-orange-700 to-slate-950",
      "Shape Effects": "bg-gradient-to-br from-teal-700 to-slate-950",
      Shapes: "bg-gradient-to-br from-emerald-700 to-slate-950",
      Stylize: "bg-gradient-to-br from-violet-700 to-slate-950",
      Textures: "bg-gradient-to-br from-amber-700 to-slate-950",
      Transitions: "bg-gradient-to-br from-fuchsia-700 to-slate-950",
      Utilities: "bg-gradient-to-br from-indigo-700 to-slate-950",
    };
    return fixed[category] ?? coverSwatch(`shaders:${category}`);
  }
  if (track === "dither") {
    if (category === "Textures") return "bg-gradient-to-br from-orange-700 to-slate-950";
    if (category === "Space") return "bg-gradient-to-br from-indigo-800 to-slate-950";
    if (category === "Atmosphere") return "bg-gradient-to-br from-teal-800 to-slate-950";
    if (category === "Print") return "bg-gradient-to-br from-stone-600 to-slate-950";
    if (category === "Interface") return "bg-gradient-to-br from-zinc-600 to-slate-950";
    if (category === "Charts") return "bg-gradient-to-br from-cyan-800 to-slate-950";
    if (category === "Text") return "bg-gradient-to-br from-yellow-800 to-slate-950";
    if (category === "Images") return "bg-gradient-to-br from-lime-800 to-slate-950";
    return "bg-gradient-to-br from-amber-700 to-slate-950";
  }
  if (track === "three") {
    return coverSwatch(`three:${category}`);
  }
  return coverSwatch(`compose:${category}`);
}
