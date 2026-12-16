import { catalogByCategory, type CatalogEntry } from "../catalog.ts";
import { typeGpuGroups, type TypeGpuSceneId } from "../typegpu/scenes.ts";
import { ditherGroups, type DitherSceneId } from "../dither/scenes.ts";
import { threeGroups, type ThreeSceneId } from "../three/scenes.ts";
import type { TrackId } from "./tracks.ts";

export type { TrackId };

export type DemoRef =
  | { track: "typegpu"; id: TypeGpuSceneId }
  | { track: "shaders"; id: string }
  | { track: "compose"; id: ComposePresetId }
  | { track: "dither"; id: DitherSceneId }
  | { track: "three"; id: ThreeSceneId };

export type ComposePresetId = "noise-over-gradient" | "soft-blur" | "shape-glow";

type BrowserPage = {
  readonly category: string;
  readonly subtitle: string;
  readonly items: readonly DemoCard[];
};

export type DemoCard = {
  readonly id: string;
  readonly title: string;
  readonly detail: string;
  readonly ref: DemoRef;
};

export const COMPOSE_PRESETS: readonly DemoCard[] = [
  {
    id: "noise-over-gradient",
    title: "Noise / Gradient",
    detail: "SimplexNoise over LinearGradient",
    ref: { track: "compose", id: "noise-over-gradient" },
  },
  {
    id: "soft-blur",
    title: "Soft Blur",
    detail: "Blur + Vignette over gradient",
    ref: { track: "compose", id: "soft-blur" },
  },
  {
    id: "shape-glow",
    title: "Shape Glow",
    detail: "Circle + chromatic fringe",
    ref: { track: "compose", id: "shape-glow" },
  },
];

export function pagesForTrack(track: TrackId): BrowserPage[] {
  if (track === "typegpu") {
    return typeGpuGroups().map((group) => ({
      category: titleCase(group.category),
      subtitle: `${group.items.length} TypeGPU demos`,
      items: group.items.map((scene) => ({
        id: scene.id,
        title: scene.title,
        detail: scene.detail,
        ref: { track: "typegpu", id: scene.id } as DemoRef,
      })),
    }));
  }
  if (track === "dither") {
    return ditherGroups().map((group) => ({
      category: titleCase(group.category),
      subtitle: `${group.items.length} fields`,
      items: group.items.map((scene) => ({
        id: scene.id,
        title: scene.title,
        detail: scene.detail,
        ref: { track: "dither", id: scene.id } as DemoRef,
      })),
    }));
  }
  if (track === "three") {
    return threeGroups().map((group) => ({
      category: titleCase(group.category),
      subtitle: `${group.items.length} Three.js WebGPU demos`,
      items: group.items.map((scene) => ({
        id: scene.id,
        title: scene.title,
        detail: scene.detail,
        ref: { track: "three", id: scene.id } as DemoRef,
      })),
    }));
  }
  if (track === "shaders") {
    return catalogByCategory().map((group) => ({
      category: group.category,
      subtitle: `${group.items.length} effects`,
      items: group.items.map((effect: CatalogEntry) => ({
        id: effect.name,
        title: effect.name,
        detail: effect.description || group.category,
        ref: { track: "shaders", id: effect.name } as DemoRef,
      })),
    }));
  }
  return [
    {
      category: "Presets",
      subtitle: "Nested @holt/shaders stacks",
      items: COMPOSE_PRESETS,
    },
  ];
}

function flatDemos(track: TrackId): DemoCard[] {
  return pagesForTrack(track).flatMap((page) => [...page.items]);
}

/** First catalog demo for a workspace — atelier landing target. */
export function firstDemo(track: TrackId): DemoCard | undefined {
  return pagesForTrack(track)[0]?.items[0];
}

/** Category page that owns this demo, if any. */
export function demoCategory(ref: DemoRef): string | undefined {
  for (const page of pagesForTrack(ref.track)) {
    if (page.items.some((item) => item.id === ref.id)) return page.category;
  }
  return undefined;
}

/** Flat catalog across every workspace — command palette source. */
export function allDemoCards(): readonly DemoCard[] {
  return (["typegpu", "shaders", "compose", "dither", "three"] as const).flatMap((track) =>
    flatDemos(track),
  );
}

export function demoCard(ref: DemoRef): DemoCard | undefined {
  return flatDemos(ref.track).find((item) => item.id === ref.id);
}

export function neighborDemo(ref: DemoRef, delta: number): DemoCard | undefined {
  const list = flatDemos(ref.track);
  const index = list.findIndex((item) => item.id === ref.id);
  if (index < 0) return undefined;
  const next = (index + delta + list.length) % list.length;
  return list[next];
}

function titleCase(value: string): string {
  if (!value) return value;
  return value.replace(/(^|[\s/_-])(\w)/g, (_, border: string, ch: string) => {
    return `${border === "_" || border === "-" || border === "/" ? " " : border}${ch.toUpperCase()}`;
  });
}
