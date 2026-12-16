import type { DialConfig } from "verx/devtools";
import { DITHER_MATRICES } from "./matrices.ts";
import { DITHER_COLOR_NAMES } from "./palette.ts";
import type { DitherSceneId } from "./scenes.ts";
import { ENTRY as aurora } from "./entries/aurora.ts";
import { ENTRY as smoke } from "./entries/smoke.ts";
import { ENTRY as horizon } from "./entries/horizon.ts";
import { ENTRY as mesh } from "./entries/mesh.ts";
import { ENTRY as metaballs } from "./entries/metaballs.ts";
import { ENTRY as ridgelines } from "./entries/ridgelines.ts";
import { ENTRY as contours } from "./entries/contours.ts";
import { ENTRY as retroGrid } from "./entries/retro-grid.ts";
import { ENTRY as halftone } from "./entries/halftone.ts";
import { ENTRY as fade } from "./entries/fade.ts";
import { ENTRY as orb } from "./entries/orb.ts";
import { ENTRY as loader } from "./entries/loader.ts";
import { ENTRY as skeleton } from "./entries/skeleton.ts";
import { ENTRY as progress } from "./entries/progress.ts";
import { ENTRY as divider } from "./entries/divider.ts";
import { ENTRY as barChart } from "./entries/bar-chart.ts";
import { ENTRY as areaChart } from "./entries/area-chart.ts";
import { ENTRY as sparkline } from "./entries/sparkline.ts";
import { ENTRY as gauge } from "./entries/gauge.ts";
import { ENTRY as heatmap } from "./entries/heatmap.ts";
import { ENTRY as donut } from "./entries/donut.ts";
import { ENTRY as radar } from "./entries/radar.ts";
import { ENTRY as uptime } from "./entries/uptime.ts";
import { ENTRY as lineChart } from "./entries/line-chart.ts";
import { ENTRY as ditherText } from "./entries/dither-text.ts";
import { ENTRY as dissolveText } from "./entries/dissolve-text.ts";
import { ENTRY as scrambleText } from "./entries/scramble-text.ts";
import { ENTRY as ditherNumber } from "./entries/dither-number.ts";
import { ENTRY as ditherImage } from "./entries/dither-image.ts";
import { ENTRY as imageCompare } from "./entries/image-compare.ts";
import { ENTRY as scrollReveal } from "./entries/scroll-reveal.ts";
import { ENTRY as logo } from "./entries/logo.ts";
import { ENTRY as avatar } from "./entries/avatar.ts";
import { ENTRY as empty } from "./entries/empty.ts";
import { ENTRY as notFound } from "./entries/not-found.ts";
import { ENTRY as card } from "./entries/card.ts";
import { ENTRY as button } from "./entries/button.ts";
import { ENTRY as cartesian } from "./entries/cartesian.ts";
import { ENTRY as statCard } from "./entries/stat-card.ts";
import { ENTRY as marquee } from "./entries/marquee.ts";
import { ENTRY as globe } from "./entries/globe.ts";
import { ENTRY as dotMap } from "./entries/dot-map.ts";

const MATRIX = { type: "select", options: [...DITHER_MATRICES], default: "bayer4" } as const;
const INK = { type: "select", options: [...DITHER_COLOR_NAMES], default: "ink" } as const;
const MODE = { type: "select", options: ["linear", "radial", "conic"], default: "linear" } as const;

export const GRADIENT_DIALS = {
  mode: MODE,
  ink: INK,
  matrix: MATRIX,
  cell: [3, 1, 8, 1],
  angle: [160, 0, 360, 5],
  radius: [0.8, 0.1, 2, 0.05],
  strength: [0.85, 0.2, 1, 0.05],
  noise: [0.12, 0, 0.5, 0.02],
  animate: true,
} as const satisfies DialConfig;

export const NOISE_DIALS = {
  variant: { type: "select", options: ["smoke", "ridges", "contours", "marble"], default: "smoke" },
  ink: INK,
  matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer8" },
  cell: [3, 1, 8, 1],
  scale: [1.3, 0.5, 6, 0.1],
  warp: [1.7, 0, 4, 0.1],
  contrast: [1.2, 0.4, 3, 0.1],
  coverage: [0, -0.4, 0.4, 0.02],
  intensity: [0.9, 0.1, 1, 0.05],
  bands: [8, 2, 24, 1],
  angle: [90, 0, 360, 15],
  flow: [1, 0, 4, 0.25],
  invert: false,
  animate: true,
} as const satisfies DialConfig;

export const WAVES_DIALS = {
  variant: { type: "select", options: ["ocean", "lines"], default: "ocean" },
  ink: INK,
  matrix: { type: "select", options: [...DITHER_MATRICES], default: "bayer8" },
  cell: [3, 1, 8, 1],
  layers: [6, 2, 6, 1],
  amplitude: [1, 0.4, 2, 0.1],
  horizon: [0.62, 0.15, 0.9, 0.01],
  animate: true,
} as const satisfies DialConfig;

const CORE8 = {
  ink: INK,
  matrix: { type: "select" as const, options: [...DITHER_MATRICES], default: "bayer8" },
  cell: [3, 1, 8, 1] as [number, number, number, number],
  animate: true,
};

const CORE4 = {
  ink: INK,
  matrix: MATRIX,
  cell: [3, 1, 8, 1] as [number, number, number, number],
  animate: true,
};

export const SCENE_DIALS: Record<DitherSceneId, { name: string; config: DialConfig }> = {
  gradient: { name: "Gradient", config: GRADIENT_DIALS },
  "gradient-radial": {
    name: "Radial",
    config: {
      ...GRADIENT_DIALS,
      mode: { type: "select", options: ["linear", "radial", "conic"], default: "radial" },
      angle: [0, 0, 360, 5],
      radius: [0.5, 0.1, 2, 0.05],
      strength: [1, 0.2, 1, 0.05],
    },
  },
  "gradient-conic": {
    name: "Conic",
    config: {
      ...GRADIENT_DIALS,
      mode: { type: "select", options: ["linear", "radial", "conic"], default: "conic" },
      matrix: { type: "select", options: [...DITHER_MATRICES], default: "blue-noise" },
      angle: [45, 0, 360, 5],
      noise: [0.15, 0, 0.5, 0.02],
    },
  },
  noise: { name: "Noise field", config: NOISE_DIALS },
  waves: { name: "Waves", config: WAVES_DIALS },
  plasma: {
    name: "Plasma",
    config: {
      ...CORE4,
      scale: [1, 0.2, 3, 0.05],
      warp: [0.3, 0, 1, 0.05],
      bands: [1.5, 0.4, 4, 0.1],
      intensity: [1, 0.2, 1, 0.05],
    },
  },
  glow: {
    name: "Glow",
    config: { ...CORE4, radius: [0.7, 0.2, 1.5, 0.05], intensity: [0.75, 0.1, 1, 0.05] },
  },
  silk: {
    name: "Silk",
    config: {
      ...CORE4,
      folds: [6, 2, 16, 1],
      angle: [110, 0, 360, 5],
      sheen: [0.6, 0, 1, 0.05],
      intensity: [1, 0.2, 1, 0.05],
    },
  },
  beams: {
    name: "Beams",
    config: {
      ...CORE4,
      angle: [200, 0, 360, 5],
      spread: [28, 8, 80, 1],
      rays: [8, 2, 24, 1],
      sweep: [6, 0, 30, 1],
      reach: [1, 0.3, 2, 0.05],
    },
  },
  ripples: {
    name: "Ripples",
    config: {
      ...CORE4,
      rings: [12, 4, 24, 1],
      decay: [1, 0, 3, 0.1],
      intensity: [1, 0.2, 1, 0.05],
    },
  },
  starfield: {
    name: "Starfield",
    config: {
      ...CORE8,
      density: [1, 0, 2, 0.05],
      twinkle: [0.6, 0, 1, 0.05],
      angle: [270, 0, 360, 5],
      drift: [1.6, 0, 6, 0.1],
      nebula: [0.5, 0, 1, 0.05],
    },
  },
  tunnel: {
    name: "Tunnel",
    config: {
      ...CORE8,
      shape: { type: "select", options: ["circle", "square"], default: "circle" },
      rings: [1, 0.4, 3, 0.1],
      spokes: [12, 0, 32, 1],
      sway: [1, 0, 2, 0.1],
      fog: [1, 0.3, 3, 0.1],
    },
  },
  eclipse: {
    name: "Eclipse",
    config: {
      ...CORE8,
      size: [0.22, 0.08, 0.45, 0.01],
      corona: [1, 0, 2, 0.05],
      light: [40, 0, 360, 5],
      pulse: [0.4, 0, 1, 0.05],
    },
  },
  aurora: { name: aurora.dialsName, config: aurora.config },
  smoke: { name: smoke.dialsName, config: smoke.config },
  horizon: { name: horizon.dialsName, config: horizon.config },
  mesh: { name: mesh.dialsName, config: mesh.config },
  metaballs: { name: metaballs.dialsName, config: metaballs.config },
  ridgelines: { name: ridgelines.dialsName, config: ridgelines.config },
  contours: { name: contours.dialsName, config: contours.config },
  "retro-grid": { name: retroGrid.dialsName, config: retroGrid.config },
  halftone: { name: halftone.dialsName, config: halftone.config },
  fade: { name: fade.dialsName, config: fade.config },
  orb: { name: orb.dialsName, config: orb.config },
  loader: { name: loader.dialsName, config: loader.config },
  skeleton: { name: skeleton.dialsName, config: skeleton.config },
  progress: { name: progress.dialsName, config: progress.config },
  divider: { name: divider.dialsName, config: divider.config },
  "bar-chart": { name: barChart.dialsName, config: barChart.config },
  "area-chart": { name: areaChart.dialsName, config: areaChart.config },
  sparkline: { name: sparkline.dialsName, config: sparkline.config },
  gauge: { name: gauge.dialsName, config: gauge.config },
  heatmap: { name: heatmap.dialsName, config: heatmap.config },
  donut: { name: donut.dialsName, config: donut.config },
  radar: { name: radar.dialsName, config: radar.config },
  uptime: { name: uptime.dialsName, config: uptime.config },
  "line-chart": { name: lineChart.dialsName, config: lineChart.config },
  "dither-text": { name: ditherText.dialsName, config: ditherText.config },
  "dissolve-text": { name: dissolveText.dialsName, config: dissolveText.config },
  "scramble-text": { name: scrambleText.dialsName, config: scrambleText.config },
  "dither-number": { name: ditherNumber.dialsName, config: ditherNumber.config },
  "dither-image": { name: ditherImage.dialsName, config: ditherImage.config },
  "image-compare": { name: imageCompare.dialsName, config: imageCompare.config },
  "scroll-reveal": { name: scrollReveal.dialsName, config: scrollReveal.config },
  logo: { name: logo.dialsName, config: logo.config },
  avatar: { name: avatar.dialsName, config: avatar.config },
  empty: { name: empty.dialsName, config: empty.config },
  "not-found": { name: notFound.dialsName, config: notFound.config },
  card: { name: card.dialsName, config: card.config },
  button: { name: button.dialsName, config: button.config },
  cartesian: { name: cartesian.dialsName, config: cartesian.config },
  "stat-card": { name: statCard.dialsName, config: statCard.config },
  marquee: { name: marquee.dialsName, config: marquee.config },
  globe: { name: globe.dialsName, config: globe.config },
  "dot-map": { name: dotMap.dialsName, config: dotMap.config },
};

export function ditherPanelId(sceneId: DitherSceneId): string {
  return `dither:${sceneId}`;
}
