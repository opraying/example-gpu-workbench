export const DITHER_SCENES = [
  { id: "gradient", title: "Gradient", detail: "Linear ordered dither", category: "backgrounds" },
  {
    id: "gradient-radial",
    title: "Radial",
    detail: "Glow from the bottom edge",
    category: "backgrounds",
  },
  {
    id: "gradient-conic",
    title: "Conic",
    detail: "Sweep with blue-noise grain",
    category: "backgrounds",
  },
  { id: "glow", title: "Glow", detail: "Soft spotlight from an edge", category: "backgrounds" },
  { id: "plasma", title: "Plasma", detail: "Overlapping sine blobs", category: "backgrounds" },
  { id: "silk", title: "Silk", detail: "Folded cloth sheen", category: "backgrounds" },
  { id: "beams", title: "Beams", detail: "Cone of volumetric rays", category: "backgrounds" },
  { id: "waves", title: "Waves", detail: "Stacked crests, lines variant", category: "backgrounds" },
  { id: "mesh", title: "Mesh", detail: "Drifting colour blobs", category: "backgrounds" },
  {
    id: "retro-grid",
    title: "Retro grid",
    detail: "Perspective floor under a sun",
    category: "backgrounds",
  },
  { id: "aurora", title: "Aurora", detail: "Swaying curtains of light", category: "atmosphere" },
  { id: "smoke", title: "Smoke", detail: "Billows thinning as they rise", category: "atmosphere" },
  { id: "noise", title: "Noise field", detail: "Smoke / ridges / contours", category: "textures" },
  { id: "ripples", title: "Ripples", detail: "Interfering ring trains", category: "textures" },
  {
    id: "metaballs",
    title: "Metaballs",
    detail: "Blobs that merge and split",
    category: "textures",
  },
  { id: "ridgelines", title: "Ridgelines", detail: "Stacked pulsar ridges", category: "textures" },
  { id: "contours", title: "Contours", detail: "Survey lines over hills", category: "textures" },
  {
    id: "starfield",
    title: "Starfield",
    detail: "Three layers of snapped stars",
    category: "space",
  },
  { id: "tunnel", title: "Tunnel", detail: "Rings and spokes into fog", category: "space" },
  { id: "eclipse", title: "Eclipse", detail: "Disc with a lit corona", category: "space" },
  { id: "horizon", title: "Horizon", detail: "Lit rim, aurora, and stars", category: "space" },
  { id: "orb", title: "Orb", detail: "Breathing lit sphere", category: "space" },
  { id: "globe", title: "Globe", detail: "Lit land, sea, and atmosphere", category: "space" },
  { id: "dot-map", title: "Dot map", detail: "Equirectangular land dots", category: "space" },
  { id: "halftone", title: "Halftone", detail: "Rotated print dots", category: "print" },
  { id: "fade", title: "Fade", detail: "Dithered edge into ink", category: "print" },
  { id: "loader", title: "Loader", detail: "Ring, dots, pulse, or bar", category: "interface" },
  { id: "skeleton", title: "Skeleton", detail: "Sweeping Bayer band", category: "interface" },
  { id: "progress", title: "Progress", detail: "Horizontal dither bar", category: "interface" },
  { id: "divider", title: "Divider", detail: "Horizontal fade-out rule", category: "interface" },
  { id: "avatar", title: "Avatar", detail: "Mirrored 5x5 face over a disc", category: "interface" },
  { id: "empty", title: "Empty", detail: "Box, search, folder, or planet", category: "interface" },
  {
    id: "not-found",
    title: "Not found",
    detail: "Block 404 with a print sweep",
    category: "interface",
  },
  { id: "card", title: "Card", detail: "Rounded plate, rim, and glow", category: "interface" },
  {
    id: "button",
    title: "Button",
    detail: "Rounded bevel, filled or outline",
    category: "interface",
  },
  { id: "bar-chart", title: "Bar chart", detail: "Hashed columns with caps", category: "charts" },
  { id: "area-chart", title: "Area chart", detail: "Line over dither fill", category: "charts" },
  {
    id: "sparkline",
    title: "Sparkline",
    detail: "Thin trend with a latest-dot",
    category: "charts",
  },
  { id: "gauge", title: "Gauge", detail: "Arc blocks with a solid head", category: "charts" },
  { id: "heatmap", title: "Heatmap", detail: "Calendar squares of activity", category: "charts" },
  { id: "donut", title: "Donut", detail: "Ring of hashed slices", category: "charts" },
  { id: "radar", title: "Radar", detail: "Polygon of hashed vertices", category: "charts" },
  { id: "uptime", title: "Uptime", detail: "Status blocks from hashed days", category: "charts" },
  {
    id: "line-chart",
    title: "Line chart",
    detail: "Polyline, dither band, last marker",
    category: "charts",
  },
  {
    id: "cartesian",
    title: "Cartesian",
    detail: "Plot frame, y-grid, one polyline",
    category: "charts",
  },
  {
    id: "stat-card",
    title: "Stat card",
    detail: "5x7 digits over a sine area",
    category: "charts",
  },
  {
    id: "dither-text",
    title: "Dither text",
    detail: "5x7 HOLT, gradient or noise fill",
    category: "text",
  },
  {
    id: "dissolve-text",
    title: "Dissolve text",
    detail: "Bayer reveal left to right",
    category: "text",
  },
  {
    id: "scramble-text",
    title: "Scramble text",
    detail: "Random blocks settle into HOLT",
    category: "text",
  },
  {
    id: "dither-number",
    title: "Dither number",
    detail: "Three rolling 5x7 digits",
    category: "text",
  },
  {
    id: "dither-image",
    title: "Dither image",
    detail: "Synthetic photo, ordered dither",
    category: "images",
  },
  {
    id: "image-compare",
    title: "Image compare",
    detail: "Continuous luma vs ordered dither",
    category: "images",
  },
  {
    id: "scroll-reveal",
    title: "Scroll reveal",
    detail: "Coarse cells resolve to fine",
    category: "images",
  },
  { id: "logo", title: "Logo", detail: "H mark, solid rim, dither fill", category: "images" },
  {
    id: "marquee",
    title: "Marquee",
    detail: "Scrolling H marks, dithered ends",
    category: "images",
  },
] as const;

export type DitherSceneId = (typeof DITHER_SCENES)[number]["id"];

export function ditherGroups(): {
  category: string;
  items: (typeof DITHER_SCENES)[number][];
}[] {
  const map = new Map<string, (typeof DITHER_SCENES)[number][]>();
  for (const scene of DITHER_SCENES) {
    const list = map.get(scene.category) ?? [];
    list.push(scene);
    map.set(scene.category, list);
  }
  const order = [
    "backgrounds",
    "atmosphere",
    "textures",
    "space",
    "print",
    "interface",
    "charts",
    "text",
    "images",
  ];
  return [...map.entries()]
    .sort(([a], [b]) => order.indexOf(a) - order.indexOf(b) || a.localeCompare(b))
    .map(([category, items]) => ({ category, items }));
}
