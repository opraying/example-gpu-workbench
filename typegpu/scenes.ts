/** TypeGPU demo catalog — titles for the showcase browser; starters stay beside this file. */

export const TYPEGPU_SCENES = [
  { id: "cube", title: "Cube", detail: "Indexed mesh, depth, cull" },
  { id: "triangle", title: "Triangle", detail: "Vertex color, draw(3)" },
  { id: "flat", title: "Uniform", detail: "Fullscreen, one vec4" },
  { id: "compute", title: "Compute", detail: "Storage buffer, then draw" },
  { id: "boids", title: "Boids", detail: "1000 instances, compute" },
  { id: "stencil", title: "Stencil", detail: "stencil8 mask" },
  { id: "confetti", title: "Confetti", detail: "Strip quads, instance step" },
  { id: "tiles", title: "Tiles", detail: "Fragment span uniform" },
  { id: "square", title: "Square", detail: "Indexed quad, vertex color" },
  { id: "noise", title: "Noise", detail: "@typegpu/noise perlin3d" },
  { id: "spin", title: "Spin", detail: "React sample, Solid frame" },
  { id: "sdf", title: "SDF", detail: "@typegpu/sdf disk" },
  { id: "boxes", title: "Two Boxes", detail: "rendering/two-boxes" },
  { id: "triangle-gl", title: "Triangle GL", detail: "simple/triangle-gl" },
  { id: "texture-gl", title: "Texture GL", detail: "simple/texture-gl" },
  { id: "oklab", title: "Oklab", detail: "simple/oklab" },
  { id: "vaporrave", title: "Vaporrave", detail: "simple/vaporrave" },
  { id: "shift", title: "Shift", detail: "react/shifting-gradient" },
  { id: "wind", title: "Wind", detail: "simulation/wind-map" },
  { id: "smoky", title: "Smoky", detail: "rendering/smoky-triangle" },
  { id: "ray-march", title: "Ray March", detail: "rendering/ray-marching" },
  { id: "disco", title: "Disco", detail: "rendering/disco" },
  { id: "life", title: "Life", detail: "simulation/game-of-life" },
  { id: "circles", title: "Circles", detail: "geometry/circles" },
  { id: "fn-viz", title: "Fn Viz", detail: "rendering/function-visualizer" },
  { id: "area-light", title: "Area Light", detail: "rendering/area-light" },
  { id: "box-rt", title: "Box RT", detail: "rendering/box-raytracing" },
  { id: "shadow", title: "Shadow", detail: "rendering/simple-shadow" },
  { id: "xor", title: "Xor", detail: "rendering/xor-dev-centrifuge-2" },
  { id: "runner", title: "Runner", detail: "rendering/xor-dev-runner" },
  { id: "bitonic", title: "Bitonic", detail: "algorithms/bitonic-sort" },
  { id: "matmul", title: "Matmul", detail: "algorithms/matrix-multiplication" },
  { id: "slime", title: "Slime", detail: "simulation/slime-mold" },
  { id: "chart", title: "Chart", detail: "algorithms/concurrent-chart" },
  { id: "voronoi", title: "Voronoi", detail: "algorithms/jump-flood-voronoi" },
  { id: "matmul-next", title: "Matmul Next", detail: "algorithms/matrix-next" },
  { id: "fluid", title: "Fluid", detail: "simulation/fluid-double-buffering" },
  { id: "jfa", title: "JFA", detail: "algorithms/jump-flood-distance" },
  { id: "slime3d", title: "Slime 3D", detail: "simulation/slime-mold-3d" },
  { id: "lines", title: "Lines", detail: "geometry/lines-combinations" },
] as const;

export type TypeGpuSceneId = (typeof TYPEGPU_SCENES)[number]["id"];

function typeGpuGroup(detail: string): string {
  if (detail.startsWith("@typegpu")) return "packages";
  const slash = detail.indexOf("/");
  if (slash > 0) return detail.slice(0, slash);
  return "basics";
}

type TypeGpuScene = (typeof TYPEGPU_SCENES)[number];

export function typeGpuGroups(): { category: string; items: TypeGpuScene[] }[] {
  const map = new Map<string, TypeGpuScene[]>();
  for (const scene of TYPEGPU_SCENES) {
    const category = typeGpuGroup(scene.detail);
    const list = map.get(category) ?? [];
    list.push(scene);
    map.set(category, list);
  }
  const order = [
    "basics",
    "simple",
    "packages",
    "react",
    "rendering",
    "simulation",
    "geometry",
    "algorithms",
  ];
  return [...map.entries()]
    .sort(([a], [b]) => {
      const ia = order.indexOf(a);
      const ib = order.indexOf(b);
      const ra = ia === -1 ? 999 : ia;
      const rb = ib === -1 ? 999 : ib;
      return ra - rb || a.localeCompare(b);
    })
    .map(([category, items]) => ({ category, items }));
}
