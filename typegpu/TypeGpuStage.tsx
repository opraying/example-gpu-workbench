import { createEffect, createSignal, onCleanup, Show } from "verx/reactive";
import { Text, View } from "verx";
import { GPUView } from "@verx/webgpu";
import type { GpuRegion } from "@verx/webgpu";
import { onFrame, retainFrame } from "verx/lifecycle";
import { virtualNow } from "verx/lifecycle";
import { asBoolean, asNumber, DialStore } from "verx/devtools";
import { startTypeGpu, type TypeGpuProgram } from "./gpu.ts";
import { startCube, type CubeProgram } from "./cube.ts";
import { startTriangle, type TriangleProgram } from "./triangle.ts";
import { startCompute, type ComputeProgram } from "./compute.ts";
import { startBoids, type BoidsProgram } from "./boids.ts";
import { startStencil, type StencilProgram } from "./stencil.ts";
import { startConfetti, type ConfettiProgram } from "./confetti.ts";
import { startTiles, type TilesProgram } from "./tiles.ts";
import { startSquare, type SquareProgram } from "./square.ts";
import { startNoise, type NoiseProgram } from "./noise.ts";
import { startSpin, type SpinProgram } from "./spin.ts";
import { startSdf, type SdfProgram } from "./sdf.ts";
import { startTwoBoxes, type TwoBoxesProgram } from "./two-boxes.ts";
import { startTriangleGl, type TriangleGlProgram } from "./triangle-gl.ts";
import { startTextureGl, type TextureGlProgram } from "./texture-gl.ts";
import { startOklab, type OklabProgram } from "./oklab.ts";
import { startVaporrave, type VaporraveProgram } from "./vaporrave.ts";
import { startShift, type ShiftProgram } from "./shift.ts";
import { startWind, type WindProgram } from "./wind-map.ts";
import { startSmokyTriangle, type SmokyTriangleProgram } from "./smoky-triangle.ts";
import { startRayMarching, type RayMarchingProgram } from "./ray-marching.ts";
import { startDisco, type DiscoProgram } from "./disco.ts";
import { startGameOfLife, type GameOfLifeProgram } from "./game-of-life.ts";
import { startCircles, type CirclesProgram } from "./circles.ts";
import { startFunctionVisualizer, type FunctionVisualizerProgram } from "./function-visualizer.ts";
import { startAreaLight, type AreaLightProgram } from "./area-light.ts";
import { startBoxRaytracing, type BoxRaytracingProgram } from "./box-raytracing.ts";
import { startSimpleShadow, type SimpleShadowProgram } from "./simple-shadow.ts";
import { startXorCentrifuge, type XorCentrifugeProgram } from "./xor-centrifuge.ts";
import { startXorRunner, type XorRunnerProgram } from "./xor-runner.ts";
import { startBitonicSort, type BitonicSortProgram } from "./bitonic-sort.ts";
import {
  startMatrixMultiplication,
  type MatrixMultiplicationProgram,
} from "./matrix-multiplication.ts";
import { startSlimeMold, type SlimeMoldProgram } from "./slime-mold.ts";
import { startConcurrentChart, type ConcurrentChartProgram } from "./concurrent-chart.ts";
import { startJumpFloodVoronoi, type JumpFloodVoronoiProgram } from "./jump-flood-voronoi.ts";
import { startMatrixNext, type MatrixNextProgram } from "./matrix-next.ts";
import {
  startFluidDoubleBuffering,
  type FluidDoubleBufferingProgram,
} from "./fluid-double-buffering.ts";
import { startJumpFloodDistance, type JumpFloodDistanceProgram } from "./jump-flood-distance.ts";
import { startSlimeMold3d, type SlimeMold3dProgram } from "./slime-mold-3d.ts";
import { startLinesCombinations, type LinesCombinationsProgram } from "./lines-combinations.ts";

import type { TypeGpuSceneId } from "./scenes.ts";
import { SCENE_DIALS, STAGE_DIALS, scenePanelId, stagePanelId } from "./dials.ts";

type Scene = TypeGpuSceneId;

type Program =
  | TypeGpuProgram
  | CubeProgram
  | TriangleProgram
  | ComputeProgram
  | BoidsProgram
  | StencilProgram
  | ConfettiProgram
  | TilesProgram
  | SquareProgram
  | NoiseProgram
  | SpinProgram
  | SdfProgram
  | TwoBoxesProgram
  | TriangleGlProgram
  | TextureGlProgram
  | OklabProgram
  | VaporraveProgram
  | ShiftProgram
  | WindProgram
  | SmokyTriangleProgram
  | RayMarchingProgram
  | DiscoProgram
  | GameOfLifeProgram
  | CirclesProgram
  | FunctionVisualizerProgram
  | AreaLightProgram
  | BoxRaytracingProgram
  | SimpleShadowProgram
  | XorCentrifugeProgram
  | XorRunnerProgram
  | BitonicSortProgram
  | MatrixMultiplicationProgram
  | SlimeMoldProgram
  | ConcurrentChartProgram
  | JumpFloodVoronoiProgram
  | MatrixNextProgram
  | FluidDoubleBufferingProgram
  | JumpFloodDistanceProgram
  | SlimeMold3dProgram
  | LinesCombinationsProgram;

const START: Record<Scene, (region: GpuRegion) => Promise<Program>> = {
  cube: startCube,
  triangle: startTriangle,
  flat: startTypeGpu,
  compute: startCompute,
  boids: startBoids,
  stencil: startStencil,
  confetti: startConfetti,
  tiles: startTiles,
  square: startSquare,
  noise: startNoise,
  spin: startSpin,
  sdf: startSdf,
  boxes: startTwoBoxes,
  "triangle-gl": startTriangleGl,
  "texture-gl": startTextureGl,
  oklab: startOklab,
  vaporrave: startVaporrave,
  shift: startShift,
  wind: startWind,
  smoky: startSmokyTriangle,
  "ray-march": startRayMarching,
  disco: startDisco,
  life: startGameOfLife,
  circles: startCircles,
  "fn-viz": startFunctionVisualizer,
  "area-light": startAreaLight,
  "box-rt": startBoxRaytracing,
  shadow: startSimpleShadow,
  xor: startXorCentrifuge,
  runner: startXorRunner,
  bitonic: startBitonicSort,
  matmul: startMatrixMultiplication,
  slime: startSlimeMold,
  chart: startConcurrentChart,
  voronoi: startJumpFloodVoronoi,
  "matmul-next": startMatrixNext,
  fluid: startFluidDoubleBuffering,
  jfa: startJumpFloodDistance,
  slime3d: startSlimeMold3d,
  lines: startLinesCombinations,
};

/** Fullscreen TypeGPU demo stage for the showcase detail layer. */
export default function TypeGpuStage(props: {
  sceneId: TypeGpuSceneId;
  onStatus?: (status: string) => void;
}) {
  const [status, setStatus] = createSignal("starting TypeGPU");
  const [error, setError] = createSignal<string | null>(null);
  let sceneRef: Scene = props.sceneId;
  let program: Program | null = null;
  let region: GpuRegion | null = null;
  let surfaceId = 0;
  let label = "";
  let center = "?";
  let frames = 0;
  let generation = 0;

  const report = (): void => {
    const text = `${sceneRef} · ${label} · frame ${frames} · center ${center}`;
    setStatus(text);
    props.onStatus?.(text);
  };

  const fail = (message: string): void => {
    label = message;
    console.error(`[gpu-workbench] ${message}`);
    setError(message);
    report();
  };

  const dropProgram = (): void => {
    const prior = program;
    program = null;
    if (!prior) return;
    const d = (prior as { dispose?: () => void }).dispose;
    if (typeof d !== "function") return;
    try {
      d.call(prior);
    } catch (err) {
      console.error(
        `[gpu-workbench] dispose failed: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  };

  // Region textures are replaced when the laid-out box grows past the current
  // allocation. TypeGPU records createView() into an immediate submit; drawing
  // across a replace races wgpu TextureViewIds. Wait until the box is stable
  // before build/frame, and drop the program on every size change.
  //
  // After build, `configureContext` has also replaced the region texture.
  // Skip one frame before the first draw so present can rebind the sampling
  // view (generation bump) before deferred color attachments land.
  const STABLE_FRAMES = 5;
  const POST_BUILD_SETTLE = 3;
  let stableW = 0;
  let stableH = 0;
  let stableCount = 0;
  let settleLeft = 0;
  let alive = true;

  const build = (next: GpuRegion, want: Scene): void => {
    const gen = ++generation;
    dropProgram();
    setError(null);
    label = "building";
    report();
    START[want](next)
      .then((ready) => {
        if (!alive || gen !== generation || sceneRef !== want) {
          const d = (ready as { dispose?: () => void }).dispose;
          try {
            d?.call(ready);
          } catch {
            /* superseded */
          }
          return;
        }
        program = ready;
        settleLeft = POST_BUILD_SETTLE;
        const size = `${next.width}x${next.height}`;
        label = ready.kind === "flat" ? `flat ${size} ${ready.backend}` : `${ready.kind} ${size}`;
        console.log(`[gpu-workbench] ${label}`);
        report();
      })
      .catch((err: unknown) => {
        if (!alive || gen !== generation) return;
        fail(`${want} init failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  };

  createEffect(() => {
    const want = props.sceneId;
    sceneRef = want;
    dropProgram();
    generation += 1;
    stableCount = 0;
    settleLeft = 0;
    setError(null);
    label = "switching";
    report();
    DialStore.registerPanel(stagePanelId(want), "Stage", STAGE_DIALS);
    const extra = SCENE_DIALS[want];
    if (extra) DialStore.registerPanel(scenePanelId(want), extra.name, extra.config);
    onCleanup(() => {
      DialStore.unregisterPanel(stagePanelId(want));
      if (extra) DialStore.unregisterPanel(scenePanelId(want));
    });
  });

  const onRegion = (next: GpuRegion): void => {
    region = next;
  };

  retainFrame();
  onFrame((): void => {
    if (!alive) return;
    retainFrame();
    frames += 1;
    if (!region) return;
    const w = region.width;
    const h = region.height;
    if (w < 2 || h < 2 || region.pixelWidth < 1 || region.pixelHeight < 1) {
      return;
    }
    if (w === stableW && h === stableH) {
      stableCount += 1;
    } else {
      stableW = w;
      stableH = h;
      stableCount = 1;
      if (program) {
        dropProgram();
        generation += 1;
        label = "resizing";
        report();
      }
    }
    if (error()) return;
    if (!program) {
      if (stableCount >= STABLE_FRAMES) build(region, sceneRef);
      return;
    }
    if (settleLeft > 0) {
      settleLeft -= 1;
      return;
    }
    try {
      const stage = DialStore.getValues(stagePanelId(sceneRef));
      if (asBoolean(stage.paused, false)) return;
      const extra = DialStore.getValues(scenePanelId(sceneRef));
      const tunable = program as { tune?: (values: Readonly<Record<string, unknown>>) => void };
      tunable.tune?.(extra);
      if ("bindSurface" in program)
        (program as { bindSurface: (id: number) => void }).bindSurface(surfaceId);
      program.frame(virtualNow() * asNumber(stage.speed, 1));
    } catch (err) {
      dropProgram();
      fail(`TypeGPU draw failed: ${err instanceof Error ? err.message : String(err)}`);
    }
    if (frames % 60 === 1) report();
  });

  onCleanup((): void => {
    alive = false;
    generation += 1;
    dropProgram();
    region = null;
  });

  const retry = (): void => {
    setError(null);
    dropProgram();
    generation += 1;
    stableCount = 0;
    settleLeft = 0;
    label = "retrying";
    report();
  };

  void status;

  return (
    <View class="relative w-full h-full">
      <GPUView
        class="w-full h-full"
        onRegion={onRegion}
        onSurface={(id) => {
          surfaceId = id;
        }}
      />
      <Show when={error()}>
        {(message) => (
          <View class="absolute left-0 right-0 top-0 bottom-0 flex-col items-center justify-center bg-black px-6">
            <Text class="text-sm text-red-300 text-center mb-3">{message()}</Text>
            <View
              focusable
              class="px-3 py-2 rounded-md bg-slate-800 border-slate-600"
              onPress={retry}
            >
              <Text class="text-sm text-white">Retry</Text>
            </View>
          </View>
        )}
      </Show>
    </View>
  );
}
