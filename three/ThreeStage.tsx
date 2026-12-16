import { createEffect, createSignal, onCleanup, Show } from "verx/reactive";
import { Text, View } from "verx";
import { GPUView, gpuRenderAvailable, type GpuCanvas } from "@verx/webgpu";
import { onFrame, retainFrame, virtualNow } from "verx/lifecycle";
import { startCube, type CubeScene } from "./scene-cube.ts";
import { startTsl, type TslScene } from "./scene-tsl.ts";
import { startTextured, type TexturedScene } from "./scene-textured.ts";
import { startLoader, type LoaderScene } from "./scene-loader.ts";
import { startTypeGpu, type TypeGpuScene } from "./scene-typegpu.ts";
import type { ThreeSceneId } from "./scenes.ts";

type ActiveThreeScene = CubeScene | TslScene | TexturedScene | LoaderScene | TypeGpuScene;

export default function ThreeStage(props: {
  sceneId: ThreeSceneId;
  onStatus?: (status: string) => void;
}) {
  const [error, setError] = createSignal<string | null>(null);
  let canvas: GpuCanvas | null = null;
  let active: ActiveThreeScene | null = null;
  let alive = true;
  let generation = 0;
  let frames = 0;
  let sceneRef: ThreeSceneId = props.sceneId;

  const report = (label: string) => {
    const region = canvas?.region;
    const size = region ? `${region.width}x${region.height}` : "";
    props.onStatus?.(size ? `${label} · ${size}` : label);
  };

  const dropScene = (): void => {
    const dead = active;
    active = null;
    if (dead) {
      try {
        dead.dispose();
      } catch {
        // Ignore teardown faults during scene swap.
      }
    }
  };

  const fail = (message: string): void => {
    setError(message);
    props.onStatus?.(`failed: ${message}`);
  };

  const start = (id: ThreeSceneId): void => {
    if (!canvas || !alive) return;
    if (!gpuRenderAvailable()) {
      fail("gpu.render is not granted");
      return;
    }
    dropScene();
    const gen = ++generation;
    sceneRef = id;
    setError(null);
    report(`three:${id} loading`);
    const target = canvas;
    const run =
      id === "cube"
        ? startCube(target)
        : id === "tsl"
          ? startTsl(target)
          : id === "textured"
            ? startTextured(target)
            : id === "loader"
              ? startLoader(target)
              : startTypeGpu(target);
    run
      .then((next) => {
        if (!alive || gen !== generation) {
          next.dispose();
          return;
        }
        active = next;
        report(`${next.kind} ready`);
      })
      .catch((err: unknown) => {
        if (!alive || gen !== generation) return;
        fail(`${id} init failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  };

  createEffect(() => {
    const id = props.sceneId;
    sceneRef = id;
    if (canvas) start(id);
  });

  retainFrame();
  onFrame(() => {
    if (!alive) return;
    retainFrame();
    frames += 1;
    if (!active) return;
    try {
      active.frame(virtualNow());
      if (frames % 60 === 1) report(`${active.kind} active`);
    } catch (err) {
      dropScene();
      fail(`Three.js frame failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  });

  onCleanup(() => {
    alive = false;
    generation += 1;
    dropScene();
    canvas = null;
  });

  return (
    <View class="relative w-full h-full">
      <GPUView
        class="w-full h-full"
        onCanvas={(next) => {
          canvas = next;
          start(sceneRef);
        }}
      />
      <Show when={error()}>
        {(message) => (
          <View class="absolute left-0 right-0 top-0 bottom-0 flex-col items-center justify-center bg-black px-6">
            <Text class="text-sm text-red-300 text-center mb-3">{message()}</Text>
            <View
              focusable
              class="px-3 py-2 rounded-md bg-slate-800 border-slate-600"
              onPress={() => start(sceneRef)}
            >
              <Text class="text-sm text-white">Retry</Text>
            </View>
          </View>
        )}
      </Show>
    </View>
  );
}
