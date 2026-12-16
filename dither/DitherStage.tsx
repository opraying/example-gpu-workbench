import { createEffect, createSignal, onCleanup, Show } from "verx/reactive";
import { Text, View } from "verx";
import { GPUView } from "@verx/webgpu";
import type { GpuRegion } from "@verx/webgpu";
import { onFrame, retainFrame, virtualNow } from "verx/lifecycle";
import { DialStore } from "verx/devtools";
import { ditherPanelId, SCENE_DIALS } from "./dials.ts";
import type { DitherSceneId } from "./scenes.ts";
import { startScene } from "./starters.ts";
import type { DitherProgram } from "./host.ts";

export default function DitherStage(props: {
  sceneId: DitherSceneId;
  onStatus?: (status: string) => void;
}) {
  const [error, setError] = createSignal<string | null>(null);
  let sceneRef: DitherSceneId = props.sceneId;
  let program: DitherProgram | null = null;
  let region: GpuRegion | null = null;
  let label = "";
  let frames = 0;
  let generation = 0;
  const STABLE_FRAMES = 5;
  const POST_BUILD_SETTLE = 3;
  let stableW = 0;
  let stableH = 0;
  let stableCount = 0;
  let settleLeft = 0;
  let alive = true;

  const report = (): void => {
    props.onStatus?.(`${sceneRef} · ${label} · frame ${frames}`);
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
    try {
      prior.dispose();
    } catch (err) {
      console.error(
        `[gpu-workbench] dispose failed: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  };

  const build = (next: GpuRegion, want: DitherSceneId): void => {
    const gen = ++generation;
    dropProgram();
    setError(null);
    label = "building";
    report();
    startScene(next, want)
      .then((ready) => {
        if (!alive || gen !== generation || sceneRef !== want) {
          try {
            ready.dispose();
          } catch {
            /* superseded */
          }
          return;
        }
        program = ready;
        settleLeft = POST_BUILD_SETTLE;
        label = `${ready.kind} ${next.width}x${next.height}`;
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
    const extra = SCENE_DIALS[want];
    DialStore.registerPanel(ditherPanelId(want), extra.name, extra.config);
    onCleanup(() => DialStore.unregisterPanel(ditherPanelId(want)));
  });

  retainFrame();
  onFrame((): void => {
    if (!alive) return;
    retainFrame();
    frames += 1;
    if (!region) return;
    const w = region.width;
    const h = region.height;
    if (w < 2 || h < 2 || region.pixelWidth < 1 || region.pixelHeight < 1) return;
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
      program.tune(DialStore.getValues(ditherPanelId(sceneRef)));
      program.frame(virtualNow());
    } catch (err) {
      dropProgram();
      fail(`dither draw failed: ${err instanceof Error ? err.message : String(err)}`);
    }
    if (frames % 60 === 1) report();
  });

  onCleanup((): void => {
    alive = false;
    generation += 1;
    dropProgram();
    region = null;
  });

  return (
    <View class="relative w-full h-full">
      <GPUView class="w-full h-full" onRegion={(next) => (region = next)} />
      <Show when={error()}>
        {(message) => (
          <View class="absolute left-0 right-0 top-0 bottom-0 flex-col items-center justify-center bg-black px-8">
            <Text class="text-sm text-red-300 text-center">
              {message().split("\n")[0] ?? message()}
            </Text>
          </View>
        )}
      </Show>
    </View>
  );
}
