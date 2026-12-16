import { createEffect, createSignal, Match, Show, Switch } from "verx/reactive";
import { FocusScope } from "verx/ui";
import { Portal, Text, View } from "verx";
import { DialRoot } from "verx/devtools";
import { onFrame, onShortcut, retainFrame } from "verx/lifecycle";
import TypeGpuStage from "../typegpu/TypeGpuStage.tsx";
import type { TypeGpuSceneId } from "../typegpu/scenes.ts";
import DitherStage from "../dither/DitherStage.tsx";
import type { DitherSceneId } from "../dither/scenes.ts";
import ThreeStage from "../three/ThreeStage.tsx";
import type { ThreeSceneId } from "../three/scenes.ts";
import EffectStage from "./EffectStage.tsx";
import ComposeStage from "./ComposeStage.tsx";
import { demoCard, neighborDemo, type ComposePresetId, type DemoRef } from "./model.ts";

export default function DetailView(props: {
  demo: DemoRef;
  onDemoChange: (demo: DemoRef) => void;
  /** Browser overlay returns to the card grid. Omitted in atelier chrome. */
  onBack?: () => void;
  /** `atelier`: stage-only chrome (no Back / title HUD — shell owns those). */
  chrome?: "browser" | "atelier";
}) {
  const atelier = () => props.chrome === "atelier";
  const [status, setStatus] = createSignal("booting");
  const [stageReady, setStageReady] = createSignal(false);
  const [leaving, setLeaving] = createSignal(false);
  const card = () => demoCard(props.demo);
  const demoId = () => `${props.demo.track}:${props.demo.id}`;

  // Defer GPU mount once when detail opens. Do NOT reset on L/R demo changes:
  // remounting <GPUView> retires taffy nodes + region TextureViews mid-flight
  // (TextureViewId assertion / taffy SlotMap panic). Scene switches stay on the
  // same stage via props (TypeGpuStage sceneId / EffectStage name / Compose preset).
  // `opened` is a plain flag so flipping stageReady does not re-enter this effect
  // and clobber the stage status with "switching".
  let opened = false;
  createEffect(() => {
    demoId();
    if (opened) {
      setStatus("switching");
      return;
    }
    setStatus("preparing");
    let seen = 0;
    // onFrame's onCleanup is scoped to this effect run — re-entry disposes the prior waiter.
    // retainFrame while waiting or the host parks DisplayLink (same as DeferredMount).
    onFrame(() => {
      if (opened || leaving()) return;
      retainFrame();
      seen += 1;
      if (seen >= 3) {
        opened = true;
        setStageReady(true);
      }
    });
  });

  const step = (delta: number) => {
    if (leaving()) return;
    const next = neighborDemo(props.demo, delta);
    if (next) props.onDemoChange(next.ref);
  };

  // Stop frames / unmount GPU first, then back out next ticks so GPUView
  // teardown does not share a tick with setSelected(null).
  const requestBack = () => {
    if (atelier() || !props.onBack || leaving()) return;
    setLeaving(true);
    setStageReady(false);
    setStatus("leaving");
    let seen = 0;
    onFrame(() => {
      retainFrame();
      seen += 1;
      if (seen >= 2) props.onBack?.();
    });
  };

  // Keyboard only (holt onShortcut). No gamepad BTN.* wiring — host maps
  // arrows for focus elsewhere; FocusScope below keeps L/R here.
  onShortcut("ArrowLeft", () => step(-1));
  onShortcut("ArrowRight", () => step(1));
  onShortcut("Escape", () => {
    if (atelier()) return false;
    requestBack();
  });

  return (
    <FocusScope
      class="relative w-full h-full bg-black overflow-hidden"
      autoFocus
      restoreFocus={false}
    >
      <Show when={!atelier()}>
        <View class="absolute left-0 right-0 top-0 z-10 flex-row items-start justify-between px-4 pt-3">
          <View
            focusable
            class="px-2 py-1 rounded-md bg-slate-900 border-slate-700"
            onPress={requestBack}
          >
            <Text class="text-xs text-white">Back</Text>
          </View>
          <View class="flex-col items-end gap-1 px-2 py-1 rounded-md bg-slate-900">
            <Text class="text-sm text-white font-bold">{card()?.title ?? props.demo.id}</Text>
            <Text class="text-xs text-slate-300">{card()?.detail ?? ""}</Text>
          </View>
        </View>
      </Show>

      <View class="w-full h-full">
        <Show
          when={stageReady() && !leaving()}
          fallback={
            <View class="w-full h-full flex-col items-center justify-center">
              <Text class="text-sm text-slate-500">
                {leaving() ? "Closing…" : "Preparing GPU…"}
              </Text>
            </View>
          }
        >
          <Switch>
            {/* Key Match on track only — keying on the demo object remounted the
                GPU subtree on every L/R neighbor step and raced host teardown. */}
            <Match when={props.demo.track === "typegpu"}>
              <TypeGpuStage sceneId={props.demo.id as TypeGpuSceneId} onStatus={setStatus} />
            </Match>
            <Match when={props.demo.track === "shaders"}>
              <EffectStage name={props.demo.id} onStatus={setStatus} />
            </Match>
            <Match when={props.demo.track === "compose"}>
              <ComposeStage preset={props.demo.id as ComposePresetId} onStatus={setStatus} />
            </Match>
            <Match when={props.demo.track === "dither"}>
              <DitherStage sceneId={props.demo.id as DitherSceneId} onStatus={setStatus} />
            </Match>
            <Match when={props.demo.track === "three"}>
              <ThreeStage sceneId={props.demo.id as ThreeSceneId} onStatus={setStatus} />
            </Match>
          </Switch>
        </Show>
      </View>

      {/* Bottom glass bar — insetL/R/B pins track the window on resize. */}
      <Portal>
        <View
          class={
            atelier()
              ? "absolute flex-row items-center justify-between px-3 py-2 rounded-[10] shadow-md bg-[#0b1220cc] border border-[#94a3b848] backdrop-blur-md app-region-no-drag"
              : "absolute left-3 right-3 bottom-2 flex-row items-center justify-between px-3 py-1 rounded-lg shadow-md bg-slate-900 border-slate-700 app-region-no-drag"
          }
          style={atelier() ? { insetL: 16, insetR: 16, insetB: 14 } : undefined}
        >
          <Text class="text-xs text-slate-300">{status()}</Text>
          <Text class="text-xs text-slate-500">
            {atelier() ? "← / → next · ⌘K jump" : "← / → next · Esc Back"}
          </Text>
        </View>
      </Portal>
      <DialRoot position="top-right" />
    </FocusScope>
  );
}
