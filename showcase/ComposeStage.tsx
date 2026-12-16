import { Match, Switch, Dynamic } from "verx/reactive";
import { View } from "verx";
import {
  Shader,
  LinearGradient,
  SimplexNoise,
  Blur,
  Vignette,
  ChromaticAberration,
  Circle,
} from "@verx/typegpu/shaders/solid";
import type { ComposePresetId } from "./model.ts";
import DeferredMount from "./DeferredMount.tsx";

/** `@holt/shaders/solid` EffectProps stub only lists gradient/noise fields; compose
 *  presets pass the real runtime knobs (intensity, radius, …) like EffectStage. */
type LooseEffect = (props: Record<string, unknown>) => JSX.Element;

/** Fullscreen nested preset preview — one Shader tree at a time. */
export default function ComposeStage(props: {
  preset: ComposePresetId;
  onStatus?: (status: string) => void;
}) {
  return (
    <View class="w-full h-full bg-black">
      {/* Same settle as EffectStage / DeferredMount — Shader configure+resize
          races TextureViews if the box is still moving after detail open. */}
      <DeferredMount frames={3}>
        <Switch>
          <Match when={props.preset === "noise-over-gradient"}>
            <Shader
              onReady={() => props.onStatus?.("noise-over-gradient · ready")}
              onUnavailable={(reason) => props.onStatus?.(reason)}
            >
              <LinearGradient colorA="#1aff00" colorB="#0000ff" />
              <SimplexNoise colorA="#ffffff" colorB="#000000" scale={3} speed={0.4} seed={1} />
            </Shader>
          </Match>
          <Match when={props.preset === "soft-blur"}>
            <Shader
              onReady={() => props.onStatus?.("soft-blur · ready")}
              onUnavailable={(reason) => props.onStatus?.(reason)}
            >
              <Dynamic component={Blur as LooseEffect} intensity={40}>
                <LinearGradient colorA="#ff7a18" colorB="#2b32b2" />
              </Dynamic>
              <Dynamic
                component={Vignette as LooseEffect}
                color="#000000"
                intensity={0.7}
                radius={0.45}
                falloff={0.4}
              />
            </Shader>
          </Match>
          <Match when={props.preset === "shape-glow"}>
            <Shader
              onReady={() => props.onStatus?.("shape-glow · ready")}
              onUnavailable={(reason) => props.onStatus?.(reason)}
            >
              <LinearGradient colorA="#050505" colorB="#1a1030" />
              <Dynamic component={Circle as LooseEffect} color="#66ccff" radius={0.45} />
              <Dynamic component={ChromaticAberration as LooseEffect} strength={0.35} />
            </Shader>
          </Match>
        </Switch>
      </DeferredMount>
    </View>
  );
}
