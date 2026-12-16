import { Show, createEffect, createSignal, onCleanup, Dynamic } from "verx/reactive";
import { View } from "verx";
import { Shader, LinearGradient } from "@verx/typegpu/shaders/solid";
import { setShadersDebug } from "@verx/typegpu/shaders";
import { getShaderByName } from "@verx/typegpu/shaders/registry";
import { DialStore, resolveValues } from "verx/devtools";
setShadersDebug(true);
import { catalogEntry } from "../catalog.ts";
import DeferredMount from "./DeferredMount.tsx";
import {
  flattenDialProps,
  propToDials,
  shaderPanelId,
  syncShape3dTypeFromShape,
  syncShapeTypeFromShape,
} from "./propToDials.ts"; // DIAL_FLATTEN_V2

/** Fullscreen single-effect preview. LightEdge TGSL hotfix reload40. */
export default function EffectStage(props: { name: string; onStatus?: (status: string) => void }) {
  const entry = () => catalogEntry(props.name);
  const [dialProps, setDialProps] = createSignal<Record<string, unknown>>({});

  // Shape Effects default to sphere3D (volumetric). Several materials resolve
  // ready-but-black on the volumetric path in this guest. Pin a 2D analytic
  // circle so materials still get a real SDF silhouette. Do NOT apply this to
  // the Shapes category — those demos *are* the SDF shapes themselves.
  const stageExtras = (): Record<string, unknown> => {
    const e = entry();
    const cat = e?.category ?? "";
    const name = e?.name ?? "";
    const extra: Record<string, unknown> = {};
    if (cat === "Shape Effects") {
      extra.shapeType = "circleSDF";
      extra.shape = JSON.stringify({ type: "circleSDF", radius: 0.35 });
    }
    // ContourLines defaults: lineColor #000 + colorMode source → black-on-black on a dark stage.
    if (name === "ContourLines") {
      // Default lineColor #000 on a dark stage reads as black-on-black; keep source
      // colorMode so the child gradient shows through, with bright contour strokes.
      extra.colorMode = "custom";
      extra.lineColor = "#ffe08a";
      extra.backgroundColor = "transparent";
      extra.levels = 10;
      extra.lineWidth = 2.5;
      extra.softness = 0.15;
    }
    // FilmStock: isolate grade vs child — strength 0 should show LinearGradient child.
    // Also disable halation (recompile at 0) so bloom path cannot zero the frame.
    if (name === "FilmStock") {
      // Explicit strength=1 +halation off to verify LUT grade alone.
      extra.strength = 1;
      extra.halation = 0;
      extra.weave = 0;
    }
    return extra;
  };

  createEffect(() => {
    const name = props.name;
    const extras = stageExtras();
    const meta = getShaderByName(name)?.propsMetadata ?? {};
    // Every EffectStage shader with propsMetadata gets a Dial panel via propToDials
    // (Bulge, FilmStock, ContourLines, …). ContourLines also demos selection + spring.
    const config = {
      ...propToDials(meta, extras),
      ...(name === "ContourLines"
        ? {
            quality: {
              type: "selection" as const,
              options: [
                { value: "draft", label: "Draft" },
                { value: "good", label: "Good" },
                { value: "ultra", label: "Ultra" },
              ],
              default: "good",
            },
            transitionSpring: {
              type: "spring" as const,
              default: { type: "time", bounce: 0.04, duration: 0.5 },
            },
          }
        : {}),
    };
    const id = shaderPanelId(name);
    const allowed = new Set<string>([...Object.keys(meta), ...Object.keys(extras)]);
    // shape dial writes JSON; shapeType is compile-time and often has no ui, so ensure it can pass through.
    if ("shape" in meta || "shape" in extras) allowed.add("shapeType");
    if ("shape3d" in meta || "shape3d" in extras) allowed.add("shape3dType");
    if (Object.keys(config).length === 0) {
      setDialProps({});
      return;
    }
    DialStore.registerPanel(id, name, config);
    const sync = (): void => {
      const flat = flattenDialProps(
        resolveValues(config, DialStore.getValues(id)) as Record<string, unknown>,
        allowed,
      );
      const next: Record<string, unknown> = {};
      for (const [key, value] of Object.entries(flat)) {
        if (allowed.has(key)) next[key] = value;
      }
      // Keep shapeType in lockstep with shape JSON so SDF kernels recompile to the preset.
      syncShapeTypeFromShape(next);
      syncShape3dTypeFromShape(next);
      if (typeof next.shapeType === "string") allowed.add("shapeType");
      if (typeof next.shape3dType === "string") allowed.add("shape3dType");
      setDialProps(next);
    };
    sync();
    const unsub = DialStore.subscribe(id, sync);
    onCleanup(() => {
      unsub();
      DialStore.unregisterPanel(id);
    });
  });

  const effectProps = (): Record<string, unknown> => ({
    ...stageExtras(),
    ...dialProps(),
  });

  return (
    <View class="w-full h-full bg-black">
      <Show when={entry()} keyed>
        {(effect) => (
          <DeferredMount frames={3}>
            <Shader
              onReady={() => props.onStatus?.(`${effect.name} · ready`)}
              onUnavailable={(reason) => props.onStatus?.(`${effect.name} · ${reason}`)}
            >
              <Dynamic component={effect.Component} {...effectProps()}>
                <LinearGradient colorA="#ff3300" colorB="#0033ff" />
              </Dynamic>
            </Shader>
          </DeferredMount>
        )}
      </Show>
    </View>
  );
}
