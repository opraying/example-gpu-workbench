import { createMemo, createSignal, For, onCleanup } from "verx/reactive";
import { TrafficLightSpacer } from "verx/macos";
import { Text, View } from "verx";
import { CommandPalette, type Command } from "verx/ui";
import { after, onShortcut } from "verx/lifecycle";
import DetailView from "./DetailView.tsx";
import { TRACKS, type TrackId } from "./tracks.ts";
import { allDemoCards, demoCard, demoCategory, firstDemo, type DemoRef } from "./model.ts";

/** Compact floating pill width (prototype --rail). */
const RAIL_WIDTH = 44;
const GLASS = "bg-[#0b1220cc] border border-[#94a3b848] backdrop-blur-md rounded-[14] shadow-md";
const GLASS_CHIP = "px-2 py-1 rounded-md bg-[#0b1220cc] border border-[#94a3b848] backdrop-blur-md";

const RAIL_GLYPHS: readonly { track: TrackId; glyph: string; label: string }[] = [
  { track: "typegpu", glyph: "TG", label: "TypeGPU" },
  { track: "shaders", glyph: "SH", label: "Shaders" },
  { track: "compose", glyph: "CO", label: "Compose" },
  { track: "dither", glyph: "DI", label: "Dither" },
  { track: "three", glyph: "3D", label: "Three" },
];

/**
 * Command Atelier: full-bleed GPU stage, edge-peek workspace rail, glass floats.
 * Chromeless header is guest-drawn beside the traffic lights via TrafficLightSpacer.
 * ⌘K must be `mod+k` (keyboard.ts splits on `+` only).
 */
export function AtelierShell() {
  const landing = firstDemo("typegpu")?.ref ?? ({ track: "typegpu", id: "cube" } as DemoRef);
  const [demo, setDemo] = createSignal<DemoRef>(landing);
  const [paletteOpen, setPaletteOpen] = createSignal(false);
  const [recent, setRecent] = createSignal<string[]>([]);
  const [railOpen, setRailOpen] = createSignal(true);
  let hideRail: (() => void) | undefined;
  let railHover = false;
  let edgeHover = false;

  // Brief peek on boot (prototype).
  const cancelPeek = after(1.2, () => {
    if (!railHover && !edgeHover) setRailOpen(false);
  });
  onCleanup(() => {
    cancelPeek();
    hideRail?.();
  });

  const scheduleHide = () => {
    hideRail?.();
    hideRail = after(0.35, () => {
      if (!railHover && !edgeHover) setRailOpen(false);
    });
  };

  const card = () => demoCard(demo());
  const track = () => TRACKS.find((entry) => entry.id === demo().track);
  const hudLine = () => {
    const workspace = track()?.title ?? demo().track;
    const category = demoCategory(demo());
    const title = card()?.title ?? demo().id;
    const kicker = category ? `${workspace} · ${category}` : workspace;
    return `${kicker} · ${title}`;
  };

  const commands = createMemo<Command[]>(() =>
    allDemoCards().map((item) => {
      const workspace =
        TRACKS.find((entry) => entry.id === item.ref.track)?.title ?? item.ref.track;
      const category = demoCategory(item.ref);
      return {
        id: commandId(item.ref),
        title: item.title,
        group: category ? `${workspace} · ${category}` : workspace,
        keywords: `${item.ref.track} ${item.id} ${item.detail} ${category ?? ""}`,
      };
    }),
  );

  const openPalette = () => setPaletteOpen(true);
  const closePalette = () => setPaletteOpen(false);

  const jumpDemo = (next: DemoRef) => {
    setDemo(next);
    const id = commandId(next);
    setRecent((prev) => [id, ...prev.filter((entry) => entry !== id)].slice(0, 12));
  };

  const jumpWorkspace = (trackId: TrackId) => {
    const first = firstDemo(trackId);
    if (first) jumpDemo(first.ref);
  };

  const runCommand = (id: string) => {
    const next = parseCommandId(id);
    if (next) jumpDemo(next);
  };

  // Hyphen form never matches — keyboard.ts splits chords on `+` only.
  onShortcut("mod+k", () => {
    if (paletteOpen()) closePalette();
    else openPalette();
  });
  onShortcut("/", () => {
    if (paletteOpen()) return false;
    openPalette();
  });
  onShortcut("Escape", () => {
    if (!paletteOpen()) return false;
    closePalette();
  });

  return (
    <View class="relative w-full h-full bg-black overflow-hidden" debugName="AtelierShell">
      <View class="absolute left-0 right-0 top-0 bottom-0 w-full h-full">
        <DetailView demo={demo()} onDemoChange={jumpDemo} chrome="atelier" />
      </View>

      {/* Guest chromeless header: safeArea.t strip beside traffic lights. */}
      <View class="absolute left-0 right-0 top-0 z-20 h-[44] px-3 flex-row items-center app-region-drag">
        <TrafficLightSpacer />
        <Text class="text-xs text-sky-300 font-bold mr-3">{hudLine()}</Text>
        <View
          focusable
          class={`${GLASS_CHIP} app-region-no-drag`}
          onPress={openPalette}
          ariaLabel="Open command palette"
        >
          <Text class="text-xs text-slate-300">⌘K</Text>
        </View>
      </View>

      {/* Thin left hit strip — reveals the floating rail */}
      <View
        class="absolute left-0 top-0 bottom-0 z-20"
        style={{ width: 10 }}
        onHoverIn={() => {
          edgeHover = true;
          hideRail?.();
          setRailOpen(true);
        }}
        onHoverOut={() => {
          edgeHover = false;
          scheduleHide();
        }}
      />

      {/* Full-height column only for vertical centering; pill itself is glass. */}
      <View
        class="absolute left-0 top-0 bottom-0 z-30 flex-col justify-center pointer-events-box-none"
        style={{
          insetL: 8,
          width: RAIL_WIDTH,
          translateX: railOpen() ? 0 : -(RAIL_WIDTH + 24),
          opacity: railOpen() ? 1 : 0,
        }}
      >
        <View
          class={`flex-col items-center app-region-no-drag ${GLASS}`}
          style={{ width: RAIL_WIDTH, paddingT: 10, paddingB: 10 }}
          onHoverIn={() => {
            railHover = true;
            hideRail?.();
            setRailOpen(true);
          }}
          onHoverOut={() => {
            railHover = false;
            scheduleHide();
          }}
          ariaLabel="Workspaces"
        >
          <For each={RAIL_GLYPHS}>
            {(entry) => {
              const on = () => demo().track === entry.track;
              return (
                <View
                  focusable
                  class={
                    on()
                      ? "w-[32] h-[32] mb-2 items-center justify-center rounded-md bg-sky-900/80 border-sky-500 app-region-no-drag"
                      : "w-[32] h-[32] mb-2 items-center justify-center rounded-md hover:bg-sky-900/40 app-region-no-drag"
                  }
                  onPress={() => jumpWorkspace(entry.track)}
                  ariaLabel={entry.label}
                >
                  <Text
                    class={
                      on() ? "text-xs font-bold text-sky-200" : "text-xs font-bold text-slate-400"
                    }
                  >
                    {entry.glyph}
                  </Text>
                </View>
              );
            }}
          </For>
        </View>
      </View>

      <CommandPalette
        open={paletteOpen()}
        commands={commands()}
        recent={recent()}
        onRun={runCommand}
        onClose={closePalette}
        placeholder="Jump to demo…"
      />
    </View>
  );
}

function commandId(ref: DemoRef): string {
  return `${ref.track}:${ref.id}`;
}

function parseCommandId(id: string): DemoRef | undefined {
  const split = id.indexOf(":");
  if (split <= 0) return undefined;
  const track = id.slice(0, split) as TrackId;
  const demoId = id.slice(split + 1);
  if (!TRACKS.some((entry) => entry.id === track) || !demoId) return undefined;
  return { track, id: demoId } as DemoRef;
}

export default AtelierShell;
