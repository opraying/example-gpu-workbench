import { createSignal, For, Show } from "verx/reactive";
import { Text, View } from "verx";
import DeferredMount from "./DeferredMount.tsx";
import DetailView from "./DetailView.tsx";
import { Cover, Playground, Story, StoryGrid } from "./chrome.tsx";
import { categorySwatch, coverSwatch } from "./covers.ts";
import { pagesForTrack, type DemoCard, type DemoRef, type TrackId } from "./model.ts";

export default function DemoBrowser(props: {
  track: TrackId;
  category: string;
  title: string;
  summary: string;
  kicker?: string | undefined;
}) {
  const [selected, setSelected] = createSignal<DemoRef | null>(null);
  const page = () =>
    pagesForTrack(props.track).find(
      (entry) => entry.category === props.category || entry.category === props.title,
    );
  const items = () => page()?.items ?? [];
  const hero = () => categorySwatch(props.track, props.category || props.title);

  return (
    <View class="relative w-full h-full bg-slate-950">
      {/* Keep the list mounted so entering a demo does not mass-retire taffy nodes. */}
      <View class="w-full h-full" style={selected() ? { opacity: 0 } : undefined}>
        <Playground kicker={props.kicker} title={props.title} summary={props.summary}>
          <View class="flex-col flex-1 w-full h-full min-w-0" style={{ gap: 12 }}>
            <Cover class={hero()} badge={props.track.toUpperCase()} height={72}>
              <Text class="text-xs text-slate-200">{props.summary}</Text>
            </Cover>
            <Show
              when={items().length > 0}
              fallback={<Text class="text-sm text-slate-400">No demos in this category.</Text>}
            >
              <StoryGrid columns={2} height={148}>
                <For each={items()}>
                  {(item: DemoCard) => (
                    <Story
                      title={item.title}
                      hint={item.detail}
                      fill
                      focusable={!selected()}
                      coverClass={coverSwatch(`${props.track}:${item.id}`)}
                      coverHeight={48}
                      onPress={() => setSelected(item.ref)}
                    >
                      <Text class="text-xs text-sky-400">Open live demo</Text>
                    </Story>
                  )}
                </For>
              </StoryGrid>
            </Show>
            <Text class="text-xs text-slate-400">
              {`${items().length} demos · cover marks the entry · Enter / click opens fullscreen`}
            </Text>
          </View>
        </Playground>
      </View>

      <Show when={selected()}>
        {(demo) => (
          <View class="absolute left-0 right-0 top-0 bottom-0 bg-black">
            <DeferredMount
              frames={3}
              fallback={
                <View class="w-full h-full flex-col items-center justify-center bg-black">
                  <Text class="text-sm text-slate-400">Starting demo…</Text>
                </View>
              }
            >
              <DetailView
                demo={demo()}
                onDemoChange={setSelected}
                onBack={() => setSelected(null)}
              />
            </DeferredMount>
          </View>
        )}
      </Show>
    </View>
  );
}
