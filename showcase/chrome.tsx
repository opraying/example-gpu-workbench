import { For, Show, children as resolveChildren } from "verx/reactive";
import { Text, View } from "verx";

/**
 * Page chrome for workspace screens.
 * Do not wrap UnderChrome here — sidebar layouts already provide one layer
 * (`lab-layout.tsx`). Overview wraps UnderChrome at the route instead.
 */
export function Playground(props: {
  kicker?: string | undefined;
  title: string;
  summary: string;
  children: JSX.Element;
}) {
  return (
    <View class="flex-col w-full h-full overflow-hidden bg-slate-950">
      <View class="flex-col flex-1 w-full h-full overflow-hidden" style={{ gap: 14 }}>
        <View class="flex-col px-5 pt-5" style={{ gap: 6 }}>
          <Text class="text-xs tracking-wide text-sky-400">{props.kicker ?? "WORKBENCH"}</Text>
          <Text class="text-2xl font-bold text-slate-50">{props.title}</Text>
          <Text class="text-sm text-slate-400">{props.summary}</Text>
        </View>
        <View class="flex-1 min-h-0 overflow-hidden px-5 pb-5">{props.children}</View>
      </View>
    </View>
  );
}

/** Gradient cover strip used on cards and overview heroes. */
export function Cover(props: {
  class: string;
  badge?: string | undefined;
  height?: number | undefined;
  children?: JSX.Element | undefined;
}) {
  const h = props.height ?? 56;
  return (
    <View
      class={`w-full rounded-lg overflow-hidden border-slate-700 ${props.class}`}
      style={{ height: h }}
    >
      <View class="w-full h-full flex-col justify-between p-2">
        <Show when={props.badge}>
          <Text class="text-xs tracking-wide text-white">{props.badge}</Text>
        </Show>
        {props.children}
      </View>
    </View>
  );
}

/** One demo / category card. */
export function Story(props: {
  title: string;
  hint?: string | undefined;
  fill?: boolean | undefined;
  focusable?: boolean | undefined;
  onPress?: (() => void) | undefined;
  coverClass?: string | undefined;
  coverBadge?: string | undefined;
  coverHeight?: number | undefined;
  children?: JSX.Element | undefined;
}) {
  return (
    <View
      focusable={props.focusable}
      onPress={props.onPress}
      class={
        props.fill
          ? "flex-col flex-1 w-full h-full min-w-0 overflow-hidden rounded-xl corner-continuous bg-slate-900 border-slate-700 p-3 focus:border-sky-400"
          : "flex-col rounded-xl corner-continuous bg-slate-900 border-slate-700 p-3 focus:border-sky-400"
      }
      style={{ gap: 8 }}
    >
      <Show when={props.coverClass}>
        <Cover
          class={props.coverClass!}
          badge={props.coverBadge}
          height={props.coverHeight ?? 52}
        />
      </Show>
      <View class="flex-row items-baseline w-full min-w-0" style={{ gap: 8 }}>
        <Text class="text-sm text-slate-50 font-bold shrink-0">{props.title}</Text>
        {props.hint ? (
          <View class="flex-1 min-w-0 overflow-hidden">
            <Text class="text-xs text-slate-400">{props.hint}</Text>
          </View>
        ) : undefined}
      </View>
      {props.children}
    </View>
  );
}

/** Equal story cells. */
export function StoryGrid(props: { columns?: number; height?: number; children: JSX.Element }) {
  const resolved = resolveChildren(() => props.children);
  const columns = () => (props.columns && props.columns > 0 ? props.columns : 2);
  const rows = () => {
    const list = resolved.toArray().filter((node) => node != null && typeof node !== "boolean");
    const size = columns();
    const out: JSX.Element[][] = [];
    for (let i = 0; i < list.length; i += size) out.push(list.slice(i, i + size));
    return out;
  };
  return (
    <View
      class={props.height ? "flex-col w-full min-w-0" : "flex-col flex-1 w-full h-full min-w-0"}
      style={{ gap: 10 }}
    >
      <For each={rows()}>
        {(row) => (
          <View
            class={props.height ? "flex-row w-full min-w-0" : "flex-row w-full min-w-0 flex-1"}
            style={props.height ? { gap: 10, height: props.height } : { gap: 10 }}
          >
            <For each={row}>{(cell) => <View class="flex-1 h-full min-w-0">{cell}</View>}</For>
            <For each={Array.from({ length: Math.max(0, columns() - row.length) })}>
              {() => <View class="flex-1 min-w-0" />}
            </For>
          </View>
        )}
      </For>
    </View>
  );
}
