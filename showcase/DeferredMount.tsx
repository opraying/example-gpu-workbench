import { createSignal, Show } from "verx/reactive";
import { onFrame, retainFrame } from "verx/lifecycle";

/**
 * Wait N guest frames before mounting children.
 * Entering a demo used to tear down the story grid and mount GPUView in the
 * same turn — that raced taffy retire and wgpu TextureViews. Deferring the
 * GPU subtree lets layout settle first.
 *
 * Must `retainFrame()` while waiting: without it `__holtWantsFrame` goes
 * false and the host parks CADisplayLink, so this waiter never sees frames
 * until a click/drag forces one turn.
 */
export default function DeferredMount(props: {
  frames?: number;
  fallback?: JSX.Element;
  children: JSX.Element;
}) {
  const [ready, setReady] = createSignal(false);
  let seen = 0;
  const need = () => (props.frames && props.frames > 0 ? props.frames : 3);

  onFrame(() => {
    if (ready()) return;
    retainFrame();
    seen += 1;
    if (seen >= need()) setReady(true);
  });

  return (
    <Show when={ready()} fallback={props.fallback ?? null}>
      {props.children}
    </Show>
  );
}
