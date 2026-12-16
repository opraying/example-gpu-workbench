import { createSignal } from "verx/reactive";
import { Text, View } from "verx";
import { useRouter } from "verx/navigation";
import DeferredMount from "../../showcase/DeferredMount.tsx";
import DetailView from "../../showcase/DetailView.tsx";
import type { DemoRef } from "../../showcase/model.ts";

export const options = { title: "Noise / Gradient", order: 1 };

export default function Page() {
  const router = useRouter();
  const [demo, setDemo] = createSignal<DemoRef>({ track: "compose", id: "noise-over-gradient" });
  return (
    <DeferredMount
      frames={3}
      fallback={
        <View class="w-full h-full flex-col items-center justify-center bg-black">
          <Text class="text-sm text-slate-400">Starting demo…</Text>
        </View>
      }
    >
      <DetailView demo={demo()} onDemoChange={setDemo} onBack={() => router.navigate("/compose")} />
    </DeferredMount>
  );
}
