import { View } from "verx";
import { Slot } from "verx/navigation";
import { AtelierShell } from "../showcase/AtelierShell.tsx";

// No NSToolbar. The three window buttons stay. The guest draws the atelier
// HUD in that band (rex-port recipe).
export const options = { title: "GPU Workbench", header: "hidden", titlebar: "hidden" };

/**
 * Immersive atelier stage — no native Tabs / toolbar / title chrome.
 * AtelierShell owns the GPU stage / HUD / rail / palette.
 * Slot + app/index.tsx keep guestInitialKey and host initial_screen on `index-0`.
 */
export default function Layout() {
  return (
    <View class="relative w-full h-full bg-black overflow-hidden">
      <AtelierShell />
      <View class="hidden">
        <Slot />
      </View>
    </View>
  );
}
