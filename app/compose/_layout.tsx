import { Slot } from "verx/navigation";

export const options = { title: "Compose", icon: "square.on.square", order: 3 };

export default function Layout() {
  return <Slot />;
}
