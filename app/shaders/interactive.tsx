import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Interactive", order: 4 };

export default function Page() {
  return (
    <DemoBrowser
      track="shaders"
      category="Interactive"
      title="Interactive"
      summary="Pointer-driven and interactive fields."
      kicker="@holt/shaders"
    />
  );
}
