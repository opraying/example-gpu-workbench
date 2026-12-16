import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Shapes", order: 6 };

export default function Page() {
  return (
    <DemoBrowser
      track="shaders"
      category="Shapes"
      title="Shapes"
      summary="SDF shapes and fills."
      kicker="@holt/shaders"
    />
  );
}
