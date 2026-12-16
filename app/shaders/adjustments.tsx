import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Adjustments", order: 1 };

export default function Page() {
  return (
    <DemoBrowser
      track="shaders"
      category="Adjustments"
      title="Adjustments"
      summary="Color and tone adjustments."
      kicker="@holt/shaders"
    />
  );
}
