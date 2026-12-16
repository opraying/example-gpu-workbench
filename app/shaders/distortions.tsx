import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Distortions", order: 3 };

export default function Page() {
  return (
    <DemoBrowser
      track="shaders"
      category="Distortions"
      title="Distortions"
      summary="Warps, ripples, and lens-like distortions."
      kicker="@holt/shaders"
    />
  );
}
