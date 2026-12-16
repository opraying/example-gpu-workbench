import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Textures", order: 8 };

export default function Page() {
  return (
    <DemoBrowser
      track="shaders"
      category="Textures"
      title="Textures"
      summary="Noise, materials, and texture generators."
      kicker="@holt/shaders"
    />
  );
}
