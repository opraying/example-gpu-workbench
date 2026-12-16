import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Utilities", order: 10 };

export default function Page() {
  return (
    <DemoBrowser
      track="shaders"
      category="Utilities"
      title="Utilities"
      summary="Utility layers and helpers."
      kicker="@holt/shaders"
    />
  );
}
