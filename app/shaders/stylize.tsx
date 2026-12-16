import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Stylize", order: 7 };

export default function Page() {
  return (
    <DemoBrowser
      track="shaders"
      category="Stylize"
      title="Stylize"
      summary="Looks, film, and stylization."
      kicker="@holt/shaders"
    />
  );
}
