import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Charts", order: 6 };

export default function Page() {
  return (
    <DemoBrowser
      track="dither"
      category="Charts"
      title="Charts"
      summary="Dithered chart fields from fake data — not the SVG FillPattern widgets."
      kicker="dithercn"
    />
  );
}
