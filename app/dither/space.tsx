import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Space", order: 3 };

export default function Page() {
  return (
    <DemoBrowser
      track="dither"
      category="Space"
      title="Space"
      summary="Starfield, tunnel, and eclipse fields from dithercn."
      kicker="dithercn"
    />
  );
}
