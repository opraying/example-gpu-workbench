import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Textures", order: 2 };

export default function Page() {
  return (
    <DemoBrowser
      track="dither"
      category="Textures"
      title="Textures"
      summary="Noise fields from dithercn — smoke, ridges, contours."
      kicker="dithercn"
    />
  );
}
