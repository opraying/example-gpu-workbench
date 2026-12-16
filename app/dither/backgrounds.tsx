import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Backgrounds", order: 1 };

export default function Page() {
  return (
    <DemoBrowser
      track="dither"
      category="Backgrounds"
      title="Backgrounds"
      summary="Full-bleed dithered fields. Gradient is the dithercn DitherGradient port."
      kicker="dithercn"
    />
  );
}
