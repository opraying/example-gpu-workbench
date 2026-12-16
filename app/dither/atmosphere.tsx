import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Atmosphere", order: 4 };

export default function Page() {
  return (
    <DemoBrowser
      track="dither"
      category="Atmosphere"
      title="Atmosphere"
      summary="Aurora curtains and rising smoke from dithercn."
      kicker="dithercn"
    />
  );
}
