import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Print", order: 5 };

export default function Page() {
  return (
    <DemoBrowser
      track="dither"
      category="Print"
      title="Print"
      summary="Halftone dots and dithered fades."
      kicker="dithercn"
    />
  );
}
