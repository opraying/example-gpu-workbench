import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Interface", order: 7 };

export default function Page() {
  return (
    <DemoBrowser
      track="dither"
      category="Interface"
      title="Interface"
      summary="Loader, skeleton, progress, and divider as full-screen dither fields."
      kicker="dithercn"
    />
  );
}
