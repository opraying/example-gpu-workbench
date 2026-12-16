import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Text", order: 8 };

export default function Page() {
  return (
    <DemoBrowser
      track="dither"
      category="Text"
      title="Text"
      summary="5x7 bitmap letters — not selectable DOM text."
      kicker="dithercn"
    />
  );
}
