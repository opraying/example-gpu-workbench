import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Images", order: 9 };

export default function Page() {
  return (
    <DemoBrowser
      track="dither"
      category="Images"
      title="Images"
      summary="Synthetic luma dithered in-shader — no JPEG upload."
      kicker="dithercn"
    />
  );
}
