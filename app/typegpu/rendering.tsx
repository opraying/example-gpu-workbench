import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Rendering", order: 5 };

export default function Page() {
  return (
    <DemoBrowser
      track="typegpu"
      category="Rendering"
      title="Rendering"
      summary="Ray march, lights, shadows, and stylized draws."
      kicker="holt/typegpu"
    />
  );
}
