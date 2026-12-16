import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Geometry", order: 7 };

export default function Page() {
  return (
    <DemoBrowser
      track="typegpu"
      category="Geometry"
      title="Geometry"
      summary="Circles, lines, and geometry helpers."
      kicker="holt/typegpu"
    />
  );
}
