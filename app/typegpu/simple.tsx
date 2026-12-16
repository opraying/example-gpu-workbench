import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Simple", order: 2 };

export default function Page() {
  return (
    <DemoBrowser
      track="typegpu"
      category="Simple"
      title="Simple"
      summary="Ports of TypeGPU simple/* examples."
      kicker="holt/typegpu"
    />
  );
}
