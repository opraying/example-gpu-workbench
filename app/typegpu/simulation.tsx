import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Simulation", order: 6 };

export default function Page() {
  return (
    <DemoBrowser
      track="typegpu"
      category="Simulation"
      title="Simulation"
      summary="Boids, fluids, slime molds, and life."
      kicker="holt/typegpu"
    />
  );
}
