import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Packages", order: 3 };

export default function Page() {
  return (
    <DemoBrowser
      track="typegpu"
      category="Packages"
      title="Packages"
      summary="@typegpu/noise, @typegpu/sdf, and related packages."
      kicker="holt/typegpu"
    />
  );
}
