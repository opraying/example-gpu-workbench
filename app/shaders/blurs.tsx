import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Blurs", order: 2 };

export default function Page() {
  return (
    <DemoBrowser
      track="shaders"
      category="Blurs"
      title="Blurs"
      summary="Gaussian and specialty blurs."
      kicker="@holt/shaders"
    />
  );
}
