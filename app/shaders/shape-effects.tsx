import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Shape Effects", order: 5 };

export default function Page() {
  return (
    <DemoBrowser
      track="shaders"
      category="Shape Effects"
      title="Shape Effects"
      summary="Effects that need or produce shape coverage."
      kicker="@holt/shaders"
    />
  );
}
