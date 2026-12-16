import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Transitions", order: 9 };

export default function Page() {
  return (
    <DemoBrowser
      track="shaders"
      category="Transitions"
      title="Transitions"
      summary="Wipes and transitions."
      kicker="@holt/shaders"
    />
  );
}
