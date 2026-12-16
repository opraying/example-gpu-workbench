import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "React", order: 4 };

export default function Page() {
  return (
    <DemoBrowser
      track="typegpu"
      category="React"
      title="React"
      summary="Frame-driven ports of the React samples."
      kicker="holt/typegpu"
    />
  );
}
