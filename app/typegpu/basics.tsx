import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Basics", order: 1 };

export default function Page() {
  return (
    <DemoBrowser
      track="typegpu"
      category="Basics"
      title="Basics"
      summary="Meshes, uniforms, compute dispatch, and core WebGPU samples."
      kicker="holt/typegpu"
    />
  );
}
