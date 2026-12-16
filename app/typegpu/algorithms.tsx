import DemoBrowser from "../../showcase/DemoBrowser.tsx";

export const options = { title: "Algorithms", order: 8 };

export default function Page() {
  return (
    <DemoBrowser
      track="typegpu"
      category="Algorithms"
      title="Algorithms"
      summary="Bitonic sort, matmul, jump flood, charts."
      kicker="holt/typegpu"
    />
  );
}
