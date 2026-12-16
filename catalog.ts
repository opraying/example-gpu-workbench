import { getShaderByName } from "@verx/typegpu/shaders/registry";
import { ALLOWED, type EffectModule } from "./shaders/allowlist.ts";

export type CatalogEntry = EffectModule & {
  readonly category: string;
  readonly description: string;
};

/** Allowlisted effects joined with registry category / description. */
const CATALOG: readonly CatalogEntry[] = ALLOWED.map((effect) => {
  const entry = getShaderByName(effect.name);
  return {
    ...effect,
    category: entry?.category ?? "Uncategorized",
    description: entry?.definition.description ?? "",
  };
});

export function catalogByCategory(): {
  readonly category: string;
  readonly items: readonly CatalogEntry[];
}[] {
  const map = new Map<string, CatalogEntry[]>();
  for (const item of CATALOG) {
    const list = map.get(item.category) ?? [];
    list.push(item);
    map.set(item.category, list);
  }
  return [...map.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([category, items]) => ({ category, items }));
}

export function catalogEntry(name: string): CatalogEntry | undefined {
  return CATALOG.find((item) => item.name === name);
}
