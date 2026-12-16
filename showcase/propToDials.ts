// Adapter: shader propsMetadata → DialKit DialConfig.
// Supports range/number/checkbox/select/color/text/origin/position, plus
// gradient-stops / list / shape3d Dial kinds, lightweight fallbacks
// (image/video-upload→text, font-family→text, font-weight→slider, shape→2D presets).
// `layer` is skipped (needs a layer picker).
// Props with `ui.group` nest under a folder so DialPanel can collapse sections.

import type { ColorStop, DialConfig, ListItemFieldSpec } from "verx/devtools";
import { DEFAULT_MAX_COLOR_STOPS, shape3dDefaultJson } from "verx/devtools";

export type PropMeta = {
  readonly ui?: {
    readonly type?: string | readonly string[];
    readonly min?: number;
    readonly max?: number;
    readonly step?: number;
    readonly options?: readonly (string | { readonly label: string; readonly value: unknown })[];
    readonly label?: string;
    readonly group?: string;
    readonly hidden?: boolean;
    /** List prop item field specs (`ui.type: "list"`). */
    readonly item?: Readonly<Record<string, ListItemFieldSpec>>;
    readonly maxItems?: number;
    readonly minItems?: number;
    readonly itemLabel?: string;
  };
  readonly default?: unknown;
  readonly description?: string;
};

/** ui.type values that map to a Dial control (native or fallback). */
const DIAL_TYPES = new Set([
  "range",
  "number",
  "checkbox",
  "select",
  "color",
  "text",
  "origin",
  "position",
  // Fallbacks — reuse existing Dial primitives (no new control kinds).
  "image-upload",
  "video-upload",
  "font-family",
  "font-weight",
  "shape",
  "gradient-stops",
  "list",
  "shape3d",
  // `layer` needs a layer picker — intentionally unmapped.
]);

const ORIGIN_OPTIONS = [
  "center",
  "top-left",
  "top",
  "top-right",
  "left",
  "right",
  "bottom-left",
  "bottom",
  "bottom-right",
] as const;

/**
 * 2D analytic presets for `ui.type: "shape"`. Matches EffectStage's circleSDF
 * pin for Shape Effects (volumetric 3D often ready-but-black in the guest).
 * Option values are full shape JSON so the dial writes the prop the shader expects.
 */
const SHAPE_2D_PRESETS: readonly {
  readonly label: string;
  readonly type: string;
  readonly json: string;
}[] = [
  { label: "Circle", type: "circleSDF", json: JSON.stringify({ type: "circleSDF", radius: 0.35 }) },
  {
    label: "Rounded Rect",
    type: "roundedRectSDF",
    json: JSON.stringify({ type: "roundedRectSDF", radius: 0.28, height: 0.22, rounding: 0.06 }),
  },
  {
    label: "Ellipse",
    type: "ellipseSDF",
    json: JSON.stringify({ type: "ellipseSDF", radius: 0.35, height: 0.22 }),
  },
  { label: "Heart", type: "heartSDF", json: JSON.stringify({ type: "heartSDF", radius: 0.32 }) },
  {
    label: "Star",
    type: "starSDF",
    json: JSON.stringify({ type: "starSDF", radius: 0.32, sides: 5, innerRatio: 0.45 }),
  },
  {
    label: "Ring",
    type: "ringSDF",
    json: JSON.stringify({ type: "ringSDF", radius: 0.32, innerRatio: 0.55 }),
  },
  {
    label: "Cross",
    type: "crossSDF",
    json: JSON.stringify({ type: "crossSDF", radius: 0.32, innerRatio: 0.28, rounding: 0.04 }),
  },
  {
    label: "Flower",
    type: "flowerSDF",
    json: JSON.stringify({ type: "flowerSDF", radius: 0.32, sides: 6, innerRatio: 0.5 }),
  },
];

function primaryType(type: string | readonly string[] | undefined): string | undefined {
  if (!type) return undefined;
  for (const entry of Array.isArray(type) ? type : [type]) {
    if (DIAL_TYPES.has(entry)) return entry;
  }
  return undefined;
}

function optionValue(option: string | { readonly label: string; readonly value: unknown }): string {
  return typeof option === "string" ? option : String(option.value);
}

function asXY(value: unknown, fallback: { x: number; y: number }): { x: number; y: number } {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const rec = value as { x?: unknown; y?: unknown };
    return {
      x: typeof rec.x === "number" ? rec.x : fallback.x,
      y: typeof rec.y === "number" ? rec.y : fallback.y,
    };
  }
  return fallback;
}

/** Prefer matching a preset JSON; else fall back to circle (EffectStage default). */
function shapeDefault(seeded: unknown, metaDefault: unknown): string {
  const candidates = [seeded, metaDefault];
  for (const raw of candidates) {
    if (typeof raw !== "string" || !raw) continue;
    for (const preset of SHAPE_2D_PRESETS) {
      if (preset.json === raw) return raw;
    }
    try {
      const type = (JSON.parse(raw) as { type?: unknown }).type;
      if (typeof type === "string") {
        const hit = SHAPE_2D_PRESETS.find((p) => p.type === type);
        if (hit) return hit.json;
      }
    } catch {
      /* ignore */
    }
  }
  return SHAPE_2D_PRESETS[0]!.json;
}

/**
 * When a dial writes `shape` JSON, also set `shapeType` so compile-time SDF
 * samplers pick the matching kernel (EffectStage Shape Effects pin both).
 */
export function syncShapeTypeFromShape(props: Record<string, unknown>): void {
  const raw = props.shape;
  if (typeof raw !== "string" || !raw) return;
  try {
    const type = (JSON.parse(raw) as { type?: unknown }).type;
    if (typeof type === "string" && type.length > 0) props.shapeType = type;
  } catch {
    /* leave shapeType alone */
  }
}

export { syncShape3dTypeFromShape } from "verx/devtools";

function isColorStopArray(value: unknown): value is ColorStop[] {
  if (!Array.isArray(value)) return false;
  return value.every(
    (item) =>
      typeof item === "object" &&
      item !== null &&
      typeof (item as ColorStop).color === "string" &&
      typeof (item as ColorStop).position === "number",
  );
}

function gradientStopsDefault(seeded: unknown, metaDefault: unknown): ColorStop[] | null {
  for (const raw of [seeded, metaDefault]) {
    if (raw === null) return null;
    if (isColorStopArray(raw)) return raw;
  }
  return null;
}

function listItemsDefault(
  seeded: unknown,
  metaDefault: unknown,
  item: Readonly<Record<string, ListItemFieldSpec>>,
  minItems: number,
): Record<string, unknown>[] {
  for (const raw of [seeded, metaDefault]) {
    if (Array.isArray(raw)) {
      return raw.map((row) =>
        typeof row === "object" && row !== null && !Array.isArray(row)
          ? { ...(row as Record<string, unknown>) }
          : defaultListRow(item),
      );
    }
  }
  if (minItems <= 0) return [];
  return Array.from({ length: minItems }, () => defaultListRow(item));
}

function defaultListRow(
  item: Readonly<Record<string, ListItemFieldSpec>>,
): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, spec] of Object.entries(item)) {
    out[key] = spec.default;
  }
  return out;
}

function leafEntry(
  kind: string,
  meta: PropMeta,
  ui: NonNullable<PropMeta["ui"]>,
  seeded: unknown,
): DialConfig[string] | undefined {
  switch (kind) {
    case "range":
    case "number": {
      const fallback = typeof meta.default === "number" ? meta.default : 0;
      const def = typeof seeded === "number" ? seeded : fallback;
      const min = ui.min ?? 0;
      const max = ui.max ?? (def > 0 ? def * 3 : 1);
      return typeof ui.step === "number" ? [def, min, max, ui.step] : [def, min, max];
    }
    case "checkbox": {
      const fallback = typeof meta.default === "boolean" ? meta.default : false;
      return typeof seeded === "boolean" ? seeded : fallback;
    }
    case "select": {
      const options = (ui.options ?? []).map(optionValue);
      const fallback = typeof meta.default === "string" ? meta.default : (options[0] ?? "");
      const def = typeof seeded === "string" ? seeded : fallback;
      return { type: "select", options, default: def };
    }
    case "origin": {
      const options = [...ORIGIN_OPTIONS];
      const fallback = typeof meta.default === "string" ? meta.default : "center";
      const def = typeof seeded === "string" ? seeded : fallback;
      return { type: "selection", options, default: def };
    }
    case "color": {
      const fallback = typeof meta.default === "string" ? meta.default : "#000000";
      const def = typeof seeded === "string" ? seeded : fallback;
      return { type: "color", default: def };
    }
    case "text":
    case "image-upload":
    case "video-upload":
    case "font-family": {
      // Uploads: URL text field (no native file picker in Dial). Fonts: family name.
      const fallback = typeof meta.default === "string" ? meta.default : "";
      const def = typeof seeded === "string" ? seeded : fallback;
      return { type: "text", default: def };
    }
    case "font-weight": {
      const fallbackNum = typeof meta.default === "number" ? meta.default : 400;
      const seededNum =
        typeof seeded === "number"
          ? seeded
          : typeof seeded === "string" && seeded.trim() !== ""
            ? Number(seeded)
            : NaN;
      const def = Number.isFinite(seededNum) ? seededNum : fallbackNum;
      return [def, 100, 900, 100];
    }
    case "shape": {
      const def = shapeDefault(seeded, meta.default);
      return {
        type: "select",
        options: SHAPE_2D_PRESETS.map((p) => ({ label: p.label, value: p.json })),
        default: def,
      };
    }
    case "gradient-stops": {
      const def = gradientStopsDefault(seeded, meta.default);
      return {
        type: "gradient-stops",
        default: def,
        maxStops: DEFAULT_MAX_COLOR_STOPS,
      };
    }
    case "list": {
      const item = ui.item;
      if (!item || typeof ui.maxItems !== "number") return undefined;
      const minItems = ui.minItems ?? 0;
      const def = listItemsDefault(seeded, meta.default, item, minItems);
      return {
        type: "list",
        item,
        maxItems: ui.maxItems,
        minItems,
        itemLabel: ui.itemLabel,
        default: def,
      };
    }
    case "shape3d": {
      const def = shape3dDefaultJson(seeded, meta.default);
      return { type: "shape3d", default: def };
    }
    case "position": {
      const fallback = asXY(meta.default, { x: 0.5, y: 0.5 });
      const def = asXY(seeded, fallback);
      // Nested folder under the prop key so resolveValues yields { x, y }.
      // flattenDialProps retains this object when `propKeys` includes the key.
      return {
        x: [def.x, 0, 1, 0.01],
        y: [def.y, 0, 1, 0.01],
      };
    }
    default:
      return undefined;
  }
}

/**
 * Map shader `propsMetadata` into a DialConfig. When `seed` has a value for a
 * prop (e.g. EffectStage hardcoded ContourLines extras), that value becomes
 * the dial default so the panel opens already matching the stage.
 *
 * `ui.group` values become collapsible folders (Photo Stack sections).
 * Position props nest as `{ x, y }` under the prop key (not the ui.group), so
 * the object survives flatten when propKeys are passed.
 */
export function propToDials(
  propsMetadata: Readonly<Record<string, PropMeta>>,
  seed: Readonly<Record<string, unknown>> = {},
): DialConfig {
  const ungrouped: Record<string, DialConfig[string]> = {};
  const groups = new Map<string, Record<string, DialConfig[string]>>();
  const groupOrder: string[] = [];

  for (const [key, meta] of Object.entries(propsMetadata)) {
    const ui = meta.ui;
    if (!ui || ui.hidden) continue;
    const kind = primaryType(ui.type);
    if (!kind) continue;
    const seeded = Object.prototype.hasOwnProperty.call(seed, key) ? seed[key] : undefined;
    const entry = leafEntry(kind, meta, ui, seeded);
    if (entry === undefined) continue;

    // Position stays keyed by prop name (object {x,y}); still place under ui.group
    // when set so the panel sections match Photo Stack.
    const group = typeof ui.group === "string" ? ui.group.trim() : "";
    if (group) {
      let bucket = groups.get(group);
      if (!bucket) {
        bucket = {};
        groups.set(group, bucket);
        groupOrder.push(group);
      }
      bucket[key] = entry;
    } else {
      ungrouped[key] = entry;
    }
  }

  const config: Record<string, DialConfig[string]> = { ...ungrouped };
  for (const name of groupOrder) {
    config[name] = groups.get(name)!;
  }
  return config;
}

/**
 * Flatten nested dial resolveValues trees back to shader prop bags.
 * When `propKeys` is provided, objects whose key is a real shader prop (e.g.
 * position `{x,y}`) are kept intact; only synthetic folder names are unwrapped.
 */
export function flattenDialProps(
  value: Readonly<Record<string, unknown>>,
  propKeys?: ReadonlySet<string>,
): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, child] of Object.entries(value)) {
    if (child !== null && typeof child === "object" && !Array.isArray(child)) {
      if (propKeys?.has(key)) {
        out[key] = child;
      } else {
        Object.assign(out, flattenDialProps(child as Record<string, unknown>, propKeys));
      }
    } else {
      out[key] = child;
    }
  }
  return out;
}

export function shaderPanelId(name: string): string {
  return `shader:${name}`;
}
