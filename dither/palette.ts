// Named inks. Theme is a JS record, not CSS variables — Holt has no CSS engine.

export const DITHER_COLOR_NAMES = [
  "ink",
  "blue",
  "purple",
  "green",
  "pink",
  "orange",
  "red",
  "grey",
] as const;

export type DitherColorName = (typeof DITHER_COLOR_NAMES)[number];

export type Rgb = [number, number, number];

export const PAPER_RGB: Rgb = [0.008, 0.024, 0.09];

export const INK_RGB: Record<DitherColorName, Rgb> = {
  ink: [0.42, 0.3, 0.86],
  blue: [0.22, 0.48, 0.84],
  purple: [0.55, 0.28, 0.78],
  green: [0.26, 0.68, 0.4],
  pink: [0.84, 0.36, 0.62],
  orange: [0.9, 0.54, 0.2],
  red: [0.84, 0.26, 0.26],
  grey: [0.55, 0.55, 0.55],
};

export function paperRgb(): readonly [number, number, number] {
  return PAPER_RGB;
}

export function inkRgb(name: string): readonly [number, number, number] {
  return INK_RGB[name as DitherColorName] ?? INK_RGB.ink;
}

export type DitherTheme = {
  paper?: readonly [number, number, number];
  ink?: readonly [number, number, number];
  colors?: Partial<Record<DitherColorName, readonly [number, number, number]>>;
};

function writeRgb(target: Rgb, next: readonly [number, number, number]): void {
  target[0] = next[0];
  target[1] = next[1];
  target[2] = next[2];
}

/** Replace paper / named inks. Next `frame()` uploads the new colours. */
export function setDitherTheme(theme: DitherTheme): void {
  if (theme.paper) writeRgb(PAPER_RGB, theme.paper);
  if (theme.ink) writeRgb(INK_RGB.ink, theme.ink);
  if (theme.colors) {
    for (const name of DITHER_COLOR_NAMES) {
      const rgb = theme.colors[name];
      if (rgb) writeRgb(INK_RGB[name], rgb);
    }
  }
}
