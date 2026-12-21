import { terminalFont, terminalTheme } from "./xtermTheme";

function luminance(hex: string): number {
  const channels = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
  const [r = 0, g = 0, b = 0] = channels.map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return ((hi ?? 0) + 0.05) / ((lo ?? 0) + 0.05);
}

describe("terminalTheme", () => {
  it("takes every colour from the design tokens", () => {
    const theme = terminalTheme();
    const colours = Object.values(theme);
    expect(colours).toHaveLength(21);
    for (const colour of colours) expect(colour).toMatch(/^#[0-9a-f]{6}$/);
    expect(theme.brightMagenta).toBeDefined();
  });

  it("keeps every ANSI colour readable as text on the background (WCAG AA, 4.5:1)", () => {
    const { background, cursor, cursorAccent, selectionBackground, foreground, ...ansi } = terminalTheme();
    expect(Object.keys(ansi)).toHaveLength(16);
    for (const [name, colour] of Object.entries(ansi)) {
      expect({ name, ratio: contrast(String(colour), String(background)) >= 4.5 }).toEqual({ name, ratio: true });
    }
    expect(contrast(String(foreground), String(background))).toBeGreaterThan(4.5);
    expect(cursor).toBeDefined();
    expect(cursorAccent).toBeDefined();
    expect(selectionBackground).toBeDefined();
  });

  it("uses the mono font stack", () => {
    expect(terminalFont()).toMatch(/JetBrains Mono/);
  });
});
