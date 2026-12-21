import { IS_MAC, isTabTrapToggle } from "./platform";

const key = (overrides: Partial<Pick<KeyboardEvent, "key" | "ctrlKey" | "shiftKey" | "altKey" | "metaKey">>) => ({
  key: "m",
  ctrlKey: true,
  shiftKey: false,
  altKey: false,
  metaKey: false,
  ...overrides,
});

describe("isTabTrapToggle (jsdom is not a Mac: Ctrl+M)", () => {
  it("runs on a non-Mac user agent", () => {
    expect(IS_MAC).toBe(false);
  });

  it("matches Ctrl+M in either case", () => {
    expect(isTabTrapToggle(key({}))).toBe(true);
    expect(isTabTrapToggle(key({ key: "M" }))).toBe(true);
  });

  it.each([
    ["without Ctrl", { ctrlKey: false }],
    ["with Shift", { shiftKey: true }],
    ["with Alt", { altKey: true }],
    ["with Meta", { metaKey: true }],
    ["another key", { key: "n" }],
  ])("ignores %s", (_, overrides) => {
    expect(isTabTrapToggle(key(overrides))).toBe(false);
  });
});
