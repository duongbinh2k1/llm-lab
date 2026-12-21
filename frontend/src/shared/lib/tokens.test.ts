import { readColorToken, toLongHex } from "./tokens";

describe("toLongHex", () => {
  it.each([
    ["#fff", "#ffffff"],
    [" #0070F3 ", "#0070f3"],
    ["#666", "#666666"],
    ["rgb(0, 0, 0)", null],
    ["", null],
  ])("%s -> %s", (input, output) => {
    expect(toLongHex(input)).toBe(output);
  });
});

describe("readColorToken", () => {
  it("reads a real token as six-digit hex", () => {
    expect(readColorToken(getComputedStyle(document.documentElement), "--bg")).toMatch(/^#[0-9a-f]{6}$/);
  });

  it("fails loudly on a missing token", () => {
    expect(() => readColorToken(getComputedStyle(document.documentElement), "--no-such-token")).toThrow(/--no-such-token/);
  });
});
