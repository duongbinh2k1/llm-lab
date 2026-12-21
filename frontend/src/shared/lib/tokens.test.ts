import { toLongHex } from "./editorTheme";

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
