import { normalizeDisplayMath } from "./math";

describe("normalizeDisplayMath", () => {
  it("turns a one-line $$...$$ into a display block", () => {
    expect(normalizeDisplayMath("a\n$$x^2$$\nb")).toBe("a\n$$\nx^2\n$$\nb");
  });

  it("leaves inline $$ inside a sentence, and code, alone", () => {
    const text = "Có $$x$$ giữa câu.\n```\n$$y$$\n```";
    expect(normalizeDisplayMath(text)).toBe(text);
  });
});
