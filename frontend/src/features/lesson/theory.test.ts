import { embeddedIds, headings, splitTheory } from "./theory";

describe("splitTheory", () => {
  it("keeps prose and places directives where they are written, dropping a leading # title", () => {
    const blocks = splitTheory("\n# A\n\ntext\n\n:::question q1\n\nmore\n:::exercise e1\n");
    expect(blocks).toEqual([
      { kind: "markdown", source: "text" },
      { kind: "question", id: "q1" },
      { kind: "markdown", source: "more" },
      { kind: "exercise", id: "e1" },
    ]);
  });

  it("parses widget props as a JSON object", () => {
    expect(splitTheory(':::widget float-explorer {"format": "fp16"}')).toEqual([
      { kind: "widget", name: "float-explorer", props: { format: "fp16" } },
    ]);
    expect(splitTheory(":::widget roofline")).toEqual([{ kind: "widget", name: "roofline", props: {} }]);
  });

  it.each([
    [":::widget w {not json}", "widget props are not valid JSON"],
    [":::widget w [1, 2]", "widget props must be a JSON object"],
    [":::question q1 extra", "unexpected text after :::question q1"],
  ])("reports %s as invalid", (source, message) => {
    expect(splitTheory(`x\n${source}`)).toEqual([
      { kind: "markdown", source: "x" },
      { kind: "invalid", line: 2, message },
    ]);
  });

  it("ignores directives inside fenced code, ``` or ~~~", () => {
    const md = "```markdown\n:::question q1\n```\n~~~\n:::note\n~~~";
    expect(splitTheory(md)).toEqual([{ kind: "markdown", source: md }]);
  });

  it("collects callouts, with fences inside them kept intact", () => {
    const blocks = splitTheory(":::warning\nCareful\n```\n:::\n```\n:::\nafter");
    expect(blocks).toEqual([
      { kind: "callout", tone: "warning", source: "Careful\n```\n:::\n```" },
      { kind: "markdown", source: "after" },
    ]);
  });

  it("closes an unterminated callout at the end", () => {
    expect(splitTheory(":::tip\nhello")).toEqual([{ kind: "callout", tone: "tip", source: "hello" }]);
  });

  it("treats fences exactly like the backend: unclosed is not a fence, the closer must match the opener", () => {
    // Same rule as _FENCE in backend/app/content/directives.py, so verify_content and the page agree.
    const unclosed = splitTheory("```\ncode\n:::question q");
    expect(unclosed.at(-1)).toEqual({ kind: "question", id: "q" });
    const mixed = splitTheory("~~~\n```\n:::question hidden\n~~~\n:::question shown");
    expect(embeddedIds(mixed, "question")).toEqual(new Set(["shown"]));
  });

  it("does not treat an indented or unknown directive as one", () => {
    expect(splitTheory("  :::question q1\n:::quiz q1")).toEqual([{ kind: "markdown", source: "  :::question q1\n:::quiz q1" }]);
  });
});

describe("theory helpers", () => {
  const blocks = splitTheory("## One\n:::question a\n```\n## not a heading\n```\n## Two ##\n:::question b\n:::exercise e");

  it("lists embedded ids by kind", () => {
    expect([...embeddedIds(blocks, "question")]).toEqual(["a", "b"]);
    expect([...embeddedIds(blocks, "exercise")]).toEqual(["e"]);
  });

  it("finds h2 headings outside code, with the ids rehype-slug gives them", () => {
    expect(headings(blocks)).toEqual([
      { id: "one", text: "One" },
      { id: "two", text: "Two" },
    ]);
    expect(headings(splitTheory("## Vì sao `softmax` hỏng"))).toEqual([{ id: "vì-sao-softmax-hỏng", text: "Vì sao softmax hỏng" }]);
  });
});
