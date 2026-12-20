import { render, screen } from "@testing-library/react";
import { Markdown } from "./Markdown";
import { grammarFor } from "./highlight";

describe("Markdown", () => {
  it("renders math with KaTeX, tables and inline code", () => {
    const { container } = render(<Markdown source={"Có $e^x$ và `logits`.\n\n| a | b |\n|---|---|\n| 1 | 2 |"} />);
    expect(container.querySelector(".katex")).not.toBeNull();
    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.getByText("logits").tagName).toBe("CODE");
  });

  it("shows raw HTML as text, never as elements", () => {
    const { container } = render(<Markdown source={'<script>alert(1)</script>\n\n<img src=x onerror="alert(1)">'} />);
    expect(container.querySelector("script, img")).toBeNull();
  });

  it("renders a fenced block, even a one-line one, as a block with its language", () => {
    const { container } = render(<Markdown source={"```python\nprint(1)\n```"} />);
    expect(container.querySelector("pre")).toHaveTextContent("print(1)");
    expect(screen.getByText("python")).toBeInTheDocument();
  });

  it("gives h2 an id and opens external links in a new tab", () => {
    render(<Markdown source={"## Vì sao\n\n[docs](https://example.com) [nội bộ](/roadmap)"} />);
    expect(screen.getByRole("heading", { name: "Vì sao" })).toHaveAttribute("id", "vì-sao");
    expect(screen.getByRole("link", { name: "docs" })).toHaveAttribute("rel", "noopener noreferrer");
    expect(screen.getByRole("link", { name: "nội bộ" })).not.toHaveAttribute("target");
  });

  it("inline variant drops the paragraph", () => {
    const { container } = render(<Markdown source="một **dòng**" variant="inline" />);
    expect(container.querySelector("p")).toBeNull();
    expect(container.firstElementChild?.tagName).toBe("SPAN");
  });
});

describe("grammarFor", () => {
  it.each([
    ["py", "python"],
    ["CUDA", "cpp"],
    ["sh", "bash"],
    ["text", null],
    [undefined, null],
  ])("%s -> %s", (lang, grammar) => {
    expect(grammarFor(lang)).toBe(grammar);
  });
});
