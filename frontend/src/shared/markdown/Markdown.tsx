import "katex/dist/katex.min.css";
import { Children, isValidElement, type ComponentProps, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import rehypeKatex from "rehype-katex";
import rehypeSlug from "rehype-slug";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { cx } from "@/shared/lib/cx";
import { CodeBlock } from "./CodeBlock";
import { normalizeDisplayMath } from "./math";
import styles from "./Markdown.module.css";

type Variant = "prose" | "compact" | "inline";

const REMARK = [remarkGfm, remarkMath];
// No rehype-raw: raw HTML in content is shown as text, never injected. KaTeX runs with trust off (its default).
const REHYPE_PROSE = [rehypeKatex, rehypeSlug];
const REHYPE_COMPACT = [rehypeKatex];

function isExternal(href: string | undefined): boolean {
  return href !== undefined && /^https?:\/\//i.test(href);
}

/** A fenced block arrives as <pre><code class="language-x">: render it whole, so a one-line block stays a block. */
function FencedCode({ children }: ComponentProps<"pre">) {
  const child = Children.only(children);
  if (!isValidElement<{ className?: string; children?: ReactNode }>(child)) return <pre>{children}</pre>;
  const language = /language-([\w+-]+)/.exec(child.props.className ?? "")?.[1];
  const text = Children.toArray(child.props.children)
    .filter((part): part is string | number => typeof part === "string" || typeof part === "number")
    .join("");
  return <CodeBlock code={text.replace(/\n$/, "")} language={language} />;
}

const COMPONENTS: Components = {
  // The page owns the only h1 (its title); a `#` heading in content reads as a section.
  h1: ({ children, id }) => <h2 id={id}>{children}</h2>,
  pre: FencedCode,
  code: ({ children }) => <code className={styles.inline}>{children}</code>,
  a: ({ href, children }) =>
    isExternal(href) ? (
      <a href={href} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    ) : (
      <a href={href}>{children}</a>
    ),
  table: (props: ComponentProps<"table">) => (
    <div className={styles.tableWrap}>
      <table {...props} />
    </div>
  ),
};

/** For one-line text inside controls (an option, a list item): paragraphs become plain spans. */
const INLINE_COMPONENTS: Components = { ...COMPONENTS, p: ({ children }) => <>{children}</> };

/**
 * Lesson Markdown: GFM, KaTeX math, highlighted code.
 * `prose` (theory, with heading ids for the contents rail), `compact` (prompts, explanations), `inline` (option labels).
 */
export function Markdown({ source, variant = "prose" }: { source: string; variant?: Variant }) {
  const Wrapper = variant === "inline" ? "span" : "div";
  return (
    <Wrapper className={cx(styles.root, styles[variant])}>
      <ReactMarkdown
        remarkPlugins={REMARK}
        rehypePlugins={variant === "prose" ? REHYPE_PROSE : REHYPE_COMPACT}
        components={variant === "inline" ? INLINE_COMPONENTS : COMPONENTS}
      >
        {normalizeDisplayMath(source)}
      </ReactMarkdown>
    </Wrapper>
  );
}
