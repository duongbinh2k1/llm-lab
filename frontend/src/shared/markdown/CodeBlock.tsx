import { Fragment, useEffect, useState } from "react";
import { grammarFor, HIGHLIGHT_THEME, loadHighlighter } from "./highlight";
import styles from "./Markdown.module.css";

type Token = { content: string; color?: string | undefined };

/** A fenced code block: plain text at once, coloured when the highlighter has loaded. Text is never set as HTML. */
export function CodeBlock({ code, language }: { code: string; language: string | undefined }) {
  const grammar = grammarFor(language);
  const [lines, setLines] = useState<Token[][] | null>(null);

  useEffect(() => {
    if (!grammar) return;
    let alive = true;
    loadHighlighter(grammar)
      .then((h) => {
        if (alive) setLines(h.codeToTokensBase(code, { lang: grammar, theme: HIGHLIGHT_THEME }));
      })
      .catch(() => {
        // Highlighting is decoration: on failure the plain text stays.
      });
    return () => {
      alive = false;
    };
  }, [code, grammar]);

  return (
    <figure className={styles.code}>
      {language && <figcaption className={styles.codeLang}>{language}</figcaption>}
      <pre tabIndex={0}>
        <code>
          {/* Lines are inline and joined by "\n", so copying the block gives back exactly the source. */}
          {lines
            ? lines.map((line, i) => (
                <Fragment key={i}>
                  {i > 0 && "\n"}
                  {line.map((token, j) => (
                    <span key={j} style={token.color ? { color: token.color } : undefined}>
                      {token.content}
                    </span>
                  ))}
                </Fragment>
              ))
            : code}
        </code>
      </pre>
    </figure>
  );
}
