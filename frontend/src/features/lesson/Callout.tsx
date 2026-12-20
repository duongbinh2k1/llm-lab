import { cx } from "@/shared/lib/cx";
import { Markdown } from "@/shared/markdown";
import type { CalloutTone } from "./theory";
import styles from "./Lesson.module.css";

const TITLE: Readonly<Record<CalloutTone, string>> = { note: "Ghi chú", tip: "Mẹo", warning: "Cẩn thận" };

/** `:::note`, `:::tip`, `:::warning`: the label names the kind, so the tint is never the only signal. */
export function Callout({ tone, source }: { tone: CalloutTone; source: string }) {
  return (
    // role=note, not <aside>: a landmark per tip would crowd the landmark list.
    <div role="note" className={cx(styles.callout, styles[tone])} aria-label={TITLE[tone]}>
      <p className={styles.calloutTitle}>{TITLE[tone]}</p>
      <Markdown source={source} variant="compact" />
    </div>
  );
}
