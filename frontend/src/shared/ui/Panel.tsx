import { useId, type ReactNode } from "react";
import { cx } from "@/shared/lib/cx";
import styles from "./Panel.module.css";

type Props = {
  title: ReactNode;
  aside?: ReactNode;
  /** Grey header band, for lists that are tables (roadmap phases). */
  subtleHead?: boolean;
  /** Render children edge to edge (tables, lists with their own padding). */
  flush?: boolean;
  headingLevel?: 2 | 3;
  children: ReactNode;
};

/** A bordered section with a titled head. The section is labelled by its title. */
export function Panel({ title, aside, subtleHead = false, flush = false, headingLevel = 2, children }: Props) {
  const id = useId();
  const Heading = headingLevel === 2 ? "h2" : "h3";
  return (
    <section className={styles.panel} aria-labelledby={id}>
      <div className={cx(styles.head, subtleHead && styles.subtle)}>
        <Heading id={id} className={styles.title}>
          {title}
        </Heading>
        {aside !== undefined && <div className={styles.aside}>{aside}</div>}
      </div>
      {flush ? children : <div className={styles.body}>{children}</div>}
    </section>
  );
}
