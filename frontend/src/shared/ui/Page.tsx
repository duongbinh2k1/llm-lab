import type { ReactNode } from "react";
import { cx } from "@/shared/lib/cx";
import styles from "./Page.module.css";

type Props = {
  title: string;
  /** A small line above the title (breadcrumb, section). */
  eyebrow?: ReactNode;
  lead?: ReactNode;
  /** Controls on the right of the title (filters). */
  actions?: ReactNode;
  narrow?: boolean;
  /** Room for a side panel next to the content (lesson page). */
  wide?: boolean;
  children?: ReactNode;
};

export function Page({ title, eyebrow, lead, actions, narrow = false, wide = false, children }: Props) {
  return (
    <div className={cx(styles.page, narrow && styles.narrow, wide && styles.wide)}>
      <div className={styles.head}>
        <div className={styles.titles}>
          {eyebrow !== undefined && <div className={styles.eyebrow}>{eyebrow}</div>}
          <h1 className={styles.title}>{title}</h1>
          {lead !== undefined && <p className={styles.lead}>{lead}</p>}
        </div>
        {actions}
      </div>
      {children}
    </div>
  );
}
