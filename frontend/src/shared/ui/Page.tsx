import type { ReactNode } from "react";
import { cx } from "@/shared/lib/cx";
import styles from "./Page.module.css";

type Props = {
  title: string;
  lead?: ReactNode;
  /** Controls on the right of the title (filters). */
  actions?: ReactNode;
  narrow?: boolean;
  children?: ReactNode;
};

export function Page({ title, lead, actions, narrow = false, children }: Props) {
  return (
    <div className={cx(styles.page, narrow && styles.narrow)}>
      <div className={styles.head}>
        <div className={styles.titles}>
          <h1 className={styles.title}>{title}</h1>
          {lead !== undefined && <p className={styles.lead}>{lead}</p>}
        </div>
        {actions}
      </div>
      {children}
    </div>
  );
}
