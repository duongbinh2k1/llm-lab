import type { ReactNode } from "react";
import styles from "./Checkbox.module.css";

type Props = {
  checked: boolean;
  onChange: (checked: boolean) => void;
  /** While true, changes are ignored but focus stays (a disabled input would drop keyboard focus). */
  busy?: boolean;
  children: ReactNode;
};

/** The native input stays in the DOM (keyboard, screen readers, forms); only its look is ours. */
export function Checkbox({ checked, onChange, busy = false, children }: Props) {
  return (
    <label className={styles.root}>
      <input
        type="checkbox"
        className={styles.input}
        checked={checked}
        aria-disabled={busy}
        onChange={(e) => {
          if (!busy) onChange(e.target.checked);
        }}
      />
      <span className={styles.box} aria-hidden="true">
        <svg className={styles.mark} width="10" height="10" viewBox="0 0 10 10">
          <path d="M1.8 5.2l2.1 2.1L8.2 2.8" stroke="currentColor" strokeWidth="1.6" fill="none" />
        </svg>
      </span>
      <span>{children}</span>
    </label>
  );
}
