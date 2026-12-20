import type { ReactNode } from "react";
import styles from "./DisclosureButton.module.css";

type Props = {
  expanded: boolean;
  /** id of the region this button shows and hides */
  controls: string;
  onToggle: () => void;
  children: ReactNode;
};

/** Shows or hides a related region; the chevron turns when open. */
export function DisclosureButton({ expanded, controls, onToggle, children }: Props) {
  return (
    <button type="button" className={styles.button} aria-expanded={expanded} aria-controls={controls} onClick={onToggle}>
      {children}
      <svg className={styles.chevron} width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden="true">
        <path d="M9 6l6 6-6 6" />
      </svg>
    </button>
  );
}
