import type { ReactNode } from "react";
import styles from "./ToggleButton.module.css";

type Props = {
  pressed: boolean;
  onChange: (pressed: boolean) => void;
  /** Accessible name when the visible content is not enough ("bit 15, sign"). */
  label?: string;
  children: ReactNode;
};

/**
 * An on/off button (aria-pressed). Its "on" colour is `--toggle-accent`, so a parent can colour groups of
 * toggles by meaning (e.g. the sign, exponent and fraction bits of a float) without new variants here.
 */
export function ToggleButton({ pressed, onChange, label, children }: Props) {
  return (
    <button
      type="button"
      className={styles.toggle}
      aria-pressed={pressed}
      aria-label={label}
      onClick={() => {
        onChange(!pressed);
      }}
    >
      {children}
    </button>
  );
}
