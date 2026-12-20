import type { ButtonHTMLAttributes, ReactNode, Ref } from "react";
import { cx } from "@/shared/lib/cx";
import styles from "./Button.module.css";

type Props = Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label" | "children" | "className" | "type"> & {
  /** Required: an icon-only button has no other name. */
  label: string;
  icon: ReactNode;
  ref?: Ref<HTMLButtonElement>;
};

export function IconButton({ label, icon, ...rest }: Props) {
  return (
    <button type="button" aria-label={label} title={label} className={cx(styles.button, styles.ghost, styles.icon)} {...rest}>
      {icon}
    </button>
  );
}
