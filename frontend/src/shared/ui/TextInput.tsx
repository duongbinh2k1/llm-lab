import { useId, type InputHTMLAttributes } from "react";
import { cx } from "@/shared/lib/cx";
import styles from "./TextInput.module.css";

type Props = Omit<InputHTMLAttributes<HTMLInputElement>, "className" | "id" | "type"> & {
  label: string;
  /** Hide the label visually (it stays for screen readers), e.g. an answer box right under its question. */
  hideLabel?: boolean;
  hint?: string;
  error?: string | null;
  /** Code-like values (outputs, identifiers) in the mono face. */
  mono?: boolean;
  type?: "text" | "search";
};

export function TextInput({ label, hideLabel = false, hint, error, mono = false, type = "text", ...rest }: Props) {
  const id = useId();
  const describedBy = [hint ? `${id}-hint` : "", error ? `${id}-error` : ""].filter(Boolean).join(" ") || undefined;
  return (
    <div className={styles.root}>
      <label htmlFor={id} className={hideLabel ? "visually-hidden" : styles.label}>
        {label}
      </label>
      <input
        id={id}
        type={type}
        className={cx(styles.input, mono && styles.mono)}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy}
        {...rest}
      />
      {hint && (
        <p id={`${id}-hint`} className={styles.hint}>
          {hint}
        </p>
      )}
      {error && (
        <p id={`${id}-error`} className={styles.error} role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
