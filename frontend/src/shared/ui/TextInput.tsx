import { useId, type InputHTMLAttributes } from "react";
import { cx } from "@/shared/lib/cx";
import type { OptionTone } from "./ChoiceGroup";
import styles from "./TextInput.module.css";

type Props = Omit<InputHTMLAttributes<HTMLInputElement>, "className" | "id" | "type" | "aria-describedby"> & {
  /** ids of more elements describing the field (e.g. the question it answers), read after the hint. */
  describedBy?: string;
  label: string;
  /** Hide the label visually (it stays for screen readers), e.g. an answer box right under its question. */
  hideLabel?: boolean;
  hint?: string;
  error?: string | null;
  /** Code-like values (outputs, identifiers) in the mono face. */
  mono?: boolean;
  /** A unit shown at the right edge of the field ("GB", "ms"). */
  suffix?: string | null;
  tone?: OptionTone;
  type?: "text" | "search";
};

export function TextInput(props: Props) {
  const { label, hideLabel = false, hint, error, mono = false, suffix, tone, type = "text", describedBy: extra, ...rest } = props;
  const id = useId();
  const describedBy = [hint ? `${id}-hint` : "", error ? `${id}-error` : "", extra ?? ""].filter(Boolean).join(" ") || undefined;
  return (
    <div className={styles.root}>
      <label htmlFor={id} className={hideLabel ? "visually-hidden" : styles.label}>
        {label}
      </label>
      <div className={cx(styles.field, tone && styles[tone])}>
        <input
          id={id}
          type={type}
          className={cx(styles.input, mono && styles.mono)}
          aria-invalid={error ? true : undefined}
          aria-describedby={describedBy}
          {...rest}
        />
        {suffix && (
          <span className={styles.suffix} aria-hidden="true">
            {suffix}
          </span>
        )}
      </div>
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
