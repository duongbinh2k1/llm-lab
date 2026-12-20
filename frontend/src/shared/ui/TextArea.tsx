import { useId, type TextareaHTMLAttributes } from "react";
import { cx } from "@/shared/lib/cx";
import type { OptionTone } from "./ChoiceGroup";
import styles from "./TextArea.module.css";

type Props = Omit<TextareaHTMLAttributes<HTMLTextAreaElement>, "className" | "id" | "aria-describedby"> & {
  /** ids of more elements describing the field, read after the hint. */
  describedBy?: string;
  label: string;
  hideLabel?: boolean;
  hint?: string;
  mono?: boolean;
  tone?: OptionTone;
};

export function TextArea({ label, hideLabel = false, hint, mono = false, tone, describedBy, ...rest }: Props) {
  const id = useId();
  const described = [hint ? `${id}-hint` : "", describedBy ?? ""].filter(Boolean).join(" ") || undefined;
  return (
    <div className={styles.root}>
      <label htmlFor={id} className={hideLabel ? "visually-hidden" : styles.label}>
        {label}
      </label>
      <textarea
        id={id}
        className={cx(styles.area, mono && styles.mono, tone && styles[tone])}
        aria-describedby={described}
        spellCheck={!mono}
        {...rest}
      />
      {hint && (
        <p id={`${id}-hint`} className={styles.hint}>
          {hint}
        </p>
      )}
    </div>
  );
}
