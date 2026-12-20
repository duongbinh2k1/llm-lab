import { useId, type ReactNode } from "react";
import { cx } from "@/shared/lib/cx";
import styles from "./ChoiceGroup.module.css";

/** Marks an option after grading. The adornment carries the words; the tint only repeats them. */
export type OptionTone = "ok" | "bad" | undefined;

export type ChoiceOption<T extends string> = { value: T; label: ReactNode; tone?: OptionTone; adornment?: ReactNode };

type Common<T extends string> = {
  labelledBy: string;
  options: readonly ChoiceOption<T>[];
  disabled?: boolean;
};

type Props<T extends string> = Common<T> &
  (
    | { multiple?: false; value: T | null; onChange: (value: T) => void }
    | { multiple: true; value: readonly T[]; onChange: (value: T[]) => void }
  );

/**
 * A list of answer options as bordered rows: radios (pick one) or checkboxes (pick any).
 * The native inputs stay for keyboard and screen readers; only the look is ours.
 */
export function ChoiceGroup<T extends string>(props: Props<T>) {
  const name = useId();
  const { labelledBy, options, disabled = false } = props;
  const isChecked = (v: T) => (props.multiple ? props.value.includes(v) : props.value === v);
  const toggle = (v: T) => {
    if (props.multiple) {
      props.onChange(props.value.includes(v) ? props.value.filter((x) => x !== v) : [...props.value, v]);
    } else {
      props.onChange(v);
    }
  };
  return (
    <div
      role={props.multiple ? "group" : "radiogroup"}
      aria-labelledby={labelledBy}
      className={cx(styles.group, !props.multiple && styles.radio)}
    >
      {options.map((o) => (
        <label key={o.value} className={cx(styles.option, o.tone && styles[o.tone])}>
          <input
            type={props.multiple ? "checkbox" : "radio"}
            className={styles.input}
            name={name}
            value={o.value}
            checked={isChecked(o.value)}
            disabled={disabled}
            onChange={() => {
              toggle(o.value);
            }}
          />
          <span className={styles.mark} aria-hidden="true">
            {props.multiple && (
              <svg className={styles.tick} width="10" height="10" viewBox="0 0 10 10">
                <path d="M1.8 5.2l2.1 2.1L8.2 2.8" stroke="currentColor" strokeWidth="1.6" fill="none" />
              </svg>
            )}
          </span>
          <span className={styles.label}>{o.label}</span>
          {o.adornment && <span className={styles.adornment}>{o.adornment}</span>}
        </label>
      ))}
    </div>
  );
}
