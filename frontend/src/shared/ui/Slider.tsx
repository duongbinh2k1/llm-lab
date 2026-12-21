import { useId, type CSSProperties } from "react";
import styles from "./Slider.module.css";

type Props = {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  /** The value as words for the readout and for screen readers ("1 000", "-12,5"). */
  format?: (value: number) => string;
};

/**
 * A range input with its label and current value. The native input stays (arrow keys, Page Up/Down,
 * Home/End, screen readers); only the track and thumb are drawn by us.
 */
export function Slider({ label, value, min, max, step = 1, onChange, format = String }: Props) {
  const id = useId();
  const text = format(value);
  const filled = max > min ? ((Math.min(Math.max(value, min), max) - min) / (max - min)) * 100 : 0;
  return (
    <div className={styles.root}>
      <div className={styles.head}>
        <label htmlFor={id} className={styles.label}>
          {label}
        </label>
        {/* Shown, not announced: screen readers get the value from aria-valuetext with the slider itself. */}
        <span className={styles.value} aria-hidden="true">
          {text}
        </span>
      </div>
      <input
        id={id}
        type="range"
        className={styles.input}
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={text}
        style={{ "--filled": `${String(filled)}%` } as CSSProperties}
        onChange={(e) => {
          onChange(Number(e.target.value));
        }}
      />
    </div>
  );
}
