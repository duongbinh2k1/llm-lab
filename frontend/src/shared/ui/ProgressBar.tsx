import styles from "./ProgressBar.module.css";

type Props = { percent: number; label: string; width?: number };

/** A thin bar; `label` names what is measured for screen readers ("Tiến độ cả khóa"). */
export function ProgressBar({ percent, label, width = 96 }: Props) {
  const value = Math.min(100, Math.max(0, Math.round(percent)));
  return (
    <span
      className={styles.track}
      style={{ width }}
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={value}
    >
      <span className={styles.fill} style={{ transform: `scaleX(${value / 100})` }} />
    </span>
  );
}
