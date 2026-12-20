import type { ReactNode } from "react";
import { cx } from "@/shared/lib/cx";
import styles from "./Feedback.module.css";

/** Per-option verdict after grading: an icon plus words, never colour alone. */
export function Mark({ ok, children }: { ok: boolean; children: ReactNode }) {
  return (
    <span className={cx(styles.mark, ok ? styles.ok : styles.bad)}>
      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.8" aria-hidden="true">
        {ok ? <path d="M5 12.5l4.5 4.5L19 7.5" /> : <path d="M6 6l12 12M18 6L6 18" />}
      </svg>
      {children}
    </span>
  );
}

/** "Đáp án: …" line under free-form answers. */
export function CorrectAnswer({ children }: { children: ReactNode }) {
  return (
    <p className={styles.answer}>
      Đáp án đúng: <strong>{children}</strong>
    </p>
  );
}

/** A question whose data does not have the expected shape: a content bug, shown instead of crashing the lesson. */
export function BrokenQuestion() {
  return <p className={styles.broken}>Dữ liệu câu hỏi này không hợp lệ. Hãy chạy verify_content để xem lỗi.</p>;
}

export const feedbackStyles = styles;
