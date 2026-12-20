import type { LessonStatus, SectionStatus } from "@/shared/api";

type Status = SectionStatus | LessonStatus;

/** Each status has its own shape, so it never relies on colour alone (docs/06, "Design system"). */
export function StatusIcon({ status, size = 16 }: { status: Status; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" aria-hidden="true" focusable="false" data-status={status}>
      {status === "done" && (
        <>
          <circle cx="8" cy="8" r="7" fill="var(--ok)" />
          <path d="M5 8.3l2 2 4-4.3" stroke="var(--on-accent)" strokeWidth="1.7" fill="none" />
        </>
      )}
      {status === "in_progress" && (
        <>
          <circle cx="8" cy="8" r="6.25" fill="none" stroke="var(--text)" strokeWidth="1.5" />
          <path d="M8 3.5a4.5 4.5 0 0 1 0 9z" fill="var(--text)" />
        </>
      )}
      {status === "not_started" && (
        <circle cx="8" cy="8" r="6.25" fill="none" stroke="var(--faint-line)" strokeWidth="1.5" />
      )}
      {status === "outline" && (
        <circle cx="8" cy="8" r="6.25" fill="none" stroke="var(--line-strong)" strokeWidth="1.5" strokeDasharray="2.4 2.4" />
      )}
    </svg>
  );
}
