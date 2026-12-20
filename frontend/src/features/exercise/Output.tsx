import type { CheckReport, ProcessResult } from "@/shared/api";
import { cx } from "@/shared/lib/cx";
import styles from "./Exercise.module.css";

function seconds(ms: number): string {
  return `${(ms / 1000).toLocaleString("vi-VN", { maximumFractionDigits: 2 })} s`;
}

function exitLabel(result: ProcessResult): string {
  if (result.timed_out) return `Quá thời gian sau ${seconds(result.duration_ms)}`;
  return `Mã thoát ${String(result.returncode)} · ${seconds(result.duration_ms)}`;
}

function Stream({ title, text, tone }: { title: string; text: string; tone?: "err" }) {
  if (!text) return null;
  return (
    <section className={styles.stream} aria-label={title}>
      <h3 className={styles.streamTitle}>{title}</h3>
      <pre className={cx(styles.streamText, tone === "err" && styles.streamErr)} tabIndex={0}>
        {text}
      </pre>
    </section>
  );
}

/** Result of Run: exit status first, then the program's own output. */
export function RunOutput({ result }: { result: ProcessResult }) {
  const ok = result.returncode === 0 && !result.timed_out;
  const empty = !result.stdout && !result.stderr;
  return (
    <div className={styles.output}>
      <p className={cx(styles.status, ok ? styles.statusOk : styles.statusBad)}>{exitLabel(result)}</p>
      <Stream title="stdout" text={result.stdout} />
      <Stream title="stderr" text={result.stderr} tone="err" />
      {empty && <p className={styles.muted}>Chương trình không in gì.</p>}
    </div>
  );
}

function TestIcon({ passed }: { passed: boolean }) {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" aria-hidden="true">
      {passed ? <path d="M5 12.5l4.5 4.5L19 7.5" /> : <path d="M6 6l12 12M18 6L6 18" />}
    </svg>
  );
}

function verdictOf(report: CheckReport, passedCount: number): string {
  const ratio = `${String(passedCount)} / ${String(report.tests.length)} test`;
  if (report.passed) return `Đạt: ${ratio}`;
  if (report.build_error) return "Không biên dịch được";
  if (report.tests.length === 0) return "Không có test nào chạy";
  return `Chưa đạt: ${ratio}`;
}

/** One short sentence for the live region: the full output is far too long to be read out. */
export function resultSummary(last: { kind: "run"; result: ProcessResult } | { kind: "check"; result: { report: CheckReport } }): string {
  if (last.kind === "run") return exitLabel(last.result);
  const { report } = last.result;
  return verdictOf(report, report.tests.filter((t) => t.passed).length);
}

/** Result of Check: verdict, build error if any, then each hidden test. */
export function CheckOutput({ report }: { report: CheckReport }) {
  const passedCount = report.tests.filter((t) => t.passed).length;
  const verdict = verdictOf(report, passedCount);
  return (
    <div className={styles.output}>
      <p className={cx(styles.status, report.passed ? styles.statusOk : styles.statusBad)}>{verdict}</p>
      {report.build_error && <Stream title="Lỗi biên dịch" text={report.build_error} tone="err" />}
      {report.tests.length > 0 && (
        <ul className={styles.tests}>
          {report.tests.map((test) => (
            <li key={test.name} className={cx(styles.test, test.passed ? styles.testOk : styles.testBad)}>
              <span className={styles.testHead}>
                <TestIcon passed={test.passed} />
                <span className={styles.testName}>{test.name}</span>
                <span className="visually-hidden">{test.passed ? "đạt" : "không đạt"}</span>
              </span>
              {!test.passed && test.message && (
                <pre className={styles.testMessage} tabIndex={0}>
                  {test.message}
                </pre>
              )}
            </li>
          ))}
        </ul>
      )}
      {report.process?.timed_out && <p className={styles.muted}>Test bị dừng vì quá thời gian.</p>}
      {!report.passed && report.process && (report.process.stderr || report.process.stdout) && report.tests.length === 0 && (
        <>
          <Stream title="stdout" text={report.process.stdout} />
          <Stream title="stderr" text={report.process.stderr} tone="err" />
        </>
      )}
    </div>
  );
}
