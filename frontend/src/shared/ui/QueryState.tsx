import { ApiError } from "@/shared/api";
import { Button } from "./Button";
import styles from "./QueryState.module.css";

export function LoadingBlock({ label, height = 240 }: { label: string; height?: number }) {
  return (
    <div className={styles.skeleton} style={{ height }} role="status" aria-live="polite">
      <span className="visually-hidden">{label}</span>
    </div>
  );
}

function describe(error: unknown): { title: string; detail: string } {
  if (error instanceof ApiError) {
    if (error.status === 0) return { title: "Mất kết nối", detail: error.message };
    if (error.isNotFound) return { title: "Không tìm thấy", detail: error.message };
    return { title: `Máy chủ báo lỗi (${error.status})`, detail: error.message };
  }
  return { title: "Có lỗi không mong đợi", detail: error instanceof Error ? error.message : String(error) };
}

export function ErrorBlock({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const { title, detail } = describe(error);
  return (
    <div className={styles.box} role="alert">
      <p className={styles.title}>{title}</p>
      <p className={styles.detail}>{detail}</p>
      {onRetry && <Button onClick={onRetry}>Thử lại</Button>}
    </div>
  );
}
