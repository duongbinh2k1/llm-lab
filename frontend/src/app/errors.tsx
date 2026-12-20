import { isRouteErrorResponse, useRouteError } from "react-router";
import { ButtonLink } from "@/shared/ui";
import { paths } from "@/shared/lib/routes";
import styles from "./errors.module.css";

export function NotFound() {
  return (
    <div className={styles.page}>
      <h1 className={styles.title}>Không có trang này</h1>
      <p className={styles.text}>Đường dẫn có thể đã cũ. Lộ trình liệt kê mọi bài đang có.</p>
      <ButtonLink to={paths.roadmap} variant="primary">
        Mở lộ trình
      </ButtonLink>
    </div>
  );
}

/** Last resort for a crash while rendering a route: the header disappears, so offer a way home. */
export function RouteError() {
  const error = useRouteError();
  const detail = isRouteErrorResponse(error)
    ? `${error.status} ${error.statusText}`
    : error instanceof Error
      ? error.message
      : String(error);
  return (
    <div className={styles.page} role="alert">
      <h1 className={styles.title}>Trang gặp lỗi</h1>
      <p className={styles.text}>{detail}</p>
      <ButtonLink to={paths.dashboard} variant="primary">
        Về trang tổng quan
      </ButtonLink>
    </div>
  );
}
