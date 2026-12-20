import { useDashboard } from "@/shared/api";
import { ErrorBlock, LoadingBlock } from "@/shared/ui";
import { ResumeSection } from "./ResumeSection";
import { ActivityGrid, ProgressSummary, RoadmapSummary } from "./SidePanels";
import styles from "./Dashboard.module.css";

export function DashboardPage() {
  const dashboard = useDashboard();
  if (dashboard.isPending) {
    return (
      <div className={styles.grid}>
        <h1 className="visually-hidden">Tổng quan</h1>
        <LoadingBlock label="Đang tải trang tổng quan" height={320} />
      </div>
    );
  }
  if (dashboard.isError) {
    return (
      <div className={styles.grid}>
        <h1 className="visually-hidden">Tổng quan</h1>
        <ErrorBlock
          error={dashboard.error}
          onRetry={() => {
            void dashboard.refetch();
          }}
        />
      </div>
    );
  }
  return (
    <div className={styles.grid}>
      <div className={styles.column}>
        <ResumeSection dashboard={dashboard.data} />
      </div>
      <aside className={styles.column} aria-label="Tiến độ và hoạt động">
        <ProgressSummary dashboard={dashboard.data} />
        <ActivityGrid days={dashboard.data.activity} />
        <RoadmapSummary />
      </aside>
    </div>
  );
}
