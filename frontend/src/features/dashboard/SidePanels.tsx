import { Link } from "react-router";
import { useRoadmap, type ActivityDay, type DashboardView, type PhaseView } from "@/shared/api";
import { shortDate, weekdayLabel } from "@/shared/lib/dates";
import { cx } from "@/shared/lib/cx";
import { paths } from "@/shared/lib/routes";
import { ErrorBlock, LoadingBlock, Panel, ProgressBar } from "@/shared/ui";
import { heatLevel, totalCount } from "./activity";
import styles from "./Dashboard.module.css";

export function ProgressSummary({ dashboard }: { dashboard: DashboardView }) {
  const { progress, lessons, milestones, streak } = dashboard;
  return (
    <Panel title="Tiến độ" flush>
      <dl className={styles.summary}>
        <dt>Cả khóa</dt>
        <dd>
          <ProgressBar percent={progress.percent} label="Tiến độ cả khóa" width={72} />
          {progress.percent}%
        </dd>
        <dt>Bài học xong</dt>
        <dd>
          {lessons.done} / {lessons.total}
        </dd>
        <dt>Cột mốc</dt>
        <dd>
          {milestones.done} / {milestones.total}
        </dd>
        <dt>Chuỗi ngày học</dt>
        <dd>{streak} ngày</dd>
      </dl>
    </Panel>
  );
}

const HEAT = [styles.h0, styles.h1, styles.h2, styles.h3, styles.h4] as const;

export function ActivityGrid({ days }: { days: readonly ActivityDay[] }) {
  const lastIndex = days.length - 1;
  return (
    <Panel title={`${days.length} ngày qua`} aside={`${totalCount(days)} lần học`}>
      <div className={styles.week} aria-hidden="true">
        {days.slice(0, 7).map((d) => (
          <span key={d.day} className={styles.weekday}>
            {weekdayLabel(d.day)}
          </span>
        ))}
      </div>
      <ol className={cx(styles.week, styles.days)} aria-label="Số lần học mỗi ngày, cũ nhất trước">
        {days.map((d, i) => {
          const label = `${weekdayLabel(d.day)} ${shortDate(d.day)}: ${d.count} lần`;
          const classes = cx(styles.day, HEAT[heatLevel(d.count)], i === lastIndex && styles.today);
          return (
            <li key={d.day} className={classes} title={label}>
              <span className="visually-hidden">{label}</span>
            </li>
          );
        })}
      </ol>
      <p className={styles.note}>
        Ô đậm hơn là ngày học nhiều hơn. Ô có viền là hôm nay.
      </p>
    </Panel>
  );
}

function hasLessons(phase: PhaseView): boolean {
  return phase.sections.some((s) => s.module !== null);
}

export function RoadmapSummary() {
  const roadmap = useRoadmap();
  if (roadmap.isPending) return <LoadingBlock label="Đang tải lộ trình" height={220} />;
  if (roadmap.isError) {
    return (
      <ErrorBlock
        error={roadmap.error}
        onRetry={() => {
          void roadmap.refetch();
        }}
      />
    );
  }
  const sections = roadmap.data.phases.reduce((n, p) => n + p.sections.length, 0);
  return (
    <Panel
      title="Lộ trình"
      aside={
        <Link to={paths.roadmap} className={styles.link}>
          Xem cả {sections} mục
        </Link>
      }
      flush
    >
      <table className={styles.table}>
        <tbody>
          {roadmap.data.phases.map((phase) => {
            const live = hasLessons(phase);
            return (
              <tr key={phase.id}>
                <th scope="row" className={live ? styles.live : styles.muted}>
                  {phase.title}
                </th>
                <td className={live ? undefined : styles.muted}>
                  {live ? `${phase.progress.done} / ${phase.progress.total} mục` : "Đề cương"}
                </td>
                <td className={styles.right}>
                  <ProgressBar percent={phase.progress.percent} label={`Tiến độ ${phase.title}`} width={64} />
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </Panel>
  );
}
