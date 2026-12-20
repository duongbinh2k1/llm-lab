import { Link, useParams } from "react-router";
import { useModule, type ModuleView } from "@/shared/api";
import { paths } from "@/shared/lib/routes";
import { ButtonLink, ErrorBlock, LoadingBlock, Page, ProgressBar, Tag } from "@/shared/ui";
import { LessonList, MilestoneChecklist } from "./ModuleParts";
import styles from "./Module.module.css";

/** Where the main button leads: the first lesson not done, or the first lesson to review once all are done. */
function nextStep(module: ModuleView): { lesson: ModuleView["lessons"][number]; verb: string } | null {
  const open = module.lessons.find((l) => l.status !== "done");
  if (open) return { lesson: open, verb: open.status === "not_started" && module.progress.done === 0 ? "Bắt đầu" : "Học tiếp" };
  const first = module.lessons[0];
  return first ? { lesson: first, verb: "Ôn lại" } : null;
}

/** Route `/modules/:module` (docs/06): overview, lessons, milestones. */
export function ModulePage() {
  const { module: id = "" } = useParams();
  const query = useModule(id);
  if (query.isPending) {
    return (
      <Page title="Đang tải module" narrow>
        <LoadingBlock label="Đang tải module" />
      </Page>
    );
  }
  if (query.error) {
    return (
      <Page title="Không mở được module" narrow>
        <ErrorBlock error={query.error} onRetry={() => void query.refetch()} />
      </Page>
    );
  }
  const module = query.data;
  const next = nextStep(module);
  return (
    <Page
      narrow
      title={module.title}
      eyebrow={
        <span className={styles.eyebrow}>
          <Link to={paths.roadmap}>Lộ trình</Link>
          <Tag tag={module.tag} />
        </span>
      }
      lead={module.summary}
      actions={
        next && (
          <ButtonLink variant="primary" to={paths.lesson(module.id, next.lesson.id)}>
            {next.verb}: {next.lesson.title}
          </ButtonLink>
        )
      }
    >
      <div className={styles.stats}>
        <ProgressBar percent={module.progress.percent} label="Tiến độ module" width={240} />
        <span className={styles.meta}>
          {module.progress.done} / {module.progress.total} mục · khoảng {module.estimated_hours} giờ
        </span>
      </div>
      {module.prerequisites.length > 0 && (
        <p className={styles.prereq}>
          Nên học trước:{" "}
          {module.prerequisites.map((p, i) => (
            <span key={p}>
              {i > 0 && ", "}
              <Link to={paths.module(p)}>{p}</Link>
            </span>
          ))}
        </p>
      )}
      <LessonList module={module} title="Bài học" withSummary />
      <MilestoneChecklist module={module} title="Cột mốc" />
    </Page>
  );
}
