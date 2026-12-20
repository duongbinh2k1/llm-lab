import { LessonList, MilestoneChecklist } from "@/features/module";
import { useModule, type DashboardView, type LessonLink, type ModuleView } from "@/shared/api";
import { paths } from "@/shared/lib/routes";
import { ButtonLink, ErrorBlock, LoadingBlock } from "@/shared/ui";
import styles from "./Dashboard.module.css";

function ArrowRight() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" aria-hidden="true">
      <path d="M9 6l6 6-6 6" />
    </svg>
  );
}

function NothingToResume({ finished }: { finished: boolean }) {
  return (
    <section className={styles.resume} aria-labelledby="resume-title">
      <h1 id="resume-title" className={styles.title}>
        {finished ? "Bạn đã học xong mọi bài đang có" : "Chưa có bài nào để học"}
      </h1>
      <p className={styles.lead}>Lộ trình cho biết mục nào đã có bài và mục nào mới có đề cương.</p>
      <div className={styles.actions}>
        <ButtonLink to={paths.roadmap} variant="primary">
          Mở lộ trình
        </ButtonLink>
      </div>
    </section>
  );
}

function leadFor(module: ModuleView, lessonId: string): string {
  const lesson = module.lessons.find((l) => l.id === lessonId);
  if (!lesson) return "";
  if (lesson.status === "not_started") {
    return `${lesson.summary} Khoảng ${lesson.estimated_minutes} phút.`;
  }
  return `${lesson.summary} Bạn đã xong ${lesson.progress.done} trên ${lesson.progress.total} mục của bài.`;
}

function Target({ target, isResume, nextUp }: { target: LessonLink; isResume: boolean; nextUp: LessonLink | null }) {
  const module = useModule(target.module_id);
  const showNext = isResume && nextUp !== null && nextUp.lesson_id !== target.lesson_id;
  return (
    <>
      <section className={styles.resume} aria-labelledby="resume-title">
        <span className={styles.kicker}>
          {isResume ? "Học tiếp" : "Bài kế tiếp"}, {target.module_title}
        </span>
        <h1 id="resume-title" className={styles.title}>
          {target.title}
        </h1>
        {module.data && leadFor(module.data, target.lesson_id) && (
          <p className={styles.lead}>{leadFor(module.data, target.lesson_id)}</p>
        )}
        <div className={styles.actions}>
          <ButtonLink to={paths.lesson(target.module_id, target.lesson_id)} variant="primary">
            {isResume ? "Tiếp tục bài học" : "Bắt đầu bài học"}
            <ArrowRight />
          </ButtonLink>
          {showNext && (
            <ButtonLink to={paths.lesson(nextUp.module_id, nextUp.lesson_id)}>Bài kế tiếp: {nextUp.title}</ButtonLink>
          )}
        </div>
      </section>
      {module.isPending && <LoadingBlock label="Đang tải các bài trong chương" height={160} />}
      {module.isError && (
        <ErrorBlock
          error={module.error}
          onRetry={() => {
            void module.refetch();
          }}
        />
      )}
      {module.data && (
        <>
          <LessonList module={module.data} currentId={target.lesson_id} />
          <MilestoneChecklist module={module.data} />
        </>
      )}
    </>
  );
}

export function ResumeSection({ dashboard }: { dashboard: DashboardView }) {
  const target = dashboard.resume ?? dashboard.next_up;
  if (!target) {
    const { done, total } = dashboard.progress;
    return <NothingToResume finished={total > 0 && done === total} />;
  }
  return <Target target={target} isResume={dashboard.resume !== null} nextUp={dashboard.next_up} />;
}
