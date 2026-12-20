import { Link } from "react-router";
import { useModule, useSetMilestone, type DashboardView, type LessonLink, type ModuleView } from "@/shared/api";
import { cx } from "@/shared/lib/cx";
import { paths } from "@/shared/lib/routes";
import { STATUS_LABEL } from "@/shared/lib/labels";
import { ButtonLink, ErrorBlock, LoadingBlock, Panel, StatusIcon } from "@/shared/ui";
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

function Milestones({ module }: { module: ModuleView }) {
  const setMilestone = useSetMilestone(module.id);
  if (module.milestones.length === 0) return null;
  return (
    <Panel title={`Cột mốc của ${module.title}`}>
      <div className={styles.milestones}>
        {module.milestones.map((m) => (
          <label key={m.index} className={styles.milestone}>
            <input
              type="checkbox"
              checked={m.done}
              aria-disabled={setMilestone.isPending}
              onChange={(e) => {
                // Not `disabled`: that would drop keyboard focus while saving.
                if (!setMilestone.isPending) setMilestone.mutate({ index: m.index, done: e.target.checked });
              }}
            />
            {m.text}
          </label>
        ))}
        {setMilestone.isError && (
          <p className={styles.error} role="alert">
            Không lưu được cột mốc: {setMilestone.error.message}
          </p>
        )}
      </div>
    </Panel>
  );
}

function ChapterLessons({ module, currentId }: { module: ModuleView; currentId: string }) {
  const done = module.lessons.filter((l) => l.status === "done").length;
  return (
    <Panel title={`Các bài trong ${module.title}`} aside={`${done} / ${module.lessons.length} bài xong`} flush>
      <ul className={styles.lessons}>
        {module.lessons.map((lesson) => (
          <li key={lesson.id} className={styles.lesson}>
            <StatusIcon status={lesson.status} />
            <span className="visually-hidden">{STATUS_LABEL[lesson.status]}: </span>
            <Link
              to={paths.lesson(module.id, lesson.id)}
              className={cx(styles.lessonLink, lesson.id === currentId && styles.current)}
              aria-current={lesson.id === currentId ? "true" : undefined}
            >
              {lesson.title}
            </Link>
            <span className={styles.meta}>
              {lesson.progress.done} / {lesson.progress.total} mục
            </span>
          </li>
        ))}
      </ul>
    </Panel>
  );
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
          <ChapterLessons module={module.data} currentId={target.lesson_id} />
          <Milestones module={module.data} />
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
