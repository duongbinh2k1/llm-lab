import { Link } from "react-router";
import { useSetMilestone, type ModuleView } from "@/shared/api";
import { cx } from "@/shared/lib/cx";
import { STATUS_LABEL } from "@/shared/lib/labels";
import { paths } from "@/shared/lib/routes";
import { Checkbox, Panel, StatusIcon } from "@/shared/ui";
import styles from "./Module.module.css";

type LessonListProps = {
  module: ModuleView;
  /** Highlighted as the lesson the learner is on. */
  currentId?: string;
  title?: string;
  /** Show each lesson's one-line summary (module page) or keep rows compact (dashboard). */
  withSummary?: boolean;
};

/** The module's lessons with their status and progress. */
export function LessonList({ module, currentId, title, withSummary = false }: LessonListProps) {
  const done = module.lessons.filter((l) => l.status === "done").length;
  return (
    <Panel title={title ?? `Các bài trong ${module.title}`} aside={`${String(done)} / ${String(module.lessons.length)} bài xong`} flush>
      <ul className={styles.lessons}>
        {module.lessons.map((lesson) => (
          <li key={lesson.id} className={styles.lesson}>
            <StatusIcon status={lesson.status} />
            <span className="visually-hidden">{STATUS_LABEL[lesson.status]}: </span>
            <span className={styles.lessonText}>
              <Link
                to={paths.lesson(module.id, lesson.id)}
                className={cx(styles.lessonLink, lesson.id === currentId && styles.current)}
                aria-current={lesson.id === currentId ? "true" : undefined}
              >
                {lesson.title}
              </Link>
              {withSummary && lesson.summary && <span className={styles.lessonSummary}>{lesson.summary}</span>}
            </span>
            <span className={styles.meta}>
              {lesson.progress.done} / {lesson.progress.total} mục
            </span>
          </li>
        ))}
      </ul>
    </Panel>
  );
}

/** The module's milestones, each a checkbox the learner ticks by hand. */
export function MilestoneChecklist({ module, title }: { module: ModuleView; title?: string }) {
  const setMilestone = useSetMilestone(module.id);
  if (module.milestones.length === 0) return null;
  return (
    <Panel title={title ?? `Cột mốc của ${module.title}`}>
      <div className={styles.milestones}>
        {module.milestones.map((m) => (
          <Checkbox
            key={m.index}
            checked={m.done}
            busy={setMilestone.isPending}
            onChange={(done) => {
              setMilestone.mutate({ index: m.index, done });
            }}
          >
            {m.text}
          </Checkbox>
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
