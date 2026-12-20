import { Link } from "react-router";
import type { LessonView } from "@/shared/api";
import { ExerciseCard } from "@/features/exercise";
import { QuestionCard } from "@/features/quiz";
import { cx } from "@/shared/lib/cx";
import { paths } from "@/shared/lib/routes";
import { StatusIcon } from "@/shared/ui";
import { tally } from "./progress";
import styles from "./Lesson.module.css";

/** One line under the title: read, questions right, exercises passed (docs/06). */
export function LessonProgress({ lesson }: { lesson: LessonView }) {
  const t = tally(lesson);
  const item = (done: boolean, text: string) => (
    <li className={styles.progressItem}>
      <StatusIcon status={done ? "done" : "not_started"} size={14} />
      {text}
    </li>
  );
  return (
    <ul className={styles.progress} aria-label="Tiến độ bài học">
      {item(lesson.read, lesson.read ? "Đã đọc" : "Chưa đọc xong")}
      {t.questions > 0 && item(t.questionsPassed === t.questions, `Câu hỏi ${String(t.questionsPassed)} / ${String(t.questions)}`)}
      {t.exercises > 0 && item(t.exercisesPassed === t.exercises, `Bài tập ${String(t.exercisesPassed)} / ${String(t.exercises)}`)}
    </ul>
  );
}

export function Objectives({ objectives, minutes }: { objectives: readonly string[]; minutes: number }) {
  if (objectives.length === 0) return null;
  return (
    <section className={styles.objectives} aria-labelledby="lesson-objectives">
      <h2 id="lesson-objectives" className={styles.objectivesTitle}>
        Sau bài này bạn sẽ · khoảng {minutes} phút
      </h2>
      <ul>
        {objectives.map((o) => (
          <li key={o}>{o}</li>
        ))}
      </ul>
    </section>
  );
}

type LeftoverProps = {
  lesson: LessonView;
  questionIds: ReadonlySet<string>;
  exerciseIds: ReadonlySet<string>;
  openExercise: string | null;
  onOpenExercise: (id: string) => void;
};

/** Questions and exercises the theory never embeds still show, at the end (docs/03): nothing is ever lost. */
export function Leftovers({ lesson, questionIds, exerciseIds, openExercise, onOpenExercise }: LeftoverProps) {
  const questions = lesson.questions.filter((q) => !questionIds.has(q.id));
  const exercises = lesson.exercises.filter((e) => !exerciseIds.has(e.id));
  if (questions.length === 0 && exercises.length === 0) return null;
  return (
    <section className={styles.leftovers} aria-labelledby="lesson-more">
      <h2 id="lesson-more" className={styles.leftoversTitle}>
        Luyện thêm
      </h2>
      {questions.map((q) => (
        <QuestionCard key={q.id} module={lesson.module_id} lesson={lesson.id} question={q} />
      ))}
      {exercises.map((e) => (
        <ExerciseCard
          key={e.id}
          exercise={e}
          open={openExercise === e.id}
          onOpen={() => {
            onOpenExercise(e.id);
          }}
        />
      ))}
    </section>
  );
}

/** Previous and next lesson, across modules (`prev`/`next`). */
export function LessonFooter({ lesson }: { lesson: LessonView }) {
  if (!lesson.prev && !lesson.next) return null;
  return (
    <nav className={styles.pager} aria-label="Bài trước và bài sau">
      {lesson.prev ? (
        <Link className={styles.pagerLink} to={paths.lesson(lesson.prev.module_id, lesson.prev.lesson_id)} rel="prev">
          <span className={styles.pagerLabel}>Bài trước</span>
          {lesson.prev.title}
        </Link>
      ) : (
        <span />
      )}
      {lesson.next && (
        <Link
          className={cx(styles.pagerLink, styles.pagerNext)}
          to={paths.lesson(lesson.next.module_id, lesson.next.lesson_id)}
          rel="next"
        >
          <span className={styles.pagerLabel}>Bài sau</span>
          {lesson.next.title}
        </Link>
      )}
    </nav>
  );
}
