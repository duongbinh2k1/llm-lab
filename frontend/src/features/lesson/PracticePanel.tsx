import type { LessonView } from "@/shared/api";
import { ExerciseWorkspace, exerciseStatus } from "@/features/exercise";
import { Button, StatusIcon } from "@/shared/ui";
import type { Heading } from "./theory";
import styles from "./Lesson.module.css";

type Props = {
  lesson: LessonView;
  contents: readonly Heading[];
  openExercise: string | null;
  onOpenExercise: (id: string | null) => void;
};

/**
 * The sticky right column (docs/06, "Trang bài học"): the open exercise, or, before one is opened,
 * the lesson's contents and its exercises.
 */
export function PracticePanel({ lesson, contents, openExercise, onOpenExercise }: Props) {
  const exercise = lesson.exercises.find((e) => e.id === openExercise);
  if (exercise) {
    return (
      <ExerciseWorkspace
        key={exercise.id}
        module={lesson.module_id}
        lesson={lesson.id}
        exercise={exercise}
        onClose={() => {
          onOpenExercise(null);
        }}
      />
    );
  }
  return (
    <div className={styles.overview}>
      {contents.length > 0 && (
        <nav aria-labelledby="lesson-contents" className={styles.contents}>
          <h2 id="lesson-contents" className={styles.overviewTitle}>
            Trong bài này
          </h2>
          <ol>
            {contents.map((h) => (
              <li key={h.id}>
                <a href={`#${h.id}`}>{h.text}</a>
              </li>
            ))}
          </ol>
        </nav>
      )}
      {lesson.exercises.length > 0 && (
        <section aria-labelledby="lesson-exercises" className={styles.contents}>
          <h2 id="lesson-exercises" className={styles.overviewTitle}>
            Bài tập
          </h2>
          <ul className={styles.exerciseList}>
            {lesson.exercises.map((e) => (
              <li key={e.id}>
                <StatusIcon status={exerciseStatus(e)} />
                <span className={styles.exerciseName}>{e.title}</span>
                <Button
                  variant="ghost"
                  aria-label={`Mở bài tập ${e.title}`}
                  onClick={() => {
                    onOpenExercise(e.id);
                  }}
                >
                  Mở
                </Button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
