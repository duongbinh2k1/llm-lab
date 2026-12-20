import type { ExerciseView } from "@/shared/api";
import { Button, StatusIcon } from "@/shared/ui";
import { exerciseStatus, KIND_LABEL } from "./labels";
import styles from "./Exercise.module.css";

type Props = { exercise: ExerciseView; open: boolean; onOpen: () => void };

function stateLabel(exercise: ExerciseView): string {
  if (exercise.state.passed) return "Đã đạt";
  if (exercise.state.attempts > 0) return `Chưa đạt · ${String(exercise.state.attempts)} lần nộp`;
  return "Chưa làm";
}

/** An exercise as it appears inside the theory: what it asks, its state, and a button to open it in the panel. */
export function ExerciseCard({ exercise, open, onOpen }: Props) {
  return (
    <article className={styles.card} aria-label={`Bài tập: ${exercise.title}`} data-exercise={exercise.id}>
      <div className={styles.cardMain}>
        <p className={styles.eyebrow}>Bài tập · {KIND_LABEL[exercise.kind]}</p>
        <h3 className={styles.cardTitle}>{exercise.title}</h3>
        <p className={styles.cardState}>
          <StatusIcon status={exerciseStatus(exercise)} />
          {stateLabel(exercise)}
        </p>
      </div>
      {/* While open, the button still works: it takes the learner to the panel. */}
      <Button variant={open ? "secondary" : "primary"} onClick={onOpen}>
        {open ? "Đang mở ở khung thực hành" : "Mở bài tập"}
      </Button>
    </article>
  );
}
