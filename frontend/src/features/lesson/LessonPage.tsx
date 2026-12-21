import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router";
import { useLesson, type LessonView } from "@/shared/api";
import { NoteDrawer } from "@/features/notes";
import { paths } from "@/shared/lib/routes";
import { Button, ErrorBlock, LoadingBlock, Page } from "@/shared/ui";
import { LessonFooter, LessonProgress, Leftovers, Objectives } from "./LessonParts";
import { PracticePanel } from "./PracticePanel";
import { ReadMarker } from "./ReadMarker";
import { embeddedIds, headings, splitTheory } from "./theory";
import { TheoryView } from "./TheoryView";
import styles from "./Lesson.module.css";

/** Route `/modules/:module/lessons/:lesson`. */
export function LessonPage() {
  const { module = "", lesson = "" } = useParams();
  const query = useLesson(module, lesson);
  if (query.isPending) {
    return (
      <Page title="Đang tải bài học" wide>
        <LoadingBlock label="Đang tải bài học" height={480} />
      </Page>
    );
  }
  if (query.error) {
    return (
      <Page title="Không mở được bài học" wide>
        <ErrorBlock error={query.error} onRetry={() => void query.refetch()} />
      </Page>
    );
  }
  return <Lesson key={`${module}/${lesson}`} lesson={query.data} />;
}

const NOTES_ID = "lesson-notes";

function Lesson({ lesson }: { lesson: LessonView }) {
  const blocks = useMemo(() => splitTheory(lesson.theory), [lesson.theory]);
  const contents = useMemo(() => headings(blocks), [blocks]);
  const [openExercise, setOpenExercise] = useState<string | null>(null);
  const [notesOpen, setNotesOpen] = useState(false);
  // Stable, so the drawer's effects do not re-run on every lesson render. Focus goes back where it came from.
  const closeNotes = useCallback(() => {
    setNotesOpen(false);
    notesButton.current?.focus();
  }, []);
  const panel = useRef<HTMLElement>(null);
  const main = useRef<HTMLElement>(null);
  const notesButton = useRef<HTMLButtonElement>(null);
  // Opening puts focus on the exercise; closing returns it to the card that opened it.
  const focusAfter = useRef<{ to: "panel" } | { to: "card"; id: string } | null>(null);

  const open = (id: string | null) => {
    if (id !== null && id === openExercise) {
      // Already open: the card's button takes the learner to it.
      panel.current?.querySelector<HTMLElement>("h2")?.focus();
      return;
    }
    focusAfter.current = id ? { to: "panel" } : openExercise ? { to: "card", id: openExercise } : null;
    setOpenExercise(id);
    // Single-column layouts put the panel below the theory: bring it into view.
    if (id && panel.current && getComputedStyle(panel.current).position !== "sticky") {
      const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      panel.current.scrollIntoView({ behavior: still ? "auto" : "smooth", block: "start" });
    }
  };

  useEffect(() => {
    const target = focusAfter.current;
    focusAfter.current = null;
    if (!target) return;
    if (target.to === "panel") panel.current?.querySelector<HTMLElement>("h2")?.focus({ preventScroll: true });
    else main.current?.querySelector<HTMLElement>(`[data-exercise="${CSS.escape(target.id)}"] button`)?.focus();
  }, [openExercise]);

  return (
    <Page
      wide
      title={lesson.title}
      eyebrow={<Link to={paths.module(lesson.module_id)}>{lesson.module_title}</Link>}
      lead={lesson.summary}
      actions={
        <Button
          ref={notesButton}
          aria-expanded={notesOpen}
          aria-controls={NOTES_ID}
          onClick={() => {
            setNotesOpen((v) => !v);
          }}
        >
          Ghi chú
        </Button>
      }
    >
      <LessonProgress lesson={lesson} />
      <div className={styles.layout}>
        <article ref={main} className={styles.main} aria-label="Nội dung bài học">
          <Objectives objectives={lesson.objectives} minutes={lesson.estimated_minutes} />
          {/* Keyed by lesson: widgets read their props once, so a new lesson must mount fresh ones. */}
          <TheoryView key={`${lesson.module_id}/${lesson.id}`} lesson={lesson} blocks={blocks} openExercise={openExercise} onOpenExercise={open} />
          <Leftovers
            lesson={lesson}
            questionIds={embeddedIds(blocks, "question")}
            exerciseIds={embeddedIds(blocks, "exercise")}
            openExercise={openExercise}
            onOpenExercise={open}
          />
          <ReadMarker module={lesson.module_id} lesson={lesson.id} read={lesson.read} />
          <LessonFooter lesson={lesson} />
        </article>
        <aside ref={panel} className={styles.panel} aria-label="Khung thực hành">
          <PracticePanel lesson={lesson} contents={contents} openExercise={openExercise} onOpenExercise={open} />
        </aside>
      </div>
      <NoteDrawer
        id={NOTES_ID}
        module={lesson.module_id}
        lesson={lesson.id}
        title={lesson.title}
        open={notesOpen}
        onClose={closeNotes}
      />
    </Page>
  );
}
