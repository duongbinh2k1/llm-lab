import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  useCheckExercise,
  useRunExercise,
  type CheckResult,
  type ExerciseView,
  type ProcessResult,
  type SourceFiles,
} from "@/shared/api";
import { clearDraft, loadDraft, saveDraft } from "./drafts";

export type LastResult = { kind: "run"; result: ProcessResult } | { kind: "check"; result: CheckResult } | null;

function editableStarter(exercise: ExerciseView): SourceFiles {
  return Object.fromEntries(exercise.editable.map((name) => [name, exercise.files[name] ?? ""]));
}

/**
 * Everything one open exercise needs: the learner's draft (persisted), the file shown, and Run/Check.
 * Only editable files are sent; the server rejects any other (docs/05).
 */
export function useExerciseSession(module: string, lesson: string, exercise: ExerciseView) {
  const starter = useMemo(() => editableStarter(exercise), [exercise]);
  const [draft, setDraft] = useState<SourceFiles>(() => loadDraft(module, lesson, exercise.id, starter));
  const firstFile = exercise.editable.includes(exercise.entry) ? exercise.entry : (exercise.editable[0] ?? exercise.entry);
  const [active, setActive] = useState(firstFile);
  const [last, setLast] = useState<LastResult>(null);
  const run = useRunExercise(module, lesson, exercise.id);
  const check = useCheckExercise(module, lesson, exercise.id);

  const edit = useCallback(
    (file: string, code: string) => {
      if (!Object.hasOwn(starter, file)) return;
      setDraft((current) => (current[file] === code ? current : { ...current, [file]: code }));
    },
    [starter],
  );

  const isDirty = Object.entries(draft).some(([name, code]) => code !== starter[name]);
  // Persist only real changes: a draft equal to the starter would hide a later fix to the starter.
  useEffect(() => {
    if (isDirty) saveDraft(module, lesson, exercise.id, draft);
    else clearDraft(module, lesson, exercise.id);
  }, [module, lesson, exercise.id, draft, isDirty]);

  const reset = useCallback(() => {
    setDraft(starter);
    setLast(null);
  }, [starter]);

  // A ref, not render state: two Ctrl+Enter presses before the next render must still start one run.
  const inFlight = useRef(false);
  const submit = useCallback(
    <T,>(mutation: { mutateAsync: (files: SourceFiles) => Promise<T> }, done: (result: T) => void) => {
      if (inFlight.current) return;
      inFlight.current = true;
      mutation
        .mutateAsync(draft)
        .then(done, () => undefined) // the error is shown from the mutation's own state
        .finally(() => {
          inFlight.current = false;
        });
    },
    [draft],
  );
  const { mutateAsync: runAsync } = run;
  const { mutateAsync: checkAsync } = check;
  const doRun = useCallback(() => {
    submit({ mutateAsync: runAsync }, (result) => {
      setLast({ kind: "run", result });
    });
  }, [submit, runAsync]);
  const doCheck = useCallback(() => {
    submit({ mutateAsync: checkAsync }, (result) => {
      setLast({ kind: "check", result });
    });
  }, [submit, checkAsync]);

  /** What the editor shows: the draft for editable files, the starter for read-only ones. */
  const visible = useMemo(() => ({ ...exercise.files, ...draft }), [exercise.files, draft]);

  return {
    files: visible,
    isEditable: (file: string) => Object.hasOwn(starter, file),
    active,
    setActive,
    edit,
    reset,
    run: doRun,
    check: doCheck,
    running: run.isPending,
    checking: check.isPending,
    error: run.error ?? check.error,
    last,
    isDirty,
  };
}
