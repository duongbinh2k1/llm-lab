/**
 * Learner code drafts in localStorage, per exercise (docs/06, "Khối bài tập"), so a reload loses nothing.
 * Storage can be full or blocked (private mode): then drafts simply live in memory for the visit.
 */
import type { SourceFiles } from "@/shared/api";

const PREFIX = "llm-lab:draft:";

function key(module: string, lesson: string, exercise: string): string {
  return `${PREFIX}${module}/${lesson}/${exercise}`;
}

function isSourceFiles(value: unknown): value is SourceFiles {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value) &&
    Object.values(value).every((v) => typeof v === "string")
  );
}

/** The saved draft limited to the editable files, falling back to the starter for anything missing. */
export function loadDraft(module: string, lesson: string, exercise: string, starter: SourceFiles): SourceFiles {
  let saved: SourceFiles = {};
  try {
    const raw = localStorage.getItem(key(module, lesson, exercise));
    const parsed: unknown = raw === null ? null : JSON.parse(raw);
    if (isSourceFiles(parsed)) saved = parsed;
  } catch {
    // Unreadable or corrupt: start from the starter.
  }
  return Object.fromEntries(Object.entries(starter).map(([name, code]) => [name, (Object.hasOwn(saved, name) ? saved[name] : undefined) ?? code]));
}

export function saveDraft(module: string, lesson: string, exercise: string, files: SourceFiles): void {
  try {
    localStorage.setItem(key(module, lesson, exercise), JSON.stringify(files));
  } catch {
    // Quota or privacy mode: keep working without persistence.
  }
}

export function clearDraft(module: string, lesson: string, exercise: string): void {
  try {
    localStorage.removeItem(key(module, lesson, exercise));
  } catch {
    // Nothing to clear.
  }
}
