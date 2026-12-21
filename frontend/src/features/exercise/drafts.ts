/**
 * Learner code drafts in localStorage, per exercise (docs/06, "Khối bài tập"), so a reload loses nothing.
 * When storage is unavailable, drafts simply live in memory for the visit.
 */
import type { SourceFiles } from "@/shared/api";
import { readStored, removeStored, writeStored } from "@/shared/lib/storage";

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
  const saved = readStored(key(module, lesson, exercise), isSourceFiles) ?? {};
  return Object.fromEntries(Object.entries(starter).map(([name, code]) => [name, (Object.hasOwn(saved, name) ? saved[name] : undefined) ?? code]));
}

export function saveDraft(module: string, lesson: string, exercise: string, files: SourceFiles): void {
  writeStored(key(module, lesson, exercise), files);
}

export function clearDraft(module: string, lesson: string, exercise: string): void {
  removeStored(key(module, lesson, exercise));
}
