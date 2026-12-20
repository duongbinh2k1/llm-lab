import type { NoteEntry } from "@/shared/api";

export type NoteGroup = { module: string; notes: { note: NoteEntry; lesson: string }[] };

/** Notes keyed `<module>/<lesson>` (backend refs.note_ref), grouped by module, newest first inside each. */
export function groupNotes(notes: readonly NoteEntry[]): NoteGroup[] {
  const groups = new Map<string, NoteGroup>();
  for (const note of notes) {
    const [module, lesson, ...rest] = note.ref.split("/");
    if (!module || !lesson || rest.length > 0) continue;
    const group = groups.get(module) ?? { module, notes: [] };
    groups.set(module, { ...group, notes: [...group.notes, { note, lesson }] });
  }
  return [...groups.values()].map((g) => ({
    ...g,
    notes: [...g.notes].sort((a, b) => b.note.updated_at.localeCompare(a.note.updated_at)),
  }));
}
