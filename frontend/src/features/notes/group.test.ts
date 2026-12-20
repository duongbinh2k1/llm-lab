import { groupNotes } from "./group";

const note = (ref: string, updated_at: string) => ({ ref, body: "x", updated_at });

describe("groupNotes", () => {
  it("groups by module, newest first, skipping refs that are not module/lesson", () => {
    const groups = groupNotes([
      note("m1/a", "2026-12-01T10:00:00Z"),
      note("m2/c", "2026-12-03T10:00:00Z"),
      note("m1/b", "2026-12-02T10:00:00Z"),
      note("broken", "2026-12-04T10:00:00Z"),
      note("a/b/c", "2026-12-04T10:00:00Z"),
    ]);
    expect(groups.map((g) => [g.module, g.notes.map((n) => n.lesson)])).toEqual([
      ["m1", ["b", "a"]],
      ["m2", ["c"]],
    ]);
  });
});
