import { roadmap } from "@/test/fixtures";
import { countSections, filterPhases, readFilter, splitSectionTitle, writeFilter } from "./filters";

describe("roadmap filters", () => {
  it("reads known values from the URL and falls back to all", () => {
    expect(readFilter(new URLSearchParams("tag=PRACTICE&status=done"))).toEqual({ tag: "PRACTICE", status: "done" });
    expect(readFilter(new URLSearchParams("tag=nope&status=<script>"))).toEqual({ tag: "all", status: "all" });
  });

  it("writes only non-default values, and round-trips", () => {
    expect(writeFilter({ tag: "all", status: "all" }).toString()).toBe("");
    const filter = { tag: "CORE", status: "in_progress" } as const;
    expect(readFilter(writeFilter(filter))).toEqual(filter);
  });

  it("keeps other query parameters and clears a filter set back to all", () => {
    const next = writeFilter({ tag: "all", status: "done" }, new URLSearchParams("q=softmax&tag=CORE"));
    expect(next.toString()).toBe("q=softmax&status=done");
  });

  it("keeps matching sections and drops empty phases", () => {
    const phases = filterPhases(roadmap, { tag: "OPTIONAL", status: "all" });
    expect(phases.map((p) => p.id)).toEqual(["dl"]);
    expect(phases[0]?.sections.map((s) => s.id)).toEqual(["cv"]);
    expect(filterPhases(roadmap, { tag: "all", status: "in_progress" }).flatMap((p) => p.sections.map((s) => s.id))).toEqual([
      "numerical-computing",
    ]);
  });

  it("does not change the input", () => {
    const before = JSON.stringify(roadmap);
    filterPhases(roadmap, { tag: "CORE", status: "done" });
    expect(JSON.stringify(roadmap)).toBe(before);
  });

  it.each([
    ["0. Tooling & Environment", "0", "Tooling & Environment"],
    ["2.6 Numerical Computing", "2.6", "Numerical Computing"],
    ["10. RAG & Agents", "10", "RAG & Agents"],
    ["8.3-8.6 Attention & KV Cache", "8.3-8.6", "Attention & KV Cache"],
    ["28-30 Research", "28-30", "Research"],
    ["Capstone", null, "Capstone"],
  ])("splits %s", (title, number, name) => {
    expect(splitSectionTitle(title)).toEqual({ number, name });
  });

  it("counts sections and those with lessons", () => {
    expect(countSections(roadmap)).toEqual({ total: 4, withLessons: 1 });
  });
});
