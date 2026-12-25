import type { PhaseView, RoadmapView, SectionStatus, SectionView, Tag } from "@/shared/api";

export type TagFilter = Tag | "all";
export type StatusFilter = SectionStatus | "all";
export type RoadmapFilter = { tag: TagFilter; status: StatusFilter };

export const TAG_FILTERS: readonly TagFilter[] = ["all", "CORE", "PRACTICE", "OPTIONAL"];
export const STATUS_FILTERS: readonly StatusFilter[] = ["all", "in_progress", "not_started", "done", "outline"];

function isOneOf<T extends string>(values: readonly T[], value: string | null): value is T {
  return value !== null && (values as readonly string[]).includes(value);
}

/** Filters live in the URL (shareable, survive reload). Anything unknown falls back to "all". */
export function readFilter(params: URLSearchParams): RoadmapFilter {
  const tag = params.get("tag");
  const status = params.get("status");
  return {
    tag: isOneOf(TAG_FILTERS, tag) ? tag : "all",
    status: isOneOf(STATUS_FILTERS, status) ? status : "all",
  };
}

/** Set the filter on a copy of `current`, keeping any other query parameter. */
export function writeFilter(filter: RoadmapFilter, current = new URLSearchParams()): URLSearchParams {
  const params = new URLSearchParams(current);
  for (const [key, value] of [["tag", filter.tag], ["status", filter.status]] as const) {
    if (value === "all") params.delete(key);
    else params.set(key, value);
  }
  return params;
}

function matches(section: SectionView, filter: RoadmapFilter): boolean {
  return (filter.tag === "all" || section.tag === filter.tag) && (filter.status === "all" || section.status === filter.status);
}

/** Keep matching sections; drop phases left empty. */
export function filterPhases(roadmap: RoadmapView, filter: RoadmapFilter): PhaseView[] {
  return roadmap.phases
    .map((phase) => ({ ...phase, sections: phase.sections.filter((s) => matches(s, filter)) }))
    .filter((phase) => phase.sections.length > 0);
}

/** "2.6 Numerical", "0. Tooling" or "8.3-8.6 Attention" -> number and name; a title without a number stays whole. */
export function splitSectionTitle(title: string): { number: string | null; name: string } {
  const match = /^(\d+(?:\.\d+)*(?:-\d+(?:\.\d+)*)?)\.?\s+(.+)$/.exec(title);
  return match?.[1] && match[2] ? { number: match[1], name: match[2] } : { number: null, name: title };
}

export function countSections(roadmap: RoadmapView): { total: number; withLessons: number } {
  const sections = roadmap.phases.flatMap((p) => p.sections);
  return { total: sections.length, withLessons: sections.filter((s) => s.module !== null).length };
}
