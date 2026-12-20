/** API types, generated from the backend's OpenAPI schema (`make api-types`). Never edit schema.gen.ts by hand. */
import type { components } from "./schema.gen";

type Schemas = components["schemas"];

export type Progress = Schemas["Progress"];
export type Tag = Schemas["SectionView"]["tag"];
export type SectionStatus = Schemas["SectionView"]["status"];
export type LessonStatus = Schemas["LessonSummaryView"]["status"];

export type RoadmapView = Schemas["RoadmapView"];
export type PhaseView = Schemas["PhaseView"];
export type SectionView = Schemas["SectionView"];

export type ModuleView = Schemas["ModuleView"];
export type LessonSummaryView = Schemas["LessonSummaryView"];
export type MilestoneView = Schemas["MilestoneView"];
export type LessonLink = Schemas["LessonLink"];

export type DashboardView = Schemas["DashboardView"];
export type ActivityDay = Schemas["ActivityDay"];
