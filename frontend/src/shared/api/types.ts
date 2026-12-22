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

export type LessonView = Schemas["LessonView"];
export type QuestionView = Schemas["QuestionView"];
export type ExerciseView = Schemas["ExerciseView"];
export type ExerciseKind = ExerciseView["kind"];
export type ItemState = Schemas["ItemState"];

export type AnswerResult = Schemas["AnswerResult"];
export type ProcessResult = Schemas["ProcessResult"];
export type CheckResult = Schemas["CheckResult"];
export type CheckReport = Schemas["CheckReport"];
export type TestCaseResult = Schemas["TestCaseResult"];
export type HintView = Schemas["HintView"];
export type SolutionView = Schemas["SolutionView"];

export type SystemView = Schemas["SystemView"];
export type GpuInfo = Schemas["GpuInfo"];
export type GpuStats = Schemas["GpuStats"];
export type GpuStatsView = Schemas["GpuStatsView"];

export type NotesView = Schemas["NotesView"];
export type NoteEntry = Schemas["NoteEntry"];
export type NoteView = Schemas["NoteView"];

/** Learner files keyed by file name, as sent to run/check. */
export type SourceFiles = Record<string, string>;
