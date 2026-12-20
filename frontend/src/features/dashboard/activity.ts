import type { ActivityDay } from "@/shared/api";

/** Grey ramp step 0..4 for a day's count of recorded items (reads, answers, checks). */
export function heatLevel(count: number): 0 | 1 | 2 | 3 | 4 {
  if (count <= 0) return 0;
  if (count <= 2) return 1;
  if (count <= 4) return 2;
  if (count <= 7) return 3;
  return 4;
}

export function totalCount(days: readonly ActivityDay[]): number {
  return days.reduce((sum, day) => sum + day.count, 0);
}
