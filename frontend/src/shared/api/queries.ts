import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiGet, apiPath, apiSend } from "./client";
import type { DashboardView, GpuStatsView, LessonView, ModuleView, RoadmapView, SystemView } from "./types";

/** Query keys in one place, so a progress write can invalidate exactly these (docs/06, "Quy ước dữ liệu"). */
export const queryKeys = {
  dashboard: ["dashboard"] as const,
  roadmap: ["roadmap"] as const,
  module: (id: string) => ["module", id] as const,
  lesson: (module: string, lesson: string) => ["lesson", module, lesson] as const,
  notes: ["notes"] as const,
  note: (module: string, lesson: string) => ["note", module, lesson] as const,
  system: ["system"] as const,
  gpuStats: ["system", "gpu"] as const,
};

export function useDashboard() {
  return useQuery({
    queryKey: queryKeys.dashboard,
    queryFn: ({ signal }) => apiGet<DashboardView>("/dashboard", signal),
  });
}

export function useRoadmap() {
  return useQuery({
    queryKey: queryKeys.roadmap,
    queryFn: ({ signal }) => apiGet<RoadmapView>("/roadmap", signal),
  });
}

/** Pass `null` to skip the request (e.g. nothing to resume yet). */
export function useModule(id: string | null) {
  return useQuery({
    queryKey: queryKeys.module(id ?? ""),
    queryFn: ({ signal }) => apiGet<ModuleView>(apiPath("modules", id ?? ""), signal),
    enabled: id !== null,
  });
}

export function useLesson(module: string, lesson: string) {
  return useQuery({
    queryKey: queryKeys.lesson(module, lesson),
    queryFn: ({ signal }) => apiGet<LessonView>(apiPath("modules", module, "lessons", lesson), signal),
  });
}

/** The machine the lab runs on. The backend caches its probe for 15 s, so a refresh is cheap. */
export function useSystem() {
  return useQuery({
    queryKey: queryKeys.system,
    queryFn: ({ signal }) => apiGet<SystemView>("/system", signal),
    staleTime: 60_000,
  });
}

/** How often the machine panel asks for GPU load; the backend caches its `nvidia-smi` query for 1 s. */
export const GPU_STATS_INTERVAL_MS = 2_000;

/** Live GPU load, polled while the page is visible. Pass `false` to skip it (no GPU to watch). */
export function useGpuStats(enabled: boolean) {
  return useQuery({
    queryKey: queryKeys.gpuStats,
    queryFn: ({ signal }) => apiGet<GpuStatsView>("/system/gpu", signal),
    enabled,
    refetchInterval: GPU_STATS_INTERVAL_MS,
  });
}

/** Every query a progress write can change. */
export function progressQueryKeys(module: string): readonly (readonly string[])[] {
  return [queryKeys.dashboard, queryKeys.roadmap, queryKeys.module(module), ["lesson", module]];
}

/** Refetch everything a progress write in `module` may have changed. */
export function useInvalidateProgress(module: string): () => Promise<void> {
  const client = useQueryClient();
  return async () => {
    await Promise.all(progressQueryKeys(module).map((queryKey) => client.invalidateQueries({ queryKey })));
  };
}

export function useSetMilestone(module: string) {
  const invalidate = useInvalidateProgress(module);
  return useMutation({
    mutationFn: ({ index, done }: { index: number; done: boolean }) =>
      apiSend<undefined>("PUT", `${apiPath("modules", module, "milestones")}/${index}`, { done }),
    onSettled: invalidate,
  });
}
