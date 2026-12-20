import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiGet, apiPath, apiSend } from "./client";
import type { DashboardView, ModuleView, RoadmapView } from "./types";

/** Query keys in one place, so a progress write can invalidate exactly these (docs/06, "Quy ước dữ liệu"). */
export const queryKeys = {
  dashboard: ["dashboard"] as const,
  roadmap: ["roadmap"] as const,
  module: (id: string) => ["module", id] as const,
  lesson: (module: string, lesson: string) => ["lesson", module, lesson] as const,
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

/** Every query a progress write can change. */
export function progressQueryKeys(module: string): readonly (readonly string[])[] {
  return [queryKeys.dashboard, queryKeys.roadmap, queryKeys.module(module), ["lesson", module]];
}

export function useSetMilestone(module: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ index, done }: { index: number; done: boolean }) =>
      apiSend<undefined>("PUT", `${apiPath("modules", module, "milestones")}/${index}`, { done }),
    onSettled: () =>
      Promise.all(progressQueryKeys(module).map((queryKey) => client.invalidateQueries({ queryKey }))),
  });
}
