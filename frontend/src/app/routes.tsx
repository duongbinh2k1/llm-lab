import { createBrowserRouter, type RouteObject } from "react-router";
import { paths } from "@/shared/lib/routes";
import { Layout } from "./Layout";
import { NotFound, RouteError } from "./errors";

/** Features load lazily, one chunk each (docs/06, "Cấu trúc"). */
export const routes: RouteObject[] = [
  {
    path: paths.dashboard,
    element: <Layout />,
    errorElement: <RouteError />,
    children: [
      { index: true, lazy: async () => ({ Component: (await import("@/features/dashboard")).DashboardPage }) },
      { path: "roadmap", lazy: async () => ({ Component: (await import("@/features/roadmap")).RoadmapPage }) },
      {
        path: "modules/:module",
        lazy: async () => ({ Component: (await import("@/features/placeholder")).ModulePlaceholder }),
      },
      {
        path: "modules/:module/lessons/:lesson",
        lazy: async () => ({ Component: (await import("@/features/placeholder")).LessonPlaceholder }),
      },
      { path: "lab", lazy: async () => ({ Component: (await import("@/features/placeholder")).LabPlaceholder }) },
      { path: "notes", lazy: async () => ({ Component: (await import("@/features/placeholder")).NotesPlaceholder }) },
      { path: "*", element: <NotFound /> },
    ],
  },
];

export function createAppRouter() {
  return createBrowserRouter(routes);
}
