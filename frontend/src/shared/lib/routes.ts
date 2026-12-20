/** Client routes, built in one place so links and the route table cannot drift apart. */
export const paths = {
  dashboard: "/",
  roadmap: "/roadmap",
  lab: "/lab",
  notes: "/notes",
  module: (module: string) => `/modules/${encodeURIComponent(module)}`,
  lesson: (module: string, lesson: string) =>
    `/modules/${encodeURIComponent(module)}/lessons/${encodeURIComponent(lesson)}`,
};
