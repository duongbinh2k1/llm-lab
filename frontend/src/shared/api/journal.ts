import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiGet, apiPath, apiSend } from "./client";
import { queryKeys } from "./queries";
import type { NotesView, NoteView } from "./types";

export function useNotes() {
  return useQuery({
    queryKey: queryKeys.notes,
    queryFn: ({ signal }) => apiGet<NotesView>("/notes", signal),
  });
}

export function useNote(module: string, lesson: string) {
  return useQuery({
    queryKey: queryKeys.note(module, lesson),
    queryFn: ({ signal }) => apiGet<NoteView>(apiPath("notes", module, lesson), signal),
  });
}

/** An empty body deletes the note (docs/04). The cache is updated in place so typing is never overwritten. */
export function useSaveNote(module: string, lesson: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: string) => apiSend<undefined>("PUT", apiPath("notes", module, lesson), { body }),
    onSuccess: async (_, body) => {
      client.setQueryData<NoteView>(queryKeys.note(module, lesson), { body });
      await client.invalidateQueries({ queryKey: queryKeys.notes });
    },
  });
}
