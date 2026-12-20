import { useEffect, useId, useRef, useState } from "react";
import { useNote, useSaveNote } from "@/shared/api";
import { Button, LoadingBlock, TextArea } from "@/shared/ui";
import { useAutosave } from "./useAutosave";
import styles from "./Notes.module.css";

const SAVE_DELAY_MS = 800;

type Props = { id?: string; module: string; lesson: string; title: string; open: boolean; onClose: () => void };

/**
 * The lesson's note in a side drawer (docs/06): saves itself after typing pauses, and on close.
 * Non-modal: the lesson stays usable beside it. Escape closes it.
 */
export function NoteDrawer({ id, module, lesson, title, open, onClose }: Props) {
  const headingId = useId();
  const note = useNote(module, lesson);
  return (
    <aside
      id={id}
      className={styles.drawer}
      aria-labelledby={headingId}
      hidden={!open}
      onKeyDown={(e) => {
        // Only Escape meant for the drawer: a Select or popup inside handles its own first.
        if (e.key === "Escape" && !e.defaultPrevented) onClose();
      }}
    >
      <div className={styles.drawerHead}>
        <h2 id={headingId} className={styles.drawerTitle}>
          Ghi chú · {title}
        </h2>
        <Button variant="ghost" onClick={onClose}>
          Đóng
        </Button>
      </div>
      {note.data && (
        <NoteEditor module={module} lesson={lesson} initial={note.data.body} open={open} />
      )}
      {note.error && (
        <p className={styles.error} role="alert">
          Không tải được ghi chú: {note.error.message}
        </p>
      )}
      {note.isPending && <LoadingBlock label="Đang tải ghi chú" height={120} />}
    </aside>
  );
}

function saveLabel(state: "idle" | "dirty" | "saving" | "saved" | "failed"): string {
  return {
    idle: "",
    dirty: "Chưa lưu",
    saving: "Đang lưu…",
    saved: "Đã lưu",
    failed: "Lưu thất bại, sẽ thử lại khi bạn gõ tiếp hoặc đóng ghi chú",
  }[state];
}

function NoteEditor({ module, lesson, initial, open }: Omit<Props, "title" | "onClose" | "id"> & { initial: string }) {
  const [text, setText] = useState(initial);
  const save = useSaveNote(module, lesson);
  const [state, setState] = useState<"idle" | "dirty" | "saving" | "saved" | "failed">("idle");
  const area = useRef<HTMLDivElement>(null);
  const { mutateAsync } = save;
  const { schedule, flush } = useAutosave(async (body) => {
    setState("saving");
    try {
      await mutateAsync(body);
      setState("saved");
    } catch (error) {
      setState("failed");
      throw error; // useAutosave keeps the text for the next attempt
    }
  }, SAVE_DELAY_MS);

  // Runs only when the drawer opens or closes: focus moves in on open, the text is saved on close.
  useEffect(() => {
    if (open) area.current?.querySelector("textarea")?.focus();
    else flush();
  }, [open, flush]);

  return (
    <div ref={area} className={styles.editor}>
      <TextArea
        label="Nội dung ghi chú"
        hideLabel
        rows={14}
        placeholder="Điều bạn muốn nhớ từ bài này. Hỗ trợ Markdown."
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          setState("dirty");
          schedule(e.target.value);
        }}
      />
      <p className={styles.saveState} role="status">
        {saveLabel(state)}
      </p>
    </div>
  );
}
