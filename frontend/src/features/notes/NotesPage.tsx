import { Link } from "react-router";
import { useNotes, type NoteEntry } from "@/shared/api";
import { paths } from "@/shared/lib/routes";
import { Markdown } from "@/shared/markdown";
import { ErrorBlock, LoadingBlock, Page } from "@/shared/ui";
import { groupNotes } from "./group";
import styles from "./Notes.module.css";

const DATE = new Intl.DateTimeFormat("vi-VN", { dateStyle: "medium", timeStyle: "short" });

function NoteCard({ note, module, lesson }: { note: NoteEntry; module: string; lesson: string }) {
  return (
    <article className={styles.note} aria-label={`Ghi chú bài ${lesson}`}>
      <div className={styles.noteHead}>
        <Link className={styles.noteLink} to={paths.lesson(module, lesson)}>
          {lesson}
        </Link>
        <time className={styles.noteDate} dateTime={note.updated_at}>
          {DATE.format(new Date(note.updated_at))}
        </time>
      </div>
      <Markdown source={note.body} variant="compact" />
    </article>
  );
}

/** Every note, grouped by module (docs/06, `/notes`). Editing happens in each lesson's drawer. */
export function NotesPage() {
  const notes = useNotes();
  if (notes.isPending) {
    return (
      <Page title="Ghi chú">
        <LoadingBlock label="Đang tải ghi chú" />
      </Page>
    );
  }
  if (notes.error) {
    return (
      <Page title="Ghi chú">
        <ErrorBlock error={notes.error} onRetry={() => void notes.refetch()} />
      </Page>
    );
  }
  const groups = groupNotes(notes.data.notes);
  return (
    <Page title="Ghi chú" lead="Ghi chú viết trong từng bài học. Mở bài để sửa." narrow>
      {groups.length === 0 ? (
        <p className={styles.empty}>Chưa có ghi chú nào. Mở một bài học và bấm "Ghi chú" để viết.</p>
      ) : (
        <div className={styles.groups}>
          {groups.map((group) => (
            <section key={group.module} className={styles.group} aria-labelledby={`notes-${group.module}`}>
              <h2 id={`notes-${group.module}`} className={styles.groupTitle}>
                {group.module}
              </h2>
              {group.notes.map(({ note, lesson }) => (
                <NoteCard key={note.ref} note={note} module={group.module} lesson={lesson} />
              ))}
            </section>
          ))}
        </div>
      )}
    </Page>
  );
}
