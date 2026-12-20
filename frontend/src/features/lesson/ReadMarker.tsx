import { useEffect, useRef } from "react";
import { useMarkRead } from "@/shared/api";
import { Button } from "@/shared/ui";
import styles from "./Lesson.module.css";

type Props = { module: string; lesson: string; read: boolean };

/**
 * Marks the lesson read when its end scrolls into view (docs/06), with a button for the same thing.
 * It only ever fires once per visit, and never for a lesson already read.
 */
export function ReadMarker({ module, lesson, read }: Props) {
  const sentinel = useRef<HTMLDivElement>(null);
  const markRead = useMarkRead(module, lesson);
  const fired = useRef(false);
  const { mutate } = markRead;

  useEffect(() => {
    const node = sentinel.current;
    if (read || !node || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver((entries) => {
      if (fired.current || !entries.some((e) => e.isIntersecting)) return;
      fired.current = true;
      observer.disconnect();
      mutate();
    });
    observer.observe(node);
    return () => {
      observer.disconnect();
    };
  }, [read, mutate]);

  return (
    <div ref={sentinel} className={styles.readMarker}>
      {/* Live, so marking by scroll or by the button is announced; the button it replaces had focus. */}
      <p className={read ? styles.readDone : "visually-hidden"} role="status">
        {read ? "Đã đọc xong bài này." : ""}
      </p>
      {!read && (
        <Button
          busy={markRead.isPending}
          onClick={() => {
            fired.current = true;
            mutate();
          }}
        >
          Đánh dấu đã đọc
        </Button>
      )}
      {markRead.error && (
        <p className={styles.errorText} role="alert">
          Chưa lưu được: {markRead.error.message}
        </p>
      )}
    </div>
  );
}
