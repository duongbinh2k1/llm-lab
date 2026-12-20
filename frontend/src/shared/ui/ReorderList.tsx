import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { cx } from "@/shared/lib/cx";
import type { OptionTone } from "./ChoiceGroup";
import { IconButton } from "./IconButton";
import styles from "./ReorderList.module.css";

export type ReorderItem = { id: string; label: ReactNode; text: string; tone?: OptionTone; adornment?: ReactNode };

type Props = {
  labelledBy: string;
  items: readonly ReorderItem[];
  onChange: (ids: string[]) => void;
  /** Read-only after grading: the move buttons go away. */
  locked?: boolean;
};

function moved(ids: readonly string[], from: number, to: number): string[] {
  const next = [...ids];
  const [item] = next.splice(from, 1);
  if (item !== undefined) next.splice(to, 0, item);
  return next;
}

const Arrow = ({ up }: { up: boolean }) => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" aria-hidden="true">
    <path d={up ? "M12 19V5M6 11l6-6 6 6" : "M12 5v14M6 13l6 6 6-6"} />
  </svg>
);

/**
 * An ordered list rearranged with up/down buttons: works by keyboard and screen reader, unlike drag and drop.
 * Each move is announced ("… vị trí 2 / 4") through a polite live region.
 */
export function ReorderList({ labelledBy, items, onChange, locked = false }: Props) {
  const [announcement, setAnnouncement] = useState("");
  const ids = items.map((i) => i.id);
  // Focus follows the moved item. At an edge its button turns disabled, so the other direction takes it.
  const buttons = useRef(new Map<string, HTMLButtonElement>());
  const follow = useRef<{ id: string; up: boolean } | null>(null);
  useLayoutEffect(() => {
    const target = follow.current;
    follow.current = null;
    if (!target) return;
    const same = buttons.current.get(`${target.id}:${target.up ? "up" : "down"}`);
    const other = buttons.current.get(`${target.id}:${target.up ? "down" : "up"}`);
    (same && !same.disabled ? same : other)?.focus();
  });
  const register = (key: string) => (node: HTMLButtonElement | null) => {
    if (node) buttons.current.set(key, node);
    else buttons.current.delete(key);
  };
  const move = (from: number, to: number) => {
    const item = items[from];
    if (!item || to < 0 || to >= items.length) return;
    follow.current = { id: item.id, up: to < from };
    onChange(moved(ids, from, to));
    setAnnouncement(`${item.text}: vị trí ${String(to + 1)} / ${String(items.length)}`);
  };
  return (
    <>
      <ol className={styles.list} aria-labelledby={labelledBy}>
        {items.map((item, index) => (
          <li key={item.id} className={cx(styles.row, item.tone && styles[item.tone])}>
            <span className={styles.index} aria-hidden="true">
              {index + 1}
            </span>
            <span className={styles.text}>{item.label}</span>
            {item.adornment && <span className={styles.adornment}>{item.adornment}</span>}
            {!locked && (
              <span className={styles.moves}>
                <IconButton
                  ref={register(`${item.id}:up`)}
                  label={`Đưa lên: ${item.text}`}
                  icon={<Arrow up />}
                  disabled={index === 0}
                  onClick={() => {
                    move(index, index - 1);
                  }}
                />
                <IconButton
                  ref={register(`${item.id}:down`)}
                  label={`Đưa xuống: ${item.text}`}
                  icon={<Arrow up={false} />}
                  disabled={index === items.length - 1}
                  onClick={() => {
                    move(index, index + 1);
                  }}
                />
              </span>
            )}
          </li>
        ))}
      </ol>
      <p className="visually-hidden" aria-live="polite">
        {announcement}
      </p>
    </>
  );
}
