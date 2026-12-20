import { useRef, type KeyboardEvent, type ReactNode } from "react";
import { cx } from "@/shared/lib/cx";
import styles from "./Tabs.module.css";

export type TabItem<T extends string> = { value: T; label: ReactNode };

type Props<T extends string> = {
  label: string;
  /** Prefix for tab and panel ids: tab `${idBase}-tab-${value}`, panel `${idBase}-panel-${value}`. */
  idBase: string;
  value: T;
  items: readonly TabItem<T>[];
  onChange: (value: T) => void;
  mono?: boolean;
};

export function tabPanelProps(idBase: string, value: string) {
  return { id: `${idBase}-panel-${value}`, role: "tabpanel", "aria-labelledby": `${idBase}-tab-${value}`, tabIndex: 0 } as const;
}

/** WAI-ARIA tabs with automatic activation: arrows, Home and End move and select. */
export function Tabs<T extends string>({ label, idBase, value, items, onChange, mono = false }: Props<T>) {
  const list = useRef<HTMLDivElement>(null);
  const move = (e: KeyboardEvent<HTMLDivElement>) => {
    const index = items.findIndex((i) => i.value === value);
    const last = items.length - 1;
    const target = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: last }[e.key];
    if (target === undefined) return;
    e.preventDefault();
    const next = items[(target + items.length) % items.length];
    if (!next) return;
    onChange(next.value);
    list.current?.querySelector<HTMLButtonElement>(`#${CSS.escape(`${idBase}-tab-${next.value}`)}`)?.focus();
  };
  return (
    <div role="tablist" aria-label={label} className={styles.list} ref={list} onKeyDown={move}>
      {items.map((item) => (
        <button
          key={item.value}
          id={`${idBase}-tab-${item.value}`}
          type="button"
          role="tab"
          aria-selected={item.value === value}
          aria-controls={`${idBase}-panel-${item.value}`}
          tabIndex={item.value === value ? 0 : -1}
          className={cx(styles.tab, mono && styles.mono)}
          onClick={() => {
            onChange(item.value);
          }}
        >
          {item.label}
        </button>
      ))}
    </div>
  );
}
