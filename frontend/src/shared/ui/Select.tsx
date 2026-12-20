import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { cx } from "@/shared/lib/cx";
import type { OptionTone } from "./ChoiceGroup";
import styles from "./Select.module.css";

export type SelectOption<T extends string> = { value: T; label: string };

type Props<T extends string> = {
  label: string;
  /** null shows the placeholder: nothing chosen yet. */
  value: T | null;
  options: readonly SelectOption<T>[];
  onChange: (value: T) => void;
  placeholder?: string;
  hideLabel?: boolean;
  /** Read-only: stays focusable (aria-disabled) but does not open. */
  locked?: boolean;
  tone?: OptionTone;
  /** Fill the container's width instead of sizing to content. */
  block?: boolean;
};

function clamp(index: number, length: number): number {
  return Math.max(0, Math.min(length - 1, index));
}

/**
 * Select-only combobox (WAI-ARIA APG pattern). Not a native <select>: its option list is drawn by the OS and
 * cannot follow the design. Keys: arrows, Home/End, Enter/Space to pick, Escape to close, letters to jump.
 */
export function Select<T extends string>(props: Props<T>) {
  const { label, value, options, onChange, placeholder = "Chọn…", hideLabel = false, locked = false } = props;
  const id = useId();
  const [open, setOpen] = useState(false);
  const chosen = options.findIndex((o) => o.value === value);
  const selected = Math.max(0, chosen);
  const [active, setActive] = useState(selected);
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
    };
  }, [open]);

  const show = (index = selected) => {
    if (locked) return;
    setActive(index);
    setOpen(true);
  };
  const pick = (index: number) => {
    const option = options[index];
    setOpen(false);
    if (option && option.value !== value) onChange(option.value);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    const last = options.length - 1;
    const keys: Record<string, () => void> = open
      ? {
          ArrowDown: () => { setActive((i) => clamp(i + 1, options.length)); },
          ArrowUp: () => { setActive((i) => clamp(i - 1, options.length)); },
          Home: () => { setActive(0); },
          End: () => { setActive(last); },
          Enter: () => { pick(active); },
          " ": () => { pick(active); },
          Escape: () => { setOpen(false); },
          Tab: () => { pick(active); },
        }
      : {
          ArrowDown: () => { show(); },
          ArrowUp: () => { show(); },
          Enter: () => { show(); },
          " ": () => { show(); },
          Home: () => { show(0); },
          End: () => { show(last); },
        };
    const action = keys[e.key];
    if (action) {
      if (e.key !== "Tab") e.preventDefault();
      action();
      return;
    }
    if (e.key.length === 1 && /\S/.test(e.key)) {
      const start = open ? active + 1 : selected + 1;
      const order = [...options.keys()].map((k) => (start + k) % options.length);
      const hit = order.find((i) => options[i]?.label.toLocaleLowerCase("vi").startsWith(e.key.toLocaleLowerCase("vi")));
      if (hit !== undefined) show(hit);
    }
  };

  const optionId = (index: number) => `${id}-opt-${index}`;
  return (
    <div className={cx(styles.root, props.block && styles.block)} ref={root}>
      <span id={`${id}-label`} className={hideLabel ? "visually-hidden" : styles.label}>
        {label}
      </span>
      <div className={styles.anchor}>
        <button
          type="button"
          role="combobox"
          className={cx(styles.trigger, props.tone && styles[props.tone])}
          aria-disabled={locked || undefined}
          aria-labelledby={`${id}-label`}
          aria-haspopup="listbox"
          aria-expanded={open}
          aria-controls={`${id}-list`}
          aria-activedescendant={open ? optionId(active) : undefined}
          onClick={() => {
            if (open) setOpen(false);
            else show();
          }}
          onKeyDown={onKeyDown}
        >
          <span className={cx(styles.value, chosen < 0 && styles.placeholder)}>
            {chosen < 0 ? placeholder : options[chosen]?.label}
          </span>
          <svg className={styles.chevron} width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden="true">
            <path d="M6 9l6 6 6-6" />
          </svg>
        </button>
        <ul id={`${id}-list`} role="listbox" aria-labelledby={`${id}-label`} className={styles.list} hidden={!open} tabIndex={-1}>
          {options.map((o, i) => (
            <li
              key={o.value}
              id={optionId(i)}
              role="option"
              aria-selected={i === chosen}
              className={cx(styles.option, i === active && styles.active)}
              onPointerEnter={() => { setActive(i); }}
              onPointerDown={(e) => { e.preventDefault(); }}
              onClick={() => { pick(i); }}
            >
              <svg className={styles.tick} width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" aria-hidden="true">
                <path d="M5 12.5l4.5 4.5L19 7.5" />
              </svg>
              {o.label}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
