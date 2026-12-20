import { renderWidget } from "./registry";
import styles from "./Widget.module.css";

/** Renders `:::widget <name>`; an unknown name shows a placeholder instead of breaking the lesson. */
export function WidgetSlot({ name, props }: { name: string; props: Readonly<Record<string, unknown>> }) {
  const widget = renderWidget(name, props);
  if (!widget) {
    return (
      <p className={styles.missing}>
        Widget <code>{name}</code> chưa có trong bản này.
      </p>
    );
  }
  return (
    <figure className={styles.frame}>
      {widget}
    </figure>
  );
}
