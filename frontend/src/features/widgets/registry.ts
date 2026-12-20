/**
 * Interactive widgets by the name used in `:::widget <name> {json}` (docs/06, "Registry"; docs/09 §6).
 * Adding a widget = one folder + one line here. Each widget validates its own props.
 * Empty until the first widgets arrive with stage N1.
 */
import { createElement, type ComponentType, type ReactElement } from "react";

export type WidgetProps = { props: Readonly<Record<string, unknown>> };

export const WIDGETS: Readonly<Record<string, ComponentType<WidgetProps>>> = {};

/** The widget element for a directive, or null when no widget has that name. */
export function renderWidget(name: string, props: Readonly<Record<string, unknown>>): ReactElement | null {
  const Widget = Object.hasOwn(WIDGETS, name) ? WIDGETS[name] : undefined;
  return Widget ? createElement(Widget, { props }) : null;
}
