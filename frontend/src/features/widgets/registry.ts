/**
 * Interactive widgets by the name used in `:::widget <name> {json}` (docs/06, "Registry"; docs/09 §6).
 * Adding a widget = one folder named like the widget (verify_content checks names against the folders) +
 * one line here. Each widget validates its own props and never calls the API.
 */
import { createElement, type ComponentType, type ReactElement } from "react";
import { AttentionMatrix } from "./attention-matrix/AttentionMatrix";
import { CacheGrowth } from "./cache-growth/CacheGrowth";
import type { WidgetProps } from "./contract";
import { FloatExplorer } from "./float-explorer/FloatExplorer";
import { KvCacheCalculator } from "./kv-cache-calculator/KvCacheCalculator";
import { SoftmaxPlayground } from "./softmax-playground/SoftmaxPlayground";

export type { WidgetProps } from "./contract";

export const WIDGETS: Readonly<Record<string, ComponentType<WidgetProps>>> = {
  "attention-matrix": AttentionMatrix,
  "cache-growth": CacheGrowth,
  "float-explorer": FloatExplorer,
  "kv-cache-calculator": KvCacheCalculator,
  "softmax-playground": SoftmaxPlayground,
};

/** The widget element for a directive, or null when no widget has that name. */
export function renderWidget(name: string, props: Readonly<Record<string, unknown>>): ReactElement | null {
  const Widget = Object.hasOwn(WIDGETS, name) ? WIDGETS[name] : undefined;
  return Widget ? createElement(Widget, { props }) : null;
}
