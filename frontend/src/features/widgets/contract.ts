/** What every widget receives: the JSON object written after its name in `:::widget <name> {json}`. */
export type WidgetProps = { props: Readonly<Record<string, unknown>> };
