/** Join class names, skipping empty ones. CSS module lookups are typed `string | undefined`, so this accepts that. */
export function cx(...classes: readonly (string | false | null | undefined)[]): string {
  return classes.filter(Boolean).join(" ");
}
