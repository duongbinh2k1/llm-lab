const WEEKDAY = ["CN", "T2", "T3", "T4", "T5", "T6", "T7"] as const;

/** Parse "YYYY-MM-DD" as a local calendar day (Date.parse would read it as UTC midnight and may shift the day). */
export function parseDay(iso: string): Date {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
  if (!match) {
    throw new RangeError(`not a calendar day: ${iso}`);
  }
  const [, y, m, d] = match;
  return new Date(Number(y), Number(m) - 1, Number(d));
}

/** Vietnamese short weekday: "T2".."T7", "CN". */
export function weekdayLabel(iso: string): string {
  return WEEKDAY[parseDay(iso).getDay()] ?? "";
}

/** "21/12" */
export function shortDate(iso: string): string {
  const day = parseDay(iso);
  return `${day.getDate()}/${day.getMonth() + 1}`;
}
