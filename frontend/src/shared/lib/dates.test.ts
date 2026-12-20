import { parseDay, shortDate, weekdayLabel } from "./dates";

describe("dates", () => {
  it("reads an ISO day as a local calendar day", () => {
    const day = parseDay("2026-12-21");
    expect([day.getFullYear(), day.getMonth(), day.getDate()]).toEqual([2026, 11, 21]);
  });

  it("labels weekdays the Vietnamese way", () => {
    expect(weekdayLabel("2026-12-21")).toBe("T2");
    expect(weekdayLabel("2026-12-20")).toBe("CN");
    expect(weekdayLabel("2026-12-19")).toBe("T7");
  });

  it("formats a short date", () => {
    expect(shortDate("2026-01-05")).toBe("5/1");
  });

  it("rejects anything that is not a calendar day", () => {
    expect(() => parseDay("21/12/2026")).toThrow(RangeError);
  });
});
