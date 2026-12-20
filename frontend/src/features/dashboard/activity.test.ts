import { heatLevel, totalCount } from "./activity";

describe("heatLevel", () => {
  it.each([
    [0, 0],
    [1, 1],
    [2, 1],
    [3, 2],
    [4, 2],
    [5, 3],
    [7, 3],
    [8, 4],
    [50, 4],
  ])("count %i is level %i", (count, level) => {
    expect(heatLevel(count)).toBe(level);
  });

  it("sums the days", () => {
    expect(totalCount([{ day: "2026-12-20", count: 2 }, { day: "2026-12-21", count: 3 }])).toBe(5);
  });
});
