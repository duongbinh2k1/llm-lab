import { gaussianMatrix, inkFor, INK_DARK_MIN, INK_LIGHT_MAX, meanPeak, scores, scoreSpread, softmaxRows } from "./attention";

describe("attention-matrix maths", () => {
  it("draws the same N(0, 1) matrix for the same seed", () => {
    const a = gaussianMatrix(40, 50, 7);
    expect(gaussianMatrix(40, 50, 7)).toEqual(a);
    const xs = a.flat();
    const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
    const variance = xs.reduce((s, x) => s + (x - mean) ** 2, 0) / xs.length;
    expect(Math.abs(mean)).toBeLessThan(0.1);
    expect(variance).toBeGreaterThan(0.85);
    expect(variance).toBeLessThan(1.15);
  });

  it("computes q·k, the 1/sqrt(d_k) scale and the causal mask", () => {
    const q = [
      [1, 0, 2, 0],
      [0, 1, 0, 1],
    ];
    const k = [
      [1, 1, 1, 1],
      [2, 0, 0, 0],
    ];
    expect(scores(q, k, { scaled: false, causal: false })).toEqual([
      [3, 2],
      [2, 0],
    ]);
    expect(scores(q, k, { scaled: true, causal: true })).toEqual([
      [1.5, -Infinity],
      [1, 0],
    ]);
  });

  it("gives masked keys weight exactly 0 and rows that sum to 1, even for huge scores", () => {
    const w = softmaxRows([
      [1000, -Infinity],
      [1, 1],
    ]);
    expect(w).toEqual([
      [1, 0],
      [0.5, 0.5],
    ]);
  });

  it("shows why we scale: unscaled scores spread like sqrt(d_k) and softmax collapses", () => {
    const n = 6;
    const dk = 256;
    const q = gaussianMatrix(n, dk, 11);
    const k = gaussianMatrix(n, dk, 29);
    const raw = scores(q, k, { scaled: false, causal: false });
    const scaled = scores(q, k, { scaled: true, causal: false });
    expect(scoreSpread(raw)).toBeGreaterThan(10); // ≈ 16
    expect(scoreSpread(scaled)).toBeLessThan(1.6); // ≈ 1
    expect(meanPeak(softmaxRows(raw), raw)).toBeGreaterThan(0.75); // ≈ 0.81: most rows put almost all weight on one key
    expect(meanPeak(softmaxRows(scaled), scaled)).toBeLessThan(0.5); // ≈ 0.36
  });

  it("leaves out rows with a single visible key when measuring how peaked softmax is", () => {
    const s = scores(gaussianMatrix(3, 16, 1), gaussianMatrix(3, 16, 2), { scaled: true, causal: true });
    const w = softmaxRows(s);
    expect(w[0]?.[0]).toBe(1); // the first query only sees itself
    const rest = (Math.max(...(w[1] ?? [])) + Math.max(...(w[2] ?? []))) / 2;
    expect(meanPeak(w, s)).toBeCloseTo(rest, 12);
    expect(meanPeak([[1]], [[0]])).toBeNaN();
  });

  it("maps weights to an ink that keeps either text colour readable", () => {
    expect(inkFor(0)).toBe(0);
    expect(inkFor(0.5)).toBe(INK_LIGHT_MAX);
    expect(inkFor(0.5000001)).toBeGreaterThanOrEqual(INK_DARK_MIN);
    expect(inkFor(1)).toBe(100);
    expect(inkFor(2)).toBe(100);
    expect(inkFor(-1)).toBe(0);
  });
});
