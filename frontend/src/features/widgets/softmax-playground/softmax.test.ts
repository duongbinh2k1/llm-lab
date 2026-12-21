import { FORMATS } from "../float";
import { failure, naiveSoftmax, shiftIsExact, stableSoftmax } from "./softmax";

const { fp32, fp16, bf16 } = FORMATS;

describe("softmax in a narrow format", () => {
  it("agrees with the exact softmax on small logits", () => {
    const { probabilities } = stableSoftmax(fp32, [1, 2, 3]);
    [0.09003057, 0.24472847, 0.66524096].forEach((p, i) => {
      expect(probabilities[i]).toBeCloseTo(p, 6);
    });
    expect(naiveSoftmax(fp32, [1, 2, 3]).probabilities).toEqual(probabilities);
  });

  it("overflows naively right past ln(max) and stays finite when stable", () => {
    expect(failure(naiveSoftmax(fp32, [88, 87]))).toBeNull();
    expect(failure(naiveSoftmax(fp32, [88, 88.5]))).toBe("sum-overflow"); // each exp fits, their sum does not
    const broken = naiveSoftmax(fp32, [88, 89]);
    expect(failure(broken)).toBe("overflow");
    expect(broken.probabilities.every(Number.isNaN)).toBe(false); // the finite one becomes 0, the inf one NaN
    expect(broken.probabilities.some(Number.isNaN)).toBe(true);
    expect(failure(naiveSoftmax(fp16, [11, 11.5]))).toBe("overflow");
    expect(failure(naiveSoftmax(bf16, [88, 89]))).toBe("overflow");
    const stable = stableSoftmax(fp16, [1000, 1001]);
    expect(failure(stable)).toBeNull();
    expect(stable.probabilities[1]).toBeCloseTo(0.7311, 3);
  });

  it("divides 0 by 0 when every logit is very negative, unless stable", () => {
    const naive = naiveSoftmax(fp32, [-1000, -1001]);
    expect(failure(naive)).toBe("underflow");
    expect(naive.probabilities.every(Number.isNaN)).toBe(true);
    expect(failure(stableSoftmax(fp32, [-1000, -1001]))).toBeNull();
  });

  it("rounds the logits themselves: fp16 cannot tell 1000 from 1000.25", () => {
    expect(stableSoftmax(fp16, [1000, 1000.25]).probabilities).toEqual([0.5, 0.5]);
  });
});

describe("failure and shift diagnostics", () => {
  it("catches a sum that overflows while every exp is finite", () => {
    const run = naiveSoftmax(FORMATS.fp16, [10.5, 10.5]);
    expect(run.exps.every(Number.isFinite)).toBe(true);
    expect(failure(run)).toBe("sum-overflow");
    expect(run.probabilities).toEqual([0, 0]);
  });

  it("knows when shifting the logits loses information in the format", () => {
    expect(shiftIsExact(FORMATS.fp32, [1, 2, 3], 1000)).toBe(true);
    expect(shiftIsExact(FORMATS.bf16, [1, 2, 3], 1000)).toBe(false);
    expect(shiftIsExact(FORMATS.fp16, [1.5, 2], 5)).toBe(true);
  });
});
