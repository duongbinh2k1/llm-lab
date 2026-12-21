import { FORMATS, bitAt, classify, decode, encode, exactDecimal, limits, parseNumber, round, toggleBit, ulp } from "./float";

const { fp32, fp16, bf16 } = FORMATS;

describe("float formats", () => {
  it("matches the hardware float32 on many doubles, ties and edge cases included", () => {
    const view = new DataView(new ArrayBuffer(4));
    const samples = [0.1, 1 / 3, 3.4028235e38, 3.4028236e38, 1e39, 1.17549435e-38, 1e-45, 7e-46, 1 + 2 ** -24, 1 + 3 * 2 ** -24, -2.5, 65504];
    let seed = 7;
    for (let i = 0; i < 5000; i++) {
      seed = (seed * 1103515245 + 12345) % 2 ** 31;
      samples.push((seed / 2 ** 31 - 0.5) * 10 ** ((seed % 90) - 45));
    }
    for (const x of samples) {
      view.setFloat32(0, x);
      expect({ x, bits: encode(fp32, x) }).toEqual({ x, bits: view.getUint32(0) });
      expect(Object.is(round(fp32, x), Math.fround(x))).toBe(true);
    }
  });

  it("knows the documented limits of each format", () => {
    expect(limits(fp16)).toEqual({ max: 65504, minNormal: 2 ** -14, minSubnormal: 2 ** -24, epsilon: 2 ** -10 });
    expect(limits(bf16).max).toBeCloseTo(3.3895e38, -34);
    expect(limits(fp32).max).toBe(Math.fround(3.4028234663852886e38));
  });

  it("rounds to nearest with ties to even, and overflows to infinity past the largest value", () => {
    expect(round(fp16, 0.1)).toBe(0.0999755859375);
    expect(round(fp16, 2049)).toBe(2048); // tie between 2048 and 2050: the even fraction wins
    expect(round(fp16, 2051)).toBe(2052);
    expect(round(fp16, 65519)).toBe(65504); // below the midpoint to the next power: still finite
    expect(round(fp16, 65520)).toBe(Infinity);
    expect(round(bf16, 1 + 2 ** -8)).toBe(1); // tie: stays even
    expect(round(fp16, 2 ** -25)).toBe(0); // half the smallest subnormal ties to zero
    expect(round(fp16, 2 ** -14 - 2 ** -26)).toBe(2 ** -14); // a subnormal rounding up into the normals
    expect(Object.is(round(fp16, -0), -0)).toBe(true);
    expect(round(fp16, Number.NaN)).toBeNaN();
  });

  it("decodes and classifies the special patterns", () => {
    expect(classify(fp16, 0x7c00)).toBe("infinity");
    expect(classify(fp16, 0x7e00)).toBe("nan");
    expect(classify(fp16, 0x0001)).toBe("subnormal");
    expect(decode(fp16, 0x0001)).toBe(2 ** -24);
    expect(decode(fp16, 0xfc00)).toBe(-Infinity);
    expect(decode(bf16, 0x3f80)).toBe(1);
    expect(decode(fp16, 0x3c00)).toBe(1);
  });

  it("measures the gap to the next value", () => {
    expect(ulp(fp16, encode(fp16, 1))).toBe(2 ** -10);
    expect(ulp(fp16, encode(fp16, 2048))).toBe(2);
    expect(ulp(fp16, 0x0001)).toBe(2 ** -24);
    expect(ulp(fp16, 0x7c00)).toBeNull();
  });

  it("reads and flips single bits", () => {
    expect(toggleBit(0x3c00, 15)).toBe(0xbc00);
    expect(toggleBit(0xbc00, 15)).toBe(0x3c00);
    expect(bitAt(0x80000000, 31)).toBe(1);
    expect(toggleBit(0x80000000, 31)).toBe(0);
  });

  it("prints the exact decimal value of a binary fraction", () => {
    expect(exactDecimal(0.0999755859375)).toBe("0.0999755859375");
    expect(exactDecimal(Math.fround(0.1))).toBe("0.100000001490116119384765625");
    expect(exactDecimal(65504)).toBe("65504");
    expect(exactDecimal(-0)).toBe("-0");
    expect(exactDecimal(2 ** -24)).toBe("0.000000059604644775390625");
  });

  it("parses what a learner types", () => {
    expect(parseNumber("0,1")).toBe(0.1);
    expect(parseNumber(" -1.5e3 ")).toBe(-1500);
    expect(parseNumber("-inf")).toBe(-Infinity);
    expect(parseNumber("NaN")).toBeNaN();
    expect(parseNumber("1,2,3")).toBeNull();
    expect(parseNumber("")).toBeNull();
  });
});
