import {
  FORMATS,
  FORMAT_IDS,
  bitAt,
  classify,
  decode,
  encode,
  exactDecimal,
  limits,
  parseNumber,
  round,
  toggleBit,
  ulp,
} from "./float";

const { fp32, fp16, bf16 } = FORMATS;

/** A small seeded PRNG, so the random cases are the same on every run. */
function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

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

  it("lists every format once and keeps the IEEE limits", () => {
    expect([...FORMAT_IDS].sort()).toEqual(Object.keys(FORMATS).sort());
    expect(limits(fp16).max).toBe(65504);
    expect(limits(bf16).max).toBe(3.3895313892515355e38);
    expect(limits(fp32).max).toBe(3.4028234663852886e38);
    expect(ulp(fp16, 0x7bff)).toBeNull(); // 65504: the next pattern is infinity
  });

  describe("FP8", () => {
    const e4m3 = FORMATS.e4m3;
    const e5m2 = FORMATS.e5m2;

    it("has the OCP limits: E4M3 trades infinity for range, E5M2 is IEEE-like", () => {
      expect(limits(e4m3)).toEqual({ max: 448, minNormal: 2 ** -6, minSubnormal: 2 ** -9, epsilon: 0.125 });
      expect(limits(e5m2)).toEqual({ max: 57344, minNormal: 2 ** -14, minSubnormal: 2 ** -16, epsilon: 0.25 });
      expect(decode(e4m3, 0x7e)).toBe(448);
      expect(classify(e4m3, 0x78)).toBe("normal"); // all-ones exponent is an ordinary number in E4M3: 256
      expect(decode(e4m3, 0x78)).toBe(256);
      expect(classify(e4m3, 0x7f)).toBe("nan");
      expect(classify(e4m3, 0xff)).toBe("nan");
      expect(classify(e5m2, 0x7c)).toBe("infinity");
      expect(classify(e5m2, 0x7d)).toBe("nan");
    });

    it("round-trips every non-NaN pattern and orders them by value", () => {
      for (const f of [e4m3, e5m2]) {
        const finite: number[] = [];
        for (let b = 0; b < 256; b++) {
          if (classify(f, b) === "nan") continue;
          expect(encode(f, decode(f, b))).toBe(b);
          if (b < 128 && classify(f, b) !== "infinity") finite.push(decode(f, b));
        }
        expect(finite).toEqual([...finite].sort((x, y) => x - y)); // positive patterns ascend with their value
        expect(new Set(finite).size).toBe(finite.length);
      }
    });

    it("rounds to the nearest representable value, ties to the even pattern", () => {
      const values = Array.from({ length: 127 }, (_, b) => decode(e4m3, b)); // 0 .. 448, no NaN
      const rng = mulberry32(7);
      for (let i = 0; i < 2000; i++) {
        const x = rng() * 460;
        const nearest = values.reduce((best, v, b) => {
          const d = Math.abs(v - x);
          const bd = Math.abs((values[best] ?? 0) - x);
          return d < bd || (d === bd && b % 2 === 0) ? b : best;
        }, 0);
        expect(encode(e4m3, x)).toBe(nearest);
      }
    });

    it("rounds every midpoint to the even pattern, and anything off the midpoint to the nearer value", () => {
      for (const f of [e4m3, e5m2]) {
        const last = f === e4m3 ? 0x7e : 0x7b;
        for (let b = 0; b < last; b++) {
          const lo = decode(f, b);
          const hi = decode(f, b + 1);
          const mid = (lo + hi) / 2; // exact in a double
          const nudge = (hi - lo) / 1024;
          expect(encode(f, mid)).toBe(b % 2 === 0 ? b : b + 1);
          expect(encode(f, mid - nudge)).toBe(b);
          expect(encode(f, mid + nudge)).toBe(b + 1);
          expect(encode(f, -(mid + nudge))).toBe(0x80 + b + 1);
        }
      }
    });

    it("handles signs, zero, NaN payloads and the gap to the next value", () => {
      expect(encode(e4m3, -448)).toBe(0xfe);
      expect(encode(e4m3, -500)).toBe(0xff);
      expect(encode(e4m3, -0)).toBe(0x80);
      expect(Object.is(decode(e4m3, 0x80), -0)).toBe(true);
      expect(encode(e4m3, Number.NaN)).toBe(0x7f);
      expect(encode(e5m2, Number.NaN)).toBe(0x7e);
      for (const b of [0x7d, 0x7e, 0x7f, 0xfd, 0xff]) expect(Number.isNaN(decode(e5m2, b))).toBe(true);
      expect(Number.isNaN(decode(e4m3, 0xff))).toBe(true);
      expect(ulp(e4m3, 0x01)).toBe(2 ** -9);
      expect(ulp(e4m3, 0x08)).toBe(2 ** -9);
      expect(ulp(e4m3, 0x7d)).toBe(32);
      expect(ulp(e4m3, 0x7e)).toBeNull(); // 448: the next pattern is NaN
      expect(ulp(e4m3, 0xfe)).toBeNull();
      expect(ulp(e4m3, 0x7f)).toBeNull();
      expect(ulp(e5m2, 0x7b)).toBeNull(); // 57344: the next pattern is infinity
    });

    it("overflows to NaN in E4M3 and to infinity in E5M2, after rounding", () => {
      expect(classify(e4m3, encode(e4m3, 464.0001))).toBe("nan");
      expect(classify(e5m2, encode(e5m2, 61439.999))).toBe("normal");
      expect(classify(e5m2, encode(e5m2, 61440.0001))).toBe("infinity");
      expect(encode(e4m3, 460)).toBe(0x7e); // rounds down to 448
      expect(encode(e4m3, 464)).toBe(0x7e); // halfway to the missing 480: ties to the even pattern, 448
      expect(classify(e4m3, encode(e4m3, 470))).toBe("nan");
      expect(classify(e4m3, encode(e4m3, -Infinity))).toBe("nan");
      expect(encode(e4m3, -Infinity)).toBe(0xff);
      expect(encode(e5m2, 60000)).toBe(0x7b); // 57344
      expect(encode(e5m2, 61440)).toBe(0x7c); // halfway between 57344 and 65536: ties to even, i.e. infinity
      expect(round(e4m3, 0.1)).toBe(0.1015625);
    });
  });
});
