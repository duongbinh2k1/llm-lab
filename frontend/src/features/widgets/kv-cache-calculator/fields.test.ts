import { requirePreset } from "../kvcache";
import { fieldsFrom, parseFields } from "./fields";

const llama = requirePreset("llama-3-8b");
const deepseek = requirePreset("deepseek-v3");

describe("calculator fields", () => {
  it("parses a preset back into the same configuration", () => {
    expect(parseFields("standard", fieldsFrom(llama, 8192, 4, 60))).toEqual({
      ok: true,
      value: { config: llama.config, window: null, seqLen: 8192, batch: 4, budgetGiB: 60 },
    });
    const mla = parseFields("mla", fieldsFrom(deepseek, 1024, 1, 60));
    expect(mla.ok && mla.value.config).toEqual(deepseek.config);
  });

  it("accepts digit grouping and a decimal comma", () => {
    const ok = parseFields("standard", { ...fieldsFrom(llama, 1, 1, 1), seqLen: "131.072", batch: "1 000", budget: "12,5" });
    expect(ok.ok && [ok.value.seqLen, ok.value.batch, ok.value.budgetGiB]).toEqual([131072, 1000, 12.5]);
  });

  it.each(["1.5", "8.19", "0.5", "1.0000", ".5", "12,"])("rejects %s as an integer instead of reading a different number", (text) => {
    const r = parseFields("standard", { ...fieldsFrom(llama, 1, 1, 1), layers: text });
    expect(r.ok ? null : r.errors.layers).toBe("Nhập một số nguyên.");
  });

  it("reports every bad field at once", () => {
    const bad = parseFields("standard", { ...fieldsFrom(llama, 1, 1, 1), kvHeads: "5", layers: "x", budget: "0" });
    expect(bad).toEqual({
      ok: false,
      errors: { layers: "Nhập một số nguyên.", kvHeads: "Số query head phải chia hết cho số KV head.", budget: "Lớn hơn 0 và không quá 100000." },
    });
  });

  it("enforces the bounds of each field", () => {
    const r = parseFields("standard", { ...fieldsFrom(llama, 1, 1, 1), layers: "0", headDim: "5000", batch: "2000000" });
    expect(r.ok ? null : Object.keys(r.errors).sort()).toEqual(["batch", "headDim", "layers"]);
  });

  it("reads a window of 0 as no window, and keeps a window longer than the context", () => {
    const none = parseFields("standard", { ...fieldsFrom(llama, 8192, 1, 1), window: "0" });
    expect(none.ok && none.value.window).toBeNull();
    const wide = parseFields("standard", { ...fieldsFrom(llama, 8192, 1, 1), window: "32768" });
    expect(wide.ok && wide.value.window).toBe(32768);
  });

  it("checks the MLA fields, allowing no RoPE key at all", () => {
    const fields = fieldsFrom(deepseek, 1024, 1, 60);
    const noRope = parseFields("mla", { ...fields, ropeDim: "0" });
    expect(noRope.ok && noRope.value.config).toMatchObject({ kind: "mla", ropeDim: 0 });
    const bad = parseFields("mla", { ...fields, latentDim: "0", ropeDim: "-1" });
    expect(bad.ok ? null : Object.keys(bad.errors).sort()).toEqual(["latentDim", "ropeDim"]);
  });
});
