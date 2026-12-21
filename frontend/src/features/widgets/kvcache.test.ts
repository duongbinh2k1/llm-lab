import { alternatives, bytesPerToken, cacheBytes, cachedTokens, findPreset, formatBytes, requirePreset, type AttentionConfig } from "./kvcache";

function preset(id: string): AttentionConfig {
  const p = findPreset(id);
  if (!p) throw new Error(id);
  return p.config;
}

describe("kv cache sizes", () => {
  it("matches the worked examples of the lesson", () => {
    expect(bytesPerToken(preset("llama-3-8b"), "bf16")).toBe(131072); // 2 × 32 × 8 × 128 × 2
    expect(formatBytes(cacheBytes(preset("llama-3-8b"), "bf16", 8192, 1))).toBe("1 GiB");
    expect(formatBytes(cacheBytes(preset("llama-3-8b"), "bf16", 32768, 1))).toBe("4 GiB");
    expect(bytesPerToken(preset("llama-2-7b"), "bf16")).toBe(524288);
    expect(bytesPerToken(preset("llama-3-70b"), "bf16")).toBe(327680);
    expect(bytesPerToken(preset("deepseek-v3"), "bf16")).toBe(70272); // 61 × (512 + 64) × 2
    expect(bytesPerToken(preset("llama-3-8b"), "int4")).toBe(32768);
  });

  it("caps the cache at the sliding window", () => {
    const mistral = preset("mistral-7b");
    expect(cacheBytes(mistral, "bf16", 32768, 2, 4096)).toBe(cacheBytes(mistral, "bf16", 4096, 2));
    expect(cacheBytes(mistral, "bf16", 1000, 1, 4096)).toBe(1000 * 131072);
  });

  it("compares the same model under MHA, GQA and MQA, or MHA and MLA", () => {
    expect(alternatives(preset("llama-3-8b")).map((r) => [r.label, r.elements, r.current])).toEqual([
      ["MHA, 32 KV head", 8192, false],
      ["GQA, 8 KV head", 2048, true],
      ["MQA, 1 KV head", 256, false],
    ]);
    expect(alternatives(preset("llama-2-7b")).map((r) => r.label)).toEqual(["MHA, 32 KV head", "MQA, 1 KV head"]);
    expect(alternatives(preset("deepseek-v3")).map((r) => r.elements)).toEqual([40960, 576]);
  });

  it("formats bytes in binary units with a decimal comma", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(1.5 * 2 ** 30)).toBe("1,5 GiB");
    expect(formatBytes(70272)).toBe("68,63 KiB");
    expect(formatBytes(2 ** 20 - 1)).toBe("1 MiB"); // 1023,999 KiB rounds up to the next unit
    expect(formatBytes(3 * 2 ** 50)).toBe("3.072 TiB");
  });

  it("caches every token without a window, at most the window with one", () => {
    expect(cachedTokens(5000, null)).toBe(5000);
    expect(cachedTokens(5000, 4096)).toBe(4096);
    expect(cachedTokens(100, 4096)).toBe(100);
  });

  it("names presets the code relies on, and fails loudly on a typo", () => {
    expect(requirePreset("llama-3-8b").config).toEqual(preset("llama-3-8b"));
    expect(() => requirePreset("llama-3-8")).toThrow();
  });
});
