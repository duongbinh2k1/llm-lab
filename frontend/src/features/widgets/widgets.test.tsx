import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { WIDGETS } from "./registry";
import { WidgetSlot } from "./WidgetSlot";

describe("widget registry", () => {
  it("registers exactly the widget folders, the names verify_content accepts", () => {
    // Every file one folder down, e.g. "./float-explorer/FloatExplorer.tsx" -> "float-explorer".
    const folders = new Set(Object.keys(import.meta.glob("./*/*")).map((path) => path.split("/")[1]));
    expect(Object.keys(WIDGETS).sort()).toEqual([...folders].sort());
  });

  it("shows a placeholder for an unknown widget instead of breaking the lesson", () => {
    render(<WidgetSlot name="nope" props={{}} />);
    expect(screen.getByText(/chưa có trong bản này/)).toBeInTheDocument();
  });
});

describe("float-explorer", () => {
  it("rounds 0.1 into FP16 and shows the exact stored value and its error", () => {
    render(<WidgetSlot name="float-explorer" props={{ format: "fp16", value: 0.1 }} />);
    expect(screen.getByText("0,0999755859375")).toBeInTheDocument();
    expect(screen.getByRole("group", { name: /16 bit của FP16/ })).toBeInTheDocument();
    expect(screen.getByText(/^-2,44141e-5/)).toBeInTheDocument();
  });

  it("keeps the typed number when the format changes", async () => {
    render(<WidgetSlot name="float-explorer" props={{ format: "fp16", value: 0.1 }} />);
    await userEvent.click(screen.getByRole("button", { name: "FP32" }));
    expect(screen.getByText("0,100000001490116119384765625")).toBeInTheDocument();
    expect(screen.getByRole("group", { name: /32 bit của FP32/ })).toBeInTheDocument();
  });

  it("turns a typed value too large for FP16 into infinity", async () => {
    render(<WidgetSlot name="float-explorer" props={{ format: "fp16" }} />);
    const input = screen.getByRole("textbox", { name: "Số thập phân" });
    await userEvent.clear(input);
    await userEvent.type(input, "70000{Enter}");
    expect(screen.getByText("vô cực")).toBeInTheDocument();
    await userEvent.clear(input);
    await userEvent.type(input, "abc{Enter}");
    expect(screen.getByRole("alert")).toHaveTextContent(/Nhập một số/);
  });

  it("flips a single bit: the sign bit negates the value", async () => {
    render(<WidgetSlot name="float-explorer" props={{ format: "fp16", value: 1 }} />);
    expect(screen.getByText("1", { selector: "dd" })).toBeInTheDocument();
    const sign = screen.getByRole("button", { name: "bit 15 (dấu)" });
    expect(sign).toHaveAttribute("aria-pressed", "false");
    await userEvent.click(sign);
    expect(sign).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("-1", { selector: "dd" })).toBeInTheDocument();
    expect(screen.queryByText("Sai số làm tròn")).not.toBeInTheDocument(); // no typed value to compare with
  });

  it("falls back to defaults on unusable props", () => {
    render(<WidgetSlot name="float-explorer" props={{ format: "fp8", value: "x" }} />);
    expect(screen.getByRole("button", { name: "FP16" })).toHaveAttribute("aria-pressed", "true");
  });
});

describe("softmax-playground", () => {
  const rows = () => within(screen.getByRole("table")).getAllByRole("row");

  it("agrees with the stable version while the logits are small", () => {
    render(<WidgetSlot name="softmax-playground" props={{ logits: [1, 2, 3] }} />);
    expect(screen.getByText(/Bản ngây thơ vẫn đúng/)).toBeInTheDocument();
    expect(rows()[3]).toHaveTextContent("0,665241");
  });

  it("breaks the naive version once the shift pushes exp past the format's range", () => {
    render(<WidgetSlot name="softmax-playground" props={{ logits: [1, 2, 3], shift: 100 }} />);
    expect(screen.getByText(/Bản ngây thơ hỏng: exp tràn thành inf/)).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Bảng so sánh softmax" })).toHaveAttribute("tabindex", "0");
    expect(rows()[3]).toHaveTextContent("NaN");
    expect(rows()[3]).toHaveTextContent("0,665241");
    const shift = screen.getByRole("slider", { name: "Cộng c vào mọi logit" });
    expect(shift).toHaveAttribute("aria-valuetext", "c = 100");
  });

  it("overflows far sooner in FP16", async () => {
    render(<WidgetSlot name="softmax-playground" props={{ logits: [1, 2, 3], shift: 10 }} />);
    expect(screen.getByText(/Bản ngây thơ vẫn đúng/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "FP16" }));
    expect(screen.getByText(/Bản ngây thơ hỏng:/)).toBeInTheDocument();
  });

  it("flags a summed overflow, and explains a stable column moved by rounding the logits", async () => {
    render(<WidgetSlot name="softmax-playground" props={{ logits: [10, 10, 10], format: "fp16" }} />); // 3 × 22026 > 65504
    expect(screen.getByText(/tổng của chúng tràn thành inf/)).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Bản ngây thơ hỏng.");
    await userEvent.click(screen.getByRole("button", { name: "BF16" }));
    expect(screen.getByText(/Bản trừ max không đổi/)).toBeInTheDocument();
  });

  it("says when the shifted logits themselves were rounded", () => {
    render(<WidgetSlot name="softmax-playground" props={{ logits: [1, 2, 3], shift: 1000, format: "bf16" }} />);
    expect(screen.getByText(/chỉ vì chính các logit x \+ c đã bị làm tròn khi lưu bằng BF16/)).toBeInTheDocument();
  });

  it("reports 0 / 0 when every logit is very negative", () => {
    render(<WidgetSlot name="softmax-playground" props={{ logits: [1, 2], shift: -1000 }} />);
    expect(screen.getByText(/mọi exp làm tròn về 0/)).toBeInTheDocument();
  });

  it("moves one logit with its slider", () => {
    render(<WidgetSlot name="softmax-playground" props={{ logits: [0, 0] }} />);
    expect(rows()[1]).toHaveTextContent("0,5");
    const first = screen.getByRole("slider", { name: "x1" });
    // jsdom has no native range behaviour for arrow keys; the browser does (checked by hand).
    fireEvent.change(first, { target: { value: "1" } });
    expect(first).toHaveAttribute("aria-valuetext", "1");
    expect(rows()[1]).toHaveTextContent("0,731059");
  });
});

describe("attention-matrix", () => {
  it("shows softmax weights, masks the future and reacts to the scale", async () => {
    render(<WidgetSlot name="attention-matrix" props={{ tokens: ["a", "b", "c"], dk: 256, causal: true }} />);
    const grid = screen.getByRole("table");
    expect(within(grid).getAllByText("bị mask")).toHaveLength(3); // the strict upper triangle of 3 × 3
    const firstRow = within(grid).getAllByRole("row")[1];
    if (!firstRow) throw new Error("row");
    expect(within(firstRow).getByText("1")).toBeInTheDocument(); // the first query only sees itself

    const spread = () => screen.getByText("Độ lệch chuẩn của điểm").nextElementSibling?.textContent ?? "";
    const scaled = Number(spread().replace(",", "."));
    await userEvent.click(screen.getByRole("checkbox", { name: "Chia cho √d_k" }));
    // sqrt(256) = 16; both readouts are rounded to 2 decimals, so the ratio is only close.
    expect(Number(spread().replace(",", ".")) / scaled).toBeCloseTo(16, 0);
  });

  it("falls back to defaults on unusable props", () => {
    render(<WidgetSlot name="attention-matrix" props={{ tokens: "x", dk: 3 }} />);
    expect(screen.getByRole("button", { name: "64" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("columnheader", { name: "mèo" })).toBeInTheDocument();
  });
});

describe("kv-cache-calculator", () => {
  it("sizes Llama 3 8B and compares it with MHA and MQA", () => {
    render(<WidgetSlot name="kv-cache-calculator" props={{ preset: "llama-3-8b", context: 8192 }} />);
    expect(screen.getByText("128 KiB", { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText(/= 2 × 32 layer × 8 KV head × 128 × 2 byte = 131\.072 byte/)).toBeInTheDocument();
    expect(screen.getAllByText("1 GiB")).toHaveLength(2); // one sequence, and the batch of one
    expect(screen.getByText("60 sequence")).toBeInTheDocument(); // 60 GiB / 1 GiB
    expect(screen.getByText("512 KiB · ×4")).toBeInTheDocument();
  });

  it("switches to custom when a model field is edited, and reports invalid input per field", async () => {
    render(<WidgetSlot name="kv-cache-calculator" props={{}} />);
    const kv = screen.getByRole("textbox", { name: "KV head" });
    await userEvent.clear(kv);
    await userEvent.type(kv, "32");
    expect(screen.getByRole("combobox", { name: "Model" })).toHaveTextContent("Tự nhập");
    expect(screen.getAllByText("512 KiB").length).toBeGreaterThan(0);
    await userEvent.clear(kv);
    await userEvent.type(kv, "5");
    expect(screen.getByText("Số query head phải chia hết cho số KV head.")).toBeInTheDocument();
    expect(screen.getByText(/Sửa các ô đang báo lỗi/)).toBeInTheDocument();
  });

  it("shows the MLA fields and its saving for DeepSeek-V3", async () => {
    render(<WidgetSlot name="kv-cache-calculator" props={{ preset: "deepseek-v3", dtype: "bf16" }} />);
    expect(screen.getByRole("textbox", { name: "Latent d_c" })).toHaveValue("512");
    expect(screen.queryByRole("textbox", { name: "KV head" })).not.toBeInTheDocument();
    expect(screen.getByText("68,63 KiB", { selector: "strong" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "FP8" }));
    expect(screen.getByText("34,31 KiB", { selector: "strong" })).toBeInTheDocument();
  });
});

describe("cache-growth", () => {
  it("fills one cache slot per decode step and counts the work saved", () => {
    render(<WidgetSlot name="cache-growth" props={{ prompt: 4, generate: 6, layers: 2 }} />);
    expect(screen.getByText(/Prefill: cả 4 token prompt/)).toBeInTheDocument();
    fireEvent.change(screen.getByRole("slider", { name: "Bước" }), { target: { value: "3" } });
    expect(screen.getByText(/Decode 3: chỉ đưa g3 vào model, sinh ra g4/)).toBeInTheDocument();
    expect(screen.getAllByText(/7 trên 9 vị trí K và V đã có; bước này ghi vị trí 7/)).toHaveLength(2);
    const row = screen.getByRole("rowheader", { name: "Vector K, V tính mới, không cache" }).closest("tr");
    if (!row) throw new Error("row");
    // Steps 0..3 without a cache re-project 4 + 5 + 6 + 7 tokens, on each of the 2 layers.
    expect(within(row).getAllByRole("cell").map((c) => c.textContent)).toEqual(["14", "44"]);
  });

  it("plays to the last step and stops", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      render(<WidgetSlot name="cache-growth" props={{ prompt: 2, generate: 3 }} />);
      await userEvent.click(screen.getByRole("button", { name: "Chạy" }));
      await vi.advanceTimersByTimeAsync(5000);
      expect(screen.getByText(/Decode 2/)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Chạy lại" })).toHaveAttribute("aria-pressed", "false");
      // The last generated token is never fed back, so the cache ends one short of every token.
      expect(screen.getAllByText(/4 trên 4 vị trí K và V đã có/)).toHaveLength(2); // one summary per layer
      await userEvent.click(screen.getByRole("button", { name: "Chạy lại" }));
      expect(screen.getByText(/Prefill: cả 2 token prompt/)).toBeInTheDocument();
      await vi.advanceTimersByTimeAsync(1000);
      expect(await screen.findByText(/Decode 1/)).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("stops playing when the learner moves the slider", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      render(<WidgetSlot name="cache-growth" props={{ prompt: 2, generate: 6 }} />);
      await userEvent.click(screen.getByRole("button", { name: "Chạy" }));
      expect(screen.getByRole("button", { name: "Dừng" })).toHaveAttribute("aria-pressed", "true");
      await vi.advanceTimersByTimeAsync(1000);
      expect(await screen.findByText(/Decode 1/)).toBeInTheDocument();
      fireEvent.change(screen.getByRole("slider", { name: "Bước" }), { target: { value: "0" } });
      await vi.advanceTimersByTimeAsync(5000);
      expect(screen.getByText(/Prefill/)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Chạy" })).toHaveAttribute("aria-pressed", "false");
    } finally {
      vi.useRealTimers();
    }
  });
});
