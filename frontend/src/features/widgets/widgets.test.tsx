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
