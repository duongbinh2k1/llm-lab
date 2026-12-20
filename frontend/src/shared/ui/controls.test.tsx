import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { Checkbox } from "./Checkbox";
import { Select } from "./Select";
import { TextInput } from "./TextInput";

const OPTIONS = [
  { value: "all", label: "Mọi trạng thái" },
  { value: "in_progress", label: "Đang học" },
  { value: "done", label: "Xong" },
] as const;
type Value = (typeof OPTIONS)[number]["value"];

function Harness({ onChange }: { onChange: (v: Value) => void }) {
  const [value, setValue] = useState<Value>("all");
  return (
    <>
      <Select
        label="Trạng thái"
        value={value}
        options={OPTIONS}
        onChange={(v) => {
          setValue(v);
          onChange(v);
        }}
      />
      <p>outside</p>
    </>
  );
}

describe("Select", () => {
  it("is a labelled combobox showing the current choice, closed at first", () => {
    render(<Harness onChange={vi.fn()} />);
    const box = screen.getByRole("combobox", { name: "Trạng thái" });
    expect(box).toHaveTextContent("Mọi trạng thái");
    expect(box).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
  });

  it("opens on click and picks an option", async () => {
    const onChange = vi.fn();
    render(<Harness onChange={onChange} />);
    await userEvent.click(screen.getByRole("combobox"));
    expect(screen.getByRole("listbox")).toBeVisible();
    await userEvent.click(screen.getByRole("option", { name: "Xong" }));
    expect(onChange).toHaveBeenCalledWith("done");
    expect(screen.getByRole("combobox")).toHaveTextContent("Xong");
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
  });

  it("works from the keyboard: arrows move, Enter picks, Escape cancels", async () => {
    const onChange = vi.fn();
    render(<Harness onChange={onChange} />);
    const box = screen.getByRole("combobox");
    box.focus();

    await userEvent.keyboard("{ArrowDown}");
    expect(box).toHaveAttribute("aria-expanded", "true");
    expect(box.getAttribute("aria-activedescendant")).toBe(screen.getByRole("option", { name: "Mọi trạng thái" }).id);
    await userEvent.keyboard("{ArrowDown}{ArrowDown}{ArrowDown}");
    expect(box.getAttribute("aria-activedescendant")).toBe(screen.getByRole("option", { name: "Xong" }).id);
    await userEvent.keyboard("{Escape}");
    expect(onChange).not.toHaveBeenCalled();

    await userEvent.keyboard("{End}{Home}{ArrowDown}{Enter}");
    expect(onChange).toHaveBeenCalledWith("in_progress");
    expect(box).toHaveFocus();
  });

  it("jumps to an option by its first letter", async () => {
    const onChange = vi.fn();
    render(<Harness onChange={onChange} />);
    screen.getByRole("combobox").focus();
    await userEvent.keyboard("x{Enter}");
    expect(onChange).toHaveBeenCalledWith("done");
  });

  it("closes when clicking elsewhere", async () => {
    render(<Harness onChange={vi.fn()} />);
    await userEvent.click(screen.getByRole("combobox"));
    await userEvent.click(screen.getByText("outside"));
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
  });
});

describe("Checkbox", () => {
  it("toggles through its label and ignores changes while busy, keeping focus", async () => {
    const onChange = vi.fn();
    const { rerender } = render(
      <Checkbox checked={false} onChange={onChange}>
        Cột mốc
      </Checkbox>,
    );
    await userEvent.click(screen.getByText("Cột mốc"));
    expect(onChange).toHaveBeenCalledWith(true);

    rerender(
      <Checkbox checked={false} onChange={onChange} busy>
        Cột mốc
      </Checkbox>,
    );
    const box = screen.getByRole("checkbox", { name: "Cột mốc" });
    box.focus();
    await userEvent.keyboard(" ");
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(box).toHaveFocus();
    expect(box).not.toBeDisabled();
  });
});

describe("TextInput", () => {
  it("links its label, hint and error", () => {
    render(<TextInput label="Đáp án" hint="Dùng dấu phẩy cho phần thập phân" error="Chưa đúng" />);
    const input = screen.getByRole("textbox", { name: "Đáp án" });
    expect(input).toHaveAccessibleDescription("Dùng dấu phẩy cho phần thập phân Chưa đúng");
    expect(input).toHaveAttribute("aria-invalid", "true");
  });
});
