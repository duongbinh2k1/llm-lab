import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { Button } from "./Button";
import { Checkbox } from "./Checkbox";
import { ChoiceGroup } from "./ChoiceGroup";
import { ReorderList } from "./ReorderList";
import { Select } from "./Select";
import { Tabs } from "./Tabs";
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

describe("Tabs", () => {
  function Harness() {
    const [value, setValue] = useState<"a" | "b" | "c">("a");
    return (
      <Tabs
        label="File"
        idBase="t"
        value={value}
        onChange={setValue}
        items={[
          { value: "a", label: "a.py" },
          { value: "b", label: "b.py" },
          { value: "c", label: "c.py" },
        ]}
      />
    );
  }

  it("moves selection and focus with arrows, wrapping around", async () => {
    render(<Harness />);
    await userEvent.click(screen.getByRole("tab", { name: "a.py" }));
    await userEvent.keyboard("{ArrowLeft}");
    expect(screen.getByRole("tab", { name: "c.py" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "c.py" })).toHaveFocus();
    await userEvent.keyboard("{Home}");
    expect(screen.getByRole("tab", { name: "a.py" })).toHaveFocus();
    expect(screen.getByRole("tab", { name: "b.py" })).toHaveAttribute("tabindex", "-1");
  });
});

describe("ChoiceGroup", () => {
  it("adds and removes values in multiple mode", async () => {
    const onChange = vi.fn();
    render(
      <ChoiceGroup
        multiple
        labelledBy="x"
        value={["a"]}
        onChange={onChange}
        options={[
          { value: "a", label: "A" },
          { value: "b", label: "B" },
        ]}
      />,
    );
    await userEvent.click(screen.getByRole("checkbox", { name: "B" }));
    expect(onChange).toHaveBeenLastCalledWith(["a", "b"]);
    await userEvent.click(screen.getByRole("checkbox", { name: "A" }));
    expect(onChange).toHaveBeenLastCalledWith([]);
  });
});

describe("ReorderList", () => {
  it("disables moves past the ends", () => {
    render(
      <ReorderList
        labelledBy="x"
        onChange={vi.fn()}
        items={[
          { id: "1", text: "một", label: "một" },
          { id: "2", text: "hai", label: "hai" },
        ]}
      />,
    );
    expect(screen.getByRole("button", { name: "Đưa lên: một" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Đưa xuống: hai" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Đưa xuống: một" })).toBeEnabled();
  });
  it("keeps focus on the moved item, switching direction at the edge", async () => {
    function Ordered() {
      const [ids, setIds] = useState(["1", "2", "3"]);
      const text: Record<string, string> = { "1": "một", "2": "hai", "3": "ba" };
      return (
        <ReorderList
          labelledBy="x"
          onChange={setIds}
          items={ids.map((id) => ({ id, text: text[id] ?? id, label: text[id] ?? id }))}
        />
      );
    }
    render(<Ordered />);
    await userEvent.click(screen.getByRole("button", { name: "Đưa xuống: một" }));
    expect(screen.getByRole("button", { name: "Đưa xuống: một" })).toHaveFocus();
    await userEvent.keyboard("{Enter}");
    // "một" is last now: its down button is disabled, so focus moves to its up button.
    expect(screen.getByRole("button", { name: "Đưa lên: một" })).toHaveFocus();
  });
});

describe("Button busy", () => {
  it("ignores clicks while busy but keeps focus", async () => {
    const onClick = vi.fn();
    const { rerender } = render(<Button onClick={onClick}>Kiểm tra</Button>);
    const button = screen.getByRole("button", { name: "Kiểm tra" });
    button.focus();
    rerender(
      <Button busy onClick={onClick}>
        Kiểm tra
      </Button>,
    );
    await userEvent.click(button);
    expect(onClick).not.toHaveBeenCalled();
    expect(button).toHaveAttribute("aria-disabled", "true");
    expect(button).toHaveFocus();
  });
});

describe("Select (placeholder and locked)", () => {
  it("shows the placeholder and does not open while locked", async () => {
    render(<Select label="Ghép" value={null} options={OPTIONS} onChange={vi.fn()} locked />);
    const box = screen.getByRole("combobox", { name: "Ghép" });
    expect(box).toHaveTextContent("Chọn…");
    await userEvent.click(box);
    expect(box).toHaveAttribute("aria-expanded", "false");
  });
});
