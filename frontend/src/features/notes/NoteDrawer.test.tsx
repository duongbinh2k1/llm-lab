import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { Button } from "@/shared/ui";
import { renderWithClient, stubApi } from "@/test/render";
import { NoteDrawer } from "./NoteDrawer";

const NOTE = "/api/notes/numerical-computing/stable-softmax";

/** The drawer beside an unrelated control whose clicks re-render the parent, as the lesson page does. */
function Harness() {
  const [open, setOpen] = useState(true);
  const [count, setCount] = useState(0);
  return (
    <>
      <Button
        onClick={() => {
          setCount((c) => c + 1);
        }}
      >
        Bấm {count}
      </Button>
      <NoteDrawer
        module="numerical-computing"
        lesson="stable-softmax"
        title="Softmax"
        open={open}
        onClose={() => {
          setOpen(false);
        }}
      />
    </>
  );
}

describe("NoteDrawer", () => {
  it("takes focus when it opens, and never again when the page re-renders", async () => {
    stubApi({ [`GET ${NOTE}`]: { body: "" } });
    renderWithClient(<Harness />);
    const area = await screen.findByRole("textbox", { name: "Nội dung ghi chú" });
    expect(area).toHaveFocus();

    await userEvent.click(screen.getByRole("button", { name: "Bấm 0" }));
    expect(screen.getByRole("button", { name: "Bấm 1" })).toHaveFocus();
  });

  it("keeps text whose save failed and saves it when the drawer closes", async () => {
    let fail = true;
    const calls = stubApi({
      [`GET ${NOTE}`]: { body: "" },
      [`PUT ${NOTE}`]: () => (fail ? { status: 500, body: { detail: "disk full" } } : { status: 204 }),
    });
    renderWithClient(<Harness />);
    await userEvent.type(await screen.findByRole("textbox", { name: "Nội dung ghi chú" }), "nhớ keepdims");
    expect(await screen.findByText(/Lưu thất bại/, {}, { timeout: 3000 })).toBeInTheDocument();

    fail = false;
    await userEvent.keyboard("{Escape}");
    await waitFor(() => {
      expect(calls.filter((c) => c.key === `PUT ${NOTE}`).at(-1)?.body).toEqual({ body: "nhớ keepdims" });
    });
    expect(calls.filter((c) => c.key === `PUT ${NOTE}`)).toHaveLength(2);
  });
});
