import { screen } from "@testing-library/react";
import { renderAt, stubApi } from "@/test/render";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("NotesPage", () => {
  it("groups notes by module and links each to its lesson", async () => {
    stubApi({
      "GET /api/notes": {
        notes: [{ ref: "numerical-computing/stable-softmax", body: "Trừ **max**.", updated_at: "2026-12-20T10:00:00Z" }],
      },
    });
    renderAt("/notes");
    expect(await screen.findByRole("heading", { level: 2, name: "numerical-computing" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "stable-softmax" })).toHaveAttribute(
      "href",
      "/modules/numerical-computing/lessons/stable-softmax",
    );
    expect(screen.getByText("max").tagName).toBe("STRONG");
  });

  it("says so when there are none", async () => {
    stubApi({ "GET /api/notes": { notes: [] } });
    renderAt("/notes");
    expect(await screen.findByText(/Chưa có ghi chú nào/)).toBeInTheDocument();
  });
});
