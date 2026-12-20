import { ApiError, apiGet, apiPath, apiSend } from "./client";

function respond(status: number, body?: unknown, contentType = "application/json") {
  vi.stubGlobal(
    "fetch",
    vi.fn(() =>
      Promise.resolve(
        new Response(body === undefined ? null : typeof body === "string" ? body : JSON.stringify(body), {
          status,
          headers: { "Content-Type": contentType },
        }),
      ),
    ),
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("api client", () => {
  it("returns parsed JSON under /api", async () => {
    respond(200, { ok: 1 });
    await expect(apiGet("/health")).resolves.toEqual({ ok: 1 });
    expect(vi.mocked(fetch).mock.calls[0]?.[0]).toBe("/api/health");
  });

  it("raises ApiError with the server's detail", async () => {
    respond(404, { detail: "lesson not found" });
    const error = await apiGet("/x").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 404, message: "lesson not found", isNotFound: true });
  });

  it("falls back to the status when the body is not JSON", async () => {
    respond(502, "<html>bad gateway</html>", "text/html");
    await expect(apiGet("/x")).rejects.toMatchObject({ status: 502 });
  });

  it("reports a network failure as status 0", async () => {
    vi.stubGlobal("fetch", vi.fn(() => Promise.reject(new TypeError("Failed to fetch"))));
    await expect(apiGet("/x")).rejects.toMatchObject({ status: 0 });
  });

  it("sends JSON and accepts 204", async () => {
    respond(204);
    await expect(apiSend("PUT", "/modules/m/milestones/0", { done: true })).resolves.toBeUndefined();
    const init = vi.mocked(fetch).mock.calls[0]?.[1];
    expect(init?.method).toBe("PUT");
    expect(init?.body).toBe('{"done":true}');
    expect(new Headers(init?.headers).get("Content-Type")).toBe("application/json");
  });

  it("encodes path segments so an id cannot change the route", () => {
    expect(apiPath("modules", "../system", "a b")).toBe("/modules/..%2Fsystem/a%20b");
  });
});
