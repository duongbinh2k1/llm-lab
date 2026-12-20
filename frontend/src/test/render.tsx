import { QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactNode } from "react";
import { createMemoryRouter, MemoryRouter, RouterProvider } from "react-router";
import { vi } from "vitest";
import { makeQueryClient } from "@/app/App";
import { routes } from "@/app/routes";

type Handler = (init: RequestInit | undefined) => { status: number; body?: unknown };

/** A stub is a JSON body (served with 200) or a handler choosing status and body. */
type Stub = Handler | object;

function reply(stub: Stub | undefined, key: string, init: RequestInit | undefined): { status: number; body?: unknown } {
  if (stub === undefined) return { status: 404, body: { detail: `no stub for ${key}` } };
  if (typeof stub === "function") return (stub as Handler)(init);
  return { status: 200, body: stub };
}

/** Stub fetch with a table of "METHOD /api/path" -> response; anything else is a 404 the test will see. */
export function stubApi(table: Record<string, Stub>) {
  const calls: { key: string; body: unknown }[] = [];
  const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const key = `${init?.method ?? "GET"} ${url}`;
    calls.push({ key, body: typeof init?.body === "string" ? JSON.parse(init.body) : undefined });
    const { status, body } = reply(table[key], key, init);
    return Promise.resolve(
      new Response(status === 204 ? null : JSON.stringify(body), {
        status,
        headers: { "Content-Type": "application/json" },
      }),
    );
  });
  vi.stubGlobal("fetch", fetchMock);
  return calls;
}

function testClient() {
  const client = makeQueryClient();
  client.setDefaultOptions({ queries: { retry: false, staleTime: 0 }, mutations: { retry: false } });
  return client;
}

/** Render one component (no routes) with a fresh query client; returns the client for cache assertions. */
export function renderWithClient(ui: ReactNode) {
  const client = testClient();
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
  return client;
}

export function renderAt(path: string) {
  const client = testClient();
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(
    <QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
  return router;
}
