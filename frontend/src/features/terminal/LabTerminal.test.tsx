import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { StrictMode } from "react";
import { LabTerminal } from "./LabTerminal";

type KeyHandler = (event: KeyboardEvent) => boolean;

/** xterm.js needs a layout engine; this stand-in records what the hook does with it. */
const xterm = vi.hoisted(() => {
  class FakeTerminal {
    static instances: FakeTerminal[] = [];
    options: Record<string, unknown>;
    cols = 80;
    rows = 24;
    written: (string | Uint8Array)[] = [];
    focused = false;
    disposed = false;
    keyHandler: KeyHandler = () => true;
    dataListener: (data: string) => void = () => undefined;

    constructor(options: Record<string, unknown>) {
      this.options = { ...options };
      FakeTerminal.instances.push(this);
    }
    open() {}
    loadAddon() {}
    attachCustomKeyEventHandler(handler: KeyHandler) {
      this.keyHandler = handler;
    }
    onData(listener: (data: string) => void) {
      this.dataListener = listener;
      return { dispose: () => undefined };
    }
    onResize() {
      return { dispose: () => undefined };
    }
    write(data: string | Uint8Array) {
      this.written.push(data);
    }
    focus() {
      this.focused = true;
    }
    clear() {}
    dispose() {
      this.disposed = true;
    }
  }
  return { FakeTerminal };
});

vi.mock("@xterm/xterm", () => ({ Terminal: xterm.FakeTerminal }));
vi.mock("@xterm/addon-fit", () => ({ FitAddon: class { fit() {} } }));

class FakeSocket {
  static readonly OPEN = 1;
  static instances: FakeSocket[] = [];
  readyState = 0;
  binaryType = "blob";
  sent: string[] = [];
  closed = false;
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: ArrayBuffer | string }) => void) | null = null;
  onclose: ((event: { code: number; reason: string }) => void) | null = null;

  constructor(readonly url: string) {
    FakeSocket.instances.push(this);
  }
  send(message: string) {
    this.sent.push(message);
  }
  close() {
    this.closed = true;
  }
  serverOpens() {
    this.readyState = FakeSocket.OPEN;
    this.onopen?.();
  }
  serverCloses(code: number, reason = "") {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }
}

const live = () => FakeSocket.instances.filter((s) => !s.closed);
const lastTerminal = () => xterm.FakeTerminal.instances.at(-1);
const key = (overrides: Partial<KeyboardEvent>) => ({ type: "keydown", key: "m", ctrlKey: true, shiftKey: false, altKey: false, metaKey: false, ...overrides }) as KeyboardEvent;

async function connected() {
  await waitFor(() => {
    expect(live()).toHaveLength(1);
  });
  const socket = live()[0];
  if (!socket) throw new Error("no socket");
  act(() => {
    socket.serverOpens();
  });
  return socket;
}

beforeEach(() => {
  FakeSocket.instances = [];
  xterm.FakeTerminal.instances = [];
  vi.stubGlobal("WebSocket", FakeSocket);
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("LabTerminal", () => {
  it("opens exactly one socket under StrictMode, to this origin, and closes it on unmount", async () => {
    const { unmount } = render(
      <StrictMode>
        <LabTerminal />
      </StrictMode>,
    );
    const socket = await connected();
    expect(socket.url).toBe(`ws://${window.location.host}/api/terminal`);
    expect(screen.getByRole("status")).toHaveTextContent("Đã kết nối");
    unmount();
    expect(live()).toHaveLength(0);
    expect(xterm.FakeTerminal.instances.every((t) => t.disposed)).toBe(true);
  });

  it("sends its size on open, writes output, and sends typing", async () => {
    render(<LabTerminal />);
    const socket = await connected();
    expect(socket.sent).toEqual(['{"resize":[80,24]}']);
    act(() => {
      socket.onmessage?.({ data: new Uint8Array([104, 105]).buffer });
    });
    expect(lastTerminal()?.written).toEqual([new Uint8Array([104, 105])]);
    lastTerminal()?.dataListener("ls\r");
    expect(socket.sent.at(-1)).toBe("ls\r");
  });

  it("does not take focus on page load, but a new session does", async () => {
    render(<LabTerminal />);
    const first = await connected();
    expect(lastTerminal()?.focused).toBe(false);
    act(() => {
      first.serverCloses(1013, "too many open terminals");
    });
    expect(screen.getByRole("status")).toHaveTextContent(/Đã ngắt.*quá nhiều terminal/);
    expect(lastTerminal()?.options.disableStdin).toBe(true);

    await userEvent.click(screen.getByRole("button", { name: "Phiên mới" }));
    await connected();
    expect(first.closed).toBe(true);
    expect(xterm.FakeTerminal.instances).toHaveLength(2);
    expect(lastTerminal()?.focused).toBe(true);
    expect(screen.getByRole("status")).toHaveTextContent("Đã kết nối");
  });

  it("toggles whether Tab leaves the terminal, without typing the toggle key", async () => {
    render(<LabTerminal />);
    await connected();
    const term = lastTerminal();
    if (!term) throw new Error("no terminal");
    expect(term.keyHandler(key({ type: "keydown", key: "Tab", ctrlKey: false }))).toBe(true);
    act(() => {
      expect(term.keyHandler(key({}))).toBe(false);
    });
    expect(term.keyHandler(key({ type: "keypress" }))).toBe(false);
    expect(screen.getByText(/Tab đang chuyển focus ra ngoài/)).toBeInTheDocument();
    expect(term.keyHandler(key({ key: "Tab", ctrlKey: false }))).toBe(false);
    expect(term.keyHandler(key({ key: "a", ctrlKey: false }))).toBe(true);
  });

  it("explains a server that cannot start a shell", async () => {
    render(<LabTerminal />);
    const socket = await connected();
    act(() => {
      socket.serverCloses(1011, "cannot start a shell: no pty");
    });
    expect(screen.getByRole("status")).toHaveTextContent("Máy chủ không mở được shell (cannot start a shell: no pty).");
  });
});
