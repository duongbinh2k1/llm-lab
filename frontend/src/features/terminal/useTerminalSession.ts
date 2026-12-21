import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from "react";
import { FitAddon } from "@xterm/addon-fit";
import { Terminal } from "@xterm/xterm";
import { isTabTrapToggle } from "@/shared/lib/platform";
import { endedMessage, resizeMessage, terminalUrl } from "./protocol";
import { terminalFont, terminalTheme } from "./xtermTheme";

export type TerminalStatus = { kind: "connecting" } | { kind: "open" } | { kind: "ended"; message: string };

type Options = {
  screenReader: boolean;
  /** Take focus once ready: only when the learner asked for this shell ("Phiên mới"), never on page load. */
  autoFocus: boolean;
};

type Session = {
  status: TerminalStatus;
  /** True while Tab goes to the shell (completion); false while it moves focus out of the terminal. */
  tabTrapped: boolean;
  focus: () => void;
  clear: () => void;
};

const FONT_SIZE = 13;
const LINE_HEIGHT = 1.25;
const SCROLLBACK_LINES = 5000;

/** Fonts are self-hosted and load lazily; xterm measures its cell once, so the font must be ready first. */
async function fontReady(family: string): Promise<void> {
  try {
    await document.fonts.load(`${String(FONT_SIZE)}px ${family}`);
  } catch {
    // No font API (tests) or a missing font: a fallback face only costs looks, never block the terminal on it.
  }
}

type Callbacks = {
  onStatus: (status: TerminalStatus) => void;
  onTabTrap: (trapped: boolean) => void;
};

/**
 * xterm.js in `element`, wired to a new WebSocket shell. Returns the teardown, which also ends the shell.
 * The element must be laid out (visible): xterm measures its character cell when it opens.
 */
function startTerminal(element: HTMLDivElement, options: Options, { onStatus, onTabTrap }: Callbacks): { term: Terminal; stop: () => void } {
  let trapped = true;
  const term = new Terminal({
    theme: terminalTheme(),
    fontFamily: terminalFont(),
    fontSize: FONT_SIZE,
    lineHeight: LINE_HEIGHT,
    scrollback: SCROLLBACK_LINES,
    cursorBlink: true,
    screenReaderMode: options.screenReader,
  });
  const fit = new FitAddon();
  term.loadAddon(fit);
  term.attachCustomKeyEventHandler((event) => {
    if (isTabTrapToggle(event)) {
      // Swallow keydown and keypress alike, or the keypress would also type a carriage return (Ctrl+M).
      if (event.type === "keydown") {
        trapped = !trapped;
        onTabTrap(trapped);
      }
      return false;
    }
    // Returning false leaves the key to the browser, so Tab moves focus on.
    return trapped || event.key !== "Tab";
  });

  let socket: WebSocket | null = null;
  let observer: ResizeObserver | null = null;
  let frame = 0;
  const stop = () => {
    cancelAnimationFrame(frame);
    observer?.disconnect();
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onclose = null;
      socket.close();
    }
    term.dispose(); // also disposes the addon and every onData/onResize listener
  };

  try {
    term.open(element);
    const ws = new WebSocket(terminalUrl(window.location));
    socket = ws;
    ws.binaryType = "arraybuffer";
    const send = (message: string) => {
      if (ws.readyState === WebSocket.OPEN) ws.send(message);
    };
    const refit = () => {
      // A hidden panel has no size; fitting it would shrink the shell to nothing.
      if (element.clientWidth > 0 && element.clientHeight > 0) fit.fit();
    };
    ws.onopen = () => {
      onStatus({ kind: "open" });
      refit();
      send(resizeMessage(term.cols, term.rows));
    };
    ws.onmessage = (event: MessageEvent<ArrayBuffer | string>) => {
      term.write(typeof event.data === "string" ? event.data : new Uint8Array(event.data));
    };
    ws.onclose = (event) => {
      onStatus({ kind: "ended", message: endedMessage(event.code, event.reason) });
      term.options.cursorBlink = false;
      term.options.disableStdin = true; // typing into a dead session would vanish silently
    };
    term.onData(send);
    term.onResize(({ cols, rows }) => {
      send(resizeMessage(cols, rows));
    });
    observer = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(refit);
    });
    observer.observe(element);
    refit();
    if (options.autoFocus) term.focus();
  } catch (error) {
    stop();
    throw error;
  }
  return { term, stop };
}

/**
 * One shell for the life of the calling component (remount it for a fresh one), shown in `host`.
 * Everything is torn down on unmount, which also kills the shell.
 */
export function useTerminalSession(host: RefObject<HTMLDivElement | null>, { screenReader, autoFocus }: Options): Session {
  const [status, setStatus] = useState<TerminalStatus>({ kind: "connecting" });
  const [tabTrapped, setTabTrapped] = useState(true);
  const terminal = useRef<Terminal | null>(null);
  const options = useRef({ screenReader, autoFocus });
  useLayoutEffect(() => {
    options.current = { screenReader, autoFocus };
  });

  useEffect(() => {
    let alive = true;
    let stop = () => {};
    void fontReady(terminalFont()).then(() => {
      const element = host.current;
      if (!alive || !element) return;
      try {
        const started = startTerminal(element, options.current, {
          onStatus: (next) => {
            if (alive) setStatus(next);
          },
          onTabTrap: setTabTrapped,
        });
        terminal.current = started.term;
        stop = started.stop;
      } catch (error) {
        console.error("terminal failed to start", error);
        const detail = error instanceof Error ? error.message : String(error);
        setStatus({ kind: "ended", message: `Không mở được terminal (${detail}). Hãy tải lại trang.` });
      }
    });
    return () => {
      alive = false;
      terminal.current = null;
      stop();
    };
  }, [host]);

  useEffect(() => {
    if (terminal.current) terminal.current.options.screenReaderMode = screenReader;
  }, [screenReader]);

  return {
    status,
    tabTrapped,
    focus: () => terminal.current?.focus(),
    clear: () => terminal.current?.clear(),
  };
}
