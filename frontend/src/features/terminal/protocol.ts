/** The `/api/terminal` WebSocket protocol (docs/04): raw pty bytes in, keystrokes or a resize message out. */

export const TERMINAL_PATH = "/api/terminal";

/** Close codes the server uses (backend `api/routers/terminal.py` and `api/security.py`). */
export const CLOSE = { shellExited: 1000, refused: 1008, serverError: 1011, tooMany: 1013 } as const;

/** Same origin as the page, so the localhost/Origin check passes in the built app and through the Vite proxy. */
export function terminalUrl(location: Pick<Location, "protocol" | "host">): string {
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  return `${scheme}//${location.host}${TERMINAL_PATH}`;
}

export function resizeMessage(cols: number, rows: number): string {
  return JSON.stringify({ resize: [cols, rows] });
}

/** Why the session ended, in words for the learner. `reason` is the server's own detail, in English. */
export function endedMessage(code: number, reason = ""): string {
  switch (code) {
    case CLOSE.shellExited:
      return "Shell đã thoát.";
    case CLOSE.tooMany:
      return "Đang mở quá nhiều terminal. Đóng bớt một tab khác rồi mở phiên mới.";
    case CLOSE.serverError:
      return reason ? `Máy chủ không mở được shell (${reason}).` : "Máy chủ không mở được shell.";
    case CLOSE.refused:
      return "Máy chủ từ chối kết nối: lab chỉ nhận trình duyệt trên chính máy này.";
    default:
      return "Mất kết nối tới máy chủ lab. Nó có đang chạy không?";
  }
}
