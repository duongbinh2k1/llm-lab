import { CLOSE, endedMessage, resizeMessage, terminalUrl } from "./protocol";

describe("terminal protocol", () => {
  it("connects to the page's own origin", () => {
    expect(terminalUrl({ protocol: "http:", host: "localhost:8000" })).toBe("ws://localhost:8000/api/terminal");
    expect(terminalUrl({ protocol: "https:", host: "localhost:5173" })).toBe("wss://localhost:5173/api/terminal");
  });

  it("sends the resize control message the backend expects", () => {
    expect(resizeMessage(132, 43)).toBe('{"resize":[132,43]}');
  });

  it("explains each way a session ends", () => {
    expect(endedMessage(CLOSE.shellExited)).toMatch(/thoát/);
    expect(endedMessage(CLOSE.tooMany)).toMatch(/quá nhiều/);
    expect(endedMessage(CLOSE.refused)).toMatch(/từ chối/);
    expect(endedMessage(CLOSE.serverError, "cannot start a shell: no pty")).toBe("Máy chủ không mở được shell (cannot start a shell: no pty).");
    expect(endedMessage(CLOSE.serverError)).toBe("Máy chủ không mở được shell.");
    expect(endedMessage(1006)).toMatch(/Mất kết nối/);
  });
});
