"""WebSocket `/terminal` (docs/04): the transport only. The protocol and the shell live in TerminalService."""

from __future__ import annotations

from typing import Final

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.deps import Terminals
from app.domain.errors import LabError, Unavailable

router = APIRouter(tags=["system"])

WS_NORMAL_CLOSURE: Final = 1000
WS_INTERNAL_ERROR: Final = 1011
WS_TRY_AGAIN_LATER: Final = 1013
SHELL_EXITED: Final = "shell exited"
_MAX_REASON_BYTES: Final = 123  # the WebSocket limit for a close reason


class _SocketConnection:
    """`domain.terminal.TerminalConnection` over a Starlette WebSocket."""

    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self.gone = False

    async def receive(self) -> str | None:
        while not self.gone:
            message = await self._websocket.receive()
            if message["type"] == "websocket.disconnect":
                self.gone = True
            elif (text := message.get("text")) is not None:
                return str(text)
        return None

    async def send(self, data: bytes) -> None:
        if self.gone:
            return
        try:
            await self._websocket.send_bytes(data)
        except WebSocketDisconnect:
            self.gone = True


@router.websocket("/terminal")
async def terminal(websocket: WebSocket, terminals: Terminals) -> None:
    await websocket.accept()
    connection = _SocketConnection(websocket)
    try:
        await terminals.serve(connection)
    except Unavailable as exc:
        await websocket.close(code=WS_TRY_AGAIN_LATER, reason=_reason(exc))
        return
    except LabError as exc:
        await websocket.close(code=WS_INTERNAL_ERROR, reason=_reason(exc))
        return
    if not connection.gone:
        await websocket.close(code=WS_NORMAL_CLOSURE, reason=SHELL_EXITED)


def _reason(exc: Exception) -> str:
    return str(exc).encode("utf-8")[:_MAX_REASON_BYTES].decode("utf-8", errors="ignore")
