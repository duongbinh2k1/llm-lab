"""Accept only same-origin requests addressed to localhost (HTTP and WebSocket).

- Host check: defeats DNS rebinding (a hostile domain resolving to 127.0.0.1).
- Origin check: a present Origin must be this server itself, or explicitly allowed (the Vite dev server).
  Any other local port is refused too: another local app or dev server must not be able to run code here.
There is no CORS on purpose: the frontend is served from the same origin.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Final
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Receive, Scope, Send

LOCAL_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1"})
WS_POLICY_VIOLATION: Final = 1008


def _hostname(netloc: str) -> str | None:
    try:
        return urlsplit(f"//{netloc}").hostname
    except ValueError:
        return None


# Exactly a local host name with an optional port. Parsing with urlsplit would also accept "evil@localhost".
_LOCAL_HOST_HEADER: Final = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?", re.IGNORECASE)


def is_local_host_header(value: str | None) -> bool:
    return value is not None and _LOCAL_HOST_HEADER.fullmatch(value) is not None


def origin_netloc(origin: str) -> str | None:
    """`host[:port]` of an http(s) Origin, lowercased; None if it is not a well-formed http(s) origin."""
    try:
        parts = urlsplit(origin)
    except ValueError:
        return None
    return parts.netloc.lower() if parts.scheme in {"http", "https"} and parts.netloc else None


class LocalhostOnlyMiddleware:
    def __init__(self, app: ASGIApp, extra_origins: Iterable[str] = ()) -> None:
        self._app = app
        self._extra = frozenset(n for n in map(origin_netloc, extra_origins) if n and _hostname(n) in LOCAL_HOSTS)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"} or self._allowed(scope):
            await self._app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": WS_POLICY_VIOLATION})
            return
        await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b'{"detail":"only localhost is allowed"}'})

    def _allowed(self, scope: Scope) -> bool:
        headers = {key.decode("latin-1"): value.decode("latin-1") for key, value in scope["headers"]}
        host = headers.get("host")
        if not is_local_host_header(host):
            return False
        origin = headers.get("origin")
        if origin is None:  # same-origin GETs and non-browser clients (curl) send none
            return True
        netloc = origin_netloc(origin)
        return netloc is not None and (netloc == (host or "").lower() or netloc in self._extra)
