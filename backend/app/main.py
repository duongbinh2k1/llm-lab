"""App factory: middleware, routers, error mapping and the built frontend.

Run with: uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final

from fastapi import APIRouter, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from app.api.routers import journal, learning, practice, system, terminal
from app.api.security import LocalhostOnlyMiddleware
from app.container import Container, build_container
from app.domain.errors import ContentError, InvalidInput, LabError, NotFound
from app.settings import Settings

API_PREFIX: Final = "/api"

# Domain errors -> HTTP, in exactly one place. A broken content file is an authoring bug, not the client's fault.
_ERROR_STATUS: Final[dict[type[LabError], int]] = {
    NotFound: status.HTTP_404_NOT_FOUND,
    InvalidInput: status.HTTP_422_UNPROCESSABLE_CONTENT,
    ContentError: status.HTTP_500_INTERNAL_SERVER_ERROR,
    LabError: status.HTTP_400_BAD_REQUEST,
}


def create_app(container: Container | None = None) -> FastAPI:
    lab = container or build_container(Settings.from_env())

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        lab.start()
        yield

    app = FastAPI(
        title="LLM Systems Lab",
        lifespan=lifespan,
        docs_url=f"{API_PREFIX}/docs",
        openapi_url=f"{API_PREFIX}/openapi.json",
        redoc_url=None,
    )
    app.state.services = lab.services
    app.add_middleware(LocalhostOnlyMiddleware, extra_origins=lab.settings.allowed_origins)
    _register_errors(app)
    app.include_router(_api_router(), prefix=API_PREFIX)
    _serve_frontend(app, lab.settings.frontend_dist)
    return app


def _api_router() -> APIRouter:
    api = APIRouter()
    for module in (learning, practice, journal, system, terminal):
        api.include_router(module.router)

    @api.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"], include_in_schema=False)
    def unknown_endpoint(path: str) -> Response:
        # Unknown /api paths must be a JSON 404, never the SPA's index.html.
        return JSONResponse({"detail": f"unknown endpoint: /api/{path}"}, status_code=status.HTTP_404_NOT_FOUND)

    return api


def _register_errors(app: FastAPI) -> None:
    @app.exception_handler(LabError)
    def handle_domain_error(_: Request, exc: LabError) -> Response:
        # The most specific registered class wins, whatever the order of the table.
        code = next(_ERROR_STATUS[kind] for kind in type(exc).__mro__ if kind in _ERROR_STATUS)
        return JSONResponse({"detail": str(exc)}, status_code=code)

    @app.exception_handler(RequestValidationError)
    def handle_invalid_request(_: Request, exc: RequestValidationError) -> Response:
        # Same `{"detail": "..."}` contract as domain errors. The offending input is never echoed back:
        # it may be large, and may not even be encodable (a lone surrogate).
        message = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return JSONResponse({"detail": message}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)


def _serve_frontend(app: FastAPI, dist: Path) -> None:
    """Serve the built SPA: real files as-is, every other path falls back to index.html (client routing)."""
    root = dist.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str) -> Response:
        index = root / "index.html"
        if not index.is_file():
            return JSONResponse(
                {"detail": "frontend is not built; run `npm run build` in frontend/"},
                status_code=status.HTTP_404_NOT_FOUND,
            )
        candidate = (root / path).resolve()
        if path and candidate.is_relative_to(root) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(index)
