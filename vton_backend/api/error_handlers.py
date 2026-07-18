"""Maps the internal `VTONBaseException` hierarchy onto consistent JSON
error responses, so every layer below the API can raise domain exceptions
without any awareness of HTTP.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from vton_backend.core.exceptions import VTONBaseException
from vton_backend.core.logger import get_logger

logger = get_logger(__name__)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(VTONBaseException)
    async def handle_vton_exception(
        request: Request, exc: VTONBaseException
    ) -> JSONResponse:
        logger.error(
            "Handled exception on {} {}: {} ({})",
            request.method,
            request.url.path,
            exc.message,
            exc.error_code,
        )
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception(
            "Unhandled exception on {} {}", request.method, request.url.path
        )
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected error occurred.",
                "details": {},
            },
        )
