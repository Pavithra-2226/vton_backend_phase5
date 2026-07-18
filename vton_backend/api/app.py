"""FastAPI application factory.

Uses the standard `create_app()` factory pattern so tests can build isolated
app instances (with overridden containers) instead of importing a
module-level singleton app object.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from vton_backend.api.dependencies import ApplicationContainer, build_container
from vton_backend.api.error_handlers import register_error_handlers
from vton_backend.api.routes import health
from vton_backend.core.constants import API_PREFIX, PROJECT_NAME
from vton_backend.core.logger import get_logger

logger = get_logger(__name__)


def create_app(
    *,
    config_dir: Optional[Path] = None,
    container: Optional[ApplicationContainer] = None,
) -> FastAPI:
    """Build a fully configured FastAPI application.

    Args:
        config_dir: Optional override for the configuration directory.
        container: Optional pre-built `ApplicationContainer` — primarily for
            tests that want to inject fakes/mocks instead of real
            infrastructure.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = container or build_container(config_dir=config_dir)
        logger.info("Application startup complete.")
        yield
        app.state.container.model_manager.unload_all()
        logger.info("Application shutdown complete.")

    app = FastAPI(
        title=PROJECT_NAME,
        version="0.1.0",
        description=(
            "Production-ready AI Virtual Try-On backend foundation. Model "
            "endpoints are added incrementally as InsightFace, DWPose, "
            "InstantID, SCHP, DensePose, BiRefNet, IDM-VTON and SAM2 "
            "integrations come online."
        ),
        lifespan=lifespan,
    )

    # CORS is configured from settings once the container exists; for the
    # foundation build we apply a permissive default suitable for local
    # development and tighten it via config in production deployments.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_error_handlers(app)

    app.include_router(health.router, prefix=API_PREFIX)

    return app
