"""
FastAPI application factory and Uvicorn entry point.

The ``create_app`` factory pattern keeps the application object testable:
tests can call ``create_app()`` to get a fresh, isolated instance rather
than importing a module-level singleton.

Run locally:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import ORJSONResponse

from app.api.middleware import RequestLoggingMiddleware, register_exception_handlers
from app.api.v1 import v1_router
from app.utils.config import get_settings
from app.utils.logger import configure_logging, get_logger

# ---------------------------------------------------------------------------
# Bootstrap logging immediately so any import-time issues are captured.
# ---------------------------------------------------------------------------
configure_logging()
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — startup and shutdown hooks
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan manager.

    Code before ``yield`` runs at startup; code after runs at shutdown.
    Wire heavy initialisation here (DB connections, FAISS index loading, etc.)
    instead of using module-level globals so resources can be properly cleaned up.
    """
    from app.db.database import Base, engine

    settings = get_settings()

    logger.info(
        "Starting up %s v%s [%s]",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.ENVIRONMENT,
    )

    # ------------------------------------------------------------------
    # Database — create tables if they don't already exist.
    # In production, use Alembic migrations instead of create_all().
    # ------------------------------------------------------------------
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database tables verified / created.")
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to initialise database: %s", exc)
        # Do not abort startup — the app can still serve non-DB routes.

    yield  # Application is live and serving requests.

    logger.info("Shutting down %s", settings.APP_NAME)

    # ------------------------------------------------------------------
    # Close the async DB engine / connection pool gracefully.
    # ------------------------------------------------------------------
    try:
        await engine.dispose()
        logger.info("Database engine disposed.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Error disposing DB engine: %s", exc)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application.

    Returns:
        A fully configured :class:`fastapi.FastAPI` instance.
    """
    settings = get_settings()

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=settings.APP_DESCRIPTION,
        # Use ORJSONResponse as the default for faster JSON serialisation.
        default_response_class=ORJSONResponse,
        # Disable interactive docs in production for security.
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
        openapi_url="/openapi.json" if not settings.is_production else None,
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Middleware (order matters — Starlette applies LIFO)
    # ------------------------------------------------------------------

    # 1. CORS — must be outermost so pre-flight OPTIONS requests are handled
    #    before any application logic runs.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[str(o) for o in settings.ALLOWED_ORIGINS],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
    )

    # 2. GZip compression for responses larger than 1 KB.
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    # 3. Request logging / tracing — runs after CORS but before routing.
    app.add_middleware(RequestLoggingMiddleware)

    # ------------------------------------------------------------------
    # Exception handlers
    # ------------------------------------------------------------------
    register_exception_handlers(app)

    # ------------------------------------------------------------------
    # Routers
    # ------------------------------------------------------------------
    app.include_router(v1_router, prefix=settings.API_V1_PREFIX)

    # ------------------------------------------------------------------
    # Root redirect
    # ------------------------------------------------------------------

    @app.get("/", include_in_schema=False, response_class=ORJSONResponse)
    async def root() -> dict:
        return {
            "name": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "docs": "/docs",
            "health": f"{settings.API_V1_PREFIX}/health",
        }

    return app


# ---------------------------------------------------------------------------
# Module-level app instance for Uvicorn
# ---------------------------------------------------------------------------

app = create_app()
