"""
Shared FastAPI dependencies injected via Depends().

Centralising all dependency wiring here keeps route handlers thin and
makes it trivial to override dependencies during testing.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db_session
from app.utils.config import Settings, get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Config dependency
# ---------------------------------------------------------------------------


def get_app_settings() -> Settings:
    """Inject the application Settings singleton."""
    return get_settings()


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


# ---------------------------------------------------------------------------
# Database session dependency
# ---------------------------------------------------------------------------

DbSessionDep = Annotated[AsyncSession, Depends(get_db_session)]


# ---------------------------------------------------------------------------
# Request ID
# ---------------------------------------------------------------------------


def get_request_id(request: Request) -> str:
    """Extract the request ID set by the logging middleware.

    Falls back to an empty string if the middleware has not run
    (e.g. during unit tests that call the route function directly).
    """
    return getattr(request.state, "request_id", "")


RequestIdDep = Annotated[str, Depends(get_request_id)]


# ---------------------------------------------------------------------------
# API key authentication (placeholder — wire real auth here)
# ---------------------------------------------------------------------------


async def verify_api_key(
    settings: SettingsDep,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    """Validate the X-API-Key header when the app is not in development mode.

    In development mode the check is skipped so the API is reachable
    without credentials.  Replace this stub with a DB lookup or token
    validation in production.
    """
    if settings.is_development:
        return  # Auth disabled in dev for convenience

    # TODO: Replace with real credential lookup.
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-API-Key header is required.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


ApiKeyDep = Annotated[None, Depends(verify_api_key)]
