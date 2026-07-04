"""
API v1 router aggregator.

All v1 sub-routers are registered here.  The main app factory imports a
single ``v1_router`` and mounts it under the versioned prefix defined in
Settings.API_V1_PREFIX.

Adding a new v1 endpoint group:
  1. Create ``app/api/v1/<domain>.py`` with an ``APIRouter``.
  2. Import and include it below.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.forecast import router as forecast_router
from app.api.v1.health import router as health_router

v1_router = APIRouter()

v1_router.include_router(health_router)
v1_router.include_router(forecast_router)

__all__ = ["v1_router"]
