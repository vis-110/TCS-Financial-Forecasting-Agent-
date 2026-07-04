"""
Health check router — GET /api/v1/health

Returns the operational status of the API and all critical dependencies.
Used by load balancers, container orchestrators, and monitoring tools.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

from fastapi import APIRouter, status

from app.api.dependencies import SettingsDep
from app.schemas.health import ComponentHealth, ComponentStatus, HealthResponse
from app.utils.logger import get_logger

router = APIRouter(prefix="/health", tags=["Health"])
logger = get_logger(__name__)

# Module-level start time for uptime calculation.
_START_TIME = time.monotonic()


@router.get(
    "",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Health check",
    description=(
        "Returns the overall health status and per-component diagnostics. "
        "A 200 response with status='healthy' confirms the API is fully operational. "
        "A 200 response with status='degraded' means some non-critical components "
        "are unhealthy but the API can still serve requests."
    ),
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "One or more critical components are unhealthy.",
        }
    },
)
async def health_check(settings: SettingsDep) -> HealthResponse:
    """Probe all registered components and compute aggregate status."""

    components: list[ComponentHealth] = []

    # ------------------------------------------------------------------
    # Component probes
    # Each probe function is a stub; replace with real checks as the
    # corresponding infrastructure is wired in.
    # ------------------------------------------------------------------

    components.append(await _probe_database())
    components.append(await _probe_vector_store())
    components.append(await _probe_llm())

    # Aggregate: unhealthy > degraded > healthy
    statuses = {c.status for c in components}
    if ComponentStatus.UNHEALTHY in statuses:
        aggregate = ComponentStatus.UNHEALTHY
    elif ComponentStatus.DEGRADED in statuses:
        aggregate = ComponentStatus.DEGRADED
    else:
        aggregate = ComponentStatus.HEALTHY

    uptime = time.monotonic() - _START_TIME

    logger.debug(
        "Health check completed",
        extra={"aggregate_status": aggregate, "uptime_seconds": uptime},
    )

    return HealthResponse(
        status=aggregate,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        components=components,
        uptime_seconds=round(uptime, 2),
    )


# ---------------------------------------------------------------------------
# Component probe stubs
# ---------------------------------------------------------------------------


async def _probe_database() -> ComponentHealth:
    """Check MySQL connectivity (stub)."""
    # TODO: Run `SELECT 1` via the async session factory.
    return ComponentHealth(
        name="database",
        status=ComponentStatus.HEALTHY,
        message="Probe not yet implemented.",
    )


async def _probe_vector_store() -> ComponentHealth:
    """Check FAISS index accessibility (stub)."""
    # TODO: Verify the FAISS index file exists and is loadable.
    return ComponentHealth(
        name="vector_store",
        status=ComponentStatus.HEALTHY,
        message="Probe not yet implemented.",
    )


async def _probe_llm() -> ComponentHealth:
    """Check OpenAI API reachability (stub)."""
    # TODO: Send a lightweight ping (e.g. list models) to the OpenAI API.
    return ComponentHealth(
        name="llm",
        status=ComponentStatus.HEALTHY,
        message="Probe not yet implemented.",
    )
