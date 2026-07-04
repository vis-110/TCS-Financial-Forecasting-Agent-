"""
Pydantic schemas for the health check endpoints.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ComponentStatus(str, Enum):
    """Status of a single system component."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


class ComponentHealth(BaseModel):
    """Health detail for a single dependency (DB, vector store, LLM, etc.)."""

    name: str
    status: ComponentStatus
    latency_ms: float | None = Field(default=None, description="Probe round-trip in ms.")
    message: str | None = None


class HealthResponse(BaseModel):
    """Response body for GET /api/v1/health.

    The top-level status is the worst status across all components.
    """

    status: ComponentStatus
    version: str
    environment: str
    components: list[ComponentHealth] = Field(default_factory=list)
    uptime_seconds: float | None = None
