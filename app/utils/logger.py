"""
Structured logging setup.

Outputs JSON in production (LOG_FORMAT=json) for log aggregators like
CloudWatch, Datadog, or ELK.  Falls back to a human-readable format in
development (LOG_FORMAT=text).

Usage:
    from app.utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Request received", extra={"request_id": "abc123"})
"""

from __future__ import annotations

import logging
import sys
from typing import Any

from app.utils.config import get_settings

# ---------------------------------------------------------------------------
# JSON formatter
# ---------------------------------------------------------------------------

try:
    import json

    class _JsonFormatter(logging.Formatter):
        """Emit log records as single-line JSON objects."""

        def format(self, record: logging.LogRecord) -> str:
            payload: dict[str, Any] = {
                "timestamp": self.formatTime(record, self.datefmt),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }

            # Attach extra fields injected via logger.info(..., extra={...})
            for key, value in record.__dict__.items():
                if key not in (
                    "args", "asctime", "created", "exc_info", "exc_text",
                    "filename", "funcName", "id", "levelname", "levelno",
                    "lineno", "module", "msecs", "message", "msg", "name",
                    "pathname", "process", "processName", "relativeCreated",
                    "stack_info", "thread", "threadName",
                ):
                    payload[key] = value

            if record.exc_info:
                payload["exception"] = self.formatException(record.exc_info)

            return json.dumps(payload, default=str)

except ImportError:
    _JsonFormatter = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def _build_handler(fmt: str) -> logging.Handler:
    handler = logging.StreamHandler(sys.stdout)
    if fmt == "json" and _JsonFormatter is not None:
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
    return handler


def configure_logging() -> None:
    """Configure the root logger once at application startup.

    Subsequent calls are idempotent — the handler is only attached once.
    """
    settings = get_settings()
    root = logging.getLogger()

    if root.handlers:
        # Already configured; avoid duplicate handlers on hot-reload.
        return

    root.setLevel(settings.LOG_LEVEL)
    root.addHandler(_build_handler(settings.LOG_FORMAT))

    # Silence noisy third-party loggers in production.
    if settings.is_production:
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A standard :class:`logging.Logger` instance.
    """
    return logging.getLogger(name)
