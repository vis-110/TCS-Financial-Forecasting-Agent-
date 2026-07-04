"""
Async SQLAlchemy engine and session factory.

Uses aiomysql as the async MySQL driver.  The engine is configured with
connection pool settings appropriate for a production FastAPI application.

Usage (in route handlers / services)
-------------------------------------
    from app.db.database import get_db_session
    from sqlalchemy.ext.asyncio import AsyncSession

    async def my_service(session: AsyncSession) -> None:
        result = await session.execute(select(SomeModel))

Or via FastAPI Depends (see app.api.dependencies):
    from app.api.dependencies import DbSessionDep
"""

from __future__ import annotations

from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# aiomysql compatibility patch — must run before the engine is created.
#
# SQLAlchemy 2.0 calls connection.ping(reconnect=False) as a keyword arg
# when pool_pre_ping=True.  aiomysql 0.2.0's AsyncAdapt_aiomysql_connection
# defines ping(self, reconnect) with only a positional parameter, so the
# keyword call raises:
#   "ping() missing 1 required positional argument: 'reconnect'"
#
# The adapter uses __slots__ = ('dbapi', '_execute_mutex'), so we cannot
# assign a replacement on an instance.  Instead we patch the class method
# directly — safe because this module is imported once at startup.
# ---------------------------------------------------------------------------


def _apply_aiomysql_ping_patch() -> None:
    try:
        from sqlalchemy.dialects.mysql.aiomysql import (
            AsyncAdapt_aiomysql_connection,
        )

        _original_ping = AsyncAdapt_aiomysql_connection.ping

        def _ping_patched(self, reconnect: bool = False) -> None:  # noqa: FBT001
            return _original_ping(self, reconnect)

        AsyncAdapt_aiomysql_connection.ping = _ping_patched  # type: ignore[method-assign]
        logger.debug("aiomysql ping() patch applied successfully.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not apply aiomysql ping() patch: %s", exc)


_apply_aiomysql_ping_patch()


# ---------------------------------------------------------------------------
# Declarative base — all ORM models inherit from this
# ---------------------------------------------------------------------------


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for all ORM models."""
    pass


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def _build_engine() -> AsyncEngine:
    settings = get_settings()
    logger.info("Creating async DB engine — url prefix: %s", settings.DATABASE_URL.split("@")[-1])
    return create_async_engine(
        settings.DATABASE_URL,
        # Pool sizing: 5 base connections, overflow up to 10 more.
        pool_size=5,
        max_overflow=10,
        # Recycle connections every 30 minutes to prevent stale connections.
        pool_recycle=1800,
        # Raise if no connection is available within 30 s.
        pool_timeout=30,
        # Echo SQL only in debug mode.
        echo=settings.DEBUG,
        # pool_pre_ping validates connections before use — the class-level
        # patch above makes this safe with aiomysql 0.2.0.
        pool_pre_ping=True,
    )


engine: AsyncEngine = _build_engine()


# Session factory — reused across the application lifetime.
async_session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,  # Avoid lazy-load issues after commit in async context.
    autoflush=False,
    autocommit=False,
)


# ---------------------------------------------------------------------------
# Session dependency helper
# ---------------------------------------------------------------------------


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield an AsyncSession and guarantee it is closed after use.

    Use this as a FastAPI dependency via ``Depends(get_db_session)``.
    Rolls back automatically on exception, then closes the session.

    Example::

        @router.post("/items")
        async def create_item(session: AsyncSession = Depends(get_db_session)):
            ...
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
