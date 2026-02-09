"""Postgres async session and sync engine for migrations."""
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy import create_engine
from config import get_settings
from storage.postgres_models import Base

_settings = get_settings()


def get_engine():
    return create_async_engine(
        _settings.postgres_url,
        echo=False,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


def get_sync_engine():
    return create_engine(
        _settings.postgres_url_sync,
        echo=False,
        pool_pre_ping=True,
    )


_engine = get_engine()
_async_session_factory = async_sessionmaker(
    _engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with _async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db():
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
