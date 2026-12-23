from __future__ import annotations

import logging

from api_app.config import settings
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

logger = logging.getLogger("dentalvision.db")


class Base(DeclarativeBase):
    pass


def normalize_database_url(url: str) -> str:
    """Use the installed psycopg (v3) driver for plain postgres:// URLs."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


def get_engine():
    if not settings.database_url:
        return None
    return create_engine(normalize_database_url(settings.database_url), pool_pre_ping=True)


engine = get_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def create_db_and_tables() -> None:
    """Create tables if a database is configured. The API works without one."""
    from api_app.db import models  # noqa: F401

    if engine is None:
        logger.info("DATABASE_URL is empty; running without a database.")
        return
    try:
        Base.metadata.create_all(bind=engine)
    except Exception:
        logger.warning("Database schema creation was skipped because PostgreSQL is not reachable.")
