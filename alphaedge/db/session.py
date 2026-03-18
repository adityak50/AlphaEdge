"""
SQLAlchemy engine and session factory for the AlphaEdge database.

Provides
--------
- ``get_engine()``  — singleton engine bound to the configured SQLite path.
- ``get_session()`` — context-manager that yields a scoped ``Session``.
- ``init_db()``     — create all tables if they don't already exist.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from alphaedge.config import SQLALCHEMY_DATABASE_URL, SQLALCHEMY_ECHO
from alphaedge.db.models import Base
from alphaedge.logger import get_logger

log = get_logger(__name__)

_engine: Engine | None = None
_SessionFactory: sessionmaker | None = None


# ── SQLite performance pragmas ───────────────────────────────────────────────
@event.listens_for(Engine, "connect")
def _set_sqlite_pragmas(dbapi_connection, connection_record):  # noqa: ANN001
    """Enable WAL mode + foreign keys on every new SQLite connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.close()


def get_engine() -> Engine:
    """Return (and cache) the SQLAlchemy engine."""
    global _engine  # noqa: PLW0603
    if _engine is None:
        log.info("Creating SQLAlchemy engine → %s", SQLALCHEMY_DATABASE_URL)
        _engine = create_engine(
            SQLALCHEMY_DATABASE_URL,
            echo=SQLALCHEMY_ECHO,
            pool_pre_ping=True,
        )
    return _engine


def _get_session_factory() -> sessionmaker:
    """Lazily initialise and return the session factory."""
    global _SessionFactory  # noqa: PLW0603
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _SessionFactory


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """
    Context-manager that yields a SQLAlchemy ``Session``.

    Commits on clean exit, rolls back on exception, and always closes.

    Usage
    -----
    >>> with get_session() as session:
    ...     session.add(obj)
    """
    session = _get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    """
    Create all tables defined in :mod:`alphaedge.db.models`.

    Safe to call multiple times — ``create_all`` is a no-op for tables
    that already exist.
    """
    engine = get_engine()
    Base.metadata.create_all(engine)
    log.info(
        "Database initialised — tables: %s",
        list(Base.metadata.tables.keys()),
    )
