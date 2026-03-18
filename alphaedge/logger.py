"""
Structured logging setup for the AlphaEdge platform.

Provides a rotating file handler + colourised console handler so every module
can simply call ``get_logger(__name__)`` for consistent, production-grade
logging across the entire pipeline.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from alphaedge.config import (
    LOG_BACKUP_COUNT,
    LOG_DATE_FORMAT,
    LOG_FILE,
    LOG_FORMAT,
    LOG_LEVEL,
    LOG_MAX_BYTES,
)

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger with file + console handlers.

    Calling this multiple times with the same *name* returns the same
    logger instance (standard ``logging`` behaviour).  The root AlphaEdge
    handler configuration is applied exactly once.

    Parameters
    ----------
    name : str
        Typically ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
    """
    global _CONFIGURED  # noqa: PLW0603

    if not _CONFIGURED:
        _setup_root_logger()
        _CONFIGURED = True

    return logging.getLogger(name)


def _setup_root_logger() -> None:
    """Configure the root ``alphaedge`` logger with rotating file + console."""
    root = logging.getLogger("alphaedge")
    root.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    # ── File handler (rotating) ──────────────────────────────────────────
    fh = RotatingFileHandler(
        LOG_FILE,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    root.addHandler(fh)

    # ── Console handler ──────────────────────────────────────────────────
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
    ch.setFormatter(formatter)
    root.addHandler(ch)

    root.info("AlphaEdge logging initialised (level=%s, file=%s)", LOG_LEVEL, LOG_FILE)
