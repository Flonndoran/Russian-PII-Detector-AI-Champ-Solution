"""Centralised logging setup using loguru."""

from __future__ import annotations

import sys
from typing import Literal

from loguru import logger

LogLevel = Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"]


def configure_logging(
    level: LogLevel = "INFO",
    *,
    json: bool = False,
    log_file: str | None = None,
) -> None:
    """Configure loguru for the whole application.

    Call once at application startup (e.g. in main() or FastAPI lifespan).
    """
    logger.remove()

    fmt_text = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>"
    )
    fmt_json = "{message}"  # loguru serialise=True handles JSON formatting

    logger.add(
        sys.stderr,
        level=level,
        format=fmt_text if not json else fmt_json,
        serialize=json,
        colorize=not json,
        backtrace=True,
        diagnose=True,
    )

    if log_file:
        logger.add(
            log_file,
            level=level,
            rotation="100 MB",
            retention="14 days",
            compression="gz",
            serialize=json,
        )
