"""
Structured logging with Rich console output and rotating file handler.
All pipeline scripts import get_logger() from here.
"""

import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

_LOG_DIR = Path(os.getenv("LOG_DIR", "logs"))
_LOG_DIR.mkdir(parents=True, exist_ok=True)

_DATESTAMP = datetime.now().strftime("%Y-%m-%d")
_LOG_FILE = _LOG_DIR / f"pipeline_{_DATESTAMP}.log"

_console = Console(stderr=True)


def get_logger(name: str) -> logging.Logger:
    """
    Return a logger that:
    - Writes coloured output to stderr via Rich
    - Appends structured text to a rotating log file

    Args:
        name: Usually __name__ of the calling module.

    Returns:
        Configured Logger instance.
    """
    level_str = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_str, logging.INFO)

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)

    # ── Rich console handler ────────────────────────────────────────────────
    rich_handler = RichHandler(
        console=_console,
        show_time=True,
        show_path=False,
        markup=True,
        rich_tracebacks=True,
    )
    rich_handler.setLevel(level)
    logger.addHandler(rich_handler)

    # ── Rotating file handler (10 MB × 5 backups) ──────────────────────────
    file_handler = RotatingFileHandler(
        _LOG_FILE,
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # Prevent propagation to root logger (avoids duplicate output)
    logger.propagate = False

    return logger
