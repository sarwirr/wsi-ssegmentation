"""
Logging setup using loguru.
"""
import sys
from pathlib import Path
from typing import Optional
from loguru import logger as _root_logger

_configured = False


def setup_logging(level: str = "INFO", log_file: Optional[Path] = None) -> None:
    global _configured
    _root_logger.remove()
    fmt = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>"
    )
    _root_logger.add(sys.stderr, format=fmt, level=level, colorize=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        _root_logger.add(
            str(log_file),
            format=fmt,
            level=level,
            rotation="50 MB",
            retention="7 days",
            colorize=False,
        )
    _configured = True


def get_logger(name: str):
    if not _configured:
        setup_logging()
    return _root_logger.bind(name=name)
