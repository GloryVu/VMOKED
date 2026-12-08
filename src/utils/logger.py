"""Logging setup for training and evaluation runs."""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = "vsmoked",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure the root logger with a console handler (and optionally a file handler).

    Safe to call multiple times: handlers are not duplicated.

    Args:
        name: Logger name (use root logger name "" for global setup).
        log_file: Optional path to write logs to disk.
        level: Logging level (default: INFO).

    Returns:
        Configured logger.
    """
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger(name)
    log.setLevel(level)

    if not log.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        log.addHandler(ch)

    if log_file and not any(isinstance(h, logging.FileHandler) for h in log.handlers):
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        log.addHandler(fh)

    return log
