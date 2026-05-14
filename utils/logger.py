"""
Centralised logging factory.
Every module calls get_logger(__name__) to get a named logger that
writes formatted output to stdout.
"""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """
    Return a logger for the given module name.
    Idempotent – calling twice with the same name reuses the same logger.

    Format: 2024-01-01 12:00:00 | AgentName | INFO | message
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)-22s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    logger.propagate = False

    return logger