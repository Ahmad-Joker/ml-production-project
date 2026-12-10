"""Configure Python logging once and hand out named loggers."""

import logging

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_is_configured = False


def setup_logging(level: str = "INFO") -> None:
    """Set the log format and level for the whole app (only the first call counts)."""
    global _is_configured
    if _is_configured:
        return
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt=DATE_FORMAT)
    _is_configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger for a module, e.g. get_logger(__name__)."""
    return logging.getLogger(name)
