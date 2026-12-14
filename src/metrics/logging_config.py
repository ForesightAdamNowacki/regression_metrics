from __future__ import annotations

import io
import logging
import sys
from collections.abc import Callable
from functools import wraps
from typing import ClassVar, ParamSpec, TextIO, TypeVar

logger: logging.Logger = logging.getLogger("trana_ai_analytics_agent_evals")

Parameters = ParamSpec("Parameters")
ReturnValue = TypeVar("ReturnValue")


class CustomFormatter(logging.Formatter):
    RESET: ClassVar[str] = "\033[0m"
    BOLD: ClassVar[str] = "\033[1m"
    GREY: ClassVar[str] = "\033[90m"
    YELLOW: ClassVar[str] = "\033[33m"
    RED: ClassVar[str] = "\033[31m"

    BASE_FORMAT: ClassVar[str] = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

    FORMATS: ClassVar[dict[int, str]] = {
        logging.DEBUG: GREY + BASE_FORMAT + RESET,
        logging.INFO: BOLD + BASE_FORMAT + RESET,
        logging.WARNING: YELLOW + BASE_FORMAT + RESET,
        logging.ERROR: RED + BASE_FORMAT + RESET,
        logging.CRITICAL: BOLD + RED + BASE_FORMAT + RESET,
    }

    def format(self, record: logging.LogRecord) -> str:
        log_format = self.FORMATS.get(record.levelno, self.BASE_FORMAT)
        formatter = logging.Formatter(log_format)
        return formatter.format(record)


def setup_logging() -> None:
    logger.debug("Configuring metrics logging")
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    handler: logging.StreamHandler[TextIO] = logging.StreamHandler(sys.stdout)
    handler.setFormatter(CustomFormatter())

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.handlers.clear()
    root_logger.addHandler(handler)


def log_call[**Parameters, ReturnValue](
    function: Callable[Parameters, ReturnValue],
) -> Callable[Parameters, ReturnValue]:
    logger.debug(f"Adding call logging to {function.__qualname__}")

    @wraps(function)
    def wrapped(*args: Parameters.args, **kwargs: Parameters.kwargs) -> ReturnValue:
        logger.debug(f"Calling {function.__qualname__}")
        result = function(*args, **kwargs)
        logger.debug(f"Finished {function.__qualname__}")
        return result

    return wrapped
